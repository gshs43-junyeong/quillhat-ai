//! A small web server for `index.html`. It only listens on this computer.
//!
//!   GET  /index.html   the chat page
//!   GET  /intro.html   the page about the model
//!   GET  /api/models   the trained models
//!   POST /api/chat     answers a conversation, one JSON object per line
//!   POST /api/tokens   the word pieces of a text, as the model sees them
//!   POST /api/feedback keeps a rating of an answer for `reinforce`

use crate::chat::{Sampling, Session, is_foreign};
use crate::data::clean;
use crate::feedback::{self, Rating};
use crate::file::Document;
use crate::model::{Config, Model};
use crate::about::label;
use crate::names;
use crate::tokenizer::Tokenizer;
use crate::train::{self, State};
use anyhow::{Context, Result, bail, ensure};
use candle_core::Device;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

const MAX_HEADER: u64 = 32 * 1024;
const MAX_BODY: usize = 4 * 1024 * 1024;

struct Loaded {
    id: String,
    saved: SystemTime,
    model: Model,
    tok: Tokenizer,
}

struct Server {
    page: PathBuf,
    models: PathBuf,
    /// Where the ratings go. Locked while one is written.
    feedback: Mutex<PathBuf>,
    port: u16,
    dev: Device,
    /// The model in use. Only one answer is generated at a time.
    loaded: Mutex<Option<Loaded>>,
    /// For counting tokens, also while an answer is generated: the model's name and its tokenizer.
    counter: Mutex<Option<(String, Tokenizer)>>,
}

#[derive(Deserialize)]
struct TokensRequest {
    model: String,
    text: String,
    /// Also send the pieces, and not only their number.
    #[serde(default)]
    pieces: bool,
}

/// The pieces of at most this many tokens are sent.
const MAX_PIECES: usize = 2000;

#[derive(Deserialize)]
struct ChatRequest {
    model: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    file: String,
    /// Alternating messages, the human first and last.
    messages: Vec<String>,
}

struct Request {
    method: String,
    path: String,
    host: String,
    content_type: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> Result<Request> {
    let mut reader = BufReader::new(stream);
    let mut head = (&mut reader).take(MAX_HEADER);
    let mut line = String::new();
    head.read_line(&mut line)?;
    let mut first = line.split_whitespace();
    let method = first.next().context("empty request")?.to_string();
    let path = first.next().context("no path")?.split('?').next().unwrap_or("").to_string();
    let (mut host, mut content_type, mut length) = (String::new(), String::new(), 0usize);
    loop {
        let mut line = String::new();
        ensure!(head.read_line(&mut line)? > 0, "the request ended too early");
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        let Some((key, value)) = line.split_once(':') else { continue };
        let value = value.trim();
        match key.to_ascii_lowercase().as_str() {
            "host" => host = value.to_string(),
            "content-type" => content_type = value.to_string(),
            "content-length" => length = value.parse()?,
            _ => {}
        }
    }
    ensure!(length <= MAX_BODY, "the request is too large");
    let mut body = vec![0; length];
    reader.read_exact(&mut body)?;
    Ok(Request { method, path, host, content_type, body })
}

fn respond(mut out: &TcpStream, status: &str, content_type: &str, body: &[u8]) -> Result<()> {
    write!(
        out,
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}; charset=utf-8\r\nContent-Length: {}\r\n\
         Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    Ok(out.write_all(body)?)
}


fn list_models(dir: &Path) -> Vec<Value> {
    let mut all: Vec<Value> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let path = e.ok()?.path();
            let id = path.file_name()?.to_str()?.to_string();
            // state.json is written last, so the model can be used once it exists.
            let state: State = serde_json::from_str(&fs::read_to_string(path.join("state.json")).ok()?).ok()?;
            let cfg: Config = serde_json::from_str(&fs::read_to_string(path.join("config.json")).ok()?).ok()?;
            Some(json!({
                "id": id,
                "label": label(&id),
                "params": cfg.param_count(),
                "progress": state.progress().min(1.0),
                "context": cfg.ctx,
            }))
        })
        .collect();
    all.sort_by_key(|m| m["id"].as_str().map(str::to_string));
    all
}

impl Server {
    fn tokens(&self, req: TokensRequest) -> Result<Value> {
        ensure!(list_models(&self.models).iter().any(|m| m["id"] == req.model.as_str()), "there is no model {:?}", req.model);
        let mut counter = self.counter.lock().unwrap_or_else(|e| e.into_inner());
        if !counter.as_ref().is_some_and(|(id, _)| *id == req.model) {
            let tok = Tokenizer::load(&self.models.join(&req.model).join("tokenizer.json"))?;
            *counter = Some((req.model.clone(), tok));
        }
        let (_, tok) = counter.as_ref().context("no tokenizer")?;
        let ids = tok.encode(&clean(&req.text));
        let mut answer = json!({"count": ids.len()});
        if req.pieces {
            let pieces = ids.iter().take(MAX_PIECES).map(|t| String::from_utf8_lossy(tok.token_bytes(*t)).into_owned());
            answer["pieces"] = pieces.collect::<Vec<_>>().into();
        }
        Ok(answer)
    }

    fn chat(&self, mut out: &TcpStream, req: ChatRequest) -> Result<()> {
        ensure!(req.messages.len() % 2 == 1, "the last message must come from the user");
        ensure!(
            list_models(&self.models).iter().any(|m| m["id"] == req.model.as_str()),
            "there is no model {:?}",
            req.model
        );
        let dir = self.models.join(&req.model);
        let last = req.messages.last().map_or("", |m| m);

        let name: String = req.name.trim().chars().filter(|c| !c.is_control()).take(30).collect();
        let mut session = Session::from_messages(Some(name).filter(|n| !n.is_empty()), &req.messages);
        session.model = Some(label(&req.model));
        if !req.file.trim().is_empty() {
            session.file = Some(Document::new(&req.file)).filter(|d| !d.is_empty());
        }

        write!(
            out,
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson; charset=utf-8\r\n\
             Cache-Control: no-store\r\nConnection: close\r\n\r\n"
        )?;
        let mut send = |v: Value| writeln!(out, "{v}").is_ok();
        if is_foreign(last) && names::stated(last).is_none() {
            send(json!({"notice": "영어만 이해할 수 있어요. 영어로 입력해 주세요."}));
            return Ok(());
        }
        send(json!({"name": session.name, "source": session.passage()}));

        let result = (|| -> Result<()> {
            let mut loaded = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
            let saved = fs::metadata(dir.join("model.safetensors"))?.modified()?;
            if !loaded.as_ref().is_some_and(|l| l.id == req.model && l.saved == saved) {
                *loaded = None; // Free the memory of the old model first.
                let (model, tok) = train::load_model(&dir, &self.dev)?;
                *loaded = Some(Loaded { id: req.model.clone(), saved, model, tok });
            }
            let l = loaded.as_ref().context("no model")?;
            let mut rng = StdRng::seed_from_u64(rand::random());
            let usage = session.answer(&l.model, &l.tok, &Sampling::default(), &mut rng, &self.dev, |text, u| {
                // False when the page was closed or stopped the answer.
                send(json!({"text": text, "usage": {"input": u.input, "output": u.output}}))
            })?;
            send(json!({"usage": {"input": usage.input, "output": usage.output}}));
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!("{e:#}");
            send(json!({"error": format!("{e:#}")}));
        }
        Ok(())
    }

    fn handle(&self, stream: &TcpStream) -> Result<()> {
        stream.set_read_timeout(Some(Duration::from_secs(15)))?;
        stream.set_write_timeout(Some(Duration::from_secs(15)))?;
        stream.set_nodelay(true)?;
        let req = read_request(stream)?;
        // Other websites must not be able to talk to this server through the browser.
        let hosts = [format!("localhost:{}", self.port), format!("127.0.0.1:{}", self.port)];
        if !hosts.contains(&req.host) {
            return respond(stream, "403 Forbidden", "text/plain", b"forbidden");
        }
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/" | "/index.html") => {
                let page = fs::read(&self.page).with_context(|| format!("cannot read {}", self.page.display()))?;
                respond(stream, "200 OK", "text/html", &page)
            }
            ("GET", "/intro.html") => match fs::read(self.page.with_file_name("intro.html")) {
                Ok(page) => respond(stream, "200 OK", "text/html", &page),
                Err(_) => respond(stream, "404 Not Found", "text/plain", b"not found"),
            },
            ("GET", "/api/models") => {
                let body = Value::from(list_models(&self.models)).to_string();
                respond(stream, "200 OK", "application/json", body.as_bytes())
            }
            ("POST", "/api/chat") if req.content_type.starts_with("application/json") => {
                let result = serde_json::from_slice(&req.body)
                    .context("bad request")
                    .and_then(|r| self.chat(stream, r));
                if let Err(e) = result {
                    let body = json!({"error": format!("{e:#}")}).to_string();
                    respond(stream, "400 Bad Request", "application/json", body.as_bytes())?;
                }
                Ok(())
            }
            ("POST", "/api/tokens") if req.content_type.starts_with("application/json") => {
                let (status, body) = match serde_json::from_slice(&req.body).context("bad request").and_then(|r| self.tokens(r)) {
                    Ok(v) => ("200 OK", v),
                    Err(e) => ("400 Bad Request", json!({"error": format!("{e:#}")})),
                };
                respond(stream, status, "application/json", body.to_string().as_bytes())
            }
            ("POST", "/api/feedback") if req.content_type.starts_with("application/json") => {
                let result = serde_json::from_slice::<Rating>(&req.body).context("bad request").and_then(|r| {
                    ensure!(r.messages.len() % 2 == 1 && !r.answer.trim().is_empty(), "there is no answer to rate");
                    feedback::add(&self.feedback.lock().unwrap_or_else(|e| e.into_inner()), &r)
                });
                let (status, body) = match result {
                    Ok(()) => ("200 OK", json!({})),
                    Err(e) => ("400 Bad Request", json!({"error": format!("{e:#}")})),
                };
                respond(stream, status, "application/json", body.to_string().as_bytes())
            }
            _ => respond(stream, "404 Not Found", "text/plain", b"not found"),
        }
    }
}

/// Opens `url` in the browser.
fn show(url: &str) {
    #[cfg(target_os = "windows")]
    let _ = std::process::Command::new("cmd").args(["/C", "start", "", url]).status();
    #[cfg(not(target_os = "windows"))]
    let _ = std::process::Command::new("open").arg(url).status();
}

/// Whether a Quillhat server answers on `port`: only one answers with its list of models.
fn quillhat_on(port: u16) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&(std::net::Ipv4Addr::LOCALHOST, port).into(), Duration::from_secs(2)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let mut all = String::new();
    let asked = s.write_all(format!("GET /api/models HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n").as_bytes());
    asked.is_ok() && s.read_to_string(&mut all).is_ok() && all.starts_with("HTTP/1.1 200") && all.trim_end().ends_with(']')
}

/// With `open`, as when started by a double-click: a Quillhat that already runs on one of the ten
/// ports from `port` is opened, and otherwise the first free one of them is used.
pub fn serve(page: PathBuf, models: PathBuf, data: &Path, port: u16, open: bool, dev: Device) -> Result<()> {
    let tries = if open { 10 } else { 1 };
    let mut found = None;
    for p in port..port.saturating_add(tries) {
        if open && quillhat_on(p) {
            println!("Quillhat is already running. Opening the page.");
            show(&format!("http://localhost:{p}/index.html"));
            return Ok(());
        }
        if let Ok(l) = TcpListener::bind(("127.0.0.1", p)) {
            found = Some((l, p));
            break;
        }
    }
    let Some((listener, port)) = found else {
        bail!("cannot use port {port}; choose another one with --port")
    };
    let url = format!("http://localhost:{port}/index.html");
    println!("Quillhat is ready: {url}\nCtrl+C stops it.");
    if open {
        show(&url);
    }
    let feedback = Mutex::new(data.join("feedback.jsonl"));
    let server = Arc::new(Server { page, models, feedback, port, dev, loaded: Mutex::new(None), counter: Mutex::new(None) });
    for stream in listener.incoming().flatten() {
        let server = server.clone();
        std::thread::spawn(move || {
            // A browser that closes a connection early is no problem.
            let _ = server.handle(&stream);
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_readable() {
        assert_eq!(label("wizard-v1.0-flash"), "Wizard v1.0 flash");
    }

    /// Talks to a running server without any model.
    #[test]
    fn answers_requests_and_refuses_strangers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let ratings = std::env::temp_dir().join(format!("chat-ai-serve-{port}.jsonl"));
        let server = Server {
            feedback: Mutex::new(ratings.clone()),
            page: PathBuf::from("index.html"),
            models: PathBuf::from("no-such-folder"),
            port,
            dev: Device::Cpu,
            loaded: Mutex::new(None),
            counter: Mutex::new(None),
        };
        std::thread::spawn(move || listener.incoming().flatten().for_each(|s| drop(server.handle(&s))));
        assert!(quillhat_on(port));
        let other = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(!quillhat_on(other.local_addr().unwrap().port()), "a port without Quillhat");
        drop(other);
        let ask = |text: String| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.write_all(text.as_bytes()).unwrap();
            let mut all = String::new();
            s.read_to_string(&mut all).unwrap();
            all
        };
        let get = |path: &str, host: &str| ask(format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n"));
        let me = format!("localhost:{port}");
        assert!(get("/index.html", &me).contains("<!doctype html>"));
        assert!(get("/intro.html", &me).contains("Wizard v1.0 flash"));
        assert!(get("/api/models", &me).ends_with("[]"));
        assert!(get("/index.html", "evil.example").starts_with("HTTP/1.1 403"));
        assert!(get("/../Cargo.toml", &me).starts_with("HTTP/1.1 404"));
        let body = r#"{"model":"../data","messages":["hi"]}"#;
        let send = |path: &str, kind: &str, body: &str| {
            let n = body.len();
            ask(format!("POST {path} HTTP/1.1\r\nHost: {me}\r\nContent-Type: {kind}\r\nContent-Length: {n}\r\n\r\n{body}"))
        };
        assert!(send("/api/chat", "application/json", body).contains("there is no model"));
        assert!(send("/api/chat", "text/plain", body).starts_with("HTTP/1.1 404"));
        assert!(send("/api/tokens", "application/json", r#"{"model":"../data","text":"hi"}"#).starts_with("HTTP/1.1 400"));
        let rate = |body: &str| send("/api/feedback", "application/json", body);
        assert!(rate(r#"{"messages":["hi"],"answer":"Hello!","good":true}"#).starts_with("HTTP/1.1 200"));
        assert!(rate(r#"{"messages":[],"answer":"Hello!","good":true}"#).starts_with("HTTP/1.1 400"));
        assert_eq!(feedback::load(&ratings).len(), 1);
        fs::remove_file(ratings).unwrap();
    }
}
