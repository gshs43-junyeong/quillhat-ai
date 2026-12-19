//! Arithmetic. A model this small cannot learn to calculate, so the program does it.

/// An exact fraction; the second number is always above 0.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Number(i128, i128);

enum Problem {
    ByZero,
    TooBig,
    Negative,
    NotExact,
    NotMath,
}

impl Number {
    fn new(n: Option<i128>, d: Option<i128>) -> Result<Self, Problem> {
        let (n, d) = (n.ok_or(Problem::TooBig)?, d.ok_or(Problem::TooBig)?);
        if d == 0 {
            return Err(Problem::ByZero);
        }
        let (mut a, mut b) = (n.unsigned_abs(), d.unsigned_abs());
        while b != 0 {
            (a, b) = (b, a % b);
        }
        let a = a as i128 * d.signum();
        Ok(Self(n / a, d / a))
    }

    fn apply(self, op: char, o: Self) -> Result<Self, Problem> {
        let cross = |sign: i128| self.0.checked_mul(o.1)?.checked_add(o.0.checked_mul(self.1)?.checked_mul(sign)?);
        match op {
            '+' => Self::new(cross(1), self.1.checked_mul(o.1)),
            '-' => Self::new(cross(-1), self.1.checked_mul(o.1)),
            '*' => Self::new(self.0.checked_mul(o.0), self.1.checked_mul(o.1)),
            _ => Self::new(self.0.checked_mul(o.1), self.1.checked_mul(o.0)),
        }
    }

    /// The square root, when it is an exact number.
    fn root(self) -> Result<Self, Problem> {
        if self.0 < 0 {
            return Err(Problem::Negative);
        }
        let exact = |n: i128| {
            let near = (n as f64).sqrt().round() as i128;
            (near - 1..=near + 1).find(|r| *r >= 0 && r.checked_mul(*r) == Some(n)).ok_or(Problem::NotExact)
        };
        Ok(Self(exact(self.0)?, exact(self.1)?))
    }

    fn power(self, by: Self) -> Result<Self, Problem> {
        if by.1 != 1 || by.0 < 0 {
            return Err(Problem::NotMath);
        }
        if by.0 > 100 {
            return Err(Problem::TooBig);
        }
        (0..by.0).try_fold(Self(1, 1), |n, _| n.apply('*', self))
    }

    /// "The answer is 84." Endless decimals are rounded.
    fn say(self) -> String {
        let mut d = self.1;
        while d % 10 == 0 {
            d /= 10;
        }
        for p in [2, 5] {
            while d % p == 0 {
                d /= p;
            }
        }
        let places = (0..=8).find(|p| 10i128.pow(*p) % self.1 == 0);
        let (about, places) = (if d == 1 && places.is_some() { "" } else { "about " }, places.unwrap_or(4));
        let scale = 10i128.pow(places);
        let Some(n) = self.0.checked_mul(scale) else { return TOO_BIG.to_string() };
        let round = (n.abs() + self.1 / 2) / self.1;
        let digits = (round / scale).to_string();
        let mut whole = String::new();
        for (i, c) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                whole.push(',');
            }
            whole.push(c);
        }
        let rest = if places == 0 { String::new() } else { format!(".{:0w$}", round % scale, w = places as usize) };
        let rest = rest.trim_end_matches('0').trim_end_matches('.');
        let sign = if n < 0 && round > 0 { "-" } else { "" };
        format!("The answer is {about}{sign}{whole}{rest}.")
    }
}

const TOO_BIG: &str = "That number is too big for me.";

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token {
    Num(Number),
    Op(char),
}

const SMALL: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: &[&str] = &["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
/// Words around a calculation that change nothing.
const AROUND: &[&str] = &[
    "what", "whats", "what's", "is", "s", "how", "much", "calculate", "compute", "solve", "can", "could", "you", "please",
    "tell", "me", "equals", "equal", "the", "result", "answer", "to", "ok", "okay", "and", "then", "hey", "hi", "wizard",
    "are", "do", "know", "now", "so", "total",
];

/// The value of one number word, and how it joins the number before it.
fn word_number(w: &str, before: Option<i128>) -> Option<i128> {
    let small = |w: &str| SMALL.iter().position(|s| *s == w).map(|i| i as i128);
    let tens = |w: &str| TENS.iter().position(|s| *s == w).map(|i| i as i128 * 10 + 20);
    let value = small(w).or_else(|| tens(w)).or_else(|| {
        let (a, b) = w.split_once('-')?;
        Some(tens(a)? + small(b).filter(|b| (1..10).contains(b))?)
    });
    match (before, w) {
        (Some(b), "hundred") if (1..100).contains(&b) => Some(b * 100),
        (Some(b), "thousand") if (1..1000).contains(&b) => Some(b * 1000),
        (Some(b), "million") if (1..1000).contains(&b) => Some(b * 1_000_000),
        (None, _) => value,
        (Some(b), _) => value.filter(|v| b % 100 == 0 && b > 0 || b % 10 == 0 && (20..100).contains(&(b % 100)) && *v < 10 && *v > 0).map(|v| b + v),
    }
}

fn digits(w: &str) -> Option<Number> {
    let (whole, part) = w.split_once('.').unwrap_or((w, ""));
    let groups: Vec<&str> = whole.split(',').collect();
    let grouped = groups.len() == 1 || groups[1..].iter().all(|g| g.len() == 3) && (1..=3).contains(&groups[0].len());
    let whole = groups.concat();
    let long_zero = whole.len() > 1 && whole.starts_with('0'); // Most likely a phone number.
    if !grouped || long_zero || whole.len() > 18 || part.len() > 8 || w.ends_with('.') {
        return None;
    }
    let n = format!("{}{part}", if whole.is_empty() { "0" } else { &whole }).parse().ok()?;
    Number::new(Some(n), Some(10i128.pow(part.len() as u32))).ok()
}

/// Splits a message into numbers and signs. None when it contains anything else.
fn tokens(text: &str) -> Option<Vec<Token>> {
    let mut low = format!(" {} ", text.to_lowercase().replace('\u{2019}', "'"));
    for (a, b) in [
        ("the square root of", "√"), ("square root of", "√"), ("square root", "√"), ("sqrt of", "√"), ("sqrt", "√"),
        ("to the power of", "^"), (" squared", " ^ 2"), (" cubed", " ^ 3"), ("**", "^"), ("\u{00b2}", "^2"), ("\u{00b3}", "^3"),
        ("multiplied by", "*"), ("divided by", "/"), ("percent", "%"), ("% of ", "% * "), (" plus ", " + "),
        (" minus ", " - "), (" times ", " * "), (" over ", " / "), ("\u{00d7}", "*"), ("\u{00f7}", "/"), ("\u{2212}", "-"),
    ] {
        low = low.replace(a, b);
    }
    let low = low.trim().trim_end_matches(['?', '!', '.', '=', ' ']);
    let c: Vec<char> = low.chars().collect();
    let mut out: Vec<Token> = vec![];
    let mut spelled: Option<i128> = None; // The last token is this number, written in words.
    let mut i = 0;
    while i < c.len() {
        let start = i;
        if c[i].is_ascii_digit() || c[i] == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit) {
            while i < c.len() && (c[i].is_ascii_digit() || ".,".contains(c[i]) && c.get(i + 1).is_some_and(char::is_ascii_digit)) {
                i += 1;
            }
            out.push(Token::Num(digits(&c[start..i].iter().collect::<String>())?));
            spelled = None;
        } else if c[i].is_alphabetic() {
            while i < c.len() && (c[i].is_alphabetic() || "'-".contains(c[i]) && c.get(i + 1).is_some_and(|c| c.is_alphabetic())) {
                i += 1;
            }
            let w: String = c[start..i].iter().collect();
            if let Some(n) = word_number(&w, spelled) {
                if spelled.is_some() {
                    out.pop();
                }
                out.push(Token::Num(Number(n, 1)));
                spelled = Some(n);
            } else if w == "x" && matches!(out.last(), Some(Token::Num(_))) {
                out.push(Token::Op('*'));
                spelled = None;
            } else if !AROUND.contains(&w.as_str()) {
                return None;
            }
        } else {
            match c[i] {
                '+' | '-' | '*' | '/' | '(' | ')' | '%' | '√' | '^' => {
                    out.push(Token::Op(c[i]));
                    spelled = None;
                }
                ' ' | ',' | '?' | '!' | ':' | '=' => {}
                _ => return None,
            }
            i += 1;
        }
    }
    Some(out)
}

/// Reads a calculation from the left; products bind stronger than sums.
struct Reader<'a>(&'a [Token]);

impl Reader<'_> {
    fn take(&mut self, ops: &str) -> Option<char> {
        let Some(&Token::Op(c)) = self.0.first() else { return None };
        ops.contains(c).then(|| {
            self.0 = &self.0[1..];
            c
        })
    }

    fn sum(&mut self) -> Result<Number, Problem> {
        let mut n = self.product()?;
        while let Some(op) = self.take("+-") {
            n = n.apply(op, self.product()?)?;
        }
        Ok(n)
    }

    fn product(&mut self) -> Result<Number, Problem> {
        let mut n = self.value()?;
        while let Some(op) = self.take("*/") {
            n = n.apply(op, self.value()?)?;
        }
        Ok(n)
    }

    fn value(&mut self) -> Result<Number, Problem> {
        if self.take("-").is_some() {
            return Number(0, 1).apply('-', self.value()?);
        }
        if self.take("√").is_some() {
            return self.value()?.root();
        }
        let mut n = if self.take("(").is_some() {
            let n = self.sum()?;
            self.take(")").ok_or(Problem::NotMath)?;
            n
        } else {
            let Some(&Token::Num(n)) = self.0.first() else { return Err(Problem::NotMath) };
            self.0 = &self.0[1..];
            n
        };
        while self.take("%").is_some() {
            n = n.apply('/', Number(100, 1))?;
        }
        if self.take("^").is_some() {
            n = n.power(self.value()?)?;
        }
        Ok(n)
    }
}

/// "add 5 and 7", "the product of 6 and 7" -> the two numbers with their sign.
fn in_words(text: &str) -> Option<[Token; 3]> {
    let low = text.to_lowercase();
    let forms = [
        ("add ", " and ", '+'), ("add ", " to ", '+'), ("sum of ", " and ", '+'), ("subtract ", " from ", '<'),
        ("difference between ", " and ", '-'), ("multiply ", " by ", '*'), ("multiply ", " and ", '*'),
        ("product of ", " and ", '*'), ("divide ", " by ", '/'),
    ];
    forms.iter().find_map(|(start, middle, op)| {
        let (before, rest) = low.split_once(start)?;
        let (a, b) = rest.split_once(middle)?;
        let (before, a, b) = (tokens(before)?, tokens(a)?, tokens(b)?);
        let ([], [a @ Token::Num(_)], [b @ Token::Num(_)]) = (&before[..], &a[..], &b[..]) else { return None };
        Some(if *op == '<' { [*b, Token::Op('-'), *a] } else { [*a, Token::Op(*op), *b] })
    })
}

/// "What number comes after three?"
fn neighbor(message: &str) -> Option<String> {
    let low = message.to_lowercase();
    let (asked, (start, number)) = ["after", "before"].iter().find_map(|w| Some((*w, low.split_once(&format!(" {w} "))?)))?;
    let known = ["what", "which", "number", "comes", "come", "is", "the", "next", "one", "right", "just", "and", "s", "goes"];
    let words: Vec<&str> = start.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    if !words.iter().all(|w| known.contains(w)) || !["what", "which"].iter().any(|w| words.contains(w)) {
        return None;
    }
    let [Token::Num(n)] = tokens(number.trim_start_matches("the number "))?[..] else { return None };
    let other = if asked == "after" { n.0.checked_add(1)? } else { n.0 - 1 };
    (n.1 == 1).then(|| format!("{other} comes {asked} {}.", n.0))
}

/// The human says that the answer to the calculation `before` is another number: "No, it's 5."
pub fn correction(before: &str, message: &str) -> Option<String> {
    let right = answer(before)?;
    let number = right.strip_prefix("The answer is ")?.strip_suffix('.')?;
    let low = message.to_lowercase();
    let polite = ["no", "nope", "wrong", "but", "it", "it's", "its", "i", "think", "that's", "actually", "should", "be", "not", "correct", "right", "yes"];
    let kept: Vec<&str> =
        low.split_whitespace().filter(|w| !polite.contains(&w.trim_matches(|c: char| !c.is_alphanumeric()))).collect();
    let [Token::Num(said)] = tokens(&kept.join(" "))?[..] else { return None };
    let denies = low.split(|c: char| !c.is_alphabetic()).any(|w| w == "not");
    let same = said.say() == right;
    Some(match (same, denies) {
        (true, false) => format!("Yes, the answer is {number}."),
        _ => format!("I'm sure about this one. The answer is {number}."),
    })
}

/// The answer when `message` is nothing but a calculation.
pub fn answer(message: &str) -> Option<String> {
    if let Some(n) = neighbor(message) {
        return Some(n);
    }
    let all = in_words(message).map(Vec::from).or_else(|| tokens(message))?;
    let numbers = all.iter().filter(|t| matches!(t, Token::Num(_))).count();
    if numbers < 2 && !all.contains(&Token::Op('√')) {
        return None;
    }
    let mut reader = Reader(&all);
    match reader.sum() {
        Err(Problem::Negative) => Some("A negative number has no real square root.".to_string()),
        Err(Problem::NotExact) => {
            // Only a root that stands alone, like "sqrt(2)", is worth rounding.
            let plain: Vec<_> = all.iter().filter(|t| !matches!(t, Token::Op('(' | ')'))).collect();
            let [Token::Op('√'), Token::Num(n)] = plain[..] else { return None };
            let root = format!("{:.4}", (n.0 as f64 / n.1 as f64).sqrt());
            Some(format!("The answer is about {}.", root.trim_end_matches('0').trim_end_matches('.')))
        }
        Ok(n) if reader.0.is_empty() => Some(n.say()),
        Err(Problem::ByZero) => Some("You can't divide by zero.".to_string()),
        Err(Problem::TooBig) => Some(TOO_BIG.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calculates() {
        for (q, a) in [
            ("What is 12 + 7?", "19"), ("what's 6 times 7", "42"), ("12*7=", "84"), ("2 + 3 * 4", "14"), ("(2 + 3) * 4", "20"),
            ("How much is 100 divided by 8?", "12.5"), ("Can you calculate 1,250 - 2,000?", "-750"), ("10 / 3", "about 3.3333"),
            ("What is 15% of 80?", "12"), ("twenty-five plus seventeen", "42"), ("two hundred and five minus five", "200"),
            ("0.1 + 0.2", "0.3"), ("3 x 4", "12"), ("Add 5 and 7.", "12"), ("subtract 3 from 10", "7"), ("What is the product of 6 and 7?", "42"),
            ("Divide 20 by 4", "5"), ("-5 + 2", "-3"), ("999,999 * 1000", "999,999,000"), ("2 / 3", "about 0.6667"), ("-1 / 3", "about -0.3333"),
            ("What is fifty percent of one thousand?", "500"), ("8 \u{00f7} 2 \u{00d7} 4", "16"),
            ("what is sqrt(4)?", "2"), ("What is the square root of four?", "2"), ("What is √36?", "6"), ("sqrt 2", "about 1.4142"),
            ("What is the square root of 0.25?", "0.5"), ("sqrt(16) + 3 * 2", "10"), ("What is 5 squared?", "25"), ("2^10", "1,024"),
            ("What is 2 to the power of 3?", "8"), ("what is the square root of 49", "7"), ("2 + 3 squared", "11"),
        ] {
            assert_eq!(answer(q), Some(format!("The answer is {a}.")), "{q}");
        }
        assert_eq!(answer("What number comes after three?").unwrap(), "4 comes after 3.");
        assert_eq!(answer("what comes before 10").unwrap(), "9 comes before 10.");
        assert_eq!(answer("What is the square root of -4?").unwrap(), "A negative number has no real square root.");
        assert_eq!(answer("7 / 0").unwrap(), "You can't divide by zero.");
        assert_eq!(answer("999999999999999999 * 999999999999999999 * 999999999999999999").unwrap(), TOO_BIG);
    }

    #[test]
    fn stays_with_a_right_answer() {
        let f = |m: &str| correction("What is 2+2?", m);
        assert_eq!(f("No, the answer is 5.").unwrap(), "I'm sure about this one. The answer is 4.");
        assert_eq!(f("it's not 4").unwrap(), "I'm sure about this one. The answer is 4.");
        assert_eq!(f("the answer is 4").unwrap(), "Yes, the answer is 4.");
        for m in ["No.", "I have 5 dogs.", "What is 5?x", "thanks!"] {
            assert_eq!(f(m), None, "{m}");
        }
        assert_eq!(correction("How are you?", "No, 5."), None);
    }

    #[test]
    fn leaves_other_messages_alone() {
        for q in [
            "What comes after the party?", "What do you do after 5?", "I squared it", "What is the root of the problem?", "What happens after one?",
            "", "Hi!", "I have 2 dogs.", "I am 25.", "What is 5?", "one", "Call me at 010-1234-5678", "010-1234-5678",
            "I have two dogs and three cats.", "What is the sum of my life?", "5 +", "Are you over 30?", "I work 9 to 5", "What is it?",
            "How are you?", "How old are you?", "x", "1 2 3", "I got 10/10 on my test!",
        ] {
            assert_eq!(answer(q), None, "{q}");
        }
    }
}
