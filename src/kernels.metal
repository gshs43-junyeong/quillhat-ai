// GPU programs for the model. Each one does in a single pass what would otherwise take several
// tensor operations with a large temporary result for each.
#include <metal_stdlib>
using namespace metal;

struct P { uint a, b, c, d; float w, x, y, z; };

// y = x / rms(x), one row per thread. a = row length
kernel void norm(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                 constant P& p [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    x += r * p.a; y += r * p.a;
    float s = 0;
    for (uint i = 0; i < p.a; i++) s += x[i] * x[i];
    s = rsqrt(s / p.a + 1e-5f);
    for (uint i = 0; i < p.a; i++) y[i] = x[i] * s;
}

kernel void norm_bwd(device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                     device const float* g [[buffer(2)]], device float* out [[buffer(3)]],
                     constant P& p [[buffer(4)]], uint r [[thread_position_in_grid]]) {
    uint o = r * p.a;
    x += o; y += o; g += o; out += o;
    float s = 0, gy = 0;
    for (uint i = 0; i < p.a; i++) { s += x[i] * x[i]; gy += g[i] * y[i]; }
    s = rsqrt(s / p.a + 1e-5f);
    gy /= p.a;
    for (uint i = 0; i < p.a; i++) out[i] = s * (g[i] - y[i] * gy);
}

// Rotary position: turns each pair (v[i], v[i + half]) by an angle that grows with the position.
static void rotate_copy(device const float* in, device float* out, uint n, uint pos, float sign) {
    if (sign == 0) {
        for (uint i = 0; i < n; i++) out[i] = in[i];
        return;
    }
    uint half_n = n / 2;
    for (uint i = 0; i < half_n; i++) {
        float angle = sign * pos * exp(-9.210340372f * i / half_n);
        float c;
        float s = sincos(angle, c);
        float u = in[i], v = in[i + half_n];
        out[i] = u * c - v * s;
        out[i + half_n] = u * s + v * c;
    }
}

// (batch * time, heads * n) -> (batch, heads, time, n)
// a = heads, b = time, c = n, d = first position, w = rotation sign. One thread per (head, token).
kernel void split(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                  constant P& p [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    uint h = r % p.a, bt = r / p.a, t = bt % p.b, b = bt / p.b;
    rotate_copy(in + r * p.c, out + ((b * p.a + h) * p.b + t) * p.c, p.c, t + p.d, p.w);
}

// The reverse of split.
kernel void merge(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                  constant P& p [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    uint h = r % p.a, bt = r / p.a, t = bt % p.b, b = bt / p.b;
    rotate_copy(in + ((b * p.a + h) * p.b + t) * p.c, out + r * p.c, p.c, t + p.d, p.w);
}

// Softmax over the tokens that row t may see. a = rows, b = columns, d = first position, w = scale
kernel void attend(device const float* s [[buffer(0)]], device float* out [[buffer(1)]],
                   constant P& p [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    s += r * p.b; out += r * p.b;
    uint seen = p.d + r % p.a + 1;
    float top = -INFINITY, sum = 0;
    for (uint i = 0; i < seen; i++) top = max(top, s[i]);
    for (uint i = 0; i < seen; i++) { out[i] = exp((s[i] - top) * p.w); sum += out[i]; }
    for (uint i = 0; i < seen; i++) out[i] /= sum;
    for (uint i = seen; i < p.b; i++) out[i] = 0;
}

kernel void attend_bwd(device const float* q [[buffer(0)]], device const float* g [[buffer(1)]],
                       device float* out [[buffer(2)]], constant P& p [[buffer(3)]],
                       uint r [[thread_position_in_grid]]) {
    q += r * p.b; g += r * p.b; out += r * p.b;
    uint seen = p.d + r % p.a + 1;
    float dot = 0;
    for (uint i = 0; i < seen; i++) dot += q[i] * g[i];
    for (uint i = 0; i < seen; i++) out[i] = p.w * q[i] * (g[i] - dot);
    for (uint i = seen; i < p.b; i++) out[i] = 0;
}

// SwiGLU: silu(first half) * second half. a = size of a half
kernel void glu(device const float* f [[buffer(0)]], device float* out [[buffer(1)]],
                constant P& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint j = i + (i / p.a) * p.a;
    float u = f[j];
    out[i] = u / (1 + exp(-u)) * f[j + p.a];
}

kernel void glu_bwd(device const float* f [[buffer(0)]], device const float* g [[buffer(1)]],
                    device float* out [[buffer(2)]], constant P& p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    uint j = i + (i / p.a) * p.a;
    float u = f[j], s = 1 / (1 + exp(-u));
    out[j] = g[i] * f[j + p.a] * s * (1 + u * (1 - s));
    out[j + p.a] = g[i] * u * s;
}

// Cross-entropy of each row. Also replaces the scores by the gradient of the sum of all
// weight * cross-entropy. A negative weight makes the target less likely. a = vocabulary
kernel void loss(device const uint* target [[buffer(0)]], device const float* weight [[buffer(1)]],
                 device float* z [[buffer(2)]], device float* out [[buffer(3)]],
                 constant P& p [[buffer(4)]], uint r [[thread_position_in_grid]]) {
    z += r * p.a;
    uint t = target[r];
    float top = -INFINITY, sum = 0, zt = z[t];
    for (uint i = 0; i < p.a; i++) top = max(top, z[i]);
    for (uint i = 0; i < p.a; i++) { float e = exp(z[i] - top); sum += e; z[i] = e; }
    out[r] = log(sum) + top - zt;
    float k = weight[r] / sum;
    for (uint i = 0; i < p.a; i++) z[i] *= k;
    z[t] -= weight[r];
}

// a = row length
kernel void embed(device const uint* ids [[buffer(0)]], device const float* e [[buffer(1)]],
                  device float* out [[buffer(2)]], constant P& p [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    out[i] = e[ids[i / p.a] * p.a + i % p.a];
}

// Adds each row of g to the row of the embedding gradient that it came from.
kernel void embed_bwd(device const uint* ids [[buffer(0)]], device const float* g [[buffer(1)]],
                      device atomic_float* grad [[buffer(2)]], device float* unused [[buffer(3)]],
                      constant P& p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    atomic_fetch_add_explicit(&grad[ids[i / p.a] * p.a + i % p.a], g[i], memory_order_relaxed);
    if (i == 0) unused[0] = 0;
}

// One AdamW step with beta 0.9 and 0.95.
// w = learning rate / correction 1, x = decay factor, y = 1 / correction 2
kernel void adam(device const float* g [[buffer(0)]], device const float* clip [[buffer(1)]],
                 device float* w [[buffer(2)]], device float* m [[buffer(3)]],
                 device float* v [[buffer(4)]], device float* unused [[buffer(5)]],
                 constant P& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float d = g[i] * clip[0];
    m[i] = 0.9f * m[i] + 0.1f * d;
    v[i] = 0.95f * v[i] + 0.05f * d * d;
    w[i] = w[i] * p.x - p.w * m[i] / (sqrt(v[i] * p.y) + 1e-8f);
    if (i == 0) unused[0] = 0;
}
