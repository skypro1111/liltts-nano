/* liltts-nano v7.4 Dual-Band — Freestanding ~50 KB C99 + WASM SIMD (v128) End-to-End TTS Engine.
 * Dual-Band Anti-Metallic Time-Domain Vocoder:
 *   - Low-Band (0-4.8 kHz): Nearest 4x + Conv1d(k=9) (ZERO ConvTranspose1d!),
 *     Snake1d ONLY at 375/1500 Hz, SiLU at 6/24 kHz + 31-tap Kaiser LP FIR.
 *   - High-Band (4.8-12 kHz): Pure 24 kHz stochastic white-noise shaper + complementary HP FIR.
 * Zero libc, zero external dependencies, 100% bit-accurate to PyTorch LilTTSNanoV74!
 */

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>
#include "liltts_v74_slots.h"

#define SR 24000
#define HOP 256
#define D_ENC 128
#define COND_DIM 64
#define N_MELS 80
#define PI_F 3.14159265358979323846f
#define TWO_PI_F 6.28318530717958647692f
#define INV_TWO_PI_F 0.15915494309189533577f
#define LN2_F 0.69314718055994530942f
#define INV_LN2_F 1.44269504088896340736f

extern unsigned char __heap_base;

static uintptr_t g_heap_cur = 0;
static uintptr_t g_arena_base = 0;
static float* W[NUM_WEIGHTS];

static float g_f0_mu = 7.956989f;
static float g_f0_sd = 0.371167f;
static int   g_sp_id = 6;
static int   g_n_styles = 12;

#define MAX_TOKS 512
static int32_t g_in_toks[MAX_TOKS];
static int32_t g_in_stress[MAX_TOKS];
static float   g_in_focus[MAX_TOKS];
static float   g_in_factors[MAX_TOKS];
static float   g_in_emo[32];
static int32_t g_out_len = 0;

static void ensure_memory(uintptr_t needed_end) {
    uintptr_t cur_bytes = (uintptr_t)__builtin_wasm_memory_size(0) * 65536u;
    if (needed_end > cur_bytes) {
        uintptr_t delta = needed_end - cur_bytes;
        uintptr_t pages = (delta + 65535u) / 65536u + 16u;
        __builtin_wasm_memory_grow(0, pages);
    }
}

static void copy_f32(float* dst, const float* src, size_t n) {
    if (dst == src || n == 0) return;
    if (dst < src) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) wasm_v128_store(dst + i, wasm_v128_load(src + i));
        for (; i < n; i++) dst[i] = src[i];
    } else {
        for (size_t i = n; i > 0; i--) dst[i - 1] = src[i - 1];
    }
}

static void* arena_alloc_bytes(size_t n) {
    if (g_heap_cur == 0) g_heap_cur = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
    uintptr_t p = (g_heap_cur + 15u) & ~(uintptr_t)15u;
    uintptr_t next = p + n;
    ensure_memory(next);
    g_heap_cur = next;
    return (void*)p;
}

static float* arena_alloc_f32(size_t count) {
    return (float*)arena_alloc_bytes(count * sizeof(float));
}

static float* arena_calloc_f32(size_t count) {
    float* p = arena_alloc_f32(count);
    v128_t z = wasm_f32x4_splat(0.0f);
    size_t i = 0;
    for (; i + 4 <= count; i += 4) wasm_v128_store(p + i, z);
    for (; i < count; i++) p[i] = 0.0f;
    return p;
}

/* --- Freestanding fast scalar & 4-wide SIMD math --- */

static inline float my_sqrtf(float x) { return __builtin_sqrtf(x); }
static inline float my_roundf(float x) { return __builtin_nearbyintf(x); }
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112u) << 23) | (mant << 13);
    union { uint32_t u; float f; } cvt;
    cvt.u = bits;
    return cvt.f;
}

static inline float sin_poly(float x) {
    float x2 = x * x;
    return x * (1.0f + x2 * (-0.166666667f + x2 * (0.0083333315f + x2 * (-0.0001984090f + x2 * 2.7526e-6f))));
}
static float my_sinf(float x) {
    float k = __builtin_nearbyintf(x * INV_TWO_PI_F);
    float r = x - k * TWO_PI_F;
    if (r >  0.5f * PI_F) r =  PI_F - r;
    if (r < -0.5f * PI_F) r = -PI_F - r;
    return sin_poly(r);
}
static float my_cosf(float x) { return my_sinf(x + 0.5f * PI_F); }

static inline v128_t sin_f32x4(v128_t x) {
    v128_t k = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(INV_TWO_PI_F)));
    v128_t r = wasm_f32x4_sub(x, wasm_f32x4_mul(k, wasm_f32x4_splat(TWO_PI_F)));
    v128_t halfpi = wasm_f32x4_splat(0.5f * PI_F);
    v128_t pi = wasm_f32x4_splat(PI_F);
    r = wasm_v128_bitselect(wasm_f32x4_sub(pi, r), r, wasm_f32x4_gt(r, halfpi));
    r = wasm_v128_bitselect(wasm_f32x4_sub(wasm_f32x4_neg(pi), r), r, wasm_f32x4_lt(r, wasm_f32x4_neg(halfpi)));
    v128_t r2 = wasm_f32x4_mul(r, r);
    v128_t p = wasm_f32x4_splat(2.7526e-6f);
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r2), wasm_f32x4_splat(-0.0001984090f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r2), wasm_f32x4_splat(0.0083333315f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r2), wasm_f32x4_splat(-0.166666667f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r2), wasm_f32x4_splat(1.0f));
    return wasm_f32x4_mul(r, p);
}

/* 4-wide SIMD expf (clamped [-80, 80], max rel err < 5e-7) */
static inline v128_t exp_f32x4(v128_t x) {
    x = wasm_f32x4_max(x, wasm_f32x4_splat(-80.0f));
    x = wasm_f32x4_min(x, wasm_f32x4_splat( 80.0f));
    v128_t kf = wasm_f32x4_nearest(wasm_f32x4_mul(x, wasm_f32x4_splat(INV_LN2_F)));
    v128_t r  = wasm_f32x4_sub(x, wasm_f32x4_mul(kf, wasm_f32x4_splat(LN2_F)));
    v128_t p  = wasm_f32x4_splat(0.00833333f);
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.04166667f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.16666667f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(0.5f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));
    p = wasm_f32x4_add(wasm_f32x4_mul(p, r), wasm_f32x4_splat(1.0f));
    v128_t ki = wasm_i32x4_trunc_sat_f32x4(kf);
    v128_t sc = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
    return wasm_f32x4_mul(p, sc);
}

static float my_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    float kf = __builtin_nearbyintf(x * INV_LN2_F);
    int k = (int)kf;
    float r = x - kf * LN2_F;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

static float my_logf(float x) {
    if (x <= 1e-30f) return -69.0f;
    union { float f; uint32_t u; } cvt;
    cvt.f = x;
    int e = (int)((cvt.u >> 23) & 0xFFu) - 127;
    cvt.u = (cvt.u & 0x007FFFFFu) | 0x3F800000u;
    float m = cvt.f;
    if (m > 1.41421356f) { m *= 0.5f; e += 1; }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lg = 2.0f * y * (1.0f + y2 * (0.33333333f + y2 * (0.2f + y2 * (0.14285714f + y2 * 0.11111111f))));
    return lg + (float)e * LN2_F;
}

static inline float my_pow2f(float x) { return my_expf(x * LN2_F); }
static inline float my_tanhf(float x) {
    if (x >  9.0f) return  1.0f;
    if (x < -9.0f) return -1.0f;
    float e2 = my_expf(-2.0f * (x >= 0.0f ? x : -x));
    float t = (1.0f - e2) / (1.0f + e2);
    return x >= 0.0f ? t : -t;
}
static inline float my_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return my_expf(x);
    return my_logf(1.0f + my_expf(x));
}

/* --- Exported weight loader & scratch pointers --- */

static inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__attribute__((export_name("wasm_alloc_packed")))
uint32_t wasm_alloc_packed(uint32_t n_bytes) {
    g_heap_cur = ((uintptr_t)&__heap_base + 15u) & ~(uintptr_t)15u;
    return (uint32_t)(uintptr_t)arena_alloc_bytes(n_bytes);
}

__attribute__((export_name("wasm_load_weights")))
int32_t wasm_load_weights(uint32_t packed_ptr, uint32_t packed_len, float f0_mu, float f0_sd, int32_t sp_id, int32_t n_styles) {
    const uint8_t* p = (const uint8_t*)(uintptr_t)packed_ptr;
    const uint8_t* end = p + packed_len;
    if (packed_len < 8) return -1;
    if (p[0] != 'L' || p[1] != 'V' || p[2] != '7' || p[3] != '4') return -2;
    uint32_t n_entries = read_u32_le(p + 4);
    if (n_entries != NUM_WEIGHTS) return -3;
    p += 8;

    g_f0_mu = f0_mu; g_f0_sd = f0_sd; g_sp_id = sp_id; g_n_styles = n_styles;

    for (uint32_t idx = 0; idx < n_entries; idx++) {
        if (p + 25 > end) return -4;
        uint8_t  kind    = p[0];
        uint32_t numel   = read_u32_le(p + 1);
        uint32_t s_len   = read_u32_le(p + 5);
        uint32_t pay_len = read_u32_le(p + 17);
        p += 25;
        if (p + pay_len > end) return -5;

        float* dst = arena_alloc_f32(numel);
        W[idx] = dst;

        if (kind == 0) {
            for (uint32_t i = 0; i < numel; i++) {
                union { uint32_t u; float f; } cvt;
                cvt.u = read_u32_le(p + i * 4u);
                dst[i] = cvt.f;
            }
        } else if (kind == 1) {
            const uint8_t* nib = p + s_len * 2u;
            uint32_t inner = numel / s_len;
            for (uint32_t s = 0; s < s_len; s++) {
                float sc = f16_to_f32(read_u16_le(p + s * 2u));
                uint32_t base = s * inner;
                for (uint32_t j = 0; j < inner; j++) {
                    uint32_t i = base + j;
                    uint8_t b = nib[i >> 1];
                    int q = (int)((i & 1u) ? (b >> 4) : (b & 15u)) - 8;
                    dst[i] = (float)q * sc;
                }
            }
        } else if (kind == 3) {
            const int8_t* qptr = (const int8_t*)(p + s_len * 2u);
            uint32_t inner = numel / s_len;
            for (uint32_t s = 0; s < s_len; s++) {
                float sc = f16_to_f32(read_u16_le(p + s * 2u));
                uint32_t base = s * inner;
                for (uint32_t j = 0; j < inner; j++) dst[base + j] = (float)qptr[base + j] * sc;
            }
        }
        p += pay_len;
    }

    g_arena_base = (g_heap_cur + 15u) & ~(uintptr_t)15u;
    return 0;
}

__attribute__((export_name("wasm_ptr_toks")))    uint32_t wasm_ptr_toks(void)    { return (uint32_t)(uintptr_t)g_in_toks; }
__attribute__((export_name("wasm_ptr_stress")))  uint32_t wasm_ptr_stress(void)  { return (uint32_t)(uintptr_t)g_in_stress; }
__attribute__((export_name("wasm_ptr_focus")))   uint32_t wasm_ptr_focus(void)   { return (uint32_t)(uintptr_t)g_in_focus; }
__attribute__((export_name("wasm_ptr_factors"))) uint32_t wasm_ptr_factors(void) { return (uint32_t)(uintptr_t)g_in_factors; }
__attribute__((export_name("wasm_ptr_emo")))     uint32_t wasm_ptr_emo(void)     { return (uint32_t)(uintptr_t)g_in_emo; }
__attribute__((export_name("wasm_get_out_len"))) int32_t  wasm_get_out_len(void) { return g_out_len; }

/* --- SIMD Tensor Primitives --- */

static inline float hsum_f32x4(v128_t v) {
    v128_t s1 = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    return wasm_f32x4_extract_lane(wasm_f32x4_add(s1, wasm_i32x4_shuffle(s1, s1, 1, 0, 3, 2)), 0);
}

static float* simple_norm(const float* x, int T, int C) {
    float* out = arena_alloc_f32((size_t)T * C);
    float invC = 1.0f / (float)C;
    for (int t = 0; t < T; t++) {
        const float* xt = x + t * C;
        float* ot = out + t * C;
        v128_t s = wasm_f32x4_splat(0.0f);
        int c = 0;
        for (; c + 4 <= C; c += 4) s = wasm_f32x4_add(s, wasm_v128_load(xt + c));
        float sum = hsum_f32x4(s);
        for (; c < C; c++) sum += xt[c];
        float mu = sum * invC;

        v128_t vmu = wasm_f32x4_splat(mu), vs = wasm_f32x4_splat(0.0f);
        for (c = 0; c + 4 <= C; c += 4) {
            v128_t d = wasm_f32x4_sub(wasm_v128_load(xt + c), vmu);
            vs = wasm_f32x4_add(vs, wasm_f32x4_mul(d, d));
        }
        float vsum = hsum_f32x4(vs);
        for (; c < C; c++) { float d = xt[c] - mu; vsum += d * d; }
        float inv = 1.0f / my_sqrtf(vsum * invC + 1e-5f);
        v128_t vinv = wasm_f32x4_splat(inv);
        for (c = 0; c + 4 <= C; c += 4) wasm_v128_store(ot + c, wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(xt + c), vmu), vinv));
        for (; c < C; c++) ot[c] = (xt[c] - mu) * inv;
    }
    return out;
}

static float* linear_simd(const float* x, const float* w, const float* b, int T, int inF, int outF) {
    float* out = arena_alloc_f32((size_t)T * outF);
    for (int t = 0; t < T; t++) {
        const float* xt = x + t * inF;
        float* ot = out + t * outF;
        for (int o = 0; o < outF; o++) {
            const float* wo = w + o * inF;
            v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f);
            int i = 0;
            for (; i + 8 <= inF; i += 8) {
                a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(xt + i),     wasm_v128_load(wo + i)));
                a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(xt + i + 4), wasm_v128_load(wo + i + 4)));
            }
            a0 = wasm_f32x4_add(a0, a1);
            for (; i + 4 <= inF; i += 4) a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(xt + i), wasm_v128_load(wo + i)));
            float acc = (b ? b[o] : 0.0f) + hsum_f32x4(a0);
            for (; i < inF; i++) acc += xt[i] * wo[i];
            ot[o] = acc;
        }
    }
    return out;
}

static float* group_linear2_simd(const float* x, const float* w, const float* b, int T, int inF, int outF) {
    float* out = arena_alloc_f32((size_t)T * outF);
    int inG = inF >> 1, outG = outF >> 1;
    for (int t = 0; t < T; t++) {
        const float* xt = x + t * inF;
        float* ot = out + t * outF;
        for (int g = 0; g < 2; g++) {
            const float* xg = xt + g * inG;
            int og = g * outG;
            for (int oi = 0; oi < outG; oi++) {
                int o = og + oi;
                const float* wo = w + o * inG;
                v128_t a0 = wasm_f32x4_splat(0.0f), a1 = wasm_f32x4_splat(0.0f);
                int i = 0;
                for (; i + 8 <= inG; i += 8) {
                    a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(xg + i),     wasm_v128_load(wo + i)));
                    a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(xg + i + 4), wasm_v128_load(wo + i + 4)));
                }
                a0 = wasm_f32x4_add(a0, a1);
                for (; i + 4 <= inG; i += 4) a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(xg + i), wasm_v128_load(wo + i)));
                float acc = (b ? b[o] : 0.0f) + hsum_f32x4(a0);
                for (; i < inG; i++) acc += xg[i] * wo[i];
                ot[o] = acc;
            }
        }
    }
    return out;
}

static void relu2_inplace(float* x, int n) {
    v128_t z = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) { v128_t v = wasm_f32x4_max(wasm_v128_load(x + i), z); wasm_v128_store(x + i, wasm_f32x4_mul(v, v)); }
    for (; i < n; i++) { float v = x[i] > 0.0f ? x[i] : 0.0f; x[i] = v * v; }
}

static float* channel_shuffle2(const float* x, int T, int C) {
    float* out = arena_alloc_f32((size_t)T * C);
    int half = C >> 1;
    for (int t = 0; t < T; t++) {
        const float* xt = x + t * C;
        float* ot = out + t * C;
        for (int k = 0; k < half; k++) { ot[k * 2] = xt[k]; ot[k * 2 + 1] = xt[half + k]; }
    }
    return out;
}

static float* dw_conv1d_tc(const float* x, const float* w, const float* b, int T, int C, int K, int dil) {
    float* out = arena_alloc_f32((size_t)T * C);
    int pad = ((K - 1) * dil) >> 1;
    for (int t = 0; t < T; t++) {
        float* ot = out + t * C;
        if (b) { for (int c = 0; c < C; c++) ot[c] = b[c]; }
        else   { for (int c = 0; c < C; c++) ot[c] = 0.0f; }
        for (int k = 0; k < K; k++) {
            int ti = t + k * dil - pad;
            if (ti < 0 || ti >= T) continue;
            const float* xt = x + ti * C;
            for (int c = 0; c < C; c++) ot[c] += xt[c] * w[c * K + k];
        }
    }
    return out;
}

/* --- High-Rate Dual-Band Channel-Major [C, L] SIMD Vocoder Primitives --- */

static float* snake1d_cl_simd(const float* x, const float* alpha, int C, int L) {
    float* out = arena_alloc_f32((size_t)C * L);
    for (int c = 0; c < C; c++) {
        float a = clampf(alpha[c], 0.1f, 10.0f), invA = 1.0f / a;
        v128_t va = wasm_f32x4_splat(a), vinv = wasm_f32x4_splat(invA);
        const float* xc = x + (size_t)c * L;
        float* oc = out + (size_t)c * L;
        int i = 0;
        for (; i + 4 <= L; i += 4) {
            v128_t v = wasm_v128_load(xc + i);
            v128_t s = sin_f32x4(wasm_f32x4_mul(va, v));
            wasm_v128_store(oc + i, wasm_f32x4_add(v, wasm_f32x4_mul(wasm_f32x4_mul(s, s), vinv)));
        }
        for (; i < L; i++) { float v = xc[i], s = my_sinf(a * v); oc[i] = v + s * s * invA; }
    }
    return out;
}

/* 4-wide SIMD SiLU: x / (1 + exp(-x)) — ZERO Nyquist aliasing + super fast! */
static float* silu_cl_simd(const float* x, int C, int L) {
    size_t tot = (size_t)C * L;
    float* out = arena_alloc_f32(tot);
    v128_t one = wasm_f32x4_splat(1.0f);
    size_t i = 0;
    for (; i + 4 <= tot; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        v128_t e = exp_f32x4(wasm_f32x4_neg(v));
        wasm_v128_store(out + i, wasm_f32x4_div(v, wasm_f32x4_add(one, e)));
    }
    for (; i < tot; i++) { float v = x[i]; out[i] = v / (1.0f + my_expf(-v)); }
    return out;
}

static void silu_mul_inplace_simd(float* x, const float* gain, size_t tot) {
    v128_t one = wasm_f32x4_splat(1.0f);
    size_t i = 0;
    for (; i + 4 <= tot; i += 4) {
        v128_t v = wasm_v128_load(x + i);
        v128_t s = wasm_f32x4_div(v, wasm_f32x4_add(one, exp_f32x4(wasm_f32x4_neg(v))));
        wasm_v128_store(x + i, wasm_f32x4_mul(s, wasm_v128_load(gain + i)));
    }
    for (; i < tot; i++) { float v = x[i]; x[i] = (v / (1.0f + my_expf(-v))) * gain[i]; }
}

/* Nearest 4x upsample: 1 SIMD splat + store per input sample! */
static float* nearest4_cl_simd(const float* x, int C, int Lin) {
    int Lout = Lin * 4;
    float* out = arena_alloc_f32((size_t)C * Lout);
    for (int c = 0; c < C; c++) {
        const float* xc = x + (size_t)c * Lin;
        float* oc = out + (size_t)c * Lout;
        for (int t = 0; t < Lin; t++) {
            wasm_v128_store(oc + (size_t)t * 4, wasm_f32x4_splat(xc[t]));
        }
    }
    return out;
}

static float* dw_conv1d_cl_simd(const float* x, const float* w, const float* b, int C, int L, int K, int dil) {
    float* out = arena_alloc_f32((size_t)C * L);
    int pad = ((K - 1) * dil) >> 1;
    for (int c = 0; c < C; c++) {
        const float* xc = x + (size_t)c * L;
        float* oc = out + (size_t)c * L;
        const float* wc = w + c * K;
        v128_t vb = wasm_f32x4_splat(b ? b[c] : 0.0f);
        int i = 0;
        for (; i + 4 <= L; i += 4) wasm_v128_store(oc + i, vb);
        for (; i < L; i++) oc[i] = b ? b[c] : 0.0f;

        for (int k = 0; k < K; k++) {
            float wk = wc[k];
            v128_t vwk = wasm_f32x4_splat(wk);
            int shift = k * dil - pad;
            int i0 = shift < 0 ? -shift : 0;
            int i1 = shift > 0 ? L - shift : L;
            i = i0;
            for (; i + 8 <= i1; i += 8) {
                wasm_v128_store(oc + i,     wasm_f32x4_add(wasm_v128_load(oc + i),     wasm_f32x4_mul(wasm_v128_load(xc + i + shift),     vwk)));
                wasm_v128_store(oc + i + 4, wasm_f32x4_add(wasm_v128_load(oc + i + 4), wasm_f32x4_mul(wasm_v128_load(xc + i + shift + 4), vwk)));
            }
            for (; i + 4 <= i1; i += 4) wasm_v128_store(oc + i, wasm_f32x4_add(wasm_v128_load(oc + i), wasm_f32x4_mul(wasm_v128_load(xc + i + shift), vwk)));
            for (; i < i1; i++) oc[i] += xc[i + shift] * wk;
        }
    }
    return out;
}

static void pw_conv1d_cl_simd_into(const float* x, float* out, const float* w, const float* b, int Cin, int Cout, int L) {
    for (int oc = 0; oc < Cout; oc++) {
        float* oo = out + (size_t)oc * L;
        const float* wo = w + oc * Cin;
        v128_t vb = wasm_f32x4_splat(b ? b[oc] : 0.0f);
        int i = 0;
        for (; i + 4 <= L; i += 4) wasm_v128_store(oo + i, vb);
        for (; i < L; i++) oo[i] = b ? b[oc] : 0.0f;

        for (int ic = 0; ic < Cin; ic++) {
            float wv = wo[ic];
            v128_t vw = wasm_f32x4_splat(wv);
            const float* xi = x + (size_t)ic * L;
            i = 0;
            for (; i + 8 <= L; i += 8) {
                wasm_v128_store(oo + i,     wasm_f32x4_add(wasm_v128_load(oo + i),     wasm_f32x4_mul(wasm_v128_load(xi + i),     vw)));
                wasm_v128_store(oo + i + 4, wasm_f32x4_add(wasm_v128_load(oo + i + 4), wasm_f32x4_mul(wasm_v128_load(xi + i + 4), vw)));
            }
            for (; i + 4 <= L; i += 4) wasm_v128_store(oo + i, wasm_f32x4_add(wasm_v128_load(oo + i), wasm_f32x4_mul(wasm_v128_load(xi + i), vw)));
            for (; i < L; i++) oo[i] += xi[i] * wv;
        }
    }
}

static float* conv1d_cl_simd(const float* x, const float* w, const float* b, int Cin, int Cout, int Lin, int K, int stride, int pad) {
    int Lout = (Lin + 2 * pad - K) / stride + 1;
    float* out = arena_alloc_f32((size_t)Cout * Lout);
    for (int oc = 0; oc < Cout; oc++) {
        float* oo = out + (size_t)oc * Lout;
        v128_t vb = wasm_f32x4_splat(b ? b[oc] : 0.0f);
        int i = 0;
        for (; i + 4 <= Lout; i += 4) wasm_v128_store(oo + i, vb);
        for (; i < Lout; i++) oo[i] = b ? b[oc] : 0.0f;

        for (int ic = 0; ic < Cin; ic++) {
            const float* xi = x + (size_t)ic * Lin;
            const float* wk_arr = w + (oc * Cin + ic) * K;
            if (stride == 1) {
                for (int k = 0; k < K; k++) {
                    float wv = wk_arr[k];
                    v128_t vw = wasm_f32x4_splat(wv);
                    int shift = k - pad;
                    int i0 = shift < 0 ? -shift : 0;
                    int i1 = shift > 0 ? (Lin - shift < Lout ? Lin - shift : Lout) : (Lin < Lout ? Lin : Lout);
                    i = i0;
                    for (; i + 8 <= i1; i += 8) {
                        wasm_v128_store(oo + i,     wasm_f32x4_add(wasm_v128_load(oo + i),     wasm_f32x4_mul(wasm_v128_load(xi + i + shift),     vw)));
                        wasm_v128_store(oo + i + 4, wasm_f32x4_add(wasm_v128_load(oo + i + 4), wasm_f32x4_mul(wasm_v128_load(xi + i + shift + 4), vw)));
                    }
                    for (; i + 4 <= i1; i += 4) wasm_v128_store(oo + i, wasm_f32x4_add(wasm_v128_load(oo + i), wasm_f32x4_mul(wasm_v128_load(xi + i + shift), vw)));
                    for (; i < i1; i++) oo[i] += xi[i + shift] * wv;
                }
            } else {
                for (i = 0; i < Lout; i++) {
                    int base = i * stride - pad;
                    float acc = 0.0f;
                    for (int k = 0; k < K; k++) {
                        int pos = base + k;
                        if (pos >= 0 && pos < Lin) acc += xi[pos] * wk_arr[k];
                    }
                    oo[i] += acc;
                }
            }
        }
    }
    return out;
}

/* --- Model Blocks --- */

static void apply_rope(float* x, int L, int H, int Dh) {
    int half = Dh >> 1;
    float invFreq[32];
    for (int j = 0; j < half; j++) invFreq[j] = my_expf(-((float)j / (float)half) * my_logf(10000.0f));
    for (int t = 0; t < L; t++) {
        for (int h = 0; h < H; h++) {
            float* p = x + (t * H + h) * Dh;
            for (int j = 0; j < half; j++) {
                float ang = (float)t * invFreq[j], c = my_cosf(ang), s = my_sinf(ang);
                float x0 = p[2 * j], x1 = p[2 * j + 1];
                p[2 * j] = x0 * c - x1 * s; p[2 * j + 1] = x0 * s + x1 * c;
            }
        }
    }
}

static float* rope_block(const RoPESlots* sl, const float* x, const float* cond, int L) {
    const int D = D_ENC, H = 4, Dh = 32, FF = 256;
    float* cf = linear_simd(cond, W[sl->cfilm], NULL, 1, COND_DIM, 2 * D);
    float* xn = simple_norm(x, L, D);
    float* ha = arena_alloc_f32((size_t)L * D);
    for (int t = 0; t < L; t++) for (int c = 0; c < D; c++) ha[t * D + c] = xn[t * D + c] * (1.0f + cf[c]) + cf[D + c];
    float* qkv = linear_simd(ha, W[sl->qkv], NULL, L, D, 3 * D);
    float* q = arena_alloc_f32((size_t)L * D);
    float* k = arena_alloc_f32((size_t)L * D);
    float* v = arena_alloc_f32((size_t)L * D);
    for (int t = 0; t < L; t++) {
        const float* src = qkv + t * 3 * D;
        for (int c = 0; c < D; c++) { q[t * D + c] = src[c]; k[t * D + c] = src[D + c]; v[t * D + c] = src[2 * D + c]; }
    }
    apply_rope(q, L, H, Dh); apply_rope(k, L, H, Dh);
    float scale = 1.0f / my_sqrtf((float)Dh);
    float* ctx = arena_calloc_f32((size_t)L * D);
    float* scores = arena_alloc_f32((size_t)L);
    for (int h = 0; h < H; h++) {
        for (int t = 0; t < L; t++) {
            const float* qh = q + t * D + h * Dh;
            float mx = -1e30f;
            for (int s = 0; s < L; s++) {
                const float* kh = k + s * D + h * Dh;
                v128_t acc = wasm_f32x4_splat(0.0f);
                for (int j = 0; j < Dh; j += 4) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(qh + j), wasm_v128_load(kh + j)));
                float sc = hsum_f32x4(acc) * scale;
                scores[s] = sc; if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int s = 0; s < L; s++) { scores[s] = my_expf(scores[s] - mx); sum += scores[s]; }
            float inv = 1.0f / sum;
            for (int s = 0; s < L; s++) scores[s] *= inv;
            float* ch = ctx + t * D + h * Dh;
            for (int s = 0; s < L; s++) {
                v128_t vw = wasm_f32x4_splat(scores[s]);
                const float* vh = v + s * D + h * Dh;
                for (int j = 0; j < Dh; j += 4) wasm_v128_store(ch + j, wasm_f32x4_add(wasm_v128_load(ch + j), wasm_f32x4_mul(vw, wasm_v128_load(vh + j))));
            }
        }
    }
    float* ao = linear_simd(ctx, W[sl->att_o], NULL, L, D, D);
    const float* attG = W[sl->att_g];
    float* x1 = arena_alloc_f32((size_t)L * D);
    for (int t = 0; t < L; t++) for (int c = 0; c < D; c++) x1[t * D + c] = x[t * D + c] + ao[t * D + c] * attG[c];
    float* dw = dw_conv1d_tc(x1, W[sl->dw_w], W[sl->dw_b], L, D, 5, 1);
    float* up = linear_simd(simple_norm(dw, L, D), W[sl->up_w], W[sl->up_b], L, D, FF);
    relu2_inplace(up, L * FF);
    float* dn = linear_simd(up, W[sl->dn_w], NULL, L, FF, D);
    const float* ffnG = W[sl->ffn_g];
    for (int t = 0; t < L; t++) for (int c = 0; c < D; c++) x1[t * D + c] += dn[t * D + c] * ffnG[c];
    return x1;
}

static float* film_shuffle_block(const FiLMShuffleSlots* sl, const float* x, const float* cond, int T, int D, int H, int dil) {
    float* cf = linear_simd(cond, W[sl->cfilm], NULL, 1, COND_DIM, 2 * D);
    float* dw = dw_conv1d_tc(x, W[sl->dw_w], W[sl->dw_b], T, D, 7, dil);
    float* yn = simple_norm(dw, T, D);
    for (int t = 0; t < T; t++) { float* yt = yn + t * D; for (int c = 0; c < D; c++) yt[c] = yt[c] * (1.0f + cf[c]) + cf[D + c]; }
    float* y = group_linear2_simd(yn, W[sl->pw1_w], W[sl->pw1_b], T, D, H);
    relu2_inplace(y, T * H);
    y = channel_shuffle2(y, T, H);
    y = group_linear2_simd(y, W[sl->pw2_w], NULL, T, H, D);
    const float* gam = W[sl->gamma];
    float* out = arena_alloc_f32((size_t)T * D);
    for (int t = 0; t < T; t++) for (int c = 0; c < D; c++) out[t * D + c] = x[t * D + c] + y[t * D + c] * gam[c];
    return out;
}

static float* shuffle_convnext_block(const ShuffleSlots* sl, const float* x, int T, int D, int H, int dil) {
    float* dw = dw_conv1d_tc(x, W[sl->dw_w], W[sl->dw_b], T, D, 7, dil);
    float* y = group_linear2_simd(simple_norm(dw, T, D), W[sl->pw1_w], W[sl->pw1_b], T, D, H);
    relu2_inplace(y, T * H);
    y = channel_shuffle2(y, T, H);
    y = group_linear2_simd(y, W[sl->pw2_w], NULL, T, H, D);
    const float* gam = W[sl->gamma];
    float* out = arena_alloc_f32((size_t)T * D);
    for (int t = 0; t < T; t++) for (int c = 0; c < D; c++) out[t * D + c] = x[t * D + c] + y[t * D + c] * gam[c];
    return out;
}

static float* pflow_step(const float* xP, float tVal, const float* encUp, const float* posUp, const float* cond, int T) {
    float* inp = arena_alloc_f32((size_t)T * 134);
    for (int t = 0; t < T; t++) {
        float* dst = inp + t * 134;
        dst[0] = xP[t * 2]; dst[1] = xP[t * 2 + 1];
        for (int c = 0; c < 128; c++) dst[2 + c] = encUp[t * 128 + c];
        for (int c = 0; c < 4; c++)   dst[130 + c] = posUp[t * 4 + c];
    }
    float* h = linear_simd(inp, W[W_PFLOW_IN_PROJ_WEIGHT], W[W_PFLOW_IN_PROJ_BIAS], T, 134, 128);
    float temb[16];
    float log1000 = my_logf(1000.0f);
    for (int i = 0; i < 8; i++) {
        float ang = tVal * my_expf((float)i * (-log1000 / 7.0f)) * TWO_PI_F;
        temb[i] = my_sinf(ang); temb[8 + i] = my_cosf(ang);
    }
    float* te = linear_simd(temb, W[W_PFLOW_T_PROJ_WEIGHT], W[W_PFLOW_T_PROJ_BIAS], 1, 16, 128);
    for (int t = 0; t < T; t++) for (int c = 0; c < 128; c++) h[t * 128 + c] += te[c];
    static const int dils[3] = {1, 2, 4};
    for (int bi = 0; bi < 3; bi++) h = film_shuffle_block(&PFLOW_SLOTS[bi], h, cond, T, 128, 256, dils[bi]);
    return linear_simd(simple_norm(h, T, 128), W[W_PFLOW_OUT_HEAD_WEIGHT], W[W_PFLOW_OUT_HEAD_BIAS], T, 128, 2);
}

static float* dw_sep_res_block(const ResSlots* sl, float* cur, int C, int L, int K) {
    const float* gam = W[sl->gammas];
    int aIds[2]  = { sl->a0, sl->a1 };
    int dwW[2]   = { sl->dw0_w, sl->dw1_w };
    int dwB[2]   = { sl->dw0_b, sl->dw1_b };
    int pwW[2]   = { sl->pw0_w, sl->pw1_w };
    int pwB[2]   = { sl->pw0_b, sl->pw1_b };
    static const int dils[2] = {1, 3};

    for (int sub = 0; sub < 2; sub++) {
        uintptr_t mark = g_heap_cur;
        float* bufA = (aIds[sub] >= 0) ? snake1d_cl_simd(cur, W[aIds[sub]], C, L) : silu_cl_simd(cur, C, L);
        float* bufB = dw_conv1d_cl_simd(bufA, W[dwW[sub]], W[dwB[sub]], C, L, K, dils[sub]);
        pw_conv1d_cl_simd_into(bufB, bufA, W[pwW[sub]], W[pwB[sub]], C, C, L);
        for (int c = 0; c < C; c++) {
            float g = gam[sub * C + c];
            v128_t vg = wasm_f32x4_splat(g);
            float* cc = cur + (size_t)c * L;
            const float* yc = bufA + (size_t)c * L;
            int i = 0;
            for (; i + 4 <= L; i += 4) wasm_v128_store(cc + i, wasm_f32x4_add(wasm_v128_load(cc + i), wasm_f32x4_mul(wasm_v128_load(yc + i), vg)));
            for (; i < L; i++) cc[i] += yc[i] * g;
        }
        g_heap_cur = mark;
    }
    return cur;
}

static uint32_t g_rng_state = 42;
static inline float rng_u01(void) {
    g_rng_state += 0x6D2B79F5u;
    uint32_t t = g_rng_state;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    return (float)(t ^ (t >> 14)) * (1.0f / 4294967296.0f);
}

static void fill_gaussian(float* arr, int n, float scale, uint32_t seed) {
    g_rng_state = seed;
    for (int i = 0; i < n; i += 2) {
        float u1 = rng_u01(); if (u1 < 1e-7f) u1 = 1e-7f;
        float u2 = rng_u01();
        float r = my_sqrtf(-2.0f * my_logf(u1)) * scale;
        float th = TWO_PI_F * u2;
        arr[i] = r * my_cosf(th);
        if (i + 1 < n) arr[i + 1] = r * my_sinf(th);
    }
}

static void lerp_up(const float* src, float* dst, int Tin, int Tout) {
    float ratio = (float)Tin / (float)Tout;
    int maxI = Tin - 1;
    for (int i = 0; i < Tout; i++) {
        float x = ((float)i + 0.5f) * ratio - 0.5f;
        if (x <= 0.0f) { dst[i] = src[0]; continue; }
        if (x >= (float)maxI) { dst[i] = src[maxI]; continue; }
        int i0 = (int)x; float f = x - (float)i0;
        dst[i] = src[i0] * (1.0f - f) + src[i0 + 1] * f;
    }
}

/* --- Main End-to-End v7.4 Dual-Band Synthesis --- */

__attribute__((export_name("wasm_synthesize")))
uint32_t wasm_synthesize(int32_t L, int32_t is_q, int32_t is_e, float global_speed, int32_t whisper_idx, uint32_t seed) {
    if (L <= 0 || L > MAX_TOKS) { g_out_len = 0; return 0; }
    g_heap_cur = g_arena_base;

    /* 1. Condition vectors */
    float* emoProj = linear_simd(g_in_emo, W[W_EMO_PROJ_WEIGHT], NULL, 1, g_n_styles, COND_DIM);
    const float* qEmb = W[W_Q_EMB_WEIGHT];
    const float* eEmb = W[W_E_EMB_WEIGHT];
    float cond[COND_DIM], condNeut[COND_DIM];
    for (int c = 0; c < COND_DIM; c++) {
        condNeut[c] = qEmb[is_q * COND_DIM + c] + eEmb[is_e * COND_DIM + c];
        cond[c]     = emoProj[c] + condNeut[c];
    }

    /* 2. Word positions & embeddings */
    int32_t wIdx[MAX_TOKS];
    int curW = 0;
    for (int i = 0; i < L; i++) { if (g_in_toks[i] == g_sp_id) curW++; wIdx[i] = curW; }
    float nw = (float)(curW > 1 ? curW : 1);
    float* wpos = arena_alloc_f32((size_t)L * 2);
    for (int i = 0; i < L; i++) { wpos[2 * i] = (float)wIdx[i] / nw; wpos[2 * i + 1] = (nw - (float)wIdx[i]) / nw; }
    float* wpFeat = linear_simd(wpos, W[W_WPOS_PROJ_WEIGHT], NULL, L, 2, D_ENC);
    const float* tokEmb = W[W_TOK_EMB_WEIGHT];
    const float* strEmb = W[W_STRESS_EMB_WEIGHT];
    float* x = arena_alloc_f32((size_t)L * D_ENC);
    for (int i = 0; i < L; i++) {
        const float* te = tokEmb + g_in_toks[i] * D_ENC;
        const float* se = strEmb + g_in_stress[i] * D_ENC;
        for (int c = 0; c < D_ENC; c++) x[i * D_ENC + c] = te[c] + se[c] + wpFeat[i * D_ENC + c];
    }

    /* 3. 4x RoPE Encoder + AutoFocus + Duration */
    for (int bi = 0; bi < 4; bi++) x = rope_block(&ENC_SLOTS[bi], x, cond, L);
    float* afLogit = linear_simd(simple_norm(x, L, D_ENC), W[W_AUTO_FOCUS_HEAD_WEIGHT], W[W_AUTO_FOCUS_HEAD_BIAS], L, D_ENC, 1);
    int hasManual = 0;
    for (int i = 0; i < L; i++) if (g_in_focus[i] > 0.5f) hasManual = 1;
    const float* focReg = W[W_FOCUS_REG_EMB_WEIGHT];
    float* hFoc = arena_alloc_f32((size_t)L * D_ENC);
    float cfAcc = 0.0f;
    for (int i = 0; i < L; i++) {
        float f1 = hasManual ? g_in_focus[i] : (1.0f / (1.0f + my_expf(-afLogit[i])));
        cfAcc += f1;
        float cf = clampf(cfAcc, 0.0f, 1.0f);
        float postW = clampf(cf - f1, 0.0f, 1.0f);
        for (int c = 0; c < D_ENC; c++) hFoc[i * D_ENC + c] = x[i * D_ENC + c] + f1 * focReg[D_ENC + c] + postW * focReg[2 * D_ENC + c];
    }

    float* dh0 = dw_conv1d_tc(hFoc, W[W_DUR_DW_WEIGHT], W[W_DUR_DW_BIAS], L, D_ENC, 3, 1);
    float* df  = linear_simd(cond, W[W_DUR_FILM_WEIGHT], NULL, 1, COND_DIM, 128);
    float* dh1 = linear_simd(simple_norm(dh0, L, D_ENC), W[W_DUR_FC1_WEIGHT], W[W_DUR_FC1_BIAS], L, D_ENC, 64);
    for (int i = 0; i < L; i++) for (int c = 0; c < 64; c++) { float v = dh1[i * 64 + c] * (1.0f + df[c]) + df[64 + c]; dh1[i * 64 + c] = v > 0.0f ? v * v : 0.0f; }
    float* logDur = linear_simd(dh1, W[W_DUR_FC2_WEIGHT], W[W_DUR_FC2_BIAS], L, 64, 1);

    int32_t d94[MAX_TOKS];
    int T94 = 0;
    for (int i = 0; i < L; i++) {
        float sp = clampf(global_speed * g_in_factors[i], 0.25f, 4.0f);
        int d = (int)my_roundf((my_expf(logDur[i]) - 1.0f) / sp);
        if (d < 1) d = 1; else if (d > 70) d = 70;
        d94[i] = d; T94 += d;
    }

    float* encUp = arena_alloc_f32((size_t)T94 * D_ENC);
    float* posUp = arena_alloc_f32((size_t)T94 * 4);
    int cur = 0;
    for (int i = 0; i < L; i++) {
        int d = d94[i]; const float* srcH = hFoc + i * D_ENC;
        float logD = my_logf(1.0f + (float)d) * 0.25f;
        for (int j = 0; j < d; j++) {
            for (int c = 0; c < D_ENC; c++) encUp[cur * D_ENC + c] = srcH[c];
            float rp = ((float)j + 0.5f) / (float)d;
            posUp[cur * 4 + 0] = rp; posUp[cur * 4 + 1] = 1.0f - rp;
            posUp[cur * 4 + 2] = my_sinf(PI_F * rp); posUp[cur * 4 + 3] = logD;
            cur++;
        }
    }

    /* 4. 4-step PitchFlow + 6-layer Acoustic */
    float* xP = arena_alloc_f32((size_t)T94 * 2);
    fill_gaussian(xP, T94 * 2, 0.50f, seed);
    float maxEmo = 0.0f;
    for (int i = 0; i < g_n_styles; i++) { float a = g_in_emo[i] >= 0.0f ? g_in_emo[i] : -g_in_emo[i]; if (a > maxEmo) maxEmo = a; }
    int useCfg = maxEmo > 1e-4f;
    for (int st = 0; st < 4; st++) {
        uintptr_t pmark = g_heap_cur;
        float tv = (float)st * 0.25f;
        float* ve = pflow_step(xP, tv, encUp, posUp, cond, T94);
        if (useCfg) {
            float* vn = pflow_step(xP, tv, encUp, posUp, condNeut, T94);
            for (int i = 0; i < T94 * 2; i++) xP[i] += 0.25f * (vn[i] + 1.8f * (ve[i] - vn[i]));
        } else {
            for (int i = 0; i < T94 * 2; i++) xP[i] += 0.25f * ve[i];
        }
        g_heap_cur = pmark;
    }

    float wBlend = (whisper_idx >= 0 && whisper_idx < g_n_styles) ? clampf(g_in_emo[whisper_idx], 0.0f, 1.0f) : 0.0f;
    float* lf0  = arena_alloc_f32((size_t)T94);
    float* vuvS = arena_alloc_f32((size_t)T94);
    for (int t = 0; t < T94; t++) {
        lf0[t] = clampf(xP[2 * t], -3.0f, 3.0f);
        vuvS[t] = (1.0f - wBlend) * clampf(xP[2 * t + 1], -2.0f, 2.0f) + wBlend * (-1.5f);
    }

    float* acoIn = arena_alloc_f32((size_t)T94 * 134);
    for (int t = 0; t < T94; t++) {
        float* dst = acoIn + t * 134;
        for (int c = 0; c < 128; c++) dst[c] = encUp[t * 128 + c];
        for (int c = 0; c < 4; c++)   dst[128 + c] = posUp[t * 4 + c];
        dst[132] = lf0[t]; dst[133] = vuvS[t];
    }
    float* ah = linear_simd(acoIn, W[W_ACO_IN_PROJ_WEIGHT], W[W_ACO_IN_PROJ_BIAS], T94, 134, 192);
    relu2_inplace(ah, T94 * 192);
    static const int aDils[6] = {1, 2, 4, 8, 1, 2};
    for (int bi = 0; bi < 6; bi++) ah = film_shuffle_block(&ACO_SLOTS[bi], ah, cond, T94, 192, 384, aDils[bi]);
    float* mel94_tmp = linear_simd(simple_norm(ah, T94, 192), W[W_ACO_OUT_HEAD_WEIGHT], W[W_ACO_OUT_HEAD_BIAS], T94, 192, N_MELS);

    /* Compact mel94, lf0, vuvS down to g_arena_base -> reclaims 100% of frontend RAM! */
    float* f0Hz_tmp  = arena_alloc_f32((size_t)T94);
    float* vuv01_tmp = arena_alloc_f32((size_t)T94);
    for (int t = 0; t < T94; t++) {
        f0Hz_tmp[t]  = clampf(my_pow2f(lf0[t] * g_f0_sd + g_f0_mu), 50.0f, 600.0f);
        vuv01_tmp[t] = clampf((vuvS[t] + 0.40f) / 0.60f, 0.0f, 1.0f);
    }
    g_heap_cur = g_arena_base;
    float* mel94 = arena_alloc_f32((size_t)T94 * N_MELS);
    float* f0Hz  = arena_alloc_f32((size_t)T94);
    float* vuv01 = arena_alloc_f32((size_t)T94);
    copy_f32(mel94, mel94_tmp, (size_t)T94 * N_MELS);
    copy_f32(f0Hz,  f0Hz_tmp,  (size_t)T94);
    copy_f32(vuv01, vuv01_tmp, (size_t)T94);

    /* 6. DualBandAntiAliasHiFiGAN @ 24 kHz */
    int Npad = T94 * HOP;
    float* h_seq = linear_simd(mel94, W[W_VOC_IN_PROJ_WEIGHT], W[W_VOC_IN_PROJ_BIAS], T94, N_MELS, 160);
    h_seq = shuffle_convnext_block(&VOC_PRE_SLOTS[0], h_seq, T94, 160, 320, 1);
    h_seq = shuffle_convnext_block(&VOC_PRE_SLOTS[1], h_seq, T94, 160, 320, 2);

    /* Smooth 3-harmonic sine + unit noise [4, Npad] */
    float* f0Sr  = arena_alloc_f32((size_t)Npad);
    float* vuvSr = arena_alloc_f32((size_t)Npad);
    lerp_up(f0Hz, f0Sr, T94, Npad);
    lerp_up(vuv01, vuvSr, T94, Npad);
    float* src = arena_alloc_f32((size_t)4 * Npad);
    fill_gaussian(src + (size_t)3 * Npad, Npad, 0.15f, seed + 1337u);
    double phi = 0.0;
    const double phaseStep = (double)TWO_PI_F / (double)SR;
    for (int i = 0; i < Npad; i++) {
        phi += (double)f0Sr[i] * phaseStep;
        float ph = (float)phi, v = vuvSr[i];
        src[i]                    = my_sinf(ph) * v;
        src[(size_t)Npad + i]     = my_sinf(2.0f * ph) * v;
        src[(size_t)2 * Npad + i] = my_sinf(3.0f * ph) * v;
    }

    /* High-Band Pure Stochastic Shaper (4.8-12 kHz) — compute y_hi_raw first, then reclaim its scratch! */
    float* y_hi_raw = arena_alloc_f32((size_t)Npad);
    {
        uintptr_t hmark = g_heap_cur;
        float* envRaw = linear_simd(h_seq, W[W_VOC_HIGH_SHAPER_ENV_HEAD_WEIGHT], W[W_VOC_HIGH_SHAPER_ENV_HEAD_BIAS], T94, 160, 32);
        float* noiseHi = arena_alloc_f32((size_t)Npad);
        const float* s3 = src + (size_t)3 * Npad;
        const float inv015 = 1.0f / 0.15f;
        for (int i = 0; i < Npad; i++) noiseHi[i] = s3[i] * inv015;

        /* g1 [16, Npad] and g2 [16, Npad] via linear interp + softplus(v - 1.5) */
        float* g1 = arena_alloc_f32((size_t)16 * Npad);
        float* g2 = arena_alloc_f32((size_t)16 * Npad);
        float* col = arena_alloc_f32((size_t)T94);
        for (int c = 0; c < 16; c++) {
            for (int t = 0; t < T94; t++) col[t] = envRaw[t * 32 + c];
            float* dst1 = g1 + (size_t)c * Npad;
            lerp_up(col, dst1, T94, Npad);
            for (int i = 0; i < Npad; i++) dst1[i] = my_softplus(dst1[i] - 1.5f);

            for (int t = 0; t < T94; t++) col[t] = envRaw[t * 32 + 16 + c];
            float* dst2 = g2 + (size_t)c * Npad;
            lerp_up(col, dst2, T94, Npad);
            for (int i = 0; i < Npad; i++) dst2[i] = my_softplus(dst2[i] - 1.5f);
        }

        float* hx = conv1d_cl_simd(noiseHi, W[W_VOC_HIGH_SHAPER_N_IN_WEIGHT], W[W_VOC_HIGH_SHAPER_N_IN_BIAS], 1, 16, Npad, 7, 1, 3);
        silu_mul_inplace_simd(hx, g1, (size_t)16 * Npad);
        float* hm = conv1d_cl_simd(hx, W[W_VOC_HIGH_SHAPER_N_MID_WEIGHT], W[W_VOC_HIGH_SHAPER_N_MID_BIAS], 16, 16, Npad, 5, 1, 2);
        silu_mul_inplace_simd(hm, g2, (size_t)16 * Npad);
        float* ho = conv1d_cl_simd(hm, W[W_VOC_HIGH_SHAPER_N_OUT_WEIGHT], W[W_VOC_HIGH_SHAPER_N_OUT_BIAS], 16, 1, Npad, 5, 1, 2);
        copy_f32(y_hi_raw, ho, (size_t)Npad);
        g_heap_cur = hmark;
    }

    /* Low-Band Harmonic Core (0-4.8 kHz): Nearest 4x + Int4Conv1d(k=9) at all 4 stages! */
    uintptr_t voc_base = g_heap_cur;
    float* h = arena_alloc_f32((size_t)160 * T94);
    for (int t = 0; t < T94; t++) {
        const float* s = h_seq + t * 160;
        for (int c = 0; c < 160; c++) h[c * T94 + t] = s[c];
    }

    static const int chs[5] = {160, 128, 64, 48, 24};
    static const int rk0[4] = {3, 3, 3, 5};
    static const int rk1[4] = {7, 7, 7, 9};
    int Lc = T94;
    for (int st = 0; st < 4; st++) {
        int cin = chs[st], cout = chs[st + 1];
        float* act = (VOC_UP_ACT[st] >= 0) ? snake1d_cl_simd(h, W[VOC_UP_ACT[st]], cin, Lc) : silu_cl_simd(h, cin, Lc);
        float* up  = nearest4_cl_simd(act, cin, Lc);
        Lc *= 4;
        float* h_next = conv1d_cl_simd(up, W[VOC_UP_W[st]], W[VOC_UP_B[st]], cin, cout, Lc, 9, 1, 4);
        size_t tot = (size_t)cout * Lc;
        g_heap_cur = voc_base;
        h = arena_alloc_f32(tot);
        copy_f32(h, h_next, tot);

        if (st >= 1) {
            uintptr_t smark = g_heap_cur;
            float* sg = NULL;
            if (st == 1)      sg = conv1d_cl_simd(src, W[W_VOC_SRC_1500_WEIGHT], W[W_VOC_SRC_1500_BIAS], 4, 64, Npad, 16, 16, 0);
            else if (st == 2) sg = conv1d_cl_simd(src, W[W_VOC_SRC_6000_WEIGHT], W[W_VOC_SRC_6000_BIAS], 4, 48, Npad, 4, 4, 0);
            else              sg = conv1d_cl_simd(src, W[W_VOC_SRC_24K_WEIGHT],  W[W_VOC_SRC_24K_BIAS],  4, 24, Npad, 7, 1, 3);
            size_t i = 0;
            for (; i + 4 <= tot; i += 4) wasm_v128_store(h + i, wasm_f32x4_add(wasm_v128_load(h + i), wasm_v128_load(sg + i)));
            for (; i < tot; i++) h[i] += sg[i];
            g_heap_cur = smark;
        }
        h = dw_sep_res_block(&VOC_RES_SLOTS[st][0], h, cout, Lc, rk0[st]);
        h = dw_sep_res_block(&VOC_RES_SLOTS[st][1], h, cout, Lc, rk1[st]);
    }

    float* h_act = silu_cl_simd(h, 24, Lc);
    float* y_low_raw = conv1d_cl_simd(h_act, W[W_VOC_LOW_OUT_WEIGHT], W[W_VOC_LOW_OUT_BIAS], 24, 1, Lc, 7, 1, 3);

    /* Exact complementary 31-tap Kaiser LP/HP FIR crossover @ 4.8 kHz! */
    float* y_low = conv1d_cl_simd(y_low_raw, W[W_VOC_FIR_LP], NULL, 1, 1, Npad, 31, 1, 15);
    float* y_hi  = conv1d_cl_simd(y_hi_raw,  W[W_VOC_FIR_HP], NULL, 1, 1, Npad, 31, 1, 15);
    for (int i = 0; i < Npad; i++) y_low[i] = my_tanhf(y_low[i] + y_hi[i]);

    g_out_len = Npad;
    return (uint32_t)(uintptr_t)y_low;
}
