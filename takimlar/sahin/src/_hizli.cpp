// Sahin - Yuksek hizli C++ / ARM NEON cekirdekleri (XFeat son islem + MNN eslestirme).
// Standart C++17, dis kutuphane gerektirmez (yalniz g++ ile derlenir).
// Python tarafindan ctypes ile cagirilir (src/xfeat_np.py ve src/konum.py).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define SAHIN_NEON 1
#else
#define SAHIN_NEON 0
#endif

static inline double kubik_c1(double x) {
    constexpr double A = -0.75;
    return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
}

static inline double kubik_c2(double x) {
    constexpr double A = -0.75;
    return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
}

extern "C" {

// on_isle: uint8 gri (H*W) + istege bagli maske (H*W, nullptr olabilir) -> float32 cikti (H*W)
void sahin_on_isle(const uint8_t* gri, const uint8_t* maske, int n, float* cikti) {
    double top = 0.0;
    double top2 = 0.0;
    int say = 0;
    if (maske == nullptr) {
        say = n;
        for (int i = 0; i < n; ++i) {
            double v = static_cast<double>(gri[i]);
            top += v;
            top2 += v * v;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            if (maske[i] > 0) {
                double v = static_cast<double>(gri[i]);
                top += v;
                top2 += v * v;
                ++say;
            }
        }
    }
    if (say == 0) {
        std::memset(cikti, 0, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    double ort = top / say;
    double var = top2 / say - ort * ort;
    if (var < 0.0) var = 0.0;
    float ort_f = static_cast<float>(ort);
    float inv_std = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
    if (maske == nullptr) {
        for (int i = 0; i < n; ++i) {
            cikti[i] = (static_cast<float>(gri[i]) - ort_f) * inv_std;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            cikti[i] = maske[i] ? (static_cast<float>(gri[i]) - ort_f) * inv_std : 0.0f;
        }
    }
}

// XFeat son islem: ham C7x/ONNX ciktilari -> secilen noktalar, birim tanimlar (64), puanlar.
// Girdiler (C-sirali float32):
//   tanimlar    : (64, hf, wf)
//   nokta_logit : (65, hf, wf)
//   guven       : (hf, wf)
// Ciktilar (cagiran tarafindan top_k boyutunda ayrilmis):
//   out_kp   : (top_k, 2) float32 [x, y]
//   out_desc : (top_k, 64) float32 (L2 birim)
//   out_puan : (top_k) float32
// Donus degeri: bulunan nokta sayisi (0..top_k)
int sahin_xfeat_son_islem(
    const float* tanimlar,
    const float* nokta_logit,
    const float* guven,
    int hf,
    int wf,
    int top_k,
    float esik,
    float* out_kp,
    float* out_desc,
    float* out_puan
) {
    const int H = hf * 8;
    const int W = wf * 8;
    const int hw = hf * wf;

    // 1) Softmax + 8x8 hucre acma -> hm (H x W)
    // nokta_logit (65, hw) bellekte 64 KB (hw=16384) adimli oldugu icin tek tek hucre okumak L1 onbellegi cakisir.
    // 64 hucrelik seritlerle ardisik okuyup SIMD ile isliyoruz.
    std::vector<float> hm(static_cast<size_t>(H) * W);
    constexpr int BLK = 64;
    float mx[BLK];
    float sum[BLK];
    float ebuf[65][BLK];
    for (int cell0 = 0; cell0 < hw; cell0 += BLK) {
        const int nb = std::min(BLK, hw - cell0);
        const float* p0 = nokta_logit + cell0;
        for (int b = 0; b < nb; ++b) mx[b] = p0[b];
        for (int c = 1; c < 65; ++c) {
            const float* pc = nokta_logit + static_cast<size_t>(c) * hw + cell0;
            for (int b = 0; b < nb; ++b) {
                if (pc[b] > mx[b]) mx[b] = pc[b];
            }
        }
        for (int b = 0; b < nb; ++b) sum[b] = 0.0f;
        for (int c = 0; c < 65; ++c) {
            const float* pc = nokta_logit + static_cast<size_t>(c) * hw + cell0;
            float* eb = ebuf[c];
            for (int b = 0; b < nb; ++b) {
                float ev = std::exp(pc[b] - mx[b]);
                eb[b] = ev;
                sum[b] += ev;
            }
        }
        for (int b = 0; b < nb; ++b) {
            const float inv_s = 1.0f / sum[b];
            const int cell = cell0 + b;
            const int hy = cell / wf;
            const int hx = cell - hy * wf;
            const int base_y = hy * 8;
            const int base_x = hx * 8;
            for (int dy = 0; dy < 8; ++dy) {
                float* dst = hm.data() + (base_y + dy) * W + base_x;
                const int c0 = dy * 8;
                for (int dx = 0; dx < 8; ++dx) {
                    dst[dx] = ebuf[c0 + dx][b] * inv_s;
                }
            }
        }
    }

    // 2) 5x5 yerel tepe bastirma (NMS) + puan (nearest(hm) * bilinear(guven))
    // Yalniz hm > esik piksellerde 5x5 komsu kontrolu -> hm == dilate_5x5(hm) & (hm > esik) ile bit bit ayni!
    struct Aday {
        int x;
        int y;
        double puan;
    };
    std::vector<Aday> adaylar;
    adaylar.reserve(16384);

    const double sx_hm = static_cast<double>(W) / (W - 1);
    const double sy_hm = static_cast<double>(H) / (H - 1);
    const double sx_g = static_cast<double>(wf) / (W - 1);
    const double sy_g = static_cast<double>(hf) / (H - 1);

    for (int y = 0; y < H; ++y) {
        const float* row = hm.data() + y * W;
        const int y0_n = std::max(0, y - 2);
        const int y1_n = std::min(H - 1, y + 2);
        for (int x = 0; x < W; ++x) {
            const float v = row[x];
            if (v <= esik) continue;

            const int x0_n = std::max(0, x - 2);
            const int x1_n = std::min(W - 1, x + 2);
            bool tepe = true;
            for (int ny = y0_n; ny <= y1_n; ++ny) {
                const float* nrow = hm.data() + ny * W;
                for (int nx = x0_n; nx <= x1_n; ++nx) {
                    if (nrow[nx] > v) {
                        tepe = false;
                        break;
                    }
                }
                if (!tepe) break;
            }
            if (!tepe) continue;

            if (x == 0 && y == 0) continue; // xfeat_np: puan[(0,0)] = -1 -> sonra puan > 0 ile atilir

            // nearest(hm) PyTorch grid_sample(align_corners=False, zeros) ile birebir
            const int hxi = static_cast<int>(std::nearbyint(x * sx_hm - 0.5));
            const int hyi = static_cast<int>(std::nearbyint(y * sy_hm - 0.5));
            if (hxi < 0 || hxi >= W || hyi < 0 || hyi >= H) continue;
            const double p_hm = static_cast<double>(hm[hyi * W + hxi]);

            // bilinear(guven) PyTorch grid_sample(align_corners=False, zeros) ile birebir
            const double gx = x * sx_g - 0.5;
            const double gy = y * sy_g - 0.5;
            const int gx0 = static_cast<int>(std::floor(gx));
            const int gy0 = static_cast<int>(std::floor(gy));
            const double tx = gx - gx0;
            const double ty = gy - gy0;

            auto al_g = [&](int yy, int xx) -> double {
                if (yy < 0 || yy >= hf || xx < 0 || xx >= wf) return 0.0;
                return static_cast<double>(guven[yy * wf + xx]);
            };
            const double p_g =
                al_g(gy0, gx0) * (1.0 - tx) * (1.0 - ty) +
                al_g(gy0, gx0 + 1) * tx * (1.0 - ty) +
                al_g(gy0 + 1, gx0) * (1.0 - tx) * ty +
                al_g(gy0 + 1, gx0 + 1) * tx * ty;

            const double puan = p_hm * p_g;
            if (puan > 0.0) {
                adaylar.push_back({x, y, puan});
            }
        }
    }

    if (adaylar.empty()) return 0;

    // 3) Top-K (stable: esit puanda tarama sirasi korunur)
    const int n_sec = std::min(static_cast<int>(adaylar.size()), top_k);
    std::stable_sort(adaylar.begin(), adaylar.end(),
                     [](const Aday& a, const Aday& b) { return a.puan > b.puan; });

    // 4) Tanimlari (hf, wf, 64) bicimine al ve her hucreyi L2 birim uzunluga getir (64'lu serit: L1 dostu)
    std::vector<float> M(static_cast<size_t>(hw) * 64);
    float n2[BLK];
    for (int cell0 = 0; cell0 < hw; cell0 += BLK) {
        const int nb = std::min(BLK, hw - cell0);
        for (int b = 0; b < nb; ++b) n2[b] = 0.0f;
        for (int c = 0; c < 64; ++c) {
            const float* pc = tanimlar + static_cast<size_t>(c) * hw + cell0;
            for (int b = 0; b < nb; ++b) {
                float v = pc[b];
                M[static_cast<size_t>(cell0 + b) * 64 + c] = v;
                n2[b] += v * v;
            }
        }
        for (int b = 0; b < nb; ++b) {
            const float inv_n = 1.0f / std::max(std::sqrt(n2[b]), 1e-12f);
            float* dst = M.data() + static_cast<size_t>(cell0 + b) * 64;
            for (int c = 0; c < 64; ++c) dst[c] *= inv_n;
        }
    }

    // 5) Secilen n_sec nokta icin bicubic (4x4) ornekleme + L2 birim
    for (int k = 0; k < n_sec; ++k) {
        const int x = adaylar[k].x;
        const int y = adaylar[k].y;
        out_kp[k * 2 + 0] = static_cast<float>(x);
        out_kp[k * 2 + 1] = static_cast<float>(y);
        out_puan[k] = static_cast<float>(adaylar[k].puan);

        const double ix = x * sx_g - 0.5;
        const double iy = y * sy_g - 0.5;
        const int x0 = static_cast<int>(std::floor(ix));
        const int y0 = static_cast<int>(std::floor(iy));
        const double tx = ix - x0;
        const double ty = iy - y0;

        const float kx[4] = {
            static_cast<float>(kubik_c2(tx + 1.0)),
            static_cast<float>(kubik_c1(tx)),
            static_cast<float>(kubik_c1(1.0 - tx)),
            static_cast<float>(kubik_c2(2.0 - tx))
        };
        const float ky[4] = {
            static_cast<float>(kubik_c2(ty + 1.0)),
            static_cast<float>(kubik_c1(ty)),
            static_cast<float>(kubik_c1(1.0 - ty)),
            static_cast<float>(kubik_c2(2.0 - ty))
        };

        float acc[64];
        std::memset(acc, 0, sizeof(acc));

        for (int j = 0; j < 4; ++j) {
            const int yy = y0 - 1 + j;
            if (yy < 0 || yy >= hf) continue;
            const float wy = ky[j];
            for (int i = 0; i < 4; ++i) {
                const int xx = x0 - 1 + i;
                if (xx < 0 || xx >= wf) continue;
                const float w = wy * kx[i];
                const float* src = M.data() + static_cast<size_t>(yy * wf + xx) * 64;
#if SAHIN_NEON
                const float32x4_t vw = vdupq_n_f32(w);
                for (int c = 0; c < 64; c += 4) {
                    float32x4_t va = vld1q_f32(acc + c);
                    float32x4_t vs = vld1q_f32(src + c);
                    va = vmlaq_f32(va, vs, vw);
                    vst1q_f32(acc + c, va);
                }
#else
                for (int c = 0; c < 64; ++c) {
                    acc[c] += src[c] * w;
                }
#endif
            }
        }

        float norm2 = 0.0f;
        for (int c = 0; c < 64; ++c) norm2 += acc[c] * acc[c];
        const float inv_n = 1.0f / std::max(std::sqrt(norm2), 1e-12f);
        float* dst = out_desc + static_cast<size_t>(k) * 64;
        for (int c = 0; c < 64; ++c) {
            dst[c] = acc[c] * inv_n;
        }
    }

    return n_sec;
}

// ============================================================================
// int8 nicemleme ve C++/NEON karsilikli en iyi es (MNN) eslestirme
// ============================================================================

void sahin_nicemle_i8(const float* src, int n_vec, float olcek, int8_t* dst) {
    const size_t total = static_cast<size_t>(n_vec) * 64;
    for (size_t i = 0; i < total; ++i) {
        int v = static_cast<int>(std::lrintf(src[i] * olcek));
        if (v > 127) v = 127;
        else if (v < -127) v = -127;
        dst[i] = static_cast<int8_t>(v);
    }
}

static inline int32_t dot64_i8(const int8_t* a, const int8_t* b) {
#if SAHIN_NEON
    int32x4_t acc = vdupq_n_s32(0);
    for (int k = 0; k < 64; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x16_t vb = vld1q_s8(b + k);
        int16x8_t p = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        p = vmlal_s8(p, vget_high_s8(va), vget_high_s8(vb)); // max 2*127*127 = 32258 < 32767 (tasmaz)
        acc = vpadalq_s16(acc, p);
    }
    return vaddvq_s32(acc);
#else
    int32_t s = 0;
    for (int k = 0; k < 64; ++k) {
        s += static_cast<int32_t>(a[k]) * static_cast<int32_t>(b[k]);
    }
    return s;
#endif
}

// Iki nicemlenmis tanimin carpim toplami 16 bitte TASMAZ: tanimlar birim uzunlukta ve olcek 176 ->
// nicemli uzunluk <= 176 + 0.5*sqrt(64) = 180; Cauchy-Schwarz: her serit ve her ara toplam <= 180*180 = 32400 < 32767.
// Bu yuzden 64 carpim, 32 bite her adimda genisletilmeden tek 8x16 bit yazmacta toplanir (xfeat_np.INT8_OLCEK'e bagli!).

// [s0, s1) sorgu blogu x [a, b) harita parcasi (cagiran parcayi L1 onbellege sigacak boyda verir).
// Esitlikte kucuk sira kazanir (numpy argmax ile ayni); q_en/q_arg ve m_en/m_arg yerinde guncellenir.
static void esle_parca_i8(
    const int8_t* dqs, int s0, int s1, const int8_t* mh, int a, int b,
    int32_t* q_en, int32_t* q_arg, int32_t* m_en, int32_t* m_arg
) {
    int q = s0;
#if SAHIN_NEON
    const int b4 = a + ((b - a) & ~3);
    const int32_t dort[4] = {0, 1, 2, 3};
    for (; q + 1 < s1 && b4 > a; q += 2) {
        const int8_t* pq0 = dqs + static_cast<size_t>(q) * 64;
        const int8_t* pq1 = pq0 + 64;
        // Serit basina en iyi (4 serit), parca sonunda birlestirilir
        int32x4_t e0 = vdupq_n_s32(INT32_MIN), e1 = e0;
        int32x4_t i0 = vdupq_n_s32(-1), i1 = i0;
        int32x4_t sira = vaddq_s32(vdupq_n_s32(a), vld1q_s32(dort));
        const int32x4_t vdort = vdupq_n_s32(4);
        const int32x4_t vq0 = vdupq_n_s32(q), vq1 = vdupq_n_s32(q + 1);
        for (int m = a; m < b4; m += 4) {
            const int8_t* pm = mh + static_cast<size_t>(m) * 64;
            int8x16_t x = vld1q_s8(pq0), y = vld1q_s8(pq1);
            int8x16_t v0 = vld1q_s8(pm), v1 = vld1q_s8(pm + 64), v2 = vld1q_s8(pm + 128), v3 = vld1q_s8(pm + 192);
            int16x8_t p0 = vmull_s8(vget_low_s8(x), vget_low_s8(v0));
            int16x8_t p1 = vmull_s8(vget_low_s8(x), vget_low_s8(v1));
            int16x8_t p2 = vmull_s8(vget_low_s8(x), vget_low_s8(v2));
            int16x8_t p3 = vmull_s8(vget_low_s8(x), vget_low_s8(v3));
            int16x8_t r0 = vmull_s8(vget_low_s8(y), vget_low_s8(v0));
            int16x8_t r1 = vmull_s8(vget_low_s8(y), vget_low_s8(v1));
            int16x8_t r2 = vmull_s8(vget_low_s8(y), vget_low_s8(v2));
            int16x8_t r3 = vmull_s8(vget_low_s8(y), vget_low_s8(v3));
            #define UST() do { \
                p0 = vmlal_high_s8(p0, x, v0); p1 = vmlal_high_s8(p1, x, v1); \
                p2 = vmlal_high_s8(p2, x, v2); p3 = vmlal_high_s8(p3, x, v3); \
                r0 = vmlal_high_s8(r0, y, v0); r1 = vmlal_high_s8(r1, y, v1); \
                r2 = vmlal_high_s8(r2, y, v2); r3 = vmlal_high_s8(r3, y, v3); } while (0)
            #define ADIM(K) do { \
                x = vld1q_s8(pq0 + K); y = vld1q_s8(pq1 + K); \
                v0 = vld1q_s8(pm + K); v1 = vld1q_s8(pm + 64 + K); \
                v2 = vld1q_s8(pm + 128 + K); v3 = vld1q_s8(pm + 192 + K); \
                p0 = vmlal_s8(p0, vget_low_s8(x), vget_low_s8(v0)); p1 = vmlal_s8(p1, vget_low_s8(x), vget_low_s8(v1)); \
                p2 = vmlal_s8(p2, vget_low_s8(x), vget_low_s8(v2)); p3 = vmlal_s8(p3, vget_low_s8(x), vget_low_s8(v3)); \
                r0 = vmlal_s8(r0, vget_low_s8(y), vget_low_s8(v0)); r1 = vmlal_s8(r1, vget_low_s8(y), vget_low_s8(v1)); \
                r2 = vmlal_s8(r2, vget_low_s8(y), vget_low_s8(v2)); r3 = vmlal_s8(r3, vget_low_s8(y), vget_low_s8(v3)); \
                UST(); } while (0)
            UST();
            ADIM(16);
            ADIM(32);
            ADIM(48);
            #undef ADIM
            #undef UST
            const int32x4_t sa = vpaddq_s32(vpaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                            vpaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const int32x4_t sb = vpaddq_s32(vpaddq_s32(vpaddlq_s16(r0), vpaddlq_s16(r1)),
                                            vpaddq_s32(vpaddlq_s16(r2), vpaddlq_s16(r3)));
            uint32x4_t k = vcgtq_s32(sa, e0);
            e0 = vmaxq_s32(sa, e0); i0 = vbslq_s32(k, sira, i0);
            k = vcgtq_s32(sb, e1);
            e1 = vmaxq_s32(sb, e1); i1 = vbslq_s32(k, sira, i1);
            sira = vaddq_s32(sira, vdort);
            int32x4_t me = vld1q_s32(m_en + m), ma = vld1q_s32(m_arg + m);
            k = vcgtq_s32(sa, me);
            me = vmaxq_s32(sa, me); ma = vbslq_s32(k, vq0, ma);
            k = vcgtq_s32(sb, me);
            me = vmaxq_s32(sb, me); ma = vbslq_s32(k, vq1, ma);
            vst1q_s32(m_en + m, me); vst1q_s32(m_arg + m, ma);
        }
        for (int t = 0; t < 2; ++t) {
            int32_t e[4], ix[4];
            vst1q_s32(e, t ? e1 : e0); vst1q_s32(ix, t ? i1 : i0);
            int32_t en = e[0], ar = ix[0];
            for (int l = 1; l < 4; ++l) {
                if (e[l] > en || (e[l] == en && ix[l] < ar)) { en = e[l]; ar = ix[l]; }
            }
            const int8_t* pq = t ? pq1 : pq0;
            for (int m = b4; m < b; ++m) {
                const int32_t sv = dot64_i8(pq, mh + static_cast<size_t>(m) * 64);
                if (sv > en) { en = sv; ar = m; }
                if (sv > m_en[m]) { m_en[m] = sv; m_arg[m] = q + t; }
            }
            if (en > q_en[q + t]) { q_en[q + t] = en; q_arg[q + t] = ar; }
        }
    }
#endif
    for (; q < s1; ++q) {
        const int8_t* pq = dqs + static_cast<size_t>(q) * 64;
        int32_t best_q = q_en[q], arg_q = q_arg[q];
        for (int m = a; m < b; ++m) {
            const int32_t sv = dot64_i8(pq, mh + static_cast<size_t>(m) * 64);
            if (sv > best_q) { best_q = sv; arg_q = m; }
            if (sv > m_en[m]) { m_en[m] = sv; m_arg[m] = q; }
        }
        q_en[q] = best_q;
        q_arg[q] = arg_q;
    }
}

// Harita dilimini 256 tanimlik (16 KB, Cortex-A53 L1 = 32 KB) parcalara bol: her parca, butun sorgu grubu icin bir kez yuklenir.
static void esle_blok_i8(
    const int8_t* dqs, int s0, int s1, const int8_t* mh, int a, int b,
    int32_t* q_en, int32_t* q_arg, int32_t* m_en, int32_t* m_arg
) {
    constexpr int M_PARCA = 256;
    for (int m0 = a; m0 < b; m0 += M_PARCA) {
        esle_parca_i8(dqs, s0, s1, mh, m0, std::min(b, m0 + M_PARCA), q_en, q_arg, m_en, m_arg);
    }
}

// On elemeli karsilikli en iyi es (mnn_yerel ile ayni geometri ve aday ciftler, int8 NEON).
// out_es: (nq, 2) int32 [sorgu_sirasi, kh_harita_sirasi]. Donus: bulunan es sayisi.
int sahin_mnn_yerel_i8(
    const float* kp,
    const int8_t* dq_i8,
    int nq,
    const int8_t* kh_tanim_i8,
    int nm,
    const int32_t* kh_bas,
    int G,
    int ntx,
    int nty,
    double ox,
    double oy,
    double S,
    double R_px,
    int QB,
    int32_t* out_es
) {
    if (nq <= 0 || nm <= 0) return 0;

    struct QItem {
        double bx;
        double by;
        int64_t anahtar;
        int32_t orig;
    };
    std::vector<QItem> items(static_cast<size_t>(nq));
    const double dx_off = ox - S * 0.5;
    const double dy_off = oy - S * 0.5;
    for (int i = 0; i < nq; ++i) {
        const double bx = static_cast<double>(kp[i * 2 + 0]) + dx_off;
        const double by = static_cast<double>(kp[i * 2 + 1]) + dy_off;
        const int64_t gx = static_cast<int64_t>(std::floor(bx / QB));
        const int64_t gy = static_cast<int64_t>(std::floor(by / QB));
        items[i] = {bx, by, gy * 100000LL + gx, i};
    }
    std::stable_sort(items.begin(), items.end(),
                     [](const QItem& a, const QItem& b) { return a.anahtar < b.anahtar; });

    std::vector<int8_t> dqs(static_cast<size_t>(nq) * 64);
    for (int i = 0; i < nq; ++i) {
        std::memcpy(dqs.data() + static_cast<size_t>(i) * 64,
                    dq_i8 + static_cast<size_t>(items[i].orig) * 64, 64);
    }

    constexpr int32_t NEG_INF = -2147483647 - 1;
    std::vector<int32_t> q_en(static_cast<size_t>(nq), NEG_INF);
    std::vector<int32_t> q_arg(static_cast<size_t>(nq), -1);
    std::vector<int32_t> m_en(static_cast<size_t>(nm), NEG_INF);
    std::vector<int32_t> m_arg(static_cast<size_t>(nm), -1);

    int s0 = 0;
    while (s0 < nq) {
        const int64_t key = items[s0].anahtar;
        int s1 = s0 + 1;
        double minx = items[s0].bx, maxx = items[s0].bx;
        double miny = items[s0].by, maxy = items[s0].by;
        while (s1 < nq && items[s1].anahtar == key) {
            if (items[s1].bx < minx) minx = items[s1].bx;
            if (items[s1].bx > maxx) maxx = items[s1].bx;
            if (items[s1].by < miny) miny = items[s1].by;
            if (items[s1].by > maxy) maxy = items[s1].by;
            ++s1;
        }
        const int tx0 = std::max(0, static_cast<int>(std::floor((minx - R_px) / G)));
        const int tx1 = std::min(ntx - 1, static_cast<int>(std::floor((maxx + R_px) / G)));
        const int ty0 = std::max(0, static_cast<int>(std::floor((miny - R_px) / G)));
        const int ty1 = std::min(nty - 1, static_cast<int>(std::floor((maxy + R_px) / G)));
        if (tx0 <= tx1 && ty0 <= ty1) {
            for (int ty = ty0; ty <= ty1; ++ty) {
                const int a = kh_bas[ty * ntx + tx0];
                const int b = kh_bas[ty * ntx + tx1 + 1];
                if (a < b) {
                    esle_blok_i8(dqs.data(), s0, s1, kh_tanim_i8, a, b,
                                 q_en.data(), q_arg.data(), m_en.data(), m_arg.data());
                }
            }
        }
        s0 = s1;
    }

    int n_es = 0;
    for (int t = 0; t < nq; ++t) {
        const int32_t ma = q_arg[t];
        if (ma >= 0 && m_arg[ma] == t) {
            out_es[n_es * 2 + 0] = items[t].orig;
            out_es[n_es * 2 + 1] = ma;
            ++n_es;
        }
    }
    return n_es;
}

// Genis pencere karsilikli en iyi es (mnn_genis int8 NEON).
int sahin_mnn_genis_i8(
    const int8_t* dq_i8,
    int nq,
    const int8_t* dh_i8,
    int nm,
    int32_t* out_es
) {
    if (nq <= 0 || nm <= 0) return 0;
    constexpr int32_t NEG_INF = -2147483647 - 1;
    std::vector<int32_t> q_en(static_cast<size_t>(nq), NEG_INF);
    std::vector<int32_t> q_arg(static_cast<size_t>(nq), -1);
    std::vector<int32_t> m_en(static_cast<size_t>(nm), NEG_INF);
    std::vector<int32_t> m_arg(static_cast<size_t>(nm), -1);

    // 256 sorgu x 2048 harita parcalariyla L2 onbellekte tut
    constexpr int Q_BLK = 128;
    constexpr int M_BLK = 2048;
    for (int q0 = 0; q0 < nq; q0 += Q_BLK) {
        const int q1 = std::min(nq, q0 + Q_BLK);
        for (int m0 = 0; m0 < nm; m0 += M_BLK) {
            const int m1 = std::min(nm, m0 + M_BLK);
            esle_blok_i8(dq_i8, q0, q1, dh_i8, m0, m1,
                         q_en.data(), q_arg.data(), m_en.data(), m_arg.data());
        }
    }

    int n_es = 0;
    for (int q = 0; q < nq; ++q) {
        const int32_t ma = q_arg[q];
        if (ma >= 0 && m_arg[ma] == q) {
            out_es[n_es * 2 + 0] = q;
            out_es[n_es * 2 + 1] = ma;
            ++n_es;
        }
    }
    return n_es;
}

} // extern "C"
