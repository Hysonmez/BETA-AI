//! İkinci aşama sınıflandırıcı (drone / kuş / diğer) — ADAY, 29.11.2026. Tespit adaylarını (güven ≥ ALT)
//! çevresiyle kırpar, küçük CNN'den p(drone) alır, skoru p(drone)^üs ile çarpar. Amaç kuş yanlış alarmı.
//! Model ana işlemcide (tract) çalışır. Kırpma kuralı eğitimle aynıdır (araclar/siniflayici_veri.py: kirp):
//! kare kenarı = 2,5 × max(w, h) (en az 24 px), görüntü dışı 114 gri, 48×48'e küçültmede alan ortalaması
//! (cv2.INTER_AREA), büyütmede çift doğrusal; kanal sırası BGR (OpenCV ile eğitildi).

use anyhow::Result;
use cekirdek::Tespit;
use tract_onnx::prelude::*;

const BOYUT: usize = 48;
const BAGLAM: f64 = 2.5;
const EN_AZ: f64 = 24.0;

enum Arka {
    Tract(TypedRunnableModel<TypedModel>),
    /// Derlenmiş TIDL yapıtı (klasör): tespit modeliyle aynı süreçte ikinci TIDL-RT oturumu.
    #[cfg(feature = "tidl")]
    Tidl(crate::cikarim::tidl::TidlCikarici),
}

pub struct IkinciAsama {
    model: Arka,
    us: f32,
    alt: f32,
    pub sure_ms: Vec<f64>,
    pub kirp_ms: f64,
    pub aday: usize,
}

impl IkinciAsama {
    /// yol: .onnx dosyası (ana işlemci, tract) ya da TIDL yapıt klasörü (C7x).
    pub fn yukle(yol: &str, us: f32, alt: f32) -> Result<Self> {
        let p = std::path::Path::new(yol);
        let model = if p.is_dir() {
            #[cfg(feature = "tidl")]
            {
                Arka::Tidl(crate::cikarim::tidl::TidlCikarici::yukle_genel(
                    p, "kirpma", 3 * BOYUT * BOYUT, vec![("logit", 3, [1, 3, 1, 1])])?)
            }
            #[cfg(not(feature = "tidl"))]
            anyhow::bail!("TIDL desteği olmadan derlendi")
        } else {
            Arka::Tract(tract_onnx::onnx()
                .model_for_path(yol)?
                .with_input_fact(0, f32::fact([1, 3, BOYUT, BOYUT]).into())?
                .into_optimized()?
                .into_runnable()?)
        };
        Ok(Self { model, us, alt, sure_ms: Vec::new(), kirp_ms: 0.0, aday: 0 })
    }

    /// rgb: en × boy × 3 (RGB). Skoru alt sınırın üstündeki adayların skorunu yeniden hesaplar.
    pub fn yeniden(&mut self, rgb: &[u8], en: usize, boy: usize, tes: &mut [Tespit]) -> Result<()> {
        let t = std::time::Instant::now();
        for d in tes.iter_mut().filter(|d| d.skor >= self.alt) {
            let tk = std::time::Instant::now();
            let k = kirp(rgb, en, boy, &d.kutu);
            self.kirp_ms += tk.elapsed().as_secs_f64() * 1e3;
            let l: Vec<f32> = match &mut self.model {
                Arka::Tract(m) => {
                    let x = tract_ndarray::Array4::from_shape_vec((1, 3, BOYUT, BOYUT), k)?;
                    let out = m.run(tvec!(Tensor::from(x).into()))?;
                    out[0].as_slice::<f32>()?.to_vec()
                }
                #[cfg(feature = "tidl")]
                Arka::Tidl(t) => {
                    use crate::cikarim::Cikarici;
                    t.calistir(&k)?.swap_remove(0)
                }
            };
            let m = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = l.iter().map(|v| (v - m).exp()).collect();
            let p = e[0] / e.iter().sum::<f32>();
            d.skor *= p.powf(self.us);
            self.aday += 1;
        }
        self.sure_ms.push(t.elapsed().as_secs_f64() * 1e3);
        Ok(())
    }
}

/// Python'un round()'u (yarımda çifte) ile aynı.
fn yuvarla(v: f64) -> i64 {
    v.round_ties_even() as i64
}

/// Alan ortalaması ağırlıkları: hedef o'nun kapladığı [o·s, (o+1)·s) kaynak aralığı → (kaynak, ağırlık) listesi.
fn alan_agirliklari(k: usize) -> Vec<Vec<(usize, f32)>> {
    let s = k as f64 / BOYUT as f64;
    (0..BOYUT)
        .map(|o| {
            let (a, b) = (o as f64 * s, (o + 1) as f64 * s);
            let mut v = Vec::new();
            let mut x = a.floor() as usize;
            while (x as f64) < b && x < k {
                let w = ((x + 1) as f64).min(b) - (x as f64).max(a);
                if w > 0.0 {
                    v.push((x, (w / s) as f32));
                }
                x += 1;
            }
            v
        })
        .collect()
}

/// CHW, BGR, 0–255 f32, 48×48.
fn kirp(rgb: &[u8], en: usize, boy: usize, kutu: &[f64; 4]) -> Vec<f32> {
    let [x1, y1, x2, y2] = *kutu;
    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    let kf = EN_AZ.max(BAGLAM * (x2 - x1).max(y2 - y1));
    let a = yuvarla(cx - kf / 2.0);
    let b = yuvarla(cy - kf / 2.0);
    let k = yuvarla(kf).max(1) as usize;
    let mut cikis = vec![0f32; 3 * BOYUT * BOYUT];
    if k > 4 * BOYUT {
        // Çok büyük kırpma (yakın drone): her hedef pikselin alanından 4×4 eşit aralıklı örneğin ortalaması —
        // alan ortalamasına yakın, okuma sayısı k'den bağımsız (k ~ 700'de tam alan ortalaması ~4,5 ms sürüyordu).
        let s = k as f64 / BOYUT as f64;
        for oy in 0..BOYUT {
            for ox in 0..BOYUT {
                let (mut r, mut g, mut bb) = (0f32, 0f32, 0f32);
                for j in 0..4 {
                    let gy = b + ((oy as f64 + (j as f64 + 0.5) / 4.0) * s) as i64;
                    for i in 0..4 {
                        let gx = a + ((ox as f64 + (i as f64 + 0.5) / 4.0) * s) as i64;
                        if gx < 0 || gy < 0 || gx >= en as i64 || gy >= boy as i64 {
                            r += 114.0;
                            g += 114.0;
                            bb += 114.0;
                        } else {
                            let p = (gy as usize * en + gx as usize) * 3;
                            r += rgb[p] as f32;
                            g += rgb[p + 1] as f32;
                            bb += rgb[p + 2] as f32;
                        }
                    }
                }
                cikis[oy * BOYUT + ox] = (bb / 16.0).round();
                cikis[BOYUT * BOYUT + oy * BOYUT + ox] = (g / 16.0).round();
                cikis[2 * BOYUT * BOYUT + oy * BOYUT + ox] = (r / 16.0).round();
            }
        }
        return cikis;
    }
    if k >= BOYUT {
        // İki geçişli alan ortalaması (cv2.INTER_AREA ile aynı ağırlıklar): yatay, sonra dikey.
        // 29.11.2026: tek geçişli sürüm büyük kırpmalarda (yakın drone, k ~ 700) aday başına ~14 ms sürüyordu.
        let w = alan_agirliklari(k);
        let mut yatay = vec![0f32; k * BOYUT * 3]; // [y][ox][c] (c: RGB)
        let mut satir = vec![114u8; k * 3];
        for y in 0..k {
            let gy = b + y as i64;
            satir.fill(114);
            if gy >= 0 && (gy as usize) < boy {
                let (x0, x1_) = (a.max(0), (a + k as i64).min(en as i64));
                if x1_ > x0 {
                    let kaynak = &rgb[(gy as usize * en + x0 as usize) * 3..(gy as usize * en + x1_ as usize) * 3];
                    let hedef = ((x0 - a) as usize) * 3;
                    satir[hedef..hedef + kaynak.len()].copy_from_slice(kaynak);
                }
            }
            let ys = &mut yatay[y * BOYUT * 3..(y + 1) * BOYUT * 3];
            for (ox, ag) in w.iter().enumerate() {
                let (mut r, mut g, mut bb) = (0f32, 0f32, 0f32);
                for &(x, wx) in ag {
                    r += satir[x * 3] as f32 * wx;
                    g += satir[x * 3 + 1] as f32 * wx;
                    bb += satir[x * 3 + 2] as f32 * wx;
                }
                ys[ox * 3] = r;
                ys[ox * 3 + 1] = g;
                ys[ox * 3 + 2] = bb;
            }
        }
        for (oy, ag) in w.iter().enumerate() {
            for ox in 0..BOYUT {
                let (mut r, mut g, mut bb) = (0f32, 0f32, 0f32);
                for &(y, wy) in ag {
                    let p = &yatay[(y * BOYUT + ox) * 3..(y * BOYUT + ox) * 3 + 3];
                    r += p[0] * wy;
                    g += p[1] * wy;
                    bb += p[2] * wy;
                }
                // BGR, CHW
                cikis[oy * BOYUT + ox] = bb.round();
                cikis[BOYUT * BOYUT + oy * BOYUT + ox] = g.round();
                cikis[2 * BOYUT * BOYUT + oy * BOYUT + ox] = r.round();
            }
        }
        return cikis;
    }
    let piksel = |x: i64, y: i64, c: usize| -> f32 {
        let (gx, gy) = (a + x, b + y);
        if gx < 0 || gy < 0 || gx >= en as i64 || gy >= boy as i64 {
            114.0
        } else {
            rgb[(gy as usize * en + gx as usize) * 3 + c] as f32
        }
    };
    let olcek = k as f64 / BOYUT as f64;
    for (ci, c) in [2usize, 1, 0].into_iter().enumerate() {
        // BGR; büyütme: çift doğrusal (cv2: kaynak = (hedef + 0,5) × ölçek − 0,5, kenarda sınırla)
        for oy in 0..BOYUT {
            for ox in 0..BOYUT {
                let sx = ((ox as f64 + 0.5) * olcek - 0.5).clamp(0.0, (k - 1) as f64);
                let sy = ((oy as f64 + 0.5) * olcek - 0.5).clamp(0.0, (k - 1) as f64);
                let (x0, y0) = (sx.floor() as i64, sy.floor() as i64);
                let (x1_, y1_) = ((x0 + 1).min(k as i64 - 1), (y0 + 1).min(k as i64 - 1));
                let (fx, fy) = ((sx - x0 as f64) as f32, (sy - y0 as f64) as f32);
                let ust = piksel(x0, y0, c) * (1.0 - fx) + piksel(x1_, y0, c) * fx;
                let alt = piksel(x0, y1_, c) * (1.0 - fx) + piksel(x1_, y1_, c) * fx;
                cikis[ci * BOYUT * BOYUT + oy * BOYUT + ox] = (ust * (1.0 - fy) + alt * fy).round();
            }
        }
    }
    cikis
}
