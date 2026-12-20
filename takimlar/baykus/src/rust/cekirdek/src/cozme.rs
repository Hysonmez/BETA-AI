//! YOLOX ham çıktısını kutulara çevirir (karttaki 16 bit modelin 9 sigmoid'siz çıkışı).
//!
//! Çıkış sırası: her ölçek (adım 8, 16, 32) için `kutu [4,H,W]`, `guven [1,H,W]`, `sinif [1,H,W]`
//! (güven ve sınıf logit, yani sigmoid uygulanmamış; sigmoid TIDL kalibrasyonunu bozduğu için CPU'da).
//!
//! Hız: skor = σ(güven)·σ(sınıf) ≥ eşik olması için σ(güven) ≥ eşik gerekir. Bu yüzden önce güven
//! logit'ine eşik konur (`ln(e/(1−e))`), sigmoid ve kutu çözümü yalnız kalan birkaç adaya yapılır.
//! Sonuç tüm adaylar çözülmüş gibi aynıdır.

use crate::Tespit;

pub const ADIMLAR: [usize; 3] = [8, 16, 32];

fn sigmoid(t: f32) -> f32 {
    1.0 / (1.0 + (-t).exp())
}

/// Bir ölçeğin çıkışları (düz diziler, NCHW).
pub struct Olcek<'a> {
    pub kutu: &'a [f32],
    pub guven: &'a [f32],
    pub sinif: &'a [f32],
}

/// `cikislar`: 9 düz dizi (kutu8, guven8, sinif8, kutu16, ...). `oran`: ön işlemenin oranı.
pub fn coz(cikislar: &[&[f32]], boyut: usize, esik: f32, nms_esik: f64, oran: f64) -> Vec<Tespit> {
    assert_eq!(cikislar.len(), 9, "9 çıkış bekleniyor");
    let olcekler: Vec<Olcek> = (0..3)
        .map(|i| Olcek { kutu: cikislar[3 * i], guven: cikislar[3 * i + 1], sinif: cikislar[3 * i + 2] })
        .collect();
    coz_olcekler(&olcekler, boyut, esik, nms_esik, oran)
}

pub fn coz_olcekler(olcekler: &[Olcek], boyut: usize, esik: f32, nms_esik: f64, oran: f64) -> Vec<Tespit> {
    let logit_esik = if esik > 0.0 && esik < 1.0 { (esik / (1.0 - esik)).ln() } else { f32::NEG_INFINITY };
    let mut adaylar: Vec<Tespit> = Vec::new();
    for (o, &adim) in olcekler.iter().zip(ADIMLAR.iter()) {
        let n = boyut / adim;
        let alan = n * n;
        for i in 0..alan {
            let g = o.guven[i];
            if g < logit_esik {
                continue;
            }
            let skor = sigmoid(g) * sigmoid(o.sinif[i]);
            if skor < esik {
                continue;
            }
            let (gx, gy) = ((i % n) as f64, (i / n) as f64);
            let s = adim as f64;
            let cx = (o.kutu[i] as f64 + gx) * s;
            let cy = (o.kutu[alan + i] as f64 + gy) * s;
            let w = (o.kutu[2 * alan + i].clamp(-10.0, 10.0) as f64).exp() * s;
            let h = (o.kutu[3 * alan + i].clamp(-10.0, 10.0) as f64).exp() * s;
            adaylar.push(Tespit { skor, kutu: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0] });
        }
    }
    let mut kalan = nms(adaylar, nms_esik);
    for t in &mut kalan {
        for v in &mut t.kutu {
            *v /= oran;
        }
    }
    kalan
}

/// Sınıfsız NMS: skora göre azalan (eşitlikte giriş sırası korunur), IoU ≥ eşik olanları at.
pub fn nms(mut adaylar: Vec<Tespit>, esik: f64) -> Vec<Tespit> {
    adaylar.sort_by(|a, b| b.skor.partial_cmp(&a.skor).unwrap_or(std::cmp::Ordering::Equal));
    let mut kalan: Vec<Tespit> = Vec::new();
    for a in adaylar {
        if kalan.iter().all(|k| iou(&a.kutu, &k.kutu) < esik) {
            kalan.push(a);
        }
    }
    kalan
}

pub fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let k = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    k / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - k + 1e-9)
}
