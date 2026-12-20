//! Drone tespiti çekirdeği. Kartta (AM67A, aarch64 Linux) ve Mac'te aynı kod çalışır; model çıkarımı
//! dışındaki her şey burada: görüntüyü modele hazırlama, modelin ham çıktısını kutulara çevirme, izleme,
//! rota tahmini ve başarım ölçümü.
//!
//! Python karşılıkları (birebir aynı sonucu verdiği `tests/` altında sınanır):
//! - `on_isleme`  ↔ YOLOX `ValTransform(legacy=False)`
//! - `cozme`      ↔ `tidl-derleme/derle_ozel.py` `kutular(birlestir(..., logit=True))`
//! - `izci`       ↔ `araclar/rota.py` `Izci`
//! - `metrik`     ↔ pycocotools `COCOeval` (bbox, tek sınıf, mAP@0.5)
//! - `bakis`      ↔ (yalnız Rust) yakın kırpma ile ikinci bakış

pub mod bakis;
pub mod cozme;
pub mod izci;
pub mod kestirim;
pub mod metrik;
pub mod on_isleme;

/// Bir tespit: güven skoru ve özgün görüntü koordinatında kutu `[x1, y1, x2, y2]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tespit {
    pub skor: f32,
    pub kutu: [f64; 4],
}

impl Tespit {
    pub fn merkez(&self) -> (f64, f64) {
        ((self.kutu[0] + self.kutu[2]) / 2.0, (self.kutu[1] + self.kutu[3]) / 2.0)
    }
    pub fn boyut(&self) -> (f64, f64) {
        (self.kutu[2] - self.kutu[0], self.kutu[3] - self.kutu[1])
    }
}

/// Kare alanının `oran`ından büyük kutuları atar (`oran <= 0` ise süzgeç kapalı).
///
/// Sabit kamerada gerçek drone kutusu küçüktür: Anti-UAV, Halmstad ve FRED
/// etiketlerinde kutu kare alanının en çok %7'si (FRED'de 17 909 kutudan 2'si
/// istisna). Karanlık, kalabalık sahnelerde model ise karenin yarısını kaplayan
/// yanlış kutular çizebiliyor (ofis kaydı, 23.11.2026). Yalnız takip ve canlı
/// kipte kullanılır; mAP ölçümünde kullanılmaz (DUT'taki yakın çekim internet
/// görselleri büyük kutulu).
pub fn buyukleri_at(tespitler: Vec<Tespit>, en: usize, boy: usize, oran: f64) -> Vec<Tespit> {
    if oran <= 0.0 {
        return tespitler;
    }
    let sinir = oran * en as f64 * boy as f64;
    tespitler
        .into_iter()
        .filter(|t| {
            let (w, h) = t.boyut();
            w * h <= sinir
        })
        .collect()
}

#[cfg(test)]
mod testler {
    use super::*;

    fn t(kutu: [f64; 4]) -> Tespit {
        Tespit { skor: 0.5, kutu }
    }

    #[test]
    fn buyuk_kutu_atilir_kucuk_kalir() {
        // 1280x720 kare; %15 sınırı = 138 240 piksel².
        let girdi = vec![
            t([100.0, 100.0, 140.0, 130.0]),  // 40x30, küçük drone
            t([300.0, 100.0, 1100.0, 600.0]), // 800x500, karenin %43'ü
            t([0.0, 0.0, 480.0, 288.0]),      // tam %15: kalır
        ];
        let c = buyukleri_at(girdi.clone(), 1280, 720, 0.15);
        assert_eq!(c, vec![girdi[0], girdi[2]]);
        assert_eq!(buyukleri_at(girdi.clone(), 1280, 720, 0.0), girdi);
    }
}
