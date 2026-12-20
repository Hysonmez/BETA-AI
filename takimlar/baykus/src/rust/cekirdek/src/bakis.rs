//! Yakın kırpma ("ikinci bakış"): iz sürerken tam karede hedef bulunamazsa, beklenen yerin çevresi
//! kesilip modele tek başına verilir. Kesit modele büyütülerek girdiği için uzaktaki küçük drone birkaç
//! kat daha çok pikselle görünür. Bulunan kutular tam kare koordinatına geri taşınır.

use crate::cozme::nms;
use crate::on_isleme::Goruntu;
use crate::Tespit;

/// Görüntüden kesilecek kare bölge (piksel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bolge {
    pub x0: usize,
    pub y0: usize,
    pub kenar: usize,
}

/// Beklenen kutunun (merkez x, y, en, boy) çevresinde kare bölge seç: kenar = max(en_kucuk, kat × hedef
/// boyu), görüntüden büyük olamaz; görüntü dışına taşarsa içeri kaydırılır.
pub fn bolge_sec(beklenen: (f64, f64, f64, f64), en: usize, boy: usize, en_kucuk: usize, kat: f64) -> Bolge {
    let (cx, cy, w, h) = beklenen;
    let kenar = ((kat * w.max(h)).ceil() as usize).max(en_kucuk).min(en.min(boy));
    let yerlestir = |c: f64, uzunluk: usize| -> usize {
        let x = (c - kenar as f64 / 2.0).round();
        x.clamp(0.0, (uzunluk - kenar) as f64) as usize
    };
    Bolge { x0: yerlestir(cx, en), y0: yerlestir(cy, boy), kenar }
}

/// Bölgeyi ayrı bir görüntü olarak kopyala (aynı kanal sırası).
pub fn kirp(g: &Goruntu, b: &Bolge) -> Vec<u8> {
    let mut v = Vec::with_capacity(b.kenar * b.kenar * 3);
    for y in b.y0..b.y0 + b.kenar {
        let bas = (y * g.en + b.x0) * 3;
        v.extend_from_slice(&g.veri[bas..bas + b.kenar * 3]);
    }
    v
}

/// Kesitte bulunan kutuları tam kare koordinatına taşı. Kesit kenarına yapışık kutular (hedefin bir
/// kısmı dışarıda kalmış olabilir) atılmaz; tam karedeki tespitlerle NMS'de birleşir.
pub fn geri_tasi(tespitler: Vec<Tespit>, b: &Bolge) -> Vec<Tespit> {
    tespitler
        .into_iter()
        .map(|mut t| {
            t.kutu[0] += b.x0 as f64;
            t.kutu[2] += b.x0 as f64;
            t.kutu[1] += b.y0 as f64;
            t.kutu[3] += b.y0 as f64;
            t
        })
        .collect()
}

/// Tam kare ve kesit tespitlerini birleştir (sınıfsız NMS).
pub fn birlestir(mut tam: Vec<Tespit>, ek: Vec<Tespit>, nms_esik: f64) -> Vec<Tespit> {
    tam.extend(ek);
    nms(tam, nms_esik)
}

#[cfg(test)]
mod testler {
    use super::*;

    #[test]
    fn bolge_icerde_kalir() {
        // köşeye yakın hedef: bölge görüntü içine kaydırılır
        let b = bolge_sec((10.0, 1070.0, 20.0, 15.0), 1920, 1080, 320, 8.0);
        assert_eq!(b, Bolge { x0: 0, y0: 760, kenar: 320 });
        // büyük hedef: kenar 8 × boy, görüntüden büyük olamaz
        let b = bolge_sec((960.0, 540.0, 200.0, 150.0), 1920, 1080, 320, 8.0);
        assert_eq!(b.kenar, 1080);
        assert_eq!(b.y0, 0);
    }

    #[test]
    fn kirp_ve_geri_tasi() {
        let (en, boy) = (8usize, 6usize);
        let veri: Vec<u8> = (0..en * boy * 3).map(|i| (i % 251) as u8).collect();
        let g = Goruntu { veri: &veri, en, boy, rgb: true };
        let b = Bolge { x0: 2, y0: 1, kenar: 4 };
        let k = kirp(&g, &b);
        assert_eq!(k.len(), 4 * 4 * 3);
        assert_eq!(&k[0..3], &veri[(1 * en + 2) * 3..(1 * en + 2) * 3 + 3]);
        let t = geri_tasi(vec![Tespit { skor: 0.5, kutu: [1.0, 1.0, 2.0, 3.0] }], &b);
        assert_eq!(t[0].kutu, [3.0, 2.0, 4.0, 4.0]);
    }
}
