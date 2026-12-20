//! COCO tarzı mAP@0.5 (tek sınıf, alan "all", görüntü başına en çok 100 tespit, 101 noktalı ortalama).
//! pycocotools `COCOeval` (iouType="bbox") ile aynı eşleştirme ve ortalama kuralları; `stats[1]` değerini
//! verir. Kutular COCO biçiminde: `[x, y, w, h]`.

use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct GercekKutu {
    pub goruntu: i64,
    pub kutu: [f64; 4],
    pub kalabalik: bool,
}

#[derive(Clone, Debug)]
pub struct TahminKutu {
    pub goruntu: i64,
    pub skor: f64,
    pub kutu: [f64; 4],
}

fn iou_xywh(d: &[f64; 4], g: &[f64; 4], kalabalik: bool) -> f64 {
    let (dx2, dy2) = (d[0] + d[2], d[1] + d[3]);
    let (gx2, gy2) = (g[0] + g[2], g[1] + g[3]);
    let w = (dx2.min(gx2) - d[0].max(g[0])).max(0.0);
    let h = (dy2.min(gy2) - d[1].max(g[1])).max(0.0);
    let k = w * h;
    let birlesim = if kalabalik { d[2] * d[3] } else { d[2] * d[3] + g[2] * g[3] - k };
    if birlesim <= 0.0 {
        0.0
    } else {
        k / birlesim
    }
}

/// Ortalama kesinlik (AP) — verilen IoU eşiğinde. `goruntuler`: değerlendirilecek tüm görüntü kimlikleri.
pub fn ortalama_kesinlik(gercek: &[GercekKutu], tahmin: &[TahminKutu], iou_esik: f64) -> f64 {
    let mut g_by: BTreeMap<i64, Vec<&GercekKutu>> = BTreeMap::new();
    let mut d_by: BTreeMap<i64, Vec<&TahminKutu>> = BTreeMap::new();
    for g in gercek {
        g_by.entry(g.goruntu).or_default().push(g);
    }
    for d in tahmin {
        d_by.entry(d.goruntu).or_default().push(d);
    }
    // pycocotools görüntüleri imgIds sırasıyla gezer; birikimde skorlar kararlı sıralandığı için
    // görüntü sırası yalnız eşit skorlarda etkilidir: kimlik sırasıyla gez.
    let mut kimlikler: Vec<i64> = g_by.keys().chain(d_by.keys()).copied().collect();
    kimlikler.sort_unstable();
    kimlikler.dedup();

    let mut skorlar: Vec<f64> = Vec::new();
    let mut eslesti: Vec<bool> = Vec::new();
    let mut yoksay: Vec<bool> = Vec::new();
    let mut npig = 0usize;
    let bos_g = Vec::new();
    let bos_d = Vec::new();
    for id in kimlikler {
        let g0 = g_by.get(&id).unwrap_or(&bos_g);
        let d0 = d_by.get(&id).unwrap_or(&bos_d);
        if g0.is_empty() && d0.is_empty() {
            continue;
        }
        // gt: yoksayılanlar (kalabalık) sona; alan aralığı "all" olduğu için başka yoksayma yok
        let mut gs: Vec<&GercekKutu> = g0.iter().filter(|g| !g.kalabalik).copied().collect();
        gs.extend(g0.iter().filter(|g| g.kalabalik).copied());
        let g_yok: Vec<bool> = gs.iter().map(|g| g.kalabalik).collect();
        npig += g_yok.iter().filter(|&&y| !y).count();
        // dt: skora göre azalan (mergesort = kararlı), en çok 100
        let mut ds: Vec<&TahminKutu> = d0.clone();
        ds.sort_by(|a, b| b.skor.partial_cmp(&a.skor).unwrap_or(std::cmp::Ordering::Equal));
        ds.truncate(100);
        let mut gt_es = vec![false; gs.len()];
        for d in &ds {
            let mut iou = iou_esik.min(1.0 - 1e-10);
            let mut m: isize = -1;
            for (gi, g) in gs.iter().enumerate() {
                if gt_es[gi] && !g.kalabalik {
                    continue;
                }
                if m > -1 && !g_yok[m as usize] && g_yok[gi] {
                    break;
                }
                let v = iou_xywh(&d.kutu, &g.kutu, g.kalabalik);
                if v < iou {
                    continue;
                }
                iou = v;
                m = gi as isize;
            }
            skorlar.push(d.skor);
            if m > -1 {
                eslesti.push(true);
                yoksay.push(g_yok[m as usize]);
                gt_es[m as usize] = true;
            } else {
                eslesti.push(false);
                yoksay.push(false);
            }
        }
    }
    if npig == 0 {
        return -1.0;
    }
    // birikim: tüm tespitler skora göre azalan, kararlı
    let mut sira: Vec<usize> = (0..skorlar.len()).collect();
    sira.sort_by(|&a, &b| skorlar[b].partial_cmp(&skorlar[a]).unwrap_or(std::cmp::Ordering::Equal));
    let (mut tp, mut fp) = (0.0f64, 0.0f64);
    let mut rc = Vec::new();
    let mut pr = Vec::new();
    for i in sira {
        if yoksay[i] {
            continue;
        }
        if eslesti[i] {
            tp += 1.0;
        } else {
            fp += 1.0;
        }
        rc.push(tp / npig as f64);
        pr.push(tp / (fp + tp + f64::EPSILON));
    }
    for i in (1..pr.len()).rev() {
        if pr[i] > pr[i - 1] {
            pr[i - 1] = pr[i];
        }
    }
    let mut toplam = 0.0;
    for k in 0..101 {
        let esik = k as f64 / 100.0; // np.linspace(0, 1, 101)
        // np.searchsorted(rc, esik, side="left")
        let idx = rc.partition_point(|&r| r < esik);
        if idx < pr.len() {
            toplam += pr[idx];
        }
    }
    toplam / 101.0
}
