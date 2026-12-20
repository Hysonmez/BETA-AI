//! `drone rota`: rota tahmininin ölçümü (model gerekmez, elle etiketlenmiş izler).
//!
//! Anti-UAV dizilerinde (visible.json: exist, gt_rect) her karede gerçek kutu izleyiciye tek tespit olarak
//! verilir; her an için `ufuk` saniye sonrası tahmin edilir ve o andaki gerçek konumla karşılaştırılır.
//! Yöntemler: "durur" (son konum), "dogrusal" (eski: son 0,6 sn'ye doğru uydurma; 6 kollu rotanın orta
//! kolu), "kalman" (sabit hız Kalman). Ölçüler: ortalama/ortanca piksel hatası ve "tahmin kutusu isabeti"
//! (gerçek merkez, son kutu boyunda tahmin kutusunun içinde mi).
//! Not: Anti-UAV kamerası hedefi ortada tutmaya çalışıyor (gimbal); "durur" burada olduğundan iyi
//! görünebilir. Asıl ölçü sabit kamerayla çekilmiş kendi Neo kayıtlarımız olacak.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::{Context, Result};
use cekirdek::izci::{Izci, IzciAyar};
use cekirdek::Tespit;
use serde_json::{json, Value};

use crate::video;

#[derive(Default, Clone)]
struct Birikim {
    hata: Vec<f64>,
    isabet: usize,
}

impl Birikim {
    fn ekle(&mut self, tahmin: (f64, f64), gercek: (f64, f64), boy: (f64, f64)) {
        let (dx, dy) = (gercek.0 - tahmin.0, gercek.1 - tahmin.1);
        self.hata.push((dx * dx + dy * dy).sqrt());
        if dx.abs() <= boy.0 / 2.0 && dy.abs() <= boy.1 / 2.0 {
            self.isabet += 1;
        }
    }
    fn json(&self) -> Value {
        let mut h = self.hata.clone();
        h.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = h.len().max(1) as f64;
        let y = |x: f64| (x * 10.0).round() / 10.0;
        json!({
            "ornek": h.len(),
            "hata_ort_px": y(h.iter().sum::<f64>() / n),
            "hata_ortanca_px": y(h.get(h.len() / 2).copied().unwrap_or(0.0)),
            "kutu_isabeti": (self.isabet as f64 / n * 1e4).round() / 1e4,
        })
    }
}

fn gt_merkez(v: &Value) -> Option<(f64, f64, f64, f64)> {
    let a = v.as_array()?;
    let (x, y, w, h) = (a.first()?.as_f64()?, a.get(1)?.as_f64()?, a.get(2)?.as_f64()?, a.get(3)?.as_f64()?);
    (w > 0.0 && h > 0.0).then_some((x + w / 2.0, y + h / 2.0, w, h))
}

pub fn rota(s: &HashMap<String, String>) -> Result<()> {
    let kok = PathBuf::from(s.get("klasor").context("--klasor gerekli (Anti-UAV test klasörü)")?);
    let ufuklar: Vec<f64> = s
        .get("ufuk")
        .map(String::as_str)
        .unwrap_or("0.2,0.4,0.8,1.2")
        .split(',')
        .map(|v| v.trim().parse())
        .collect::<Result<_, _>>()?;
    let yontemler = ["durur", "dogrusal", "kalman"];
    let mut b: Vec<Vec<Birikim>> = vec![vec![Birikim::default(); yontemler.len()]; ufuklar.len()];
    let mut diziler: Vec<PathBuf> = std::fs::read_dir(&kok)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("visible.json").exists())
        .collect();
    diziler.sort();
    for d in &diziler {
        let ann: Value = serde_json::from_str(&std::fs::read_to_string(d.join("visible.json"))?)?;
        let var = ann["exist"].as_array().context("exist yok")?;
        let kutu = ann["gt_rect"].as_array().context("gt_rect yok")?;
        let fps = video::bilgi(d.join("visible.mp4").to_str().unwrap()).map(|b| b.fps).unwrap_or(20.0);
        let gercek: Vec<Option<(f64, f64, f64, f64)>> = (0..kutu.len())
            .map(|i| if var.get(i).and_then(Value::as_i64) == Some(1) { gt_merkez(&kutu[i]) } else { None })
            .collect();
        let mut iz = Izci::ayarla(IzciAyar::onerilen());
        for (i, g) in gercek.iter().enumerate() {
            let t = i as f64 / fps;
            let tespit: Vec<Tespit> = g
                .map(|(cx, cy, w, h)| Tespit { skor: 0.99, kutu: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0] })
                .into_iter()
                .collect();
            if iz.guncelle(t, &tespit).is_none() {
                continue;
            }
            let (cx, cy, w, h) = g.unwrap();
            for (u, &ufuk) in ufuklar.iter().enumerate() {
                let j = i + (ufuk * fps).round() as usize;
                let Some(Some((gx, gy, _, _))) = gercek.get(j) else { continue };
                let tahminler = [
                    Some((cx, cy)),
                    iz.tahmin(t + ufuk),
                    iz.kisa_tahmin(ufuk).map(|(x, y, _, _)| (x, y)),
                ];
                for (k, tah) in tahminler.iter().enumerate() {
                    if let Some(p) = tah {
                        b[u][k].ekle(*p, (*gx, *gy), (w, h));
                    }
                }
            }
        }
    }
    let mut sonuc = serde_json::Map::new();
    for (u, ufuk) in ufuklar.iter().enumerate() {
        let mut m = serde_json::Map::new();
        for (k, y) in yontemler.iter().enumerate() {
            m.insert(y.to_string(), b[u][k].json());
        }
        sonuc.insert(format!("{ufuk:.1}_sn"), Value::Object(m));
        eprintln!(
            "{ufuk:.1} sn: hata ort durur {} / doğrusal {} / kalman {} px; kutu isabeti {} / {} / {}",
            b[u][0].json()["hata_ort_px"], b[u][1].json()["hata_ort_px"], b[u][2].json()["hata_ort_px"],
            b[u][0].json()["kutu_isabeti"], b[u][1].json()["kutu_isabeti"], b[u][2].json()["kutu_isabeti"],
        );
    }
    let cikti = json!({ "dizi_sayisi": diziler.len(), "ufuklar": sonuc });
    if let Some(y) = s.get("sonuc") {
        std::fs::write(y, serde_json::to_string_pretty(&cikti)?)?;
    }
    println!("{}", serde_json::to_string_pretty(&cikti)?);
    Ok(())
}
