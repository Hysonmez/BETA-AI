//! SPARK izleyici (spark/src/drone_spark-izci.*) ve Kalman (drone_spark-kestirim.*) karşılaştırma
//! verisi: Rust `Izci` ve `KalmanCV`'yi aynı girdilerle çalıştırıp her adımın girdisini ve çıktısını
//! rust/testdata/spark_izci.txt'ye yazar ({:.17e}: f64 değerleri bire bir geri okunur).
//! Ada tarafı: spark/sinama/sinama_izci.adb (bit bit eşitlik bekler).
//!
//! Biçim (boşlukla ayrılmış sayılar):
//!   IZCI <senaryo sayısı>
//!   her senaryo: <tür: 0 eski, 1 önerilen> <kayıp sınırı> <adım sayısı>
//!     her adım: <t> <n> ; n × (x1 y1 x2 y2 skor)
//!       güncellemeden önce: <eslesen_var 0/1> <beklenen_kutu: 0 | 1 x y w h>
//!       güncelleme:         <seçilen: 0 | 1 x1 y1 x2 y2 skor> <izliyor 0/1> <kayıp>
//!       sonra:              4 × <kisa_tahmin(0.4, 0.8, 1.0, 1.5): 0 | 1 x y w h>
//!   KALMAN <vaka sayısı>
//!     her vaka: <ivme_std> <olcum_std> <ölçüm sayısı n>
//!       baslat: <t> <x> <y> ; n × güncelle: <t> <x> <y>
//!       her birinin ardından: 4 × <tahmin x y> (0.4, 0.8, 1.0, 1.5) <vx> <vy>

use std::fmt::Write as _;
use std::path::PathBuf;

use cekirdek::izci::{Izci, IzciAyar};
use cekirdek::kestirim::KalmanCV;
use cekirdek::Tespit;
use serde_json::Value;

const UFUKLAR: [f64; 4] = [0.4, 0.8, 1.0, 1.5];

fn veri(ad: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(ad)
}

/// Deterministik xorshift64 → [0, 1).
struct Rastgele(u64);

impl Rastgele {
    fn r(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn kutu(cx: f64, cy: f64, w: f64, h: f64, skor: f32) -> Tespit {
    Tespit { skor, kutu: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0] }
}

fn secenek4(out: &mut String, v: Option<(f64, f64, f64, f64)>) {
    match v {
        None => out.push_str("0\n"),
        Some((a, b, c, d)) => writeln!(out, "1 {a:.17e} {b:.17e} {c:.17e} {d:.17e}").unwrap(),
    }
}

fn tespit_yaz(out: &mut String, t: &Tespit) {
    writeln!(
        out,
        "{:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
        t.kutu[0], t.kutu[1], t.kutu[2], t.kutu[3], t.skor as f64
    )
    .unwrap();
}

fn senaryo_yaz(out: &mut String, tur: u8, ayar: IzciAyar, adimlar: &[(f64, Vec<Tespit>)]) {
    writeln!(out, "{tur} {} {}", ayar.kayip_siniri, adimlar.len()).unwrap();
    let mut iz = Izci::ayarla(ayar);
    for (t, kutular) in adimlar {
        writeln!(out, "{t:.17e} {}", kutular.len()).unwrap();
        for k in kutular {
            tespit_yaz(out, k);
        }
        let eslesen = iz.eslesen_var(*t, kutular);
        writeln!(out, "{}", eslesen as u8).unwrap();
        secenek4(out, iz.beklenen_kutu(*t));
        match iz.guncelle(*t, kutular) {
            None => out.push_str("0\n"),
            Some(s) => {
                out.push_str("1 ");
                tespit_yaz(out, &s);
            }
        }
        writeln!(out, "{} {}", iz.izliyor(*t) as u8, iz.kayip()).unwrap();
        for u in UFUKLAR {
            secenek4(out, iz.kisa_tahmin(u));
        }
    }
}

/// Hareketli hedef: rastgele yürüyen hız, kayıplar (kısa ve uzun), zayıf tespitler, yanlış kutular
/// (bazıları hedefin yakınında), ara sıra sıçrama (yeniden yakalama), değişken kare aralığı.
fn rastgele_senaryo(r: &mut Rastgele) -> Vec<(f64, Vec<Tespit>)> {
    let fps = [10.0, 20.0, 25.0, 30.0][(r.r() * 4.0) as usize % 4];
    let adim = 120 + (r.r() * 120.0) as usize;
    let mut t = r.r() * 20.0;
    let (mut x, mut y) = (200.0 + 1500.0 * r.r(), 100.0 + 800.0 * r.r());
    let (mut vx, mut vy) = ((r.r() - 0.5) * 400.0, (r.r() - 0.5) * 300.0);
    let (mut w, mut h) = (6.0 + 60.0 * r.r(), 4.0 + 40.0 * r.r());
    let mut kayip_kalan = 0usize;
    let mut adimlar = Vec::with_capacity(adim);
    for _ in 0..adim {
        let mut dt = (1.0 / fps) * (0.7 + 0.6 * r.r());
        let s = r.r();
        if s < 0.01 {
            dt += 0.3 + 1.5 * r.r(); // kare atlama / duraklama
        } else if s < 0.015 {
            dt = 0.0; // aynı zaman damgası
        }
        t += dt;
        vx += (r.r() - 0.5) * 80.0;
        vy += (r.r() - 0.5) * 60.0;
        x += vx * dt;
        y += vy * dt;
        if !(0.0..=1920.0).contains(&x) {
            vx = -vx;
            x = x.clamp(0.0, 1920.0);
        }
        if !(0.0..=1080.0).contains(&y) {
            vy = -vy;
            y = y.clamp(0.0, 1080.0);
        }
        w = (w * (0.97 + 0.06 * r.r())).clamp(3.0, 120.0);
        h = (h * (0.97 + 0.06 * r.r())).clamp(3.0, 90.0);
        if r.r() < 0.004 {
            x = 1920.0 * r.r();
            y = 1080.0 * r.r();
        }
        if kayip_kalan == 0 && r.r() < 0.03 {
            kayip_kalan = 1 + (r.r() * 25.0) as usize;
        }
        let mut kutular = Vec::new();
        if kayip_kalan > 0 {
            kayip_kalan -= 1;
        } else if r.r() < 0.92 {
            let skor = if r.r() < 0.25 { 0.05 + 0.3 * r.r() } else { 0.3 + 0.7 * r.r() } as f32;
            let (jx, jy) = ((r.r() - 0.5) * 4.0, (r.r() - 0.5) * 4.0);
            kutular.push(kutu(x + jx, y + jy, w * (0.9 + 0.2 * r.r()), h * (0.9 + 0.2 * r.r()), skor));
        }
        let yanlis = if r.r() < 0.35 { 1 + (r.r() * 3.0) as usize } else { 0 };
        for _ in 0..yanlis {
            let (cx, cy) = if r.r() < 0.3 {
                (x + (r.r() - 0.5) * 300.0, y + (r.r() - 0.5) * 300.0)
            } else {
                (1920.0 * r.r(), 1080.0 * r.r())
            };
            let skor = match (r.r() * 10.0) as u32 {
                0 => 0.3, // eşik değerinin tam kendisi (f32 eşik karşılaştırması)
                1 => 0.1,
                _ => r.r(),
            } as f32;
            let k = kutu(cx, cy, 3.0 + 80.0 * r.r(), 3.0 + 60.0 * r.r(), skor);
            let yer = (r.r() * (kutular.len() + 1) as f64) as usize;
            kutular.insert(yer.min(kutular.len()), k);
        }
        adimlar.push((t, kutular));
    }
    adimlar
}

fn izci_json_adimlari() -> Vec<(f64, Vec<Tespit>)> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(veri("izci.json")).unwrap()).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let t = a["t"].as_f64().unwrap();
            let kutular = a["kutular"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| {
                    let b: Vec<f64> = x[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                    Tespit { skor: x[0].as_f64().unwrap() as f32, kutu: [b[0], b[1], b[2], b[3]] }
                })
                .collect();
            (t, kutular)
        })
        .collect()
}

fn kalman_tahmin_yaz(out: &mut String, k: &KalmanCV) {
    for u in UFUKLAR {
        let (x, y) = k.tahmin(u);
        write!(out, "{x:.17e} {y:.17e} ").unwrap();
    }
    let (vx, vy) = k.hiz();
    writeln!(out, "{vx:.17e} {vy:.17e}").unwrap();
}

#[test]
fn spark_izci_verisi_yaz() {
    let mut r = Rastgele(0x2545_F491_4F6C_DD1D);
    let mut out = String::new();

    // İzleyici: Python altın verisi (eski ve önerilen ayar) + rastgele senaryolar
    let mut senaryolar: Vec<(u8, IzciAyar, Vec<(f64, Vec<Tespit>)>)> = Vec::new();
    let altin = izci_json_adimlari();
    senaryolar.push((0, IzciAyar::eski(12), altin.clone()));
    senaryolar.push((1, IzciAyar::onerilen(), altin));
    for i in 0..12 {
        let (tur, ayar) = match i % 3 {
            0 => (0, IzciAyar::eski(12)),
            1 => (1, IzciAyar::onerilen()),
            _ => {
                if i % 2 == 0 {
                    (0, IzciAyar::eski(5))
                } else {
                    (1, IzciAyar::onerilen())
                }
            }
        };
        senaryolar.push((tur, ayar, rastgele_senaryo(&mut r)));
    }
    writeln!(out, "IZCI {}", senaryolar.len()).unwrap();
    for (tur, ayar, adimlar) in &senaryolar {
        senaryo_yaz(&mut out, *tur, *ayar, adimlar);
    }

    // Kalman: rastgele ölçüm dizileri (gürültü, sıçramalar, boşluklar, aynı ve geri giden zaman)
    let vaka = 40;
    writeln!(out, "KALMAN {vaka}").unwrap();
    for v in 0..vaka {
        let (ivme, olcum) = [(400.0, 2.0), (100.0, 0.5), (1000.0, 10.0), (4000.0, 1.0), (50.0, 30.0)][v % 5];
        let n = 50 + (r.r() * 150.0) as usize;
        writeln!(out, "{ivme:.17e} {olcum:.17e} {n}").unwrap();
        let mut t = r.r() * 100.0;
        let (mut x, mut y) = (1920.0 * r.r(), 1080.0 * r.r());
        let (mut vx, mut vy) = ((r.r() - 0.5) * 600.0, (r.r() - 0.5) * 400.0);
        let mut k = KalmanCV::baslat(t, (x, y), ivme, olcum);
        writeln!(out, "{t:.17e} {x:.17e} {y:.17e}").unwrap();
        kalman_tahmin_yaz(&mut out, &k);
        for _ in 0..n {
            let s = r.r();
            let dt = if s < 0.02 {
                0.0
            } else if s < 0.03 {
                -0.01 * r.r() // geri giden zaman (Rust: ilerletmez, t'yi geri alır)
            } else if s < 0.06 {
                0.2 + 3.0 * r.r()
            } else {
                (1.0 / 30.0) * (0.5 + r.r())
            };
            t = (t + dt).max(0.0);
            vx += (r.r() - 0.5) * 100.0;
            vy += (r.r() - 0.5) * 100.0;
            x += vx * dt.max(0.0);
            y += vy * dt.max(0.0);
            let (mut zx, mut zy) = (x + (r.r() - 0.5) * 2.0 * olcum, y + (r.r() - 0.5) * 2.0 * olcum);
            if r.r() < 0.03 {
                zx += (r.r() - 0.5) * 800.0; // yanlış kutu sıçraması
                zy += (r.r() - 0.5) * 800.0;
            }
            k.guncelle(t, (zx, zy));
            writeln!(out, "{t:.17e} {zx:.17e} {zy:.17e}").unwrap();
            kalman_tahmin_yaz(&mut out, &k);
        }
    }
    std::fs::write(veri("spark_izci.txt"), out).unwrap();
}
