//! Python ile birebir aynı sonuç testleri. Referans veriler `araclar/rust_altin.py` ile üretilir
//! (`rust/testdata/`).

use std::path::PathBuf;

use cekirdek::{cozme, izci::Izci, metrik, on_isleme, Tespit};
use serde_json::Value;

fn veri(ad: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(ad)
}

fn f32_oku(ad: &str) -> Vec<f32> {
    let b = std::fs::read(veri(ad)).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn json(ad: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(veri(ad)).unwrap()).unwrap()
}

/// 9 çıkışın uzunlukları (640 giriş): kutu 4·n², güven n², sınıf n² — n = 80, 40, 20
fn bol(v: &[f32]) -> Vec<&[f32]> {
    let mut parcalar = Vec::new();
    let mut i = 0;
    for n in [80usize, 40, 20] {
        for k in [4 * n * n, n * n, n * n] {
            parcalar.push(&v[i..i + k]);
            i += k;
        }
    }
    assert_eq!(i, v.len());
    parcalar
}

fn kutular_ayni(rust: &[Tespit], py: &Value, ad: &str) {
    let py = py.as_array().unwrap();
    assert_eq!(rust.len(), py.len(), "{ad}: kutu sayısı farklı");
    for (r, p) in rust.iter().zip(py) {
        let ps = p["skor"].as_f64().unwrap();
        assert!((r.skor as f64 - ps).abs() < 1e-5, "{ad}: skor {} / {}", r.skor, ps);
        for (a, b) in r.kutu.iter().zip(p["kutu"].as_array().unwrap()) {
            let b = b.as_f64().unwrap();
            assert!((a - b).abs() < 1e-3, "{ad}: kutu {a} / {b}");
        }
    }
}

#[test]
fn cozme_python_ile_ayni() {
    let ref_ = json("cozme.json");
    for (i, g) in ref_.as_array().unwrap().iter().enumerate() {
        let c = f32_oku(&format!("cikis_{i}.bin"));
        let parca = bol(&c);
        let oran = g["oran"].as_f64().unwrap();
        let r = cozme::coz(&parca, 640, 0.3, 0.65, oran);
        kutular_ayni(&r, &g["esik_0_3"], &format!("görüntü {i} eşik 0,3"));
        let r = cozme::coz(&parca, 640, 0.001, 0.65, oran);
        let r: Vec<Tespit> = r.into_iter().take(50).collect();
        kutular_ayni(&r, &g["esik_0_001_ilk50"], &format!("görüntü {i} eşik 0,001"));
    }
}

#[test]
fn on_isleme_python_ile_yakin() {
    for i in 0..3 {
        let img = image::open(veri(&format!("goruntu_{i}.jpg"))).unwrap().to_rgb8();
        let (en, boy) = (img.width() as usize, img.height() as usize);
        let h = on_isleme::hazirla(&on_isleme::Goruntu { veri: img.as_raw(), en, boy, rgb: true }, 640);
        let py = f32_oku(&format!("giris_{i}.bin"));
        assert_eq!(h.chw.len(), py.len());
        let farklar: Vec<f32> = h.chw.iter().zip(&py).map(|(a, b)| (a - b).abs()).collect();
        let ort = farklar.iter().sum::<f32>() / farklar.len() as f32;
        let buyuk = farklar.iter().filter(|&&d| d > 3.0).count() as f32 / farklar.len() as f32;
        let en_buyuk = farklar.iter().cloned().fold(0.0f32, f32::max);
        println!("görüntü {i}: ortalama fark {ort:.3}, >3 olan %{:.3}, en büyük {en_buyuk}", 100.0 * buyuk);
        // JPEG çözücü (libjpeg-turbo / zune-jpeg) ve OpenCV sabit nokta farkı: küçük olmalı
        assert!(ort < 1.0, "ortalama fark büyük: {ort}");
        assert!(buyuk < 0.01, "3'ten büyük fark oranı yüksek: {buyuk}");
    }
}

#[test]
fn izci_python_ile_ayni() {
    let adimlar = json("izci.json");
    let mut iz = Izci::default();
    let mut en_buyuk_fark = 0.0f64;
    for (k, a) in adimlar.as_array().unwrap().iter().enumerate() {
        let t = a["t"].as_f64().unwrap();
        let kutular: Vec<Tespit> = a["kutular"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| {
                let b: Vec<f64> = x[1].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
                Tespit { skor: x[0].as_f64().unwrap() as f32, kutu: [b[0], b[1], b[2], b[3]] }
            })
            .collect();
        let sec = iz.guncelle(t, &kutular);
        match (&sec, a["secilen"].is_null()) {
            (None, true) => {}
            (Some(s), false) => {
                let b = a["secilen"][1].as_array().unwrap();
                for (x, y) in s.kutu.iter().zip(b) {
                    en_buyuk_fark = en_buyuk_fark.max((x - y.as_f64().unwrap()).abs());
                }
            }
            _ => panic!("adım {k}: seçim farklı (rust {:?}, python {})", sec, a["secilen"]),
        }
        let py_iz = a["iz"].as_array().unwrap();
        let r_iz = iz.iz(1.5);
        assert_eq!(r_iz.len(), py_iz.len(), "adım {k}: iz uzunluğu");
        for (p, q) in r_iz.iter().zip(py_iz) {
            en_buyuk_fark = en_buyuk_fark.max((p.0 - q[0].as_f64().unwrap()).abs());
            en_buyuk_fark = en_buyuk_fark.max((p.1 - q[1].as_f64().unwrap()).abs());
        }
        let py_r = a["rotalar"].as_array().unwrap();
        let r_r = iz.rotalar(1.2, 0.05);
        assert_eq!(r_r.len(), py_r.len(), "adım {k}: kol sayısı");
        for (kol, pk) in r_r.iter().zip(py_r) {
            assert!((kol.agirlik - pk[1].as_f64().unwrap()).abs() < 1e-12);
            let pn = pk[0].as_array().unwrap();
            assert_eq!(kol.noktalar.len(), pn.len(), "adım {k}: kol uzunluğu");
            for (p, q) in kol.noktalar.iter().zip(pn) {
                en_buyuk_fark = en_buyuk_fark.max((p.0 - q[0].as_f64().unwrap()).abs());
                en_buyuk_fark = en_buyuk_fark.max((p.1 - q[1].as_f64().unwrap()).abs());
            }
        }
    }
    println!("izleyici en büyük fark: {en_buyuk_fark:e} piksel");
    assert!(en_buyuk_fark < 1e-6, "izleyici Python'dan sapıyor: {en_buyuk_fark}");
}

#[test]
fn map50_pycocotools_ile_ayni() {
    let gt = json("map_gt.json");
    let r = json("map.json");
    let gercek: Vec<metrik::GercekKutu> = gt["annotations"]
        .as_array()
        .unwrap()
        .iter()
        .map(|a| {
            let b: Vec<f64> = a["bbox"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            metrik::GercekKutu {
                goruntu: a["image_id"].as_i64().unwrap(),
                kutu: [b[0], b[1], b[2], b[3]],
                kalabalik: a.get("iscrowd").and_then(|v| v.as_i64()).unwrap_or(0) == 1,
            }
        })
        .collect();
    let tahmin: Vec<metrik::TahminKutu> = r["tespitler"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            let b: Vec<f64> = d["bbox"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            metrik::TahminKutu {
                goruntu: d["image_id"].as_i64().unwrap(),
                skor: d["score"].as_f64().unwrap(),
                kutu: [b[0], b[1], b[2], b[3]],
            }
        })
        .collect();
    let ap = metrik::ortalama_kesinlik(&gercek, &tahmin, 0.5);
    let py = r["mAP50"].as_f64().unwrap();
    println!("mAP@0.5 rust {ap:.6} / pycocotools {py:.6}");
    assert!((ap - py).abs() < 1e-9);
}

#[test]
fn hizli_on_isleme_basit_ile_ayni() {
    // Tam sayılı + çok çekirdekli sürüm (25.11.2026) eski f32 sürümle en fazla ±1 farklı olmalı; süreyi de yazar.
    for i in 0..3 {
        let img = image::open(veri(&format!("goruntu_{i}.jpg"))).unwrap().to_rgb8();
        let (en, boy) = (img.width() as usize, img.height() as usize);
        let g = on_isleme::Goruntu { veri: img.as_raw(), en, boy, rgb: true };
        let t = std::time::Instant::now();
        let a = on_isleme::hazirla_basit(&g, 640);
        let t1 = t.elapsed();
        let t = std::time::Instant::now();
        let b = on_isleme::hazirla(&g, 640);
        let t2 = t.elapsed();
        assert_eq!(a.oran, b.oran);
        let en_buyuk = a.chw.iter().zip(&b.chw).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let farkli = a.chw.iter().zip(&b.chw).filter(|(x, y)| x != y).count();
        println!("görüntü {i} ({en}x{boy}): basit {t1:?}, hızlı {t2:?}; en büyük fark {en_buyuk}, farklı {farkli}");
        assert!(en_buyuk <= 1.0, "fark büyük: {en_buyuk}");
    }
}

/// SPARK sürümüyle (spark/) karşılaştırma verisi: rastgele NMS durumları ve IoU çiftleri, Rust sonuçlarıyla.
/// `spark/sinama` bu dosyayı okuyup kanıtlanmış SPARK işlevleriyle aynı sonucu bulduğunu denetler.
#[test]
fn spark_karsilastirma_verisi_yaz() {
    use std::fmt::Write as _;
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut kutu = |r: &mut dyn FnMut() -> f64, cx: f64, cy: f64| -> [f64; 4] {
        let (w, h) = (2.0 + 80.0 * r(), 2.0 + 60.0 * r());
        let (x, y) = (cx + 40.0 * (r() - 0.5), cy + 40.0 * (r() - 0.5));
        [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]
    };
    let mut out = String::new();
    let vaka = 200;
    writeln!(out, "{vaka}").unwrap();
    for v in 0..vaka {
        let n = 1 + (r() * 40.0) as usize;
        let esik = [0.3, 0.5, 0.65, 0.9][v % 4];
        let merkezler: Vec<(f64, f64)> = (0..1 + (r() * 4.0) as usize).map(|_| (1920.0 * r(), 1080.0 * r())).collect();
        let mut d: Vec<Tespit> = (0..n)
            .map(|_| {
                let (cx, cy) = merkezler[(r() * merkezler.len() as f64) as usize % merkezler.len()];
                Tespit { skor: r() as f32, kutu: kutu(&mut r, cx, cy) }
            })
            .collect();
        d.sort_by(|a, b| b.skor.partial_cmp(&a.skor).unwrap_or(std::cmp::Ordering::Equal));
        let kalan = cozme::nms(d.clone(), esik);
        writeln!(out, "{n} {esik:.17e}").unwrap();
        for t in &d {
            writeln!(out, "{:.17e} {:.17e} {:.17e} {:.17e} {:.17e}", t.kutu[0], t.kutu[1], t.kutu[2], t.kutu[3], t.skor as f64).unwrap();
        }
        let bayrak: Vec<&str> = d.iter().map(|t| if kalan.iter().any(|k| k.kutu == t.kutu) { "1" } else { "0" }).collect();
        writeln!(out, "{}", bayrak.join(" ")).unwrap();
    }
    let cift = 1000;
    writeln!(out, "{cift}").unwrap();
    for i in 0..cift {
        let a = kutu(&mut r, 500.0, 500.0);
        let b = match i % 10 {
            0 => a,                                           // aynı kutu
            1 => [a[0] + 1000.0, a[1], a[2] + 1000.0, a[3]],  // ayrık
            2 => [a[0], a[1], a[0], a[3]],                    // sıfır alanlı
            _ => kutu(&mut r, 500.0, 500.0),
        };
        let v = cozme::iou(&a, &b);
        writeln!(out, "{:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
                 a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], v).unwrap();
    }
    std::fs::write(veri("spark_karsilastirma.txt"), out).unwrap();
}
