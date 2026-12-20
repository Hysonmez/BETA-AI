//! Drone tespiti uygulaması (tamamı Rust).
//!
//! Komutlar:
//!   drone degerlendir --json <ann.json> --resimler <klasör> (--model <onnx> | --artifacts <klasör>)
//!                     [--sonuc sonuc.json] [--esik 0.001] [--sinir N] [--boyut 640]
//!       COCO biçimli test setinde mAP@0.5, FPS ve gecikmeyi ölçer, jürinin beklediği sonuc.json'u yazar.
//!   drone takip --klasor <Anti-UAV test> ...   işaretli videolarda izleme kiplerini karşılaştırır
//!   drone video --girdi <video> --cikti <mp4>  kutu/iz/rota çizilmiş video (iki kip: yan yana)
//!   drone canli --artifacts <klasör> [--kaynak pocket|telefon] [--cihaz /dev/video2] [--port 18765]
//!               [--yayin HOST:PORT] [--bit-hizi 2500000] [--kare N] [--sonuc canli_ozet.json]
//!       kartta canlı kamera + TIDL + takip + çok ufuklu rota isabeti; isteğe bağlı Mac'e H.264 yayın
//!
//! Arka uç: `--model` saf Rust CPU (tract, geliştirme), `--artifacts` kartın C7x/MMA hızlandırıcısı (TIDL).

#[cfg(feature = "canli")]
mod canli;
mod cikarim;
mod cizim;
#[cfg(feature = "canli")]
mod gst;
#[cfg(feature = "tract")]
mod ikinci_asama;
#[cfg(feature = "canli")]
mod jpeg;
mod rota;
mod sigorta;
mod takip;
mod video;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use cekirdek::{cozme, metrik, on_isleme};
use cikarim::Cikarici;
use serde_json::{json, Value};

struct Ayar {
    komut: String,
    secenek: HashMap<String, String>,
}

fn ayar_oku() -> Result<Ayar> {
    let mut a = std::env::args().skip(1);
    let komut = a.next().unwrap_or_default();
    let mut secenek = HashMap::new();
    while let Some(k) = a.next() {
        let Some(ad) = k.strip_prefix("--") else { bail!("beklenmeyen argüman: {k}") };
        let v = a.next().with_context(|| format!("--{ad} için değer yok"))?;
        secenek.insert(ad.to_string(), v);
    }
    Ok(Ayar { komut, secenek })
}

pub(crate) fn cikarici_ac(s: &HashMap<String, String>, boyut: usize) -> Result<Box<dyn Cikarici>> {
    if let Some(_a) = s.get("artifacts") {
        #[cfg(feature = "tidl")]
        return Ok(Box::new(cikarim::tidl::TidlCikarici::yukle(Path::new(_a), boyut)?));
        #[cfg(not(feature = "tidl"))]
        bail!("bu derleme TIDL desteği olmadan yapıldı (--features tidl)");
    }
    if let Some(_m) = s.get("model") {
        #[cfg(feature = "tract")]
        return Ok(Box::new(cikarim::tract_::TractCikarici::yukle(_m, boyut)?));
        #[cfg(not(feature = "tract"))]
        bail!("bu derleme ONNX/tract desteği olmadan yapıldı (--features tract)");
    }
    bail!("--model <onnx> ya da --artifacts <klasör> gerekli")
}

type TestSeti = (Vec<(i64, PathBuf)>, Vec<metrik::GercekKutu>);

/// Jürinin nesne tespiti biçimi: kök/goruntuler/*.jpg|png, kök/etiketler/<ad>.txt (YOLO: sınıf xc yc w h,
/// 0–1 arası), kök/siniflar.txt. Etiket dosyası yoksa ya da boşsa görüntüde nesne yok sayılır.
/// Kimlikler dosya adı sırasıyla 1'den başlar. Yalnız 0 numaralı sınıf (drone) değerlendirilir.
fn yolo_test_seti_oku(kok: &Path) -> Result<TestSeti> {
    if let Ok(t) = std::fs::read_to_string(kok.join("siniflar.txt")) {
        if let Some(ilk) = t.lines().map(str::trim).find(|l| !l.is_empty()) {
            if !ilk.eq_ignore_ascii_case("drone") {
                eprintln!("UYARI: siniflar.txt ilk sınıf 'drone' değil: {ilk}");
            }
        }
    }
    let klasor = kok.join("goruntuler");
    let mut yollar: Vec<PathBuf> = std::fs::read_dir(&klasor)
        .with_context(|| format!("{} okunamadı", klasor.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "jpg" | "jpeg" | "png"))
        })
        .collect();
    yollar.sort();
    let mut goruntuler = Vec::new();
    let mut gercek = Vec::new();
    for (i, yol) in yollar.into_iter().enumerate() {
        let id = i as i64 + 1;
        let etiket = kok.join("etiketler").join(yol.with_extension("txt").file_name().unwrap());
        if let Ok(metin) = std::fs::read_to_string(&etiket) {
            let (en, boy) = image::image_dimensions(&yol).with_context(|| format!("{} açılamadı", yol.display()))?;
            let (en, boy) = (en as f64, boy as f64);
            for satir in metin.lines() {
                let p: Vec<f64> = satir.split_whitespace().filter_map(|v| v.parse().ok()).collect();
                if p.len() < 5 || p[0] as i64 != 0 {
                    continue;
                }
                let (xc, yc, w, h) = (p[1], p[2], p[3], p[4]);
                gercek.push(metrik::GercekKutu {
                    goruntu: id,
                    kutu: [(xc - w / 2.0) * en, (yc - h / 2.0) * boy, w * en, h * boy],
                    kalabalik: false,
                });
            }
        }
        goruntuler.push((id, yol));
    }
    Ok((goruntuler, gercek))
}

/// COCO json + resim klasörü (geliştirme ölçümleri için).
fn coco_oku(json_yolu: &Path, resimler: &Path) -> Result<TestSeti> {
    let ann: Value = serde_json::from_str(&std::fs::read_to_string(json_yolu)?)?;
    let goruntuler = ann["images"]
        .as_array()
        .context("images yok")?
        .iter()
        .map(|g| (g["id"].as_i64().unwrap(), resimler.join(g["file_name"].as_str().unwrap())))
        .collect();
    let gercek = ann["annotations"]
        .as_array()
        .context("annotations yok")?
        .iter()
        .map(|a| {
            let b: Vec<f64> = a["bbox"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            metrik::GercekKutu {
                goruntu: a["image_id"].as_i64().unwrap(),
                kutu: [b[0], b[1], b[2], b[3]],
                kalabalik: a.get("iscrowd").and_then(Value::as_i64).unwrap_or(0) == 1,
            }
        })
        .collect();
    Ok((goruntuler, gercek))
}

fn yuzdelik(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
    v[i]
}

fn degerlendir(s: &HashMap<String, String>) -> Result<()> {
    let boyut: usize = s.get("boyut").map(|v| v.parse()).transpose()?.unwrap_or(640);
    let esik: f32 = s.get("esik").map(|v| v.parse()).transpose()?.unwrap_or(0.001);
    let sinir: usize = s.get("sinir").map(|v| v.parse()).transpose()?.unwrap_or(usize::MAX);
    let sonuc_yolu = PathBuf::from(s.get("sonuc").map(String::as_str).unwrap_or("sonuc.json"));
    // Bekçi: bu kadar saniye ilerleme olmazsa (model yükleme dahil) çık; 0 = kapalı.
    let bekci_sn: f64 = s.get("bekci-sn").map(|v| v.parse()).transpose()?.unwrap_or(120.0);
    // Yalnız sınama için: DRONE_TAKILMA_DENEMESI=<sn> ikinci görüntüde bu kadar bekler (takılan çıkarım taklidi).
    let takilma: Option<f64> = std::env::var("DRONE_TAKILMA_DENEMESI").ok().and_then(|v| v.parse().ok());

    // Test seti: jürinin YOLO biçimi (--test-seti) ya da COCO json (--json + --resimler).
    let (mut goruntuler, mut gercek) = if let Some(k) = s.get("test-seti") {
        yolo_test_seti_oku(Path::new(k))?
    } else {
        coco_oku(
            Path::new(s.get("json").context("--test-seti ya da --json gerekli")?),
            Path::new(s.get("resimler").context("--resimler gerekli")?),
        )?
    };
    goruntuler.truncate(sinir);
    let secili: std::collections::HashSet<i64> = goruntuler.iter().map(|(id, _)| *id).collect();
    gercek.retain(|g| secili.contains(&g.goruntu));
    eprintln!("{} görüntü, {} kutu", goruntuler.len(), gercek.len());

    let bekci = sigorta::Bekci::baslat(bekci_sn, "değerlendirme");
    let mut model = cikarici_ac(s, boyut)?;
    bekci.dokun();
    eprintln!("arka uç: {}", model.ad());
    // ADAY (29.11.2026): --ikinci <siniflayici.onnx> [--ikinci-us 1.0] — kuş/arka plan süzgeci, ana işlemcide.
    #[cfg(feature = "tract")]
    let mut ikinci = match s.get("ikinci") {
        Some(y) => Some(ikinci_asama::IkinciAsama::yukle(y, s.get("ikinci-us").map(|v| v.parse()).transpose()?.unwrap_or(1.0),
                                                         s.get("ikinci-alt").map(|v| v.parse()).transpose()?.unwrap_or(0.3))?),
        None => None,
    };
    let mut tahmin: Vec<metrik::TahminKutu> = Vec::new();
    let (mut t_jpeg, duvar0) = (Vec::new(), Instant::now()); // JPEG çözme ve döngü duvar süresi (yalnız günlüğe)
    let (mut t_on, mut t_cik, mut t_coz, mut t_top) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, (id, dosya)) in goruntuler.iter().enumerate() {
        let id = *id;
        if sigorta::durdurulsun() {
            drop(model); // hızlandırıcıyı serbest bırak (TIDLRT_delete)
            bail!("sinyalle durduruldu: {i}/{} görüntü işlendi, sonuç dosyası yazılmadı", goruntuler.len());
        }
        bekci.dokun();
        if let (Some(sn), 1) = (takilma, i) {
            std::thread::sleep(std::time::Duration::from_secs_f64(sn));
        }
        let j0 = Instant::now();
        let img = image::open(dosya).with_context(|| format!("{} açılamadı", dosya.display()))?.to_rgb8();
        if i > 0 {
            t_jpeg.push(j0.elapsed().as_secs_f64() * 1e3);
        }
        let (en, boy) = (img.width() as usize, img.height() as usize);
        let b0 = Instant::now();
        let h = on_isleme::hazirla(&on_isleme::Goruntu { veri: img.as_raw(), en, boy, rgb: true }, boyut);
        let b1 = Instant::now();
        let cik = model.calistir(&h.chw)?;
        let b2 = Instant::now();
        let parca: Vec<&[f32]> = cik.iter().map(Vec::as_slice).collect();
        #[allow(unused_mut)]
        let mut tes = cozme::coz(&parca, boyut, esik, 0.65, h.oran);
        #[cfg(feature = "tract")]
        if let Some(ia) = ikinci.as_mut() {
            ia.yeniden(img.as_raw(), en, boy, &mut tes)?;
        }
        let b3 = Instant::now();
        if i > 0 {
            // ilk kare ısınma (önbellek, ilk çağrı ayırmaları): süre istatistiğine katma
            t_on.push((b1 - b0).as_secs_f64() * 1e3);
            t_cik.push((b2 - b1).as_secs_f64() * 1e3);
            t_coz.push((b3 - b2).as_secs_f64() * 1e3);
            t_top.push((b3 - b0).as_secs_f64() * 1e3);
        }
        for t in tes {
            let [x1, y1, x2, y2] = t.kutu;
            tahmin.push(metrik::TahminKutu { goruntu: id, skor: t.skor as f64, kutu: [x1, y1, x2 - x1, y2 - y1] });
        }
        if (i + 1) % 200 == 0 {
            eprintln!("{}/{} görüntü", i + 1, goruntuler.len());
        }
    }
    let ap50 = metrik::ortalama_kesinlik(&gercek, &tahmin, 0.5);
    // İsteğe bağlı döküm (yalnız geliştirme; jüri yolu kullanmaz): güven aralığı (bootstrap) için görüntü başına
    // tahmin ve gerçek kutular. DRONE_TAHMIN_DOKUM=<dosya.json> verilirse yazılır.
    if let Ok(yol) = std::env::var("DRONE_TAHMIN_DOKUM") {
        let adlar: Vec<String> = goruntuler.iter().map(|(_, d)| d.file_name().map(|a| a.to_string_lossy().into_owned()).unwrap_or_default()).collect();
        let t: Vec<_> = tahmin.iter().map(|t| serde_json::json!([t.goruntu, t.skor, t.kutu])).collect();
        let g: Vec<_> = gercek.iter().map(|g| serde_json::json!([g.goruntu, g.kutu, g.kalabalik])).collect();
        let idler: Vec<i64> = goruntuler.iter().map(|(i, _)| *i).collect();
        std::fs::write(&yol, serde_json::to_string(&serde_json::json!({"ap50": ap50, "idler": idler, "adlar": adlar, "tahmin": t, "gercek": g}))?)?;
    }
    // Görüntü başına alarm oranı (yanlış alarm ölçümü için: drone'suz set, ör. kuş videoları; 30.11.2026).
    {
        let mut en_yuksek: HashMap<i64, f64> = HashMap::new();
        for t in &tahmin {
            let e = en_yuksek.entry(t.goruntu).or_insert(0.0);
            *e = e.max(t.skor);
        }
        let n = goruntuler.len().max(1) as f64;
        let say = |e: f64| en_yuksek.values().filter(|&&v| v >= e).count();
        eprintln!("jpeg çözme ort. {:.2} ms; döngü duvar {:.1} kare/sn", t_jpeg.iter().sum::<f64>() / t_jpeg.len().max(1) as f64,
                  goruntuler.len() as f64 / duvar0.elapsed().as_secs_f64());
        eprintln!("alarm: {} görüntü, skor≥0,3 {} (%{:.1}), skor≥0,5 {} (%{:.1})", goruntuler.len(),
                  say(0.3), 100.0 * say(0.3) as f64 / n, say(0.5), 100.0 * say(0.5) as f64 / n);
    }
    #[cfg(feature = "tract")]
    if let Some(ia) = ikinci.as_ref() {
        let n = ia.sure_ms.len().max(1) as f64;
        eprintln!("ikinci aşama: {} aday, kare başına ort. {:.2} ms (kırpma toplam {:.0} ms)", ia.aday,
                  ia.sure_ms.iter().sum::<f64>() / n, ia.kirp_ms);
    }
    // Arka uç adı metin olduğu için sonuç dosyasına yazılmaz (jüri ek_metrikler'de yalnız sayı kabul eder).
    let sonuc = sonuc_olustur(ap50, &t_on, &t_cik, &t_coz, &t_top, goruntuler.len(), esik);
    if let Some(d) = sonuc_yolu.parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d)?;
        }
    }
    std::fs::write(&sonuc_yolu, serde_json::to_string_pretty(&sonuc)?)?;
    println!("{}", serde_json::to_string_pretty(&sonuc)?);
    Ok(())
}

/// Jürinin `sonuc.json` biçimi (repos/challenge-01/olcum/calistir.py `sonucu_dogrula`):
/// metrik_adi metin, metrik_degeri ve isteğe bağlı alanlar sonlu sayı, ek_metrikler ad → SAYI.
/// Sonlu olmayan değer (NaN, sonsuz) jüride geçersiz sayılır; 0'a çevrilir.
fn sonuc_olustur(
    ap50: f64,
    t_on: &[f64],
    t_cik: &[f64],
    t_coz: &[f64],
    t_top: &[f64],
    ornek: usize,
    esik: f32,
) -> Value {
    let sonlu = |x: f64| if x.is_finite() { x } else { 0.0 };
    let yuvarla = |x: f64, k: f64| (sonlu(x) * k).round() / k;
    let ort = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let gecikme = ort(t_top);
    json!({
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": yuvarla(ap50, 1e4),
        "fps": if gecikme > 0.0 { yuvarla(1000.0 / gecikme, 10.0) } else { 0.0 },
        "gecikme_ort_ms": yuvarla(gecikme, 100.0),
        "gecikme_p95_ms": yuvarla(yuzdelik(&mut t_top.to_vec(), 95.0), 100.0),
        "ornek_sayisi": ornek,
        "ek_metrikler": {
            "on_isleme_ort_ms": yuvarla(ort(t_on), 100.0),
            "cikarim_ort_ms": yuvarla(ort(t_cik), 100.0),
            "cozme_nms_ort_ms": yuvarla(ort(t_coz), 1000.0),
            "guven_esigi": yuvarla(esik as f64, 1e4),
        }
    })
}

/// Jürinin `sonucu_dogrula` kuralları: metrik_adi boş olmayan metin; metrik_degeri sonlu sayı (bool değil);
/// fps / gecikme_ort_ms / gecikme_p95_ms / ornek_sayisi yok ya da sonlu sayı; ek_metrikler ad → sonlu sayı.
fn sonuc_gecerli(d: &Value) -> Result<()> {
    let sayi = |v: &Value| v.as_f64().is_some_and(f64::is_finite);
    let o = d.as_object().context("sonuç bir JSON nesnesi değil")?;
    if !o.get("metrik_adi").and_then(Value::as_str).is_some_and(|m| !m.trim().is_empty()) {
        bail!("metrik_adi boş ya da metin değil");
    }
    if !o.get("metrik_degeri").is_some_and(sayi) {
        bail!("metrik_degeri sonlu bir sayı değil");
    }
    for alan in ["fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi"] {
        if let Some(v) = o.get(alan) {
            if !v.is_null() && !sayi(v) {
                bail!("{alan} sayı değil: {v}");
            }
        }
    }
    if let Some(ek) = o.get("ek_metrikler") {
        let ek = ek.as_object().context("ek_metrikler nesne değil")?;
        for (ad, v) in ek {
            if !sayi(v) {
                bail!("ek_metrikler.{ad} sayı değil: {v}");
            }
        }
    }
    Ok(())
}

/// `drone sonuc-dogrula --dosya sonuc.json --kademe N`: degerlendir.sh'nin Python'suz denetimi. Geçerliyse
/// ek_metrikler.kademe ekleyip dosyayı yeniden yazar (çıkış 0), değilse nedenini yazar (çıkış 1).
fn sonuc_dogrula(s: &HashMap<String, String>) -> Result<()> {
    let yol = s.get("dosya").context("--dosya gerekli")?;
    let kademe: i64 = s.get("kademe").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let metin = std::fs::read_to_string(yol).with_context(|| format!("{yol} okunamadı"))?;
    let mut d: Value = serde_json::from_str(&metin).with_context(|| format!("{yol} geçerli JSON değil"))?;
    if let Err(e) = sonuc_gecerli(&d) {
        eprintln!("geçersiz sonuç: {e}");
        std::process::exit(1);
    }
    let ek = d.as_object_mut().unwrap().entry("ek_metrikler").or_insert_with(|| json!({}));
    ek["kademe"] = json!(kademe);
    std::fs::write(yol, serde_json::to_string_pretty(&d)?)?;
    Ok(())
}

fn main() -> Result<()> {
    sigorta::sinyalleri_yakala();
    let a = ayar_oku()?;
    match a.komut.as_str() {
        "degerlendir" => degerlendir(&a.secenek),
        "sonuc-dogrula" => sonuc_dogrula(&a.secenek),
        "takip" => takip::takip(&a.secenek),
        "video" => takip::video(&a.secenek),
        "rota" => rota::rota(&a.secenek),
        #[cfg(feature = "canli")]
        "canli" => canli::canli(&a.secenek),
        _ => {
            eprintln!("kullanım:\n  drone degerlendir (--test-seti <YOLO klasörü> | --json <ann.json> --resimler <klasör>) (--model <onnx> | --artifacts <klasör>) [--sonuc sonuc.json] [--bekci-sn 120]\n  drone sonuc-dogrula --dosya sonuc.json --kademe N\n  drone takip --klasor <Anti-UAV test> (--model|--artifacts) [--her 5] [--kare 400] [--is 4] [--kipler ham,eski,yeni,eski+kirp,yeni+kirp]\n  drone video --girdi <video> --cikti <mp4> (--model|--artifacts) [--kipler eski,yeni+kirp] [--sinir N]\n  drone rota --klasor <Anti-UAV test> [--ufuk 0.2,0.4,0.8,1.2] [--sonuc rota.json]");
            std::process::exit(2);
        }
    }
}

#[allow(dead_code)]
fn _yol_kullan(_: &Path) {}

#[cfg(test)]
mod testler {
    use super::*;

    /// Jürinin `sayi_mi` denetiminin karşılığı: bool değil, sonlu sayı.
    fn sayi_mi(v: &Value) -> bool {
        v.as_f64().is_some_and(f64::is_finite)
    }

    fn jurinin_gozuyle(s: &Value) {
        assert!(s["metrik_adi"].as_str().is_some_and(|m| !m.trim().is_empty()));
        assert!(sayi_mi(&s["metrik_degeri"]));
        for alan in ["fps", "gecikme_ort_ms", "gecikme_p95_ms", "ornek_sayisi"] {
            assert!(s[alan].is_null() || sayi_mi(&s[alan]), "{alan} sayı değil");
        }
        for (ad, deger) in s["ek_metrikler"].as_object().expect("ek_metrikler nesne olmalı") {
            assert!(sayi_mi(deger), "ek_metrikler.{ad} sayı değil: {deger}");
        }
    }

    #[test]
    fn sonuc_jurinin_bicimine_uyar() {
        let s = sonuc_olustur(0.8842, &[1.0, 2.0], &[10.0, 12.0], &[0.1], &[11.0, 14.0], 300, 0.001);
        jurinin_gozuyle(&s);
        assert_eq!(s["ek_metrikler"]["guven_esigi"], json!(0.001));
    }

    #[test]
    fn sonuc_dogrulama_jurinin_kurallari() {
        assert!(sonuc_gecerli(&sonuc_olustur(0.9, &[1.0], &[2.0], &[0.1], &[3.0], 10, 0.001)).is_ok());
        assert!(sonuc_gecerli(&json!({"metrik_adi": "mAP@0.5", "metrik_degeri": 0.5})).is_ok());
        assert!(sonuc_gecerli(&json!({"metrik_adi": " ", "metrik_degeri": 0.5})).is_err());
        assert!(sonuc_gecerli(&json!({"metrik_adi": "m", "metrik_degeri": true})).is_err());
        assert!(sonuc_gecerli(&json!({"metrik_adi": "m", "metrik_degeri": 0.5, "fps": "hızlı"})).is_err());
        assert!(sonuc_gecerli(&json!({"metrik_adi": "m", "metrik_degeri": 0.5, "ek_metrikler": {"arka_uc": "tidl"}})).is_err());
        assert!(sonuc_gecerli(&json!([1, 2])).is_err());
    }

    #[test]
    fn bos_ve_sonlu_olmayan_degerler_gecerli_kalir() {
        let s = sonuc_olustur(f64::NAN, &[], &[], &[], &[], 0, 0.3);
        jurinin_gozuyle(&s);
        assert_eq!(s["metrik_degeri"], json!(0.0));
    }
}
