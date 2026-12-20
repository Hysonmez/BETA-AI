//! Video üzerinde izleme: `takip` (işaretli videolarda öncesi/sonrası ölçümü) ve `video` (kutu, iz,
//! rota çizilmiş video; iki kip verilirse yan yana karşılaştırma).
//!
//! Kipler:
//! - `ham`        : izleyici yok, karedeki en güvenli tespit (eşik 0,3)
//! - `eski`       : Python `rota.py` ile aynı izleyici (tek eşik 0,3, kayıp sınırı 12 kare)
//! - `yeni`       : çift eşik (başlat 0,3 / iz sürerken 0,1) + kayıp sınırı 0,6 sn
//! - `...+kirp`   : iz sürerken tam karede hedef yoksa beklenen yerin çevresine yakın bakış

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use cekirdek::bakis::{self, Bolge};
use cekirdek::izci::{Izci, IzciAyar};
use cekirdek::on_isleme::{hazirla, Goruntu};
use cekirdek::{buyukleri_at, cozme, Tespit};
use serde_json::{json, Value};

use crate::cikarim::Cikarici;
use crate::cizim::{self, Renk, Tuval};
use crate::video::{Okuyucu, Yazici};

const NMS: f64 = 0.65;

pub struct Dedektor {
    model: Box<dyn Cikarici>,
    boyut: usize,
    pub cikarim_sayisi: usize,
}

impl Dedektor {
    pub fn new(model: Box<dyn Cikarici>, boyut: usize) -> Self {
        Self { model, boyut, cikarim_sayisi: 0 }
    }

    pub fn tespit(&mut self, g: &Goruntu, esik: f32) -> Result<Vec<Tespit>> {
        let h = hazirla(g, self.boyut);
        let cik = self.model.calistir(&h.chw)?;
        self.cikarim_sayisi += 1;
        let parca: Vec<&[f32]> = cik.iter().map(Vec::as_slice).collect();
        Ok(cozme::coz(&parca, self.boyut, esik, NMS, h.oran))
    }

    /// Önceden hazırlanmış giriş (CHW) ile tespit: canlı kipte hazırlama kamera iş parçacığında yapılır.
    pub fn tespit_hazir(&mut self, chw: &[f32], oran: f64, esik: f32) -> Result<Vec<Tespit>> {
        let cik = self.model.calistir(chw)?;
        self.cikarim_sayisi += 1;
        let parca: Vec<&[f32]> = cik.iter().map(Vec::as_slice).collect();
        Ok(cozme::coz(&parca, self.boyut, esik, NMS, oran))
    }

    pub fn bolgede(&mut self, g: &Goruntu, b: &Bolge, esik: f32) -> Result<Vec<Tespit>> {
        let v = bakis::kirp(g, b);
        let k = Goruntu { veri: &v, en: b.kenar, boy: b.kenar, rgb: g.rgb };
        Ok(bakis::geri_tasi(self.tespit(&k, esik)?, b))
    }
}

pub struct Kip {
    pub ad: String,
    pub izci: Option<Izci>,
    pub esik: f32,
    pub kirp: bool,
    pub kirp_kenar: usize,
    /// Kare alanının bu oranından büyük kutular atılır (0 = kapalı).
    pub en_buyuk_alan: f64,
    /// Rota tahminleri: (hedef anı, tahmin kutusu). `ROTA_UFKU` önce yapılan tahmin, o an gelince
    /// "hayalet kutu" olarak çizilir; drone'un üstüne düşüyorsa tahmin tutmuş demektir.
    pub hayaletler: std::collections::VecDeque<(f64, [f64; 4])>,
}

/// Rota tahmin ufku (sn). Ölçüm (drone rota, Anti-UAV test, 23.11.2026): 0,4 sn'de sabit hız Kalman
/// ortanca 40 px / kutu isabeti %54; 0,8 sn ve ötesinde hiçbir yöntem "yerinde durur"u geçemiyor.
pub const ROTA_UFKU: f64 = 0.4;
/// Vadesi gelen tahmin kutusunun (hayalet) ekranda kalma süresi; kırpışmasın diye (27.11.2026).
pub const HAYALET_OMRU: f64 = 0.3;

pub struct KareSonuc {
    pub secilen: Option<Tespit>,
    pub kutular: Vec<Tespit>,
    pub bolge: Option<Bolge>,
}

impl Kip {
    pub fn ac(ad: &str, kirp_kenar: usize) -> Result<Self> {
        let kirp = ad.ends_with("+kirp");
        let (izci, esik) = match ad.trim_end_matches("+kirp") {
            "ham" => (None, 0.3),
            "eski" => (Some(Izci::new(12)), 0.3),
            "yeni" => (Some(Izci::ayarla(IzciAyar::onerilen())), IzciAyar::onerilen().takip_esigi),
            _ => bail!("bilinmeyen kip: {ad} (ham, eski, yeni, eski+kirp, yeni+kirp)"),
        };
        if kirp && izci.is_none() {
            bail!("ham kipte kırpma yok");
        }
        Ok(Self {
            ad: ad.to_string(),
            izci,
            esik,
            kirp,
            kirp_kenar,
            en_buyuk_alan: 0.0,
            hayaletler: Default::default(),
        })
    }

    /// Bir kareyi işle. `tam`: tam karede (en düşük kip eşiğiyle) bulunan tespitler.
    pub fn adim(&mut self, ded: &mut Dedektor, g: &Goruntu, t: f64, tam: &[Tespit]) -> Result<KareSonuc> {
        let k: Vec<Tespit> = tam.iter().copied().filter(|d| d.skor >= self.esik).collect();
        let mut k = buyukleri_at(k, g.en, g.boy, self.en_buyuk_alan);
        let Some(izci) = self.izci.as_mut() else {
            let secilen = k.iter().copied().max_by(|a, b| a.skor.total_cmp(&b.skor));
            return Ok(KareSonuc { secilen, kutular: k, bolge: None });
        };
        let mut bolge = None;
        if self.kirp && izci.izliyor(t) && !izci.eslesen_var(t, &k) {
            if let Some(bk) = izci.beklenen_kutu(t) {
                let b = bakis::bolge_sec(bk, g.en, g.boy, self.kirp_kenar, 8.0);
                let ek = buyukleri_at(ded.bolgede(g, &b, self.esik)?, g.en, g.boy, self.en_buyuk_alan);
                k = bakis::birlestir(k, ek, NMS);
                bolge = Some(b);
            }
        }
        let secilen = izci.guncelle(t, &k);
        if secilen.is_some() {
            if let Some((x, y, w, h)) = izci.kisa_tahmin(ROTA_UFKU) {
                self.hayaletler.push_back((t + ROTA_UFKU, [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0]));
            }
        }
        // vadesi geçen hayalet HAYALET_OMRU sn ekranda kalır (canli.rs solarak çizer), sonra atılır
        while self.hayaletler.front().is_some_and(|(th, _)| *th < t - HAYALET_OMRU) {
            self.hayaletler.pop_front();
        }
        Ok(KareSonuc { secilen, kutular: k, bolge })
    }
}

fn kipler_ac(s: &HashMap<String, String>, varsayilan: &str) -> Result<Vec<Kip>> {
    let kenar: usize = s.get("kirp-kenar").map(|v| v.parse()).transpose()?.unwrap_or(320);
    // Varsayılan %15: gerçek drone kutuları sabit kamera verisinde en çok %7.
    let alan: f64 = s.get("en-buyuk-alan").map(|v| v.parse()).transpose()?.unwrap_or(0.15);
    s.get("kipler")
        .map(String::as_str)
        .unwrap_or(varsayilan)
        .split(',')
        .map(|a| {
            let mut k = Kip::ac(a.trim(), kenar)?;
            k.en_buyuk_alan = alan;
            Ok(k)
        })
        .collect()
}

// ------------------------------------------------------------------------------ ölçüm (Anti-UAV)

#[derive(Default, Clone)]
struct Sayac {
    hedefli_kare: usize,
    dogru: usize,
    yanlis_kutu: usize,
    bos_kare: usize,
    kopma: usize,
    ek_cikarim: usize,
}

impl Sayac {
    fn ekle(&mut self, o: &Sayac) {
        self.hedefli_kare += o.hedefli_kare;
        self.dogru += o.dogru;
        self.yanlis_kutu += o.yanlis_kutu;
        self.bos_kare += o.bos_kare;
        self.kopma += o.kopma;
        self.ek_cikarim += o.ek_cikarim;
    }
    fn json(&self, kare: usize) -> Value {
        let o = |a: usize, b: usize| if b == 0 { 0.0 } else { (a as f64 / b as f64 * 1e4).round() / 1e4 };
        json!({
            "takip_orani": o(self.dogru, self.hedefli_kare),
            "yanlis_kutu_orani": o(self.yanlis_kutu, kare),
            "kopma": self.kopma,
            "ek_cikarim_orani": o(self.ek_cikarim, kare),
            "hedefli_kare": self.hedefli_kare, "dogru": self.dogru, "yanlis_kutu": self.yanlis_kutu,
            "bos_kare": self.bos_kare, "ek_cikarim": self.ek_cikarim,
        })
    }
}

fn gt_kutu(v: &Value) -> Option<[f64; 4]> {
    let a = v.as_array()?;
    if a.len() < 4 {
        return None;
    }
    let b: Vec<f64> = a.iter().filter_map(Value::as_f64).collect();
    if b.len() < 4 || b[2] <= 0.0 || b[3] <= 0.0 {
        return None;
    }
    Some([b[0], b[1], b[0] + b[2], b[1] + b[3]])
}

fn dizi_olc(
    klasor: &Path,
    s: &HashMap<String, String>,
    boyut: usize,
    kare_siniri: Option<usize>,
    iou_esik: f64,
) -> Result<(Vec<Sayac>, usize, f64)> {
    let ann: Value = serde_json::from_str(&std::fs::read_to_string(klasor.join("visible.json"))?)?;
    let var = ann["exist"].as_array().context("exist yok")?;
    let kutu = ann["gt_rect"].as_array().context("gt_rect yok")?;
    let mut ded = Dedektor::new(crate::cikarici_ac(s, boyut)?, boyut);
    let mut kipler = kipler_ac(s, "ham,eski,yeni,eski+kirp,yeni+kirp")?;
    let en_dusuk = kipler.iter().map(|k| k.esik).fold(1.0f32, f32::min);
    let yol = klasor.join("visible.mp4");
    let mut ok = Okuyucu::ac(yol.to_str().unwrap(), kare_siniri)?;
    let fps = ok.bilgi.fps;
    let mut sayac = vec![Sayac::default(); kipler.len()];
    let mut onceki_dogru = vec![false; kipler.len()];
    let mut tampon = Vec::new();
    let mut i = 0usize;
    let b0 = Instant::now();
    while ok.oku(&mut tampon)? {
        let g = Goruntu { veri: &tampon, en: ok.bilgi.en, boy: ok.bilgi.boy, rgb: true };
        let t = i as f64 / fps;
        let tam = ded.tespit(&g, en_dusuk)?;
        let gercek = if var.get(i).and_then(Value::as_i64).unwrap_or(0) == 1 {
            kutu.get(i).and_then(gt_kutu)
        } else {
            None
        };
        for (j, kip) in kipler.iter_mut().enumerate() {
            let once = ded.cikarim_sayisi;
            let r = kip.adim(&mut ded, &g, t, &tam)?;
            let sy = &mut sayac[j];
            sy.ek_cikarim += ded.cikarim_sayisi - once;
            let dogru = match (gercek, r.secilen) {
                (Some(gk), Some(sk)) => cozme::iou(&gk, &sk.kutu) >= iou_esik,
                _ => false,
            };
            if gercek.is_some() {
                sy.hedefli_kare += 1;
                sy.dogru += dogru as usize;
                if onceki_dogru[j] && !dogru {
                    sy.kopma += 1;
                }
            } else {
                sy.bos_kare += 1;
            }
            if r.secilen.is_some() && !dogru {
                sy.yanlis_kutu += 1;
            }
            onceki_dogru[j] = dogru;
        }
        i += 1;
    }
    Ok((sayac, i, b0.elapsed().as_secs_f64()))
}

pub fn takip(s: &HashMap<String, String>) -> Result<()> {
    let boyut: usize = s.get("boyut").map(|v| v.parse()).transpose()?.unwrap_or(640);
    let kok = PathBuf::from(s.get("klasor").context("--klasor gerekli (ör. veri/antiuav300/ham/test)")?);
    let her: usize = s.get("her").map(|v| v.parse()).transpose()?.unwrap_or(1);
    let kare_siniri: Option<usize> = s.get("kare").map(|v| v.parse()).transpose()?;
    let is_sayisi: usize = s.get("is").map(|v| v.parse()).transpose()?.unwrap_or(1);
    let iou_esik: f64 = s.get("iou").map(|v| v.parse()).transpose()?.unwrap_or(0.3);
    let sonuc_yolu = PathBuf::from(s.get("sonuc").map(String::as_str).unwrap_or("takip_sonuc.json"));
    let kip_adlari: Vec<String> = kipler_ac(s, "ham,eski,yeni,eski+kirp,yeni+kirp")?.into_iter().map(|k| k.ad).collect();

    let mut diziler: Vec<PathBuf> = std::fs::read_dir(&kok)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("visible.json").exists() && p.join("visible.mp4").exists())
        .collect();
    diziler.sort();
    let diziler: Vec<PathBuf> = diziler.into_iter().step_by(her.max(1)).collect();
    eprintln!("{} dizi, {} iş parçacığı, kipler: {}", diziler.len(), is_sayisi, kip_adlari.join(", "));

    let sira = AtomicUsize::new(0);
    let sonuclar: Mutex<Vec<(String, Vec<Sayac>, usize)>> = Mutex::new(Vec::new());
    let hata: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|k| {
        for _ in 0..is_sayisi.max(1) {
            k.spawn(|| loop {
                let n = sira.fetch_add(1, Ordering::SeqCst);
                if n >= diziler.len() || hata.lock().unwrap().is_some() {
                    break;
                }
                let d = &diziler[n];
                let ad = d.file_name().unwrap().to_string_lossy().into_owned();
                match dizi_olc(d, s, boyut, kare_siniri, iou_esik) {
                    Ok((sy, kare, sure)) => {
                        let ozet: Vec<String> = kip_adlari
                            .iter()
                            .zip(&sy)
                            .map(|(a, x)| format!("{a} {:.0}%", 100.0 * x.dogru as f64 / x.hedefli_kare.max(1) as f64))
                            .collect();
                        eprintln!("[{}/{}] {ad}: {kare} kare, {:.0} sn | {}", n + 1, diziler.len(), sure, ozet.join(" | "));
                        sonuclar.lock().unwrap().push((ad, sy, kare));
                    }
                    Err(e) => {
                        *hata.lock().unwrap() = Some(e.context(format!("{ad} işlenemedi")));
                    }
                }
            });
        }
    });
    if let Some(e) = hata.into_inner().unwrap() {
        return Err(e);
    }
    let mut sonuclar = sonuclar.into_inner().unwrap();
    sonuclar.sort_by(|a, b| a.0.cmp(&b.0));
    let mut toplam = vec![Sayac::default(); kip_adlari.len()];
    let mut toplam_kare = 0;
    let mut dizi_json = serde_json::Map::new();
    for (ad, sy, kare) in &sonuclar {
        toplam_kare += kare;
        let mut m = serde_json::Map::new();
        for (j, a) in kip_adlari.iter().enumerate() {
            toplam[j].ekle(&sy[j]);
            m.insert(a.clone(), sy[j].json(*kare));
        }
        dizi_json.insert(ad.clone(), Value::Object(m));
    }
    let mut ozet = serde_json::Map::new();
    for (j, a) in kip_adlari.iter().enumerate() {
        ozet.insert(a.clone(), toplam[j].json(toplam_kare));
    }
    let sonuc = json!({
        "veri": kok.display().to_string(),
        "dizi_sayisi": sonuclar.len(),
        "kare_sayisi": toplam_kare,
        "iou_esigi": iou_esik,
        "kare_siniri": kare_siniri,
        "kirp_kenar": s.get("kirp-kenar").map(String::as_str).unwrap_or("320"),
        "ozet": ozet,
        "diziler": dizi_json,
    });
    std::fs::write(&sonuc_yolu, serde_json::to_string_pretty(&sonuc)?)?;
    println!("{}", serde_json::to_string_pretty(&sonuc["ozet"])?);
    Ok(())
}

// ------------------------------------------------------------------------------ çizimli video

const SARI: Renk = [255, 230, 0];
const KIRMIZI: Renk = [255, 60, 60];
const CAMGOBEGI: Renk = [0, 230, 255];
const MOR: Renk = [230, 80, 255];
const TURUNCU: Renk = [255, 150, 0];
const GRI: Renk = [170, 170, 170];

fn ciz(tv: &mut Tuval, kip: &Kip, r: &KareSonuc, t: f64) {
    let k = (tv.en as i64 / 700).max(2);
    for d in r.kutular.iter().filter(|d| d.skor >= 0.3) {
        tv.kutu(d.kutu, (k / 2).max(1), KIRMIZI);
    }
    if let Some(b) = r.bolge {
        let (x, y, e) = (b.x0 as f64, b.y0 as f64, b.kenar as f64);
        tv.kesik_kutu([x, y, x + e, y + e], (k / 2).max(1), MOR);
    }
    if let Some(iz) = kip.izci.as_ref() {
        let nok = iz.iz(1.5);
        for w in nok.windows(2) {
            tv.cizgi(w[0], w[1], k, CAMGOBEGI);
        }
        // Hayalet: ROTA_UFKU önce yapılan tahmin (soluk gri). Drone'un üstündeyse tahmin tuttu.
        if let Some((_, hk)) = kip.hayaletler.iter().find(|(th, _)| (th - t).abs() < 0.03) {
            tv.kesik_kutu(*hk, (k / 2).max(1), GRI);
        }
        // Şimdiki tahmin: ROTA_UFKU sonra nerede olacak (turuncu kesik kutu + çizgi).
        if r.secilen.is_some() {
            if let (Some((x, y, w, h)), Some(son)) = (iz.kisa_tahmin(ROTA_UFKU), nok.last()) {
                tv.cizgi(*son, (x, y), k, TURUNCU);
                tv.kesik_kutu([x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0], k, TURUNCU);
            }
        }
        if r.secilen.is_none() && iz.izliyor(t) {
            if let Some((x, y, w, h)) = iz.beklenen_kutu(t) {
                tv.kesik_kutu([x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0], (k / 2).max(1), SARI);
            }
        }
    }
    if let Some(s) = r.secilen {
        tv.kutu(s.kutu, k + 1, SARI);
        let yazi = format!("DRONE {:.2}", s.skor);
        tv.yazi(s.kutu[0] as i64, (s.kutu[1] as i64 - 9 * k).max(2), &yazi, k, SARI);
    }
}

fn etiket(tv: &mut Tuval, metin: &str, olcek: i64) {
    let w = Tuval::yazi_genisligi(metin, olcek);
    tv.dolu(0, 0, w + 4 * olcek, 11 * olcek, [0, 0, 0], 0.6);
    tv.yazi(2 * olcek, 2 * olcek, metin, olcek, [255, 255, 255]);
}

pub fn video(s: &HashMap<String, String>) -> Result<()> {
    let boyut: usize = s.get("boyut").map(|v| v.parse()).transpose()?.unwrap_or(640);
    let girdi = s.get("girdi").context("--girdi gerekli")?;
    let cikti = s.get("cikti").context("--cikti gerekli")?;
    let sinir: Option<usize> = s.get("sinir").map(|v| v.parse()).transpose()?;
    let mut kipler = kipler_ac(s, "yeni+kirp")?;
    if kipler.len() > 2 {
        bail!("en çok iki kip (yan yana karşılaştırma)");
    }
    let mut ded = Dedektor::new(crate::cikarici_ac(s, boyut)?, boyut);
    eprintln!("arka uç: {}", ded.model.ad());
    let en_dusuk = kipler.iter().map(|k| k.esik).fold(1.0f32, f32::min);
    let mut ok = Okuyucu::ac(girdi, sinir)?;
    let (en, boy, fps) = (ok.bilgi.en, ok.bilgi.boy, ok.bilgi.fps);
    let ikili = kipler.len() == 2;
    let (cen, cboy) = if ikili { ((en / 2) * 2, boy / 2) } else { (en, boy) };
    let mut yaz = Yazici::ac(cikti, cen, cboy, fps)?;
    let mut tampon = Vec::new();
    let mut cikis = vec![0u8; cen * cboy * 3];
    let mut secilen_say = vec![0usize; kipler.len()];
    let mut ek = vec![0usize; kipler.len()];
    let mut i = 0usize;
    let b0 = Instant::now();
    while ok.oku(&mut tampon)? {
        if crate::sigorta::durdurulsun() {
            eprintln!("sinyalle durduruldu: {i} kare yazıldı");
            break;
        }
        let t = i as f64 / fps;
        let tam = {
            let g = Goruntu { veri: &tampon, en, boy, rgb: true };
            ded.tespit(&g, en_dusuk)?
        };
        for (j, kip) in kipler.iter_mut().enumerate() {
            let once = ded.cikarim_sayisi;
            let r = {
                let g = Goruntu { veri: &tampon, en, boy, rgb: true };
                kip.adim(&mut ded, &g, t, &tam)?
            };
            ek[j] += ded.cikarim_sayisi - once;
            secilen_say[j] += r.secilen.is_some() as usize;
            let mut kare = tampon.clone();
            let mut tv = Tuval { veri: &mut kare, en, boy };
            ciz(&mut tv, kip, &r, t);
            let bas = format!(
                "{}  HEDEF %{:.0}  EK BAKIS %{:.0}",
                kip.ad.replace("+kirp", " + YAKIN BAKIS").to_uppercase(),
                100.0 * secilen_say[j] as f64 / (i + 1) as f64,
                100.0 * ek[j] as f64 / (i + 1) as f64
            );
            etiket(&mut tv, &bas, (en as i64 / 480).max(2));
            if ikili {
                let k = cizim::yariya(&kare, en, boy);
                let (ye, yb) = (en / 2, boy / 2);
                for y in 0..yb {
                    let h = (y * cen + j * ye) * 3;
                    cikis[h..h + ye * 3].copy_from_slice(&k[y * ye * 3..(y + 1) * ye * 3]);
                }
            } else {
                cikis.copy_from_slice(&kare);
            }
        }
        yaz.yaz(&cikis)?;
        i += 1;
        if i % 100 == 0 {
            eprintln!("{i} kare, {:.1} kare/sn", i as f64 / b0.elapsed().as_secs_f64());
        }
    }
    yaz.bitir()?;
    for (j, kip) in kipler.iter().enumerate() {
        eprintln!("{}: hedef seçilen kare %{:.1}, ek bakış %{:.1}", kip.ad,
                  100.0 * secilen_say[j] as f64 / i.max(1) as f64, 100.0 * ek[j] as f64 / i.max(1) as f64);
    }
    eprintln!("{i} kare → {cikti}");
    Ok(())
}
