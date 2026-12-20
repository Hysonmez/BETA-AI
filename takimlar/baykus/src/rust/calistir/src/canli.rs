//! `drone canli`: kartta canlı kamera → hazırlama → TIDL (C7x/MMA) → takip → çok ufuklu rota tahmini ve
//! isabet ölçümü → çizim → (isteğe bağlı) Mac'e canlı yayın. Python'daki `araclar/ekran_dene.py` +
//! eski `kart-icin/canli_kamera.py` (kaldırıldı) + `araclar/rota_olcer.py` zincirinin Rust karşılığı.
//!
//! Kaynaklar:
//!   pocket  : V4L2 UVC MJPEG 1920×1080 → libjpeg-turbo ile DCT'de yarım boy (960×540) çözme
//!   telefon : Gemstone Kamera uygulaması (adb forward tcp:<port> tcp:8765) H.264 → Wave5 donanım çözücü →
//!             VPAC ölçekleyici (tiovxmultiscaler) 640×360 NV12 → RGB
//! İki iş parçacığı: kamera (çek + çöz + hazırla) ve ana (TIDL + takip + rota + çizim + yayın). Ana döngü
//! her zaman en taze kareyi alır; yetişemediği kareler atlanır (gecikme birikmez).
//! Yayın: H.264 (Wave5 kodlayıcı) MPEG-TS, UDP. Mac'te: `ffplay -fflags nobuffer -flags low_delay udp://@:5000`

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use cekirdek::on_isleme::{hazirla, Goruntu};
use cekirdek::Tespit;
use serde_json::{json, Value};

use crate::cizim::{Renk, Tuval};
use crate::gst::Gst;
use crate::jpeg;
use crate::sigorta;
use crate::takip::{Dedektor, Kip};

/// Rota tahmin ufukları (sn) ve isabet ölçümünde tahminin geç kalma payı (rota_olcer.py ile aynı).
const UFUKLAR: [f64; 4] = [0.4, 0.8, 1.0, 1.5];
/// Ekrana çizilen ufuklar ve renkleri (27.11.2026): canlıda ≥1 sn tahmin "yerinde kalır"dan kötü ölçüldü,
/// gürültü göstermesin diye yalnız 0,4 sn (sarı) ve 0,8 sn (mavi) çizilir; ölçüm dört ufukta sürer.
const CIZ_UFUK: [(f64, Renk); 1] = [(0.4, [255, 220, 0])];
/// 0,4 sn tahminin belirsizlik dairesi: geçmiş isabet ölçümündeki hataların %90'lık değeri (en az bu kadar örnekle).
const BELIRSIZLIK_EN_AZ_ORNEK: usize = 20;
/// Çizilen tahmin noktasının kareden kareye yumuşatma katsayısı (yalnız görüntü; ölçüm ham tahminle).
const CIZ_YUMUSAT: f64 = 0.3;
/// Vadesi gelen tahminin sonucu (yeşil = tuttu, kırmızı = tutmadı) ekranda bu kadar kalır.
const SONUC_OMRU: f64 = 0.4;
const GEC_KALMA: f64 = 0.1;
/// Kıpırdamazlık süzgeci: kilitli hedef bu kadar sn boyunca bu kadar pikselden az kıpırdarsa sabit nesnedir
/// (lamba duyu, çivi...): kilit bırakılır, o yer yasaklanır (ekran_dene.py ile aynı kural).
const SABIT_SN: f64 = 4.0;
const SABIT_PX: f64 = 2.0;
/// Yasaklar kalıcı değil (27.11.2026): havada asılı duran gerçek drone'un bölgesi sonsuza dek kör kalmasın.
const YASAK_OMRU: f64 = 30.0;
/// Bu skorun üstündeki kıpırdamayan tespit yasaklanmaz: havada asılı drone yüksek skor alır, lamba/çivi düşük.
const YASAK_SKOR_SINIRI: f32 = 0.5;
/// Bu skorun altındaki kilit "zayıf" sayılır: soluk ince kutu, rota çizilmez.
const ZAYIF_KILIT: f32 = 0.3;

const YESIL: Renk = [40, 230, 60];
const TURUNCU: Renk = [255, 150, 0];
const GRI: Renk = [170, 170, 170];
const BEYAZ: Renk = [255, 255, 255];

#[derive(Clone, Copy, PartialEq)]
enum Bicim {
    Jpeg,
    Nv12,
}

/// Kamera iş parçacığının ana döngüye verdiği hazır kare.
struct Hazir {
    t: f64,
    yakalama: Instant,
    rgb: Vec<u8>,
    en: usize,
    boy: usize,
    chw: Vec<f32>,
    oran: f64,
    sure_cek: f64,
    sure_coz: f64,
    sure_hazirla: f64,
}

/// Tek kare kapasiteli "en taze kare" yuvası: yazan eskisini ezer, okuyan bekler.
#[derive(Default)]
struct Yuva {
    kare: Mutex<(Option<Hazir>, usize, bool)>, // (kare, ezilen sayısı, bitti)
    cv: Condvar,
}

impl Yuva {
    fn koy(&self, h: Hazir) {
        let mut g = self.kare.lock().unwrap();
        if g.0.is_some() {
            g.1 += 1;
        }
        g.0 = Some(h);
        self.cv.notify_one();
    }
    fn bitir(&self) {
        self.kare.lock().unwrap().2 = true;
        self.cv.notify_all();
    }
    fn al(&self, zaman_asimi: Duration) -> Option<Hazir> {
        let g = self.kare.lock().unwrap();
        let (mut g, _) = self.cv.wait_timeout_while(g, zaman_asimi, |g| g.0.is_none() && !g.2).unwrap();
        g.0.take()
    }
    fn ezilen(&self) -> usize {
        self.kare.lock().unwrap().1
    }
}

/// Sınırlı örneklem (29.11.2026): saatlerce süren canlı kipte ölçü listeleri sınırsız büyüyordu (kare başına
/// 8 süre + rota hataları; her 30 karede tümü sıralanıyordu). Toplam sayı ve toplam tutulur (ortalama tüm
/// çalışmanın), yüzdelikler son PENCERE örnekten (güncel sahne).
const PENCERE: usize = 9000; // ~5 dk @ 30 kare/sn

struct Orneklem {
    son: VecDeque<f64>,
    n: usize,
    toplam: f64,
}

impl Default for Orneklem {
    fn default() -> Self {
        Self { son: VecDeque::with_capacity(PENCERE), n: 0, toplam: 0.0 }
    }
}

impl Orneklem {
    fn push(&mut self, v: f64) {
        if self.son.len() == PENCERE {
            self.son.pop_front();
        }
        self.son.push_back(v);
        self.n += 1;
        self.toplam += v;
    }
    fn clear(&mut self) {
        *self = Self::default();
    }
    fn is_empty(&self) -> bool {
        self.n == 0
    }
    fn ort(&self) -> f64 {
        if self.n == 0 { 0.0 } else { self.toplam / self.n as f64 }
    }
    /// Penceredeki p yüzdeliği (0..1).
    fn yuzdelik(&self, p: f64) -> f64 {
        if self.son.is_empty() {
            return 0.0;
        }
        let mut v: Vec<f64> = self.son.iter().copied().collect();
        let i = ((v.len() as f64 * p) as usize).min(v.len() - 1);
        *v.select_nth_unstable_by(i, f64::total_cmp).1
    }
    /// Son k örneğin ortalaması.
    fn son_ort(&self, k: usize) -> f64 {
        let k = k.min(self.son.len());
        if k == 0 { 0.0 } else { self.son.iter().rev().take(k).sum::<f64>() / k as f64 }
    }
}

#[derive(Default)]
struct Olcu {
    hata: Orneklem,
    isabet: usize,
}

impl Olcu {
    fn ekle(&mut self, dx: f64, dy: f64, w: f64, h: f64) {
        self.hata.push((dx * dx + dy * dy).sqrt());
        self.isabet += (dx.abs() <= w / 2.0 && dy.abs() <= h / 2.0) as usize;
    }
    fn json(&self) -> Value {
        let n = self.hata.n;
        json!({
            "n": n,
            "isabet": if n == 0 { 0.0 } else { (self.isabet as f64 / n as f64 * 1000.0).round() / 1000.0 },
            "ortanca_hata_px": (self.hata.yuzdelik(0.5) * 10.0).round() / 10.0,
        })
    }
    fn yuzde(&self) -> f64 {
        if self.hata.is_empty() { 0.0 } else { 100.0 * self.isabet as f64 / self.hata.n as f64 }
    }
}

/// Bir ufuk için bekleyen tahminler ve ölçüler: Kalman (sabit hız) ve "yerinde kalır" (taban çizgisi).
struct Ufuk {
    sn: f64,
    bekleyen: VecDeque<(f64, (f64, f64), (f64, f64))>,
    kalman: Olcu,
    yerinde: Olcu,
    /// ekranda çizilen (yumuşatılmış) tahmin noktası
    yumusak: Option<(f64, f64)>,
    /// son vadesi gelen tahmin: (zaman, tahmin noktası, tuttu mu)
    son_sonuc: Option<(f64, (f64, f64), bool)>,
}

fn sure_ozeti(v: &Orneklem) -> Value {
    if v.is_empty() {
        return json!(null);
    }
    json!({"ort_ms": (v.ort() * 100.0).round() / 100.0, "p95_ms": (v.yuzdelik(0.95) * 100.0).round() / 100.0})
}

pub fn canli(s: &HashMap<String, String>) -> Result<()> {
    sigorta::sinyalleri_yakala();
    let boyut: usize = s.get("boyut").map(|v| v.parse()).transpose()?.unwrap_or(640);
    let kare_siniri: usize = s.get("kare").map(|v| v.parse()).transpose()?.unwrap_or(0);
    let kaynak = s.get("kaynak").map(String::as_str).unwrap_or("pocket");
    let (tanim, bicim) = match (s.get("boru"), kaynak) {
        (Some(b), _) => {
            let bc = match s.get("bicim").map(String::as_str).unwrap_or("jpeg") {
                "jpeg" => Bicim::Jpeg,
                "nv12" => Bicim::Nv12,
                d => bail!("bilinmeyen --bicim {d} (jpeg, nv12)"),
            };
            (b.clone(), bc)
        }
        (None, "pocket") => {
            let cihaz = s.get("cihaz").map(String::as_str).unwrap_or("/dev/video2");
            (format!("v4l2src device={cihaz} ! image/jpeg,width=1920,height=1080,framerate=30/1 \
                      ! appsink name=al max-buffers=1 drop=true sync=false"), Bicim::Jpeg)
        }
        (None, "telefon") => {
            let port = s.get("port").map(String::as_str).unwrap_or("18765");
            (format!("tcpclientsrc host=127.0.0.1 port={port} ! h264parse ! v4l2h264dec ! tiovxmultiscaler \
                      ! video/x-raw,format=NV12,width=640,height=360 ! appsink name=al max-buffers=1 drop=true sync=false"),
             Bicim::Nv12)
        }
        (None, d) => bail!("bilinmeyen --kaynak {d} (pocket, telefon) ya da --boru \"<gst> ! appsink name=al\""),
    };
    let yayin = s.get("yayin").cloned(); // HOST:PORT
    // Avcı drone (isteğe bağlı, varsayılan KAPALI): her karede hedef kutusu + Kalman hızı UDP ile (avci/kopru
    // yonlendir okur). Biçim: avci/kopru/src/hedef.rs ile aynı, 52 bayt küçük uçlu.
    let hedef_udp = match s.get("hedef-udp") {
        Some(a) => {
            let k = std::net::UdpSocket::bind("0.0.0.0:0").context("hedef-udp soketi")?;
            k.connect(a.as_str()).with_context(|| format!("hedef-udp {a}"))?;
            eprintln!("hedef yayını: udp {a}");
            Some(k)
        }
        None => None,
    };
    let mut hedef_sira = 0u32;
    let bit_hizi: u64 = s.get("bit-hizi").map(|v| v.parse()).transpose()?.unwrap_or(2_500_000);
    let sonuc_yolu = s.get("sonuc").cloned().unwrap_or_else(|| "canli_ozet.json".into());

    let gst = Gst::yukle()?;
    let mut ded = Dedektor::new(crate::cikarici_ac(s, boyut)?, boyut);
    // varsayılan kip yeni+kirp: kilit varken tespit kaçarsa beklenen yerin çevresi tam çözünürlükte yeniden taranır
    let kip_adi = s.get("kip").cloned().unwrap_or_else(|| "yeni+kirp".into());
    let mut kip = Kip::ac(&kip_adi, 320)?;
    kip.en_buyuk_alan = 0.15;
    let kip_esik = kip.esik;
    let giris = gst.giris(&tanim)?;
    let kaynak = if s.contains_key("boru") { "boru" } else { kaynak };
    eprintln!("kaynak: {kaynak}\n  {tanim}");

    let yuva = Arc::new(Yuva::default());
    let basla = Instant::now();
    let mut ufuklar: Vec<Ufuk> = UFUKLAR
        .iter()
        .map(|&sn| Ufuk { sn, bekleyen: VecDeque::new(), kalman: Olcu::default(), yerinde: Olcu::default(), yumusak: None, son_sonuc: None })
        .collect();
    let (mut s_cek, mut s_coz, mut s_haz, mut s_cik, mut s_takip, mut s_ciz, mut s_yay, mut s_uc) =
        (Orneklem::default(), Orneklem::default(), Orneklem::default(), Orneklem::default(),
         Orneklem::default(), Orneklem::default(), Orneklem::default(), Orneklem::default());
    let (mut islenen, mut kilitli, mut kilit_sayisi, mut tespitli) = (0usize, 0usize, 0usize, 0usize);
    let mut onceki_kilit = false;
    let mut yasak: Vec<(f64, f64, f64, f64)> = Vec::new(); // (x, y, yarıçap, eklendiği an)
    let mut belirsizlik_r: Option<f64> = None;
    let mut sabit_gecmis: VecDeque<(f64, f64, f64)> = VecDeque::new();
    let mut fps_pencere: VecDeque<f64> = VecDeque::new();
    let mut ilk_t: Option<f64> = None;
    let mut son_t = 0.0;

    std::thread::scope(|sc| -> Result<()> {
        // ---------------------------------------------------------------- kamera iş parçacığı
        let yuva_k = yuva.clone();
        let giris_ref = &giris;
        let kamera = sc.spawn(move || -> Result<()> {
            let mut cozucu = if bicim == Bicim::Jpeg { Some(jpeg::Cozucu::ac()?) } else { None };
            let mut rgb = Vec::new();
            while !sigorta::durdurulsun() {
                let t0 = Instant::now();
                let Some(k) = giris_ref.cek(2.0) else {
                    eprintln!("kameradan kare gelmedi (2 sn)");
                    break;
                };
                let yakalama = Instant::now();
                let t1 = yakalama;
                let (en, boy) = match bicim {
                    Bicim::Jpeg => cozucu.as_mut().unwrap().coz(&k.veri, 2, &mut rgb)?,
                    Bicim::Nv12 => {
                        if k.en == 0 || k.boy == 0 {
                            continue;
                        }
                        let adim = k.veri.len() * 2 / (3 * k.boy);
                        jpeg::nv12_rgb(&k.veri, k.en, k.boy, adim, &mut rgb);
                        (k.en, k.boy)
                    }
                };
                let t2 = Instant::now();
                let h = hazirla(&Goruntu { veri: &rgb, en, boy, rgb: true }, boyut);
                let t3 = Instant::now();
                yuva_k.koy(Hazir {
                    t: (yakalama - basla).as_secs_f64(),
                    yakalama,
                    rgb: rgb.clone(),
                    en,
                    boy,
                    chw: h.chw,
                    oran: h.oran,
                    sure_cek: (t1 - t0).as_secs_f64() * 1e3,
                    sure_coz: (t2 - t1).as_secs_f64() * 1e3,
                    sure_hazirla: (t3 - t2).as_secs_f64() * 1e3,
                });
            }
            yuva_k.bitir();
            Ok(())
        });

        // ---------------------------------------------------------------- ana döngü
        let mut cikis = None;
        loop {
            if sigorta::durdurulsun() || (kare_siniri > 0 && islenen >= kare_siniri) {
                break;
            }
            let Some(mut h) = yuva.al(Duration::from_secs(3)) else {
                if kamera.is_finished() {
                    break;
                }
                continue;
            };
            let t = h.t;
            let a0 = Instant::now();
            let tam: Vec<Tespit> = ded
                .tespit_hazir(&h.chw, h.oran, kip_esik)?
                .into_iter()
                .filter(|d| {
                    let (cx, cy) = d.merkez();
                    !yasak.iter().any(|&(yx, yy, r, _)| (cx - yx).hypot(cy - yy) < r)
                })
                .collect();
            let a1 = Instant::now();
            let g = Goruntu { veri: &h.rgb, en: h.en, boy: h.boy, rgb: true };
            let r = kip.adim(&mut ded, &g, t, &tam)?;
            yasak.retain(|&(_, _, _, te)| t - te < YASAK_OMRU);
            let kilit = r.secilen.is_some();
            if kilit && !onceki_kilit {
                kilit_sayisi += 1;
                // yeni kilit: önceki hedefin tahmin sonuçları ve yumuşatılmış noktası ekranda kalmasın
                for u in ufuklar.iter_mut() {
                    u.son_sonuc = None;
                    u.yumusak = None;
                }
            }
            onceki_kilit = kilit;
            if islenen >= 10 {
                kilitli += kilit as usize;
                tespitli += tam.iter().any(|d| d.skor >= 0.3) as usize;
            }

            // kıpırdamazlık süzgeci
            if let Some(sk) = r.secilen {
                let (cx, cy) = sk.merkez();
                sabit_gecmis.push_back((t, cx, cy));
                while sabit_gecmis.front().is_some_and(|&(tt, _, _)| t - tt > SABIT_SN) {
                    sabit_gecmis.pop_front();
                }
                let ilk = sabit_gecmis.front().map(|&(tt, _, _)| tt).unwrap_or(t);
                let en_uzak = sabit_gecmis.iter().map(|&(_, x, y)| (x - cx).hypot(y - cy)).fold(0.0, f64::max);
                if t - ilk >= SABIT_SN * 0.95 && en_uzak < SABIT_PX && sk.skor < YASAK_SKOR_SINIRI {
                    let (w, hh) = sk.boyut();
                    yasak.push((cx, cy, w.max(hh).max(8.0), t));
                    eprintln!("sabit nesne bırakıldı: ({cx:.0}, {cy:.0}) — o yer yasaklandı");
                    kip = Kip::ac(&kip_adi, 320)?;
                    kip.en_buyuk_alan = 0.15;
                    sabit_gecmis.clear();
                }
            } else {
                sabit_gecmis.clear();
            }

            // rota: vadesi gelen tahminleri ölç, yenilerini ekle
            if let (Some(sk), Some(izci)) = (r.secilen, kip.izci.as_ref()) {
                let (cx, cy) = sk.merkez();
                let (w, hh) = sk.boyut();
                for u in ufuklar.iter_mut() {
                    while u.bekleyen.front().is_some_and(|b| b.0 <= t + 1e-9) {
                        let (vade, kt, yt) = u.bekleyen.pop_front().unwrap();
                        if t - vade <= GEC_KALMA {
                            u.kalman.ekle(kt.0 - cx, kt.1 - cy, w, hh);
                            u.yerinde.ekle(yt.0 - cx, yt.1 - cy, w, hh);
                            let tuttu = (kt.0 - cx).abs() <= w / 2.0 && (kt.1 - cy).abs() <= hh / 2.0;
                            u.son_sonuc = Some((t, kt, tuttu));
                        }
                    }
                    if let Some((x, y, _, _)) = izci.kisa_tahmin(u.sn) {
                        u.bekleyen.push_back((t + u.sn, (x, y), (cx, cy)));
                    }
                }
            } else {
                for u in ufuklar.iter_mut() {
                    while u.bekleyen.front().is_some_and(|b| t - b.0 > GEC_KALMA) {
                        u.bekleyen.pop_front();
                    }
                }
            }
            if islenen % 30 == 0 {
                belirsizlik_r = ufuklar.iter().find(|u| (u.sn - CIZ_UFUK[0].0).abs() < 1e-9).and_then(|u| {
                    (u.kalman.hata.son.len() >= BELIRSIZLIK_EN_AZ_ORNEK).then(|| u.kalman.hata.yuzdelik(0.9).max(4.0))
                });
            }
            if let Some(k) = hedef_udp.as_ref() {
                hedef_sira = hedef_sira.wrapping_add(1);
                let mut b = [0u8; 52];
                b[0..4].copy_from_slice(b"AVHD");
                b[4..6].copy_from_slice(&1u16.to_le_bytes());
                let mut v = [0f32; 7];
                let mut bayrak = 0u16;
                if let Some(sk) = r.secilen {
                    bayrak = 1;
                    let (cx, cy) = sk.merkez();
                    let (w, hh) = sk.boyut();
                    // Kalman hızı: 0,1 sn sonrası tahminden (piksel/sn)
                    let (vx, vy) = kip
                        .izci
                        .as_ref()
                        .and_then(|z| z.kisa_tahmin(0.1))
                        .map(|(x, y, _, _)| ((x - cx) / 0.1, (y - cy) / 0.1))
                        .unwrap_or((0.0, 0.0));
                    v = [cx as f32, cy as f32, w as f32, hh as f32, sk.skor, vx as f32, vy as f32];
                }
                b[6..8].copy_from_slice(&bayrak.to_le_bytes());
                b[8..12].copy_from_slice(&hedef_sira.to_le_bytes());
                b[12..20].copy_from_slice(&(((h.yakalama - basla).as_micros()) as u64).to_le_bytes());
                for (i, x) in v.iter().enumerate() {
                    b[20 + 4 * i..24 + 4 * i].copy_from_slice(&x.to_le_bytes());
                }
                b[48..50].copy_from_slice(&(h.en as u16).to_le_bytes());
                b[50..52].copy_from_slice(&(h.boy as u16).to_le_bytes());
                let _ = k.send(&b);
            }
            let a2 = Instant::now();

            // çizim
            fps_pencere.push_back(t);
            while fps_pencere.front().is_some_and(|&x| t - x > 2.0) {
                fps_pencere.pop_front();
            }
            let fps = if fps_pencere.len() > 1 {
                (fps_pencere.len() - 1) as f64 / (t - fps_pencere[0]).max(1e-6)
            } else {
                0.0
            };
            {
                let (en, boy) = (h.en, h.boy);
                let olcek = if en >= 900 { 2 } else { 1 };
                let mut tv = Tuval { veri: &mut h.rgb, en, boy };
                for d in r.kutular.iter() {
                    if Some(d.kutu) != r.secilen.map(|x| x.kutu) {
                        tv.kutu(d.kutu, 1, GRI);
                    }
                }
                if let Some(sk) = r.secilen.filter(|sk| sk.skor < ZAYIF_KILIT) {
                    // zayıf kilit: soluk ince kutu, rota yok
                    tv.kutu(sk.kutu, 1, [40, 110, 50]);
                }
                if let Some(sk) = r.secilen.filter(|sk| sk.skor >= ZAYIF_KILIT) {
                    tv.kutu(sk.kutu, 2, YESIL);
                    tv.yazi(sk.kutu[0] as i64, sk.kutu[1] as i64 - 9 * olcek, &format!("{:.2}", sk.skor), olcek, YESIL);
                    if let Some(izci) = kip.izci.as_ref() {
                        // tek, sakin yol: 0,4 sn (sarı) ve 0,8 sn (mavi), kareden kareye yumuşatılmış
                        let mut onceki = sk.merkez();
                        for &(sn, renk) in CIZ_UFUK.iter() {
                            let Some(u) = ufuklar.iter_mut().find(|u| (u.sn - sn).abs() < 1e-9) else { continue };
                            if let Some((x, y, _, _)) = izci.kisa_tahmin(sn) {
                                let p = match u.yumusak {
                                    Some((px, py)) => (px + CIZ_YUMUSAT * (x - px), py + CIZ_YUMUSAT * (y - py)),
                                    None => (x, y),
                                };
                                u.yumusak = Some(p);
                                tv.cizgi(onceki, p, 2, renk);
                                tv.dolu(p.0 as i64 - 3, p.1 as i64 - 3, p.0 as i64 + 4, p.1 as i64 + 4, renk, 1.0);
                                if let Some(rr) = belirsizlik_r {
                                    // %90 belirsizlik dairesi (32 parçalı)
                                    let mut a = (p.0 + rr, p.1);
                                    for i in 1..=32 {
                                        let q = i as f64 / 32.0 * std::f64::consts::TAU;
                                        let b = (p.0 + rr * q.cos(), p.1 + rr * q.sin());
                                        if i % 2 == 1 {
                                            tv.cizgi(a, b, 1, renk);
                                        }
                                        a = b;
                                    }
                                }
                                onceki = p;
                            }
                        }
                    }
                } else {
                    for u in ufuklar.iter_mut() {
                        u.yumusak = None;
                    }
                }
                // vadesi gelen tahmin tuttu mu: tahmin edilen noktada yeşil (tuttu) / kırmızı (tutmadı) kare, solarak
                for &(sn, _) in CIZ_UFUK.iter() {
                    if let Some(u) = ufuklar.iter().find(|u| (u.sn - sn).abs() < 1e-9) {
                        if let Some((ts, (x, y), tuttu)) = u.son_sonuc {
                            let yas = (t - ts) / SONUC_OMRU;
                            // yalnız tutan tahmin gösterilir (yeşil); tutmayanlar ekranı kirletiyordu, oran alt satırda
                            if tuttu && (0.0..1.0).contains(&yas) {
                                tv.dolu(x as i64 - 6, y as i64 - 6, x as i64 + 7, y as i64 + 7, YESIL, (0.9 * (1.0 - yas)) as f32);
                            }
                        }
                    }
                }
                tv.dolu(0, 0, en as i64, 10 * olcek + 4, [0, 0, 0], 0.55);
                let ust = format!(
                    "{fps:4.1} KARE/SN  TIDL {:4.1} MS  {}",
                    s_cik.son_ort(30),
                    if kilit { "KILIT" } else { "ARIYOR" }
                );
                tv.yazi(4, 2, &ust, olcek, BEYAZ);
                let rota: Vec<String> = ufuklar
                    .iter()
                    .filter(|u| CIZ_UFUK.iter().any(|&(sn, _)| (u.sn - sn).abs() < 1e-9))
                    .map(|u| format!("{:.1}S %{:.0} (YERINDE %{:.0})", u.sn, u.kalman.yuzde(), u.yerinde.yuzde()))
                    .collect();
                tv.dolu(0, boy as i64 - 10 * olcek - 4, en as i64, boy as i64, [0, 0, 0], 0.55);
                tv.yazi(4, boy as i64 - 9 * olcek - 2, &format!("ROTA ISABET {}  DAIRE %90", rota.join("  ")), olcek, TURUNCU);
            }
            let a3 = Instant::now();

            // yayın
            if let Some(hedef) = yayin.as_deref() {
                if cikis.is_none() {
                    let (host, port) = hedef.rsplit_once(':').context("--yayin HOST:PORT biçiminde olmalı")?;
                    let tanim = format!(
                        "appsrc name=ver is-live=true do-timestamp=true format=time \
                         caps=video/x-raw,format=RGB,width={},height={},framerate=30/1 \
                         ! queue max-size-buffers=2 leaky=downstream ! videoconvert ! video/x-raw,format=NV12 \
                         ! v4l2h264enc extra-controls=\"controls,frame_level_rate_control_enable=1,video_bitrate={bit},video_gop_size=30\" \
                         ! h264parse config-interval=1 ! mpegtsmux ! udpsink host={host} port={port} sync=false",
                        h.en, h.boy, bit = bit_hizi);
                    eprintln!("yayın: udp://{host}:{port}  (Mac: ffplay -fflags nobuffer -flags low_delay udp://@:{port})");
                    cikis = Some(gst.cikis(&tanim)?);
                }
                if let Some(c) = cikis.as_ref() {
                    if let Err(e) = c.it(&h.rgb) {
                        eprintln!("yayın hatası: {e}");
                    }
                }
            }
            let a4 = Instant::now();

            if islenen >= 10 {
                // ilk 10 kare ısınma
                s_cek.push(h.sure_cek);
                s_coz.push(h.sure_coz);
                s_haz.push(h.sure_hazirla);
                s_cik.push((a1 - a0).as_secs_f64() * 1e3);
                s_takip.push((a2 - a1).as_secs_f64() * 1e3);
                s_ciz.push((a3 - a2).as_secs_f64() * 1e3);
                s_yay.push((a4 - a3).as_secs_f64() * 1e3);
                s_uc.push((a4 - h.yakalama).as_secs_f64() * 1e3);
                ilk_t.get_or_insert(t);
                son_t = t;
            } else {
                s_cik.push((a1 - a0).as_secs_f64() * 1e3);
                if islenen == 9 {
                    s_cik.clear();
                }
            }
            islenen += 1;
            if islenen % 150 == 0 {
                eprintln!("{islenen} kare, {fps:.1} kare/sn, kilitli {kilitli}");
            }
        }
        if sigorta::durdurulsun() {
            // Ctrl-C/SIGTERM: telefon akışını önce biz keselim; kaynak EOS üretsin, kod çözücü boşalsın
            // (yarım işle kapatılan wave5 kod çözücü süreci öldürülemez bırakıyordu, 01.12.2026).
            crate::gst::tcp_soketlerini_kes();
        }
        sigorta::dur();
        if let Some(c) = cikis.take() {
            if !c.kapat(Duration::from_secs(3)) {
                eprintln!("UYARI: yayın boru hattı 3 sn içinde kapanmadı");
            }
        }
        let _ = kamera.join();
        Ok(())
    })?;

    let olculen = s_uc.n;
    let sure = (son_t - ilk_t.unwrap_or(son_t)).max(1e-6);
    let rota: Value = ufuklar
        .iter()
        .map(|u| (format!("{:.1}", u.sn), json!({"kalman": u.kalman.json(), "yerinde_kalir": u.yerinde.json()})))
        .collect::<serde_json::Map<_, _>>()
        .into();
    let ozet = json!({
        "kaynak": kaynak,
        "boru_hatti": tanim,
        "islenen_kare": islenen,
        "olculen_kare": olculen,
        "islenen_kare_sn": ((olculen.saturating_sub(1)) as f64 / sure * 10.0).round() / 10.0,
        "atlanan_eski_kare": yuva.ezilen(),
        "kilitli_kare": kilitli,
        "kilit_sayisi": kilit_sayisi,
        "tespitli_kare_esik_0_3": tespitli,
        "yasaklanan_sabit_nesne": yasak.len(),
        "kip": kip_adi,
        "sureler": {
            "kamera_bekleme": sure_ozeti(&s_cek),
            "cozme": sure_ozeti(&s_coz),
            "hazirlama": sure_ozeti(&s_haz),
            "tidl_ve_cozme": sure_ozeti(&s_cik),
            "takip_rota": sure_ozeti(&s_takip),
            "cizim": sure_ozeti(&s_ciz),
            "yayin": sure_ozeti(&s_yay),
            "uctan_uca_karttaki": sure_ozeti(&s_uc),
        },
        "rota": rota,
    });
    std::fs::write(&sonuc_yolu, serde_json::to_string_pretty(&ozet)?)?;
    println!("{}", serde_json::to_string_pretty(&ozet)?);
    eprintln!("özet → {sonuc_yolu}");
    drop(ded); // hızlandırıcıyı (TIDLRT_delete) boru hatlarından bağımsız, önce serbest bırak
    if !giris.kapat(Duration::from_secs(3)) {
        eprintln!("UYARI: giriş boru hattı 3 sn içinde kapanmadı (ölçekleyici); süreç yine de çıkıyor");
    }
    Ok(())
}
