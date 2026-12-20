//! Tek hedef izleyici ve çok kollu rota tahmini (`araclar/rota.py` `Izci` ile birebir aynı).
//!
//! İzleyici: her karede tespitler arasından, önceki harekete göre beklenen noktaya en yakın olanı seçer
//! (kapı dışındaysa almaz; birkaç kare kaybolunca en güvenli tespitle yeniden başlar ve eski izi siler).
//! Rota: son ~0,6 sn'den hız, son ~1,2 sn'den dönüş hızı kestirilir; şimdiki dönüş hızının çevresinde
//! 5 kol (±25°/sn, ±55°/sn) ve ivmeli bir kol (ikinci derece uydurma) üretilir. Fizik tabanlı ilk sürüm,
//! öğrenilmiş değil.

use std::collections::VecDeque;
use std::f64::consts::PI;

use crate::kestirim::KalmanCV;
use crate::Tespit;

#[derive(Clone, Copy, Debug)]
struct Kayit {
    t: f64,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
}

/// Bir rota kolu: noktalar (ekran koordinatı), ağırlık (1 = en olası) ve son kutunun boyu.
#[derive(Clone, Debug)]
pub struct Kol {
    pub noktalar: Vec<(f64, f64)>,
    pub agirlik: f64,
    pub boyut: (f64, f64),
}

struct Hiz {
    vx: f64,
    vy: f64,
    x0: f64,
    y0: f64,
}

/// İzleyici ayarları. `Izci::new(n)` eski davranışı verir (Python `rota.py` ile birebir): tespitler
/// dışarıda tek eşikle süzülür, kayıp sınırı kare sayısıdır. `IzciAyar::onerilen()` kartta kullanılan
/// sürüm: kayıp sınırı saniye (kare hızından bağımsız) ve çift eşik (başlatmak için güçlü tespit, iz
/// sürerken beklenen yerin yakınında zayıf tespit de yeter).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IzciAyar {
    /// Kare cinsinden kayıp sınırı (`kayip_suresi` yoksa kullanılır).
    pub kayip_siniri: usize,
    /// Saniye cinsinden kayıp sınırı: son görülmeden bu kadar sonra iz silinir; yarısından sonra en
    /// güvenli tespitle yeniden başlanır.
    pub kayip_suresi: Option<f64>,
    /// Yeni iz başlatmak / yeniden yakalamak için en düşük güven.
    pub baslatma_esigi: f32,
    /// İz sürerken beklenen yerin yakınında kabul edilen en düşük güven.
    pub takip_esigi: f32,
}

impl IzciAyar {
    pub fn eski(kayip_siniri: usize) -> Self {
        Self { kayip_siniri, kayip_suresi: None, baslatma_esigi: 0.0, takip_esigi: 0.0 }
    }
    pub fn onerilen() -> Self {
        Self { kayip_siniri: 12, kayip_suresi: Some(0.6), baslatma_esigi: 0.3, takip_esigi: 0.1 }
    }
}

pub struct Izci {
    gecmis: VecDeque<Kayit>,
    kayip: usize,
    ayar: IzciAyar,
    /// Kısa ufuklu rota tahmini (yalnız gösterim ve rota ölçümü; seçim mantığını etkilemez).
    kalman: Option<KalmanCV>,
}

impl Default for Izci {
    fn default() -> Self {
        Self::new(12)
    }
}

/// Bir karede seçimin sonucu.
enum Secim {
    Yok,
    /// Beklenen yerin yakınındaki tespit (iz sürüyor).
    Eslesti(Tespit),
    /// İz yoktu ya da uzun süre kayıptı: en güvenli tespitle (yeniden) başla.
    Basla(Tespit),
}

impl Izci {
    pub const GECMIS_UZUNLUGU: usize = 90;

    pub fn new(kayip_siniri: usize) -> Self {
        Self::ayarla(IzciAyar::eski(kayip_siniri))
    }

    pub fn ayarla(ayar: IzciAyar) -> Self {
        Self { gecmis: VecDeque::with_capacity(Self::GECMIS_UZUNLUGU), kayip: 0, ayar, kalman: None }
    }

    pub fn ayar(&self) -> IzciAyar {
        self.ayar
    }

    fn son(&self, sn: f64) -> Vec<Kayit> {
        let t0 = self.gecmis.back().map(|k| k.t).unwrap_or(0.0);
        self.gecmis.iter().copied().filter(|k| t0 - k.t <= sn).collect()
    }

    fn hiz(&self) -> Option<Hiz> {
        let a = self.son(0.6);
        if a.len() < 3 || a[a.len() - 1].t - a[0].t < 0.15 {
            return None;
        }
        let t0 = a[a.len() - 1].t;
        let t: Vec<f64> = a.iter().map(|k| k.t - t0).collect();
        let (vx, x0) = dogru_uydur(&t, &a.iter().map(|k| k.cx).collect::<Vec<_>>());
        let (vy, y0) = dogru_uydur(&t, &a.iter().map(|k| k.cy).collect::<Vec<_>>());
        Some(Hiz { vx, vy, x0, y0 })
    }

    /// `t` anında beklenen merkez (geçmiş yoksa None).
    pub fn tahmin(&self, t: f64) -> Option<(f64, f64)> {
        let son = self.gecmis.back()?;
        match self.hiz() {
            None => Some((son.cx, son.cy)),
            Some(h) => {
                let dt = t - son.t;
                Some((h.x0 + h.vx * dt, h.y0 + h.vy * dt))
            }
        }
    }

    /// `t` anında hedefin beklenen kutusu (merkez x, y, en, boy); iz yoksa None. Yakın kırpma için.
    pub fn beklenen_kutu(&self, t: f64) -> Option<(f64, f64, f64, f64)> {
        let son = self.gecmis.back()?;
        let (x, y) = self.tahmin(t)?;
        Some((x, y, son.w, son.h))
    }

    /// Son görülmeden bu yana uzun süre geçti mi (yarı sınır: yeniden yakalama kipi).
    fn uzun_kayip(&self, t: f64) -> bool {
        match (self.ayar.kayip_suresi, self.gecmis.back()) {
            (Some(s), Some(son)) => t - son.t > s / 2.0,
            _ => self.kayip > self.ayar.kayip_siniri / 2,
        }
    }

    fn sec(&self, t: f64, kutular: &[Tespit]) -> Secim {
        let p = self.tahmin(t);
        if p.is_none() || self.uzun_kayip(t) {
            // en güvenli (eşitlikte ilk), başlatma eşiğinin üstündekiler arasından
            let mut en: Option<Tespit> = None;
            for k in kutular.iter().filter(|k| k.skor >= self.ayar.baslatma_esigi) {
                if en.map_or(true, |e| k.skor > e.skor) {
                    en = Some(*k);
                }
            }
            return en.map_or(Secim::Yok, Secim::Basla);
        }
        let p = p.unwrap();
        let son = self.gecmis.back().unwrap();
        let mut kapi = f64::max(60.0, 4.0 * son.w.max(son.h));
        if self.ayar.kayip_suresi.is_some() {
            // kayıp sürdükçe tahmin hatası büyür: kapıyı biraz aç
            kapi *= 1.0 + 2.0 * (t - son.t).max(0.0);
        }
        let en_yakin = |alt: f32, ust: f32| {
            let mut en: Option<(f64, Tespit)> = None;
            for k in kutular.iter().filter(|k| k.skor >= alt && k.skor < ust) {
                let (cx, cy) = k.merkez();
                let d = (cx - p.0).hypot(cy - p.1);
                if en.map_or(true, |(ed, _)| d < ed) {
                    en = Some((d, *k));
                }
            }
            en
        };
        // önce güçlü tespitler (eski kipte eşikler 0: hepsi), sonra zayıflar daha dar kapıyla
        if let Some((d, k)) = en_yakin(self.ayar.baslatma_esigi, f32::INFINITY) {
            if d <= kapi {
                return Secim::Eslesti(k);
            }
        }
        if self.ayar.takip_esigi < self.ayar.baslatma_esigi {
            if let Some((d, k)) = en_yakin(self.ayar.takip_esigi, self.ayar.baslatma_esigi) {
                if d <= kapi * 0.5 {
                    return Secim::Eslesti(k);
                }
            }
        }
        Secim::Yok
    }

    /// Bu tespitlerle iz sürdürülebilir mi (beklenen yerin yakınında kabul edilecek tespit var mı)?
    /// İz varken `false` dönerse yakın kırpma ile ikinci bakış yapmaya değer.
    pub fn eslesen_var(&self, t: f64, kutular: &[Tespit]) -> bool {
        matches!(self.sec(t, kutular), Secim::Eslesti(_))
    }

    /// İz var ve henüz yeniden yakalama kipine düşmedi mi?
    pub fn izliyor(&self, t: f64) -> bool {
        !self.gecmis.is_empty() && !self.uzun_kayip(t)
    }

    /// Bir karenin tespitlerini işler; seçilen tespiti (yoksa None) döndürür.
    pub fn guncelle(&mut self, t: f64, kutular: &[Tespit]) -> Option<Tespit> {
        let secilen = match self.sec(t, kutular) {
            Secim::Yok => None,
            Secim::Eslesti(k) => Some(k),
            Secim::Basla(k) => {
                if !self.gecmis.is_empty() {
                    // yeniden yakalama: eski izle birleştirme (sahte sıçrama hızı)
                    self.gecmis.clear();
                }
                self.kalman = None;
                Some(k)
            }
        };
        match secilen {
            Some(k) => {
                let (cx, cy) = k.merkez();
                let (w, h) = k.boyut();
                if self.gecmis.len() == Self::GECMIS_UZUNLUGU {
                    self.gecmis.pop_front();
                }
                self.gecmis.push_back(Kayit { t, cx, cy, w, h });
                self.kayip = 0;
                match self.kalman.as_mut() {
                    Some(k) => k.guncelle(t, (cx, cy)),
                    None => {
                        self.kalman =
                            Some(KalmanCV::baslat(t, (cx, cy), KalmanCV::VARSAYILAN_IVME, KalmanCV::VARSAYILAN_OLCUM))
                    }
                }
            }
            None => {
                self.kayip += 1;
                let sil = match (self.ayar.kayip_suresi, self.gecmis.back()) {
                    (Some(s), Some(son)) => t - son.t > s,
                    _ => self.kayip > self.ayar.kayip_siniri,
                };
                if sil {
                    self.gecmis.clear();
                    self.kalman = None;
                }
            }
        }
        secilen
    }

    /// Son güncellemeden `ufuk` saniye sonrası için tahmin kutusu (merkez x, y, en, boy), sabit hız Kalman.
    /// Kutu boyu hedefin son boyu; iz yoksa None.
    pub fn kisa_tahmin(&self, ufuk: f64) -> Option<(f64, f64, f64, f64)> {
        let son = self.gecmis.back()?;
        let (x, y) = self.kalman.as_ref()?.tahmin(ufuk);
        Some((x, y, son.w, son.h))
    }

    /// Son `sn` saniyelik iz (merkezler).
    pub fn iz(&self, sn: f64) -> Vec<(f64, f64)> {
        if self.gecmis.is_empty() {
            return vec![];
        }
        self.son(sn).iter().map(|k| (k.cx, k.cy)).collect()
    }

    /// Muhtemel rotalar; hedef duruyorsa ya da kayıpsa boş.
    pub fn rotalar(&self, ufuk: f64, adim: f64) -> Vec<Kol> {
        if self.kayip > 3 || self.gecmis.len() < 4 {
            return vec![];
        }
        let Some(h) = self.hiz() else { return vec![] };
        let hiz = h.vx.hypot(h.vy);
        let son = self.gecmis.back().unwrap();
        let (w, hh) = (son.w, son.h);
        if hiz < f64::max(15.0, 0.5 * w.max(hh)) {
            return vec![];
        }
        let a = self.son(1.2);
        let mut om = 0.0;
        if a.len() >= 8 {
            let y = a.len() / 2;
            let (d1x, d1y) = (a[y].cx - a[0].cx, a[y].cy - a[0].cy);
            let (d2x, d2y) = (a[a.len() - 1].cx - a[y].cx, a[a.len() - 1].cy - a[y].cy);
            if d1x.hypot(d1y) > 3.0 && d2x.hypot(d2y) > 3.0 {
                let mut fark = d2y.atan2(d2x) - d1y.atan2(d1x);
                fark = (fark + PI).rem_euclid(2.0 * PI) - PI;
                om = fark / f64::max(1e-3, (a[a.len() - 1].t - a[0].t) / 2.0);
                om = om.clamp(-120f64.to_radians(), 120f64.to_radians());
            }
        }
        let mut kollar = Vec::with_capacity(6);
        let adim_sayisi = (ufuk / adim) as usize; // Python int(ufuk / adim): 1,2/0,05 → 23
        for (dw, agirlik) in [(0.0, 1.0), (-25.0, 0.6), (25.0, 0.6), (-55.0, 0.3), (55.0, 0.3)] {
            let o = om + f64::to_radians(dw);
            let (mut x, mut y, mut yon) = (h.x0, h.y0, h.vy.atan2(h.vx));
            let mut nok = Vec::with_capacity(adim_sayisi + 1);
            nok.push((x, y));
            for _ in 0..adim_sayisi {
                yon += o * adim;
                x += hiz * yon.cos() * adim;
                y += hiz * yon.sin() * adim;
                nok.push((x, y));
            }
            kollar.push(Kol { noktalar: nok, agirlik, boyut: (w, hh) });
        }
        if a.len() >= 8 && a[a.len() - 1].t - a[0].t > 0.5 {
            let t0 = a[a.len() - 1].t;
            let t: Vec<f64> = a.iter().map(|k| k.t - t0).collect();
            let (mut ax, bx, cx) = parabol_uydur(&t, &a.iter().map(|k| k.cx).collect::<Vec<_>>());
            let (mut ay, by, cy) = parabol_uydur(&t, &a.iter().map(|k| k.cy).collect::<Vec<_>>());
            let sinir = 2.0 * hiz;
            let ivme = (2.0 * ax).hypot(2.0 * ay);
            if ivme > sinir {
                ax *= sinir / ivme;
                ay *= sinir / ivme;
            }
            // np.arange(0, ufuk + 1e-9, adim)
            let n = ((ufuk + 1e-9) / adim).ceil() as usize;
            let nok = (0..n)
                .map(|i| {
                    let s = i as f64 * adim;
                    (cx + bx * s + ax * s * s, cy + by * s + ay * s * s)
                })
                .collect();
            kollar.push(Kol { noktalar: nok, agirlik: 0.8, boyut: (w, hh) });
        }
        kollar
    }

    pub fn kayip(&self) -> usize {
        self.kayip
    }
}

/// En küçük kareler doğrusu: (eğim, kesişim) — `np.polyfit(t, y, 1)`.
fn dogru_uydur(t: &[f64], y: &[f64]) -> (f64, f64) {
    let n = t.len() as f64;
    let mt = t.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (a, b) in t.iter().zip(y) {
        sxy += (a - mt) * (b - my);
        sxx += (a - mt) * (a - mt);
    }
    let egim = sxy / sxx;
    (egim, my - egim * mt)
}

/// İkinci derece en küçük kareler: (a, b, c) ile y = a t² + b t + c — `np.polyfit(t, y, 2)`.
/// Sayısal kararlılık için t ortalamaya göre kaydırılıp çözülür, sonra katsayılar geri çevrilir.
fn parabol_uydur(t: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = t.len() as f64;
    let m = t.iter().sum::<f64>() / n;
    let mut s = [0.0f64; 5]; // Σu^k, k=0..4
    let mut r = [0.0f64; 3]; // Σ y u^k, k=0..2
    for (ti, yi) in t.iter().zip(y) {
        let u = ti - m;
        let mut p = 1.0;
        for k in 0..5 {
            s[k] += p;
            if k < 3 {
                r[k] += yi * p;
            }
            p *= u;
        }
    }
    // Normal denklemler: [[s4 s3 s2],[s3 s2 s1],[s2 s1 s0]] · [a b c] = [r2 r1 r0]
    let mut a = [[s[4], s[3], s[2], r[2]], [s[3], s[2], s[1], r[1]], [s[2], s[1], s[0], r[0]]];
    for i in 0..3 {
        let mut p = i;
        for j in i + 1..3 {
            if a[j][i].abs() > a[p][i].abs() {
                p = j;
            }
        }
        a.swap(i, p);
        for j in i + 1..3 {
            let f = a[j][i] / a[i][i];
            for k in i..4 {
                a[j][k] -= f * a[i][k];
            }
        }
    }
    let mut x = [0.0f64; 3];
    for i in (0..3).rev() {
        let mut v = a[i][3];
        for k in i + 1..3 {
            v -= a[i][k] * x[k];
        }
        x[i] = v / a[i][i];
    }
    let (au, bu, cu) = (x[0], x[1], x[2]);
    // y = au (t−m)² + bu (t−m) + cu
    (au, bu - 2.0 * au * m, au * m * m - bu * m + cu)
}

#[cfg(test)]
mod testler {
    use super::*;

    fn kutu(cx: f64, cy: f64, skor: f32) -> Tespit {
        Tespit { skor, kutu: [cx - 5.0, cy - 5.0, cx + 5.0, cy + 5.0] }
    }

    /// 20 kare/sn, sağa 100 px/sn giden hedefle iz kur.
    fn izli(ayar: IzciAyar) -> (Izci, f64) {
        let mut iz = Izci::ayarla(ayar);
        let mut t = 0.0;
        for i in 0..10 {
            t = i as f64 / 20.0;
            assert!(iz.guncelle(t, &[kutu(100.0 + 100.0 * t, 200.0, 0.8)]).is_some());
        }
        (iz, t)
    }

    #[test]
    fn zayif_tespit_yalniz_iz_surerken_ve_yakinda() {
        let (mut iz, t) = izli(IzciAyar::onerilen());
        let t = t + 0.05;
        let beklenen = 100.0 + 100.0 * t;
        // uzaktaki zayıf tespit alınmaz, yakındaki alınır
        assert!(!iz.eslesen_var(t, &[kutu(beklenen + 150.0, 200.0, 0.15)]));
        assert!(iz.guncelle(t, &[kutu(beklenen + 2.0, 201.0, 0.15)]).is_some());
        // eski kipte aynı zayıf tespit dışarıda süzülmüş olurdu; iz yokken zayıf tespitle başlanmaz
        let mut bos = Izci::ayarla(IzciAyar::onerilen());
        assert!(bos.guncelle(0.0, &[kutu(10.0, 10.0, 0.2)]).is_none());
        assert!(bos.guncelle(0.05, &[kutu(10.0, 10.0, 0.35)]).is_some());
    }

    #[test]
    fn kayip_siniri_saniye() {
        // 0,6 sn sınır: kare hızı ne olursa olsun 0,6 sn'den sonra iz silinir
        for fps in [10.0, 30.0] {
            let mut iz = Izci::ayarla(IzciAyar::onerilen());
            iz.guncelle(0.0, &[kutu(100.0, 100.0, 0.9)]);
            let mut t = 0.0;
            while t < 0.55 {
                t += 1.0 / fps;
                iz.guncelle(t, &[]);
            }
            assert!(!iz.iz(10.0).is_empty(), "{fps} kare/sn: 0,55 sn'de iz silinmemeli");
            while t < 0.65 {
                t += 1.0 / fps;
                iz.guncelle(t, &[]);
            }
            assert!(iz.iz(10.0).is_empty(), "{fps} kare/sn: 0,65 sn'de iz silinmeli");
        }
    }

    #[test]
    fn eski_kip_ayari() {
        assert_eq!(Izci::new(12).ayar(), IzciAyar::eski(12));
    }
}
