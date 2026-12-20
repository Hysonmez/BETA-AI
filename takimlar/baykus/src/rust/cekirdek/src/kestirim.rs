//! Kısa ufuklu rota tahmini: sabit hız Kalman filtresi (Python `kestirim/kalman.py` KalmanCV ile aynı model).
//!
//! Durum [x, y, vx, vy] (piksel, piksel/sn), ölçüm [x, y]. Denetimde (23.11.2026) FRED etiket izlerinde
//! 0,8 sn ufukta sabit hız Kalman 96 px hata verdi; eski 6 kollu "en olası kol" 133 px, "yerinde durur"
//! 134 px. 1 saniyenin ötesi tahmin edilebilir değil: önerilen ufuk 0,4–0,5 sn.

type M4 = [[f64; 4]; 4];

#[derive(Clone, Copy, Debug)]
pub struct KalmanCV {
    x: [f64; 4],
    p: M4,
    t: f64,
    /// Beyaz ivme gürültüsü (piksel/sn²): drone'un ne kadar sert hız değiştirebildiği.
    pub ivme_std: f64,
    /// Ölçüm (tespit merkezi) gürültüsü, piksel.
    pub olcum_std: f64,
}

fn carp(a: &M4, b: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

fn devrik(a: &M4) -> M4 {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            c[i][j] = a[j][i];
        }
    }
    c
}

fn gecis(dt: f64) -> M4 {
    [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
}

fn surec(dt: f64, ivme_std: f64) -> M4 {
    let q = ivme_std * ivme_std;
    let (d2, d3, d4) = (dt * dt, dt * dt * dt, dt * dt * dt * dt);
    [
        [q * d4 / 4.0, 0.0, q * d3 / 2.0, 0.0],
        [0.0, q * d4 / 4.0, 0.0, q * d3 / 2.0],
        [q * d3 / 2.0, 0.0, q * d2, 0.0],
        [0.0, q * d3 / 2.0, 0.0, q * d2],
    ]
}

impl KalmanCV {
    pub const VARSAYILAN_IVME: f64 = 400.0;
    pub const VARSAYILAN_OLCUM: f64 = 2.0;

    /// İlk ölçümle başlatır (hız bilinmiyor: 0, belirsizliği büyük).
    pub fn baslat(t: f64, z: (f64, f64), ivme_std: f64, olcum_std: f64) -> Self {
        let r = olcum_std * olcum_std;
        let hv = 300.0 * 300.0;
        let mut p = [[0.0; 4]; 4];
        p[0][0] = r;
        p[1][1] = r;
        p[2][2] = hv;
        p[3][3] = hv;
        Self { x: [z.0, z.1, 0.0, 0.0], p, t, ivme_std, olcum_std }
    }

    fn ilerlet(&mut self, dt: f64) {
        if dt <= 0.0 {
            return;
        }
        let f = gecis(dt);
        let x = self.x;
        self.x = [x[0] + dt * x[2], x[1] + dt * x[3], x[2], x[3]];
        let q = surec(dt, self.ivme_std);
        let fp = carp(&f, &self.p);
        let mut p = carp(&fp, &devrik(&f));
        for i in 0..4 {
            for j in 0..4 {
                p[i][j] += q[i][j];
            }
        }
        self.p = p;
    }

    /// `t` anındaki ölçümle günceller (önce o ana kadar ilerletir).
    pub fn guncelle(&mut self, t: f64, z: (f64, f64)) {
        self.ilerlet(t - self.t);
        self.t = t;
        let r = self.olcum_std * self.olcum_std;
        // S = H P Hᵀ + R (2×2), K = P Hᵀ S⁻¹ (4×2)
        let (s00, s01, s10, s11) = (self.p[0][0] + r, self.p[0][1], self.p[1][0], self.p[1][1] + r);
        let det = s00 * s11 - s01 * s10;
        if det.abs() < 1e-12 {
            return;
        }
        let (i00, i01, i10, i11) = (s11 / det, -s01 / det, -s10 / det, s00 / det);
        let mut k = [[0.0; 2]; 4];
        for (i, ki) in k.iter_mut().enumerate() {
            ki[0] = self.p[i][0] * i00 + self.p[i][1] * i10;
            ki[1] = self.p[i][0] * i01 + self.p[i][1] * i11;
        }
        let y = (z.0 - self.x[0], z.1 - self.x[1]);
        for (i, ki) in k.iter().enumerate() {
            self.x[i] += ki[0] * y.0 + ki[1] * y.1;
        }
        // Joseph biçimi: P = (I-KH) P (I-KH)ᵀ + K R Kᵀ
        let mut ikh = [[0.0; 4]; 4];
        for (i, satir) in ikh.iter_mut().enumerate() {
            satir[i] = 1.0;
            satir[0] -= k[i][0];
            satir[1] -= k[i][1];
        }
        let mut p = carp(&carp(&ikh, &self.p), &devrik(&ikh));
        for i in 0..4 {
            for j in 0..4 {
                p[i][j] += r * (k[i][0] * k[j][0] + k[i][1] * k[j][1]);
            }
        }
        self.p = p;
    }

    /// Son güncellemeden `ufuk` saniye sonraki beklenen konum.
    pub fn tahmin(&self, ufuk: f64) -> (f64, f64) {
        (self.x[0] + self.x[2] * ufuk, self.x[1] + self.x[3] * ufuk)
    }

    /// Son güncellemenin zamanı.
    pub fn zaman(&self) -> f64 {
        self.t
    }

    /// Kestirilen hız (piksel/sn).
    pub fn hiz(&self) -> (f64, f64) {
        (self.x[2], self.x[3])
    }

    /// `ufuk` saniye sonraki konum belirsizliği (1σ, piksel; x ve y'nin ortalaması).
    pub fn belirsizlik(&self, ufuk: f64) -> f64 {
        let mut k = *self;
        k.ilerlet(ufuk);
        ((k.p[0][0] + k.p[1][1]) / 2.0).max(0.0).sqrt()
    }
}

#[cfg(test)]
mod testler {
    use super::*;

    #[test]
    fn sabit_hizli_hareketi_ogrenir() {
        // 30 kare/sn, 120 px/sn sağa, 60 px/sn aşağı
        let mut k = KalmanCV::baslat(0.0, (100.0, 200.0), 400.0, 2.0);
        for i in 1..=30 {
            let t = i as f64 / 30.0;
            k.guncelle(t, (100.0 + 120.0 * t, 200.0 + 60.0 * t));
        }
        let (vx, vy) = k.hiz();
        assert!((vx - 120.0).abs() < 5.0 && (vy - 60.0).abs() < 5.0, "hız {vx:.1}, {vy:.1}");
        let (x, y) = k.tahmin(0.4);
        assert!((x - (100.0 + 120.0 * 1.4)).abs() < 3.0 && (y - (200.0 + 60.0 * 1.4)).abs() < 3.0);
        assert!(k.belirsizlik(0.8) > k.belirsizlik(0.2));
    }

    #[test]
    fn duran_hedefte_hiz_sifira_yakin() {
        let mut k = KalmanCV::baslat(0.0, (50.0, 50.0), 400.0, 2.0);
        for i in 1..=20 {
            k.guncelle(i as f64 / 20.0, (50.0, 50.0));
        }
        let (vx, vy) = k.hiz();
        assert!(vx.abs() < 1.0 && vy.abs() < 1.0);
    }
}
