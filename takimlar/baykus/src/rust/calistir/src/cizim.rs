//! Kare üzerine çizim (RGB, satır satır): kutu, çizgi, yazı. Dış kütüphane yok; kartta da aynı kod.

pub type Renk = [u8; 3];

pub struct Tuval<'a> {
    pub veri: &'a mut [u8],
    pub en: usize,
    pub boy: usize,
}

impl Tuval<'_> {
    #[inline]
    pub fn nokta(&mut self, x: i64, y: i64, r: Renk) {
        if x >= 0 && y >= 0 && (x as usize) < self.en && (y as usize) < self.boy {
            let i = (y as usize * self.en + x as usize) * 3;
            self.veri[i..i + 3].copy_from_slice(&r);
        }
    }

    pub fn dolu(&mut self, x1: i64, y1: i64, x2: i64, y2: i64, r: Renk, saydamlik: f32) {
        let (x1, x2) = (x1.max(0), x2.min(self.en as i64));
        let (y1, y2) = (y1.max(0), y2.min(self.boy as i64));
        for y in y1..y2 {
            for x in x1..x2 {
                let i = (y as usize * self.en + x as usize) * 3;
                for c in 0..3 {
                    let v = self.veri[i + c] as f32;
                    self.veri[i + c] = (v + (r[c] as f32 - v) * saydamlik) as u8;
                }
            }
        }
    }

    /// Kalın çizgi (Bresenham, her noktada kal×kal kare).
    pub fn cizgi(&mut self, a: (f64, f64), b: (f64, f64), kal: i64, r: Renk) {
        let (mut x0, mut y0, x1, y1) = (a.0 as i64, a.1 as i64, b.0 as i64, b.1 as i64);
        // ekran çok dışındaki noktalar (taşmış rota) için sınır
        let s = 4 * (self.en.max(self.boy) as i64);
        if [x0, y0, x1, y1].iter().any(|v| v.abs() > s) {
            return;
        }
        let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
        let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
        let mut e = dx + dy;
        let h = kal / 2;
        loop {
            for oy in -h..kal - h {
                for ox in -h..kal - h {
                    self.nokta(x0 + ox, y0 + oy, r);
                }
            }
            if x0 == x1 && y0 == y1 {
                break;
            }
            let e2 = 2 * e;
            if e2 >= dy {
                e += dy;
                x0 += sx;
            }
            if e2 <= dx {
                e += dx;
                y0 += sy;
            }
        }
    }

    pub fn kutu(&mut self, k: [f64; 4], kal: i64, r: Renk) {
        let [x1, y1, x2, y2] = k;
        self.cizgi((x1, y1), (x2, y1), kal, r);
        self.cizgi((x2, y1), (x2, y2), kal, r);
        self.cizgi((x2, y2), (x1, y2), kal, r);
        self.cizgi((x1, y2), (x1, y1), kal, r);
    }

    /// Kesik çizgili kutu (tahmin edilen konum, kırpma bölgesi).
    pub fn kesik_kutu(&mut self, k: [f64; 4], kal: i64, r: Renk) {
        let [x1, y1, x2, y2] = k;
        let parca = 8.0 * kal as f64;
        for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))] {
            let l = (b.0 - a.0).hypot(b.1 - a.1);
            let n = (l / parca).ceil().max(1.0) as usize;
            for i in (0..n).step_by(2) {
                let t0 = i as f64 / n as f64;
                let t1 = ((i + 1) as f64 / n as f64).min(1.0);
                let p = |t: f64| (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
                self.cizgi(p(t0), p(t1), kal, r);
            }
        }
    }

    /// 5×7 bitmap yazı (büyük harf; Türkçe harfler ASCII karşılığına çevrilir).
    pub fn yazi(&mut self, x: i64, y: i64, metin: &str, olcek: i64, r: Renk) {
        let mut cx = x;
        for c in metin.chars() {
            if let Some(g) = glif(c) {
                for (sat, bit) in g.iter().enumerate() {
                    for sut in 0..5 {
                        if bit & (0x10 >> sut) != 0 {
                            for oy in 0..olcek {
                                for ox in 0..olcek {
                                    self.nokta(cx + sut * olcek + ox, y + sat as i64 * olcek + oy, r);
                                }
                            }
                        }
                    }
                }
            }
            cx += 6 * olcek;
        }
    }

    pub fn yazi_genisligi(metin: &str, olcek: i64) -> i64 {
        metin.chars().count() as i64 * 6 * olcek
    }
}

/// 2×2 ortalama ile yarıya küçült.
pub fn yariya(veri: &[u8], en: usize, boy: usize) -> Vec<u8> {
    let (e2, b2) = (en / 2, boy / 2);
    let mut v = vec![0u8; e2 * b2 * 3];
    for y in 0..b2 {
        for x in 0..e2 {
            for c in 0..3 {
                let p = |yy: usize, xx: usize| veri[(yy * en + xx) * 3 + c] as u32;
                let s = p(2 * y, 2 * x) + p(2 * y, 2 * x + 1) + p(2 * y + 1, 2 * x) + p(2 * y + 1, 2 * x + 1);
                v[(y * e2 + x) * 3 + c] = ((s + 2) / 4) as u8;
            }
        }
    }
    v
}

fn glif(c: char) -> Option<[u8; 7]> {
    let c = match c {
        'ı' | 'İ' | 'i' => 'I',
        'ş' | 'Ş' => 'S',
        'ğ' | 'Ğ' => 'G',
        'ü' | 'Ü' => 'U',
        'ö' | 'Ö' => 'O',
        'ç' | 'Ç' => 'C',
        c => c.to_ascii_uppercase(),
    };
    Some(match c {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0, 0, 0, 0, 0, 0x0C, 0x0C],
        ',' => [0, 0, 0, 0, 0x0C, 0x04, 0x08],
        ':' => [0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '+' => [0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0],
        '-' => [0, 0, 0, 0x1F, 0, 0, 0],
        '/' => [0, 0x01, 0x02, 0x04, 0x08, 0x10, 0],
        '=' => [0, 0, 0x1F, 0, 0x1F, 0, 0],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        ' ' => [0; 7],
        _ => return None,
    })
}
