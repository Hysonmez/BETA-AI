//! Görüntüyü modele hazırlar: YOLOX `ValTransform(legacy=False)` ile aynı.
//! En-boy oranı korunarak `boyut × boyut` kareye küçültülür, sol üst köşeye yaslanır, kalan yer 114 ile
//! doldurulur. Kanal sırası BGR (model OpenCV ile okunan görüntülerle eğitildi), düzen CHW, tür f32,
//! normalizasyon yok (0–255).

/// Giriş görüntüsü: satır satır, piksel başına 3 bayt.
pub struct Goruntu<'a> {
    pub veri: &'a [u8],
    pub en: usize,
    pub boy: usize,
    /// true: baytlar R,G,B sırasında (ör. `image` kütüphanesi); false: B,G,R (OpenCV).
    pub rgb: bool,
}

/// Hazırlanmış giriş ve özgün görüntüye dönüş oranı (`kutu_ozgun = kutu_model / oran`).
pub struct Hazir {
    pub chw: Vec<f32>,
    pub oran: f64,
}

/// Sabit noktalı ağırlık bitleri: OpenCV'nin `INTER_RESIZE_COEF_BITS` değeri (8 bitlik görüntüde 2048).
const KATSAYI_BIT: i32 = 11;
const KATSAYI: i32 = 1 << KATSAYI_BIT;

/// Hızlı sürüm (25.11.2026): `hazirla_basit` ile aynı örnekleme noktaları, ama OpenCV gibi tam sayılı
/// (11 bit sabit noktalı) ağırlıklar ve satırlar çekirdeklere bölünmüş. Kartta eski sürüm 33,6 ms sürüyordu
/// (skaler f32, dağınık yazım); Python/OpenCV 16,6 ms. Sonuç eski sürümle en fazla ±1 farklı.
pub fn hazirla(g: &Goruntu, boyut: usize) -> Hazir {
    let oran = f64::min(boyut as f64 / g.boy as f64, boyut as f64 / g.en as f64);
    let yeni_en = ((g.en as f64 * oran) as usize).max(1);
    let yeni_boy = ((g.boy as f64 * oran) as usize).max(1);
    let alan = boyut * boyut;
    let mut chw = vec![114.0f32; 3 * alan];

    let olcek_x = g.en as f64 / yeni_en as f64;
    let olcek_y = g.boy as f64 / yeni_boy as f64;
    // Sütun tablosu: kaynak bayt konumları (×3 hazır) ve tam sayılı ağırlık
    let sutunlar: Vec<(usize, usize, i32)> = (0..yeni_en)
        .map(|x| {
            let (x0, x1, a) = ornek(x, olcek_x, g.en);
            (x0 * 3, x1 * 3, (a * KATSAYI as f32).round() as i32)
        })
        .collect();
    let (kb, kg, kr) = if g.rgb { (2, 1, 0) } else { (0, 1, 2) };
    let satir_uzunlugu = g.en * 3;

    // Çıktı düzlemleri (B, G, R) satır parçalarına bölünüp iş parçacıklarına dağıtılır
    let is_sayisi = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
    let parca = yeni_boy.div_ceil(is_sayisi);
    let (pb, kalan) = chw.split_at_mut(alan);
    let (pg, pr) = kalan.split_at_mut(alan);
    let satir_isle = |y: usize, ob: &mut [f32], og: &mut [f32], or: &mut [f32]| {
        let (y0, y1, ay) = ornek(y, olcek_y, g.boy);
        let wy = (ay * KATSAYI as f32).round() as i32;
        let s0 = &g.veri[y0 * satir_uzunlugu..(y0 + 1) * satir_uzunlugu];
        let s1 = &g.veri[y1 * satir_uzunlugu..(y1 + 1) * satir_uzunlugu];
        for (x, &(a0, a1, wx)) in sutunlar.iter().enumerate() {
            let karistir = |k: usize| -> f32 {
                let ust = s0[a0 + k] as i32 * (KATSAYI - wx) + s0[a1 + k] as i32 * wx;
                let alt = s1[a0 + k] as i32 * (KATSAYI - wx) + s1[a1 + k] as i32 * wx;
                // (ust·(1−wy) + alt·wy) / 2^22, yuvarlayarak; 8 bit aralığında kalır
                ((ust * (KATSAYI - wy) + alt * wy + (1 << (2 * KATSAYI_BIT - 1))) >> (2 * KATSAYI_BIT)) as f32
            };
            ob[x] = karistir(kb);
            og[x] = karistir(kg);
            or[x] = karistir(kr);
        }
    };
    std::thread::scope(|s| {
        let parcalar = pb
            .chunks_mut(parca * boyut)
            .zip(pg.chunks_mut(parca * boyut))
            .zip(pr.chunks_mut(parca * boyut))
            .enumerate();
        for (i, ((cb, cg), cr)) in parcalar {
            let bas = i * parca;
            if bas >= yeni_boy {
                break;
            }
            let son = (bas + parca).min(yeni_boy);
            let satir_isle = &satir_isle;
            s.spawn(move || {
                for y in bas..son {
                    let o = (y - bas) * boyut;
                    satir_isle(y, &mut cb[o..o + yeni_en], &mut cg[o..o + yeni_en], &mut cr[o..o + yeni_en]);
                }
            });
        }
    });
    Hazir { chw, oran }
}

/// İlk (basit, skaler f32) sürüm: doğruluk karşılaştırması için tutuluyor.
/// `cv2.resize(..., INTER_LINEAR)` ile aynı örnekleme noktaları (piksel merkezleri hizalı) ve kenar
/// kuralı. OpenCV 8 bitte sabit noktalı ağırlık kullandığı için tek tek piksellerde ±1–2 fark olabilir;
/// model çıktısına etkisi ihmal edilebilir (testte ölçülür).
pub fn hazirla_basit(g: &Goruntu, boyut: usize) -> Hazir {
    let oran = f64::min(boyut as f64 / g.boy as f64, boyut as f64 / g.en as f64);
    let yeni_en = (g.en as f64 * oran) as usize;
    let yeni_boy = (g.boy as f64 * oran) as usize;
    let alan = boyut * boyut;
    let mut chw = vec![114.0f32; 3 * alan];

    // Yatay örnekleme tablosu (her hedef sütun için kaynak sütun ve ağırlık)
    let olcek_x = g.en as f64 / yeni_en as f64;
    let olcek_y = g.boy as f64 / yeni_boy as f64;
    let sutunlar: Vec<(usize, usize, f32)> = (0..yeni_en).map(|x| ornek(x, olcek_x, g.en)).collect();
    // Kanal eşlemesi: çıktı B,G,R düzlemleri
    let (b, gk, r) = if g.rgb { (2, 1, 0) } else { (0, 1, 2) };
    let kanal = [b, gk, r];
    let satir_uzunlugu = g.en * 3;

    for y in 0..yeni_boy {
        let (y0, y1, ay) = ornek(y, olcek_y, g.boy);
        let s0 = &g.veri[y0 * satir_uzunlugu..(y0 + 1) * satir_uzunlugu];
        let s1 = &g.veri[y1 * satir_uzunlugu..(y1 + 1) * satir_uzunlugu];
        for (x, &(x0, x1, ax)) in sutunlar.iter().enumerate() {
            for (c, &kc) in kanal.iter().enumerate() {
                let p00 = s0[x0 * 3 + kc] as f32;
                let p01 = s0[x1 * 3 + kc] as f32;
                let p10 = s1[x0 * 3 + kc] as f32;
                let p11 = s1[x1 * 3 + kc] as f32;
                let ust = p00 + (p01 - p00) * ax;
                let alt = p10 + (p11 - p10) * ax;
                let v = ust + (alt - ust) * ay;
                // cv2 sonucu uint8'e yuvarlar; aynısını yap (eğitimde de böyleydi)
                chw[c * alan + y * boyut + x] = v.round().clamp(0.0, 255.0);
            }
        }
    }
    Hazir { chw, oran }
}

/// OpenCV INTER_LINEAR: kaynak koordinat = (hedef + 0.5) · ölçek − 0.5, kenarda son piksele kenetle.
fn ornek(hedef: usize, olcek: f64, kaynak_uzunluk: usize) -> (usize, usize, f32) {
    let f = (hedef as f64 + 0.5) * olcek - 0.5;
    let mut s = f.floor();
    let mut a = (f - s) as f32;
    if s < 0.0 {
        s = 0.0;
        a = 0.0;
    }
    let s = s as usize;
    if s >= kaynak_uzunluk - 1 {
        return (kaynak_uzunluk - 1, kaynak_uzunluk - 1, 0.0);
    }
    (s, s + 1, a)
}
