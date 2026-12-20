//! SPARK sürümüyle (spark/) bit bit karşılaştırma verisi: ön işleme (`hazirla`), çözme (`coz`) ve
//! ortalama kesinlik (`ortalama_kesinlik`). Deterministik rastgele girdiler ve Rust sonuçları
//! rust/testdata/spark_goruntu.txt'ye yazılır; `spark/sinama/sinama_goruntu` aynı dosyayı okuyup kanıtlanmış
//! SPARK işlevleriyle aynı sonucu (bit bit) bulduğunu denetler.
//! Kayıpsız ondalık yazım: f32 {:.9e}, f64 {:.17e}; ön işleme çıktısı tam sayı değerli olduğu için tam sayı.

use cekirdek::cozme::coz;
use cekirdek::metrik::{ortalama_kesinlik, GercekKutu, TahminKutu};
use cekirdek::on_isleme::{hazirla, Goruntu};
use std::fmt::Write as _;
use std::path::PathBuf;

fn veri(ad: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata").join(ad)
}

/// xorshift64 (altin.rs ile aynı tür üreteç), [0, 1) f64.
struct Rastgele(u64);

impl Rastgele {
    fn u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn aralik(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.f()
    }
    fn tam(&mut self, n: usize) -> usize {
        (self.f() * n as f64) as usize % n.max(1)
    }
}

fn on_isleme_bolumu(r: &mut Rastgele, out: &mut String) {
    // (en, boy, boyut, rgb): küçültme, büyütme, 1x1, ince uzun, oranı 1'e yakın
    let vakalar: [(usize, usize, usize, bool); 9] = [
        (160, 120, 96, true),
        (120, 160, 96, false),
        (50, 30, 128, true),
        (1, 1, 32, false),
        (7, 300, 64, true),
        (333, 77, 160, false),
        (640, 360, 320, true),
        (257, 255, 256, false),
        (300, 7, 64, true),
    ];
    writeln!(out, "{}", vakalar.len()).unwrap();
    for (v, &(en, boy, boyut, rgb)) in vakalar.iter().enumerate() {
        // Yarısı tamamen rastgele, yarısı yumuşak geçişli + gürültü (gerçek görüntüye benzer)
        let veri: Vec<u8> = (0..en * boy * 3)
            .map(|i| {
                if v % 2 == 0 {
                    (r.u64() >> 56) as u8
                } else {
                    let (x, y, k) = ((i / 3) % en, (i / 3) / en, i % 3);
                    let temel = (x * 255 / en.max(1) + y * 128 / boy.max(1) + k * 40) as f64;
                    (temel + r.aralik(-20.0, 20.0)).clamp(0.0, 255.0) as u8
                }
            })
            .collect();
        let g = Goruntu { veri: &veri, en, boy, rgb };
        let h = hazirla(&g, boyut);
        writeln!(out, "{en} {boy} {boyut} {}", rgb as u8).unwrap();
        let baytlar: Vec<String> = veri.iter().map(|b| b.to_string()).collect();
        writeln!(out, "{}", baytlar.join(" ")).unwrap();
        writeln!(out, "{:.17e}", h.oran).unwrap();
        let degerler: Vec<String> = h
            .chw
            .iter()
            .map(|&d| {
                assert_eq!(d, d.round(), "ön işleme çıktısı tam sayı değerli olmalı");
                (d as i32).to_string()
            })
            .collect();
        writeln!(out, "{}", degerler.join(" ")).unwrap();
    }
}

fn cozme_bolumu(r: &mut Rastgele, out: &mut String) {
    // (boyut, eşik, nms eşiği, oran, eşit skorlu küme ekle)
    let vakalar: [(usize, f32, f64, f64, bool); 9] = [
        (640, 0.25, 0.45, 0.5, false),
        (320, 0.5, 0.65, 0.08, false),
        (96, 0.0, 0.5, 1.0, false),
        (64, 1.0, 0.45, 2.0, false),
        (160, 0.05, 0.3, 1.0 / 3.0, false),
        (100, 0.3, 0.5, 0.7, false),
        (32, 0.02, 0.45, 0.0625, false),
        (640, 0.2, 0.45, 0.3, true),
        (320, 0.7, 0.9, 1.5, true),
    ];
    // expf taşma sınırı çevresi ve doymuş sigmoid değerleri
    let ozel: [f32; 8] = [-100.0, -88.72283172607421875, -88.72283935546875, -88.7228, -87.5, 30.0, 100.0, 17.0];
    writeln!(out, "{}", vakalar.len()).unwrap();
    for &(boyut, esik, nms_esik, oran, esit) in &vakalar {
        let mut cikislar: Vec<Vec<f32>> = Vec::new();
        for adim in [8usize, 16, 32] {
            let n = boyut / adim;
            let alan = n * n;
            let mut kutu = vec![0f32; 4 * alan];
            for i in 0..alan {
                kutu[i] = r.aralik(-2.0, 3.0) as f32;
                kutu[alan + i] = r.aralik(-2.0, 3.0) as f32;
                for c in 2..4 {
                    kutu[c * alan + i] =
                        if r.f() < 0.1 { r.aralik(-14.0, 14.0) as f32 } else { r.aralik(-1.0, 4.0) as f32 };
                }
            }
            // Güven: çoğu eşik altı; bir kısmı eşik üstü; birkaçı doymuş (σ = 1, eşik 1,0 vakası için)
            let mut guven: Vec<f32> = (0..alan)
                .map(|_| {
                    let u = r.f();
                    if u < 0.015 {
                        [17.0, 30.0, 100.0][r.tam(3)]
                    } else if u < 0.06 {
                        r.aralik(-3.0, 8.0) as f32
                    } else {
                        r.aralik(-14.0, -3.0) as f32
                    }
                })
                .collect();
            let mut sinif: Vec<f32> = (0..alan)
                .map(|_| if r.f() < 0.05 { ozel[r.tam(ozel.len())] } else { r.aralik(-6.0, 9.0) as f32 })
                .collect();
            if esik >= 1.0 {
                // σ(g)·σ(s) = 1,0 tam: yalnız iki logit de doymuşsa eşik 1,0'ı geçer
                for i in 0..alan {
                    if guven[i] >= 17.0 {
                        sinif[i] = 30.0;
                    }
                }
            }
            if esit {
                // Komşu hücrelerde birebir aynı skor (kararlı sıralama ve NMS sırası sınanır)
                for i in 0..alan {
                    if (i % n) % 5 < 2 && (i / n) % 4 == 1 {
                        guven[i] = 2.0;
                        sinif[i] = 1.5;
                    }
                }
            }
            cikislar.push(kutu);
            cikislar.push(guven);
            cikislar.push(sinif);
        }
        let dilimler: Vec<&[f32]> = cikislar.iter().map(|v| v.as_slice()).collect();
        let sonuc = coz(&dilimler, boyut, esik, nms_esik, oran);
        let toplam: usize = cikislar.iter().map(|v| v.len()).sum();
        writeln!(out, "{boyut} {esik:.9e} {nms_esik:.17e} {oran:.17e} {toplam}").unwrap();
        for v in &cikislar {
            let s: Vec<String> = v.iter().map(|x| format!("{x:.9e}")).collect();
            writeln!(out, "{}", s.join(" ")).unwrap();
        }
        writeln!(out, "{}", sonuc.len()).unwrap();
        for t in &sonuc {
            writeln!(
                out,
                "{:.9e} {:.17e} {:.17e} {:.17e} {:.17e}",
                t.skor, t.kutu[0], t.kutu[1], t.kutu[2], t.kutu[3]
            )
            .unwrap();
        }
    }
}

fn metrik_bolumu(r: &mut Rastgele, out: &mut String) {
    let vaka = 80;
    writeln!(out, "{vaka}").unwrap();
    for v in 0..vaka {
        let iou_esik = [0.5, 0.75, 0.3, 0.95, 1.0][v % 5];
        let mut gercek: Vec<GercekKutu> = Vec::new();
        let mut tahmin: Vec<TahminKutu> = Vec::new();
        let goruntu_sayisi = 1 + r.tam(15);
        let mut kimlikler: Vec<i64> = Vec::new();
        while kimlikler.len() < goruntu_sayisi {
            let k = r.tam(60) as i64;
            if !kimlikler.contains(&k) {
                kimlikler.push(k);
            }
        }
        for (gi, &id) in kimlikler.iter().enumerate() {
            // Özel durumlar: 70 → hiç gerçek yok; 71 → hepsi kalabalık; 72 → hiç tahmin yok
            let g_sayisi = if v == 70 { 0 } else { r.tam(7) };
            let mut merkezler = Vec::new();
            for _ in 0..g_sayisi {
                let (w, h) = if r.f() < 0.05 { (0.0, r.aralik(1.0, 50.0)) } else { (r.aralik(4.0, 120.0), r.aralik(4.0, 90.0)) };
                let (x, y) = (r.aralik(0.0, 1800.0), r.aralik(0.0, 1000.0));
                let kalabalik = v == 71 || r.f() < 0.12;
                gercek.push(GercekKutu { goruntu: id, kutu: [x, y, w, h], kalabalik });
                merkezler.push((x, y, w, h));
            }
            let t_sayisi = if v == 72 { 0 } else if gi == 0 && v % 7 == 3 { 105 + r.tam(30) } else { r.tam(12) };
            for _ in 0..t_sayisi {
                let kutu = if !merkezler.is_empty() && r.f() < 0.7 {
                    let (x, y, w, h) = merkezler[r.tam(merkezler.len())];
                    let s = r.aralik(0.0, 0.4);
                    [
                        x + w * r.aralik(-s, s),
                        y + h * r.aralik(-s, s),
                        (w * r.aralik(1.0 - s, 1.0 + s)).max(0.0),
                        (h * r.aralik(1.0 - s, 1.0 + s)).max(0.0),
                    ]
                } else {
                    [r.aralik(0.0, 1800.0), r.aralik(0.0, 1000.0), r.aralik(2.0, 100.0), r.aralik(2.0, 100.0)]
                };
                let skor = if r.f() < 0.3 { (r.f() * 10.0).round() / 10.0 } else { r.f() };
                tahmin.push(TahminKutu { goruntu: id, skor, kutu });
            }
        }
        // Giriş sırası karışık (görüntüler iç içe)
        for i in (1..gercek.len()).rev() {
            let j = r.tam(i + 1);
            gercek.swap(i, j);
        }
        for i in (1..tahmin.len()).rev() {
            let j = r.tam(i + 1);
            tahmin.swap(i, j);
        }
        let ap = ortalama_kesinlik(&gercek, &tahmin, iou_esik);
        writeln!(out, "{} {} {iou_esik:.17e}", gercek.len(), tahmin.len()).unwrap();
        for g in &gercek {
            writeln!(
                out,
                "{} {:.17e} {:.17e} {:.17e} {:.17e} {}",
                g.goruntu, g.kutu[0], g.kutu[1], g.kutu[2], g.kutu[3], g.kalabalik as u8
            )
            .unwrap();
        }
        for t in &tahmin {
            writeln!(
                out,
                "{} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
                t.goruntu, t.skor, t.kutu[0], t.kutu[1], t.kutu[2], t.kutu[3]
            )
            .unwrap();
        }
        writeln!(out, "{ap:.17e}").unwrap();
    }
}

#[test]
fn spark_goruntu_verisi_yaz() {
    let mut r = Rastgele(0x2545_F491_4F6C_DD1D);
    let mut out = String::new();
    on_isleme_bolumu(&mut r, &mut out);
    cozme_bolumu(&mut r, &mut out);
    metrik_bolumu(&mut r, &mut out);
    std::fs::write(veri("spark_goruntu.txt"), out).unwrap();
}
