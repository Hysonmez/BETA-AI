# Ada/SPARK sürümü

Rust `drone` programının Ada karşılığı. Matematik çekirdeği SPARK ile **kanıtlanmış**, yani çalışma anı
hatası (taşma, dizi sınırı aşımı, sıfıra bölme) olmadığı matematiksel olarak gösterilmiş; Rust ile bit bit
aynı sonuç veriyor.

| Parça | Dosya | Kanıt | Rust ile karşılaştırma |
|---|---|---|---|
| IoU, NMS | `src/drone_spark-geometri` | 4 işlevsel sözleşme dahil | 1000 IoU + 200 NMS aynı |
| Ön işleme (letterbox) | `src/drone_spark-on_isleme` | hata yok | 9/9 görüntü aynı |
| YOLOX çözme + NMS | `src/drone_spark-cozme` | hata yok | 9 vaka, 1868 tespit aynı |
| mAP@0.5 (COCO) | `src/drone_spark-metrik` | sonuç −1 ya da [0,1] | 80/80 aynı |
| Kalman | `src/drone_spark-kestirim` | hata yok | 4971 ölçüm aynı |
| Tek hedef izleyici | `src/drone_spark-izci` | hata yok | 2520 adım aynı |
| Rota tahmini | `src/drone_spark-rota` | hata yok | — |
| Piksel döngüleri (NV12→RGB, nokta, saydam dolgu, çizgi, 5×7 yazı, yarıya küçültme) | `src/drone_spark-piksel` | hata yok | eski kabuk koduyla 1301/1301 aynı, saydam dolgu 48×65536 çift tam tarama (`sinama/sinama_piksel`) |

Kanıt: `alr exec -- gnatprove -P drone_spark.gpr` → 1077 çalışma anı denetimi, 122 ilklendirme, 128 doğrulama, 103 işlevsel sözleşme, 67 sonlanma (toplam 1497, kanıtlanamayan 0; 20.12.2026 yeniden koşuldu; 04.12'de doğrulama kapıları eklendi, 30.11'de 1421).
Kanıtlanmayan güven noktaları: libm'in `exp`, `expf`, `hypot` işlevleri (C kütüphanesi).

Kabuk (`uygulama/`, kanıtsız Ada): JPEG/PNG okuma (GID, saf Ada), YOLO test seti, TIDL-RT (dlopen),
sonuç dosyası ve jüri denetimi, sinyal + bekçi sigortası, canlı kip (GStreamer, turbojpeg, yayın). Canlı kipin tüm piksel döngüleri (NV12 dönüşümü, nokta, saydam dolgu, çizgi, yazı) 26.11.2026'de kanıtlı çekirdeğe taşındı: denetimsiz -O3 derlenir, kabuk ön koşulları çalışma anında sınar. Kartta (telefon 720p, 4 dk video): NV12 14,0 → 7,9 ms, çizim 4,9 → 0,4 ms, kart içi gecikme 76,6 → 54,8 ms (Rust 63,5), 29,8 kare/sn. Not: GNAT'ta Float'Truncation bir kütüphane çağrısıdır (System.Fat_Flt); sıcak döngüde kullanmayın.

```
cd uygulama && alr build
bin/drone_ada degerlendir --test-seti <klasör> --artifacts <TIDL klasörü> [--sonuc sonuc.json]
bin/drone_ada sonuc-dogrula --dosya sonuc.json --kademe N
bin/drone_ada canli --artifacts <klasör> [--kaynak pocket|telefon] [--yayin HOST:PORT]
```

Kart için: `./kart_derle.sh` (Mac'te aarch64 Linux'a çapraz Ada derleyicisi yok; derleme kartta yapılır,
derleyici Mac'teki önbellekten kopyalanır). Çıktı: `kart-icin/ada/drone_ada`.

Karşılaştırma sınamaları: önce `cd ../rust && cargo test --release -p drone-cekirdek` (veriyi üretir), sonra
`cd sinama && alr exec -- gprbuild -P <sinama|sinama_goruntu|sinama_izci>.gpr` ve programları çalıştır.

Kartsız uçtan uca deneme (Mac): `sinama/sahte_tidl_dene.sh`. Sahte bir `libvx_tidl_rt`
Rust'ın kayıtlı model çıkışlarını döndürür ve her çağrıda yapı alanlarını denetler; Rust ve Ada aynı mAP'yi vermeli.
25.11'de ayrıca denendi (sahte TIDL ile): bekçi (takılmada 124), Ctrl-C/SIGTERM (TIDL serbest, yarım sonuç yok),
çift sinyal (143), canlı kip JPEG ve NV12 girişle (GStreamer deneme görüntüsü), canlıda Ctrl-C.

Kartta (25.11.2026, 83 karelik Neo prova seti, aynı TIDL modeli): Rust mAP 0,9671 / 28,0 kare/sn,
Ada mAP 0,9665 / 28,9 kare/sn (hazırlama 5,8 ms, 4 çekirdek; kanıtlı çekirdek -O3 -gnatp). mAP farkı JPEG çözücüden.
Kartta TIDL için sudo gerekir (/dev/mem).

Sınırlar: Ada sürümünde CPU yedeği (ONNX Runtime) yok, jüri betiğinin yedek kademesi Rust kalır. JPEG çözücü
(GID) Rust'ınkinden piksel başına ortalama ~1 ton farklı çözüyor (kartta mAP farkı 0,0006).
Derleme bayrağı `-ffp-contract=off` şart (yoksa aarch64'te FMA yüzünden son basamak farkları çıkar).
