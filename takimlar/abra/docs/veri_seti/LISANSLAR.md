# Lisanslar ve atıflar

Eğitimde kullandığımız görüntülerin genişliğini en fazla 960 piksel olacak şekilde ayarladık. Kaynak etiketleri [sekiz ortak sınıfa](esleme_tablosu.md) uyarladık ve belirsiz pikselleri `255` ile işaretledik. Her kaynağın lisansı kendi verileri için geçerlidir.

| Kaynak | Lisans | Ne alındı | Bağlantı |
|---|---|---|---|
| SANPO (Google Research) | CC BY 4.0 | sanpo-real, yalnızca `HUMAN_ANNOTATED` kareler, sol kamera, RGB + segmentasyon + derinlik (`depth_maps`) | https://github.com/google-research-datasets/sanpo_dataset |
| GOOSE (Fraunhofer IOSB, UniBw München, Uni Koblenz) | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | `goose_2d` içinden 4.150 kare (`vis` ve `labelids`). Eğitim ve doğrulama için ayrı sekanslar seçtik. | https://goose-dataset.de |
| RTK – Road Traversing Knowledge (UFSC/LAPIX) | CC BY 4.0 | tüm görüntü + etiketler | https://data.mendeley.com/datasets/hssswvmjwf |
| Cracks and Potholes in Road Images (Passos ve ark., DNIT görüntüleri) | CC BY 4.0 | RAW görüntü + LANE, CRACK ve POTHOLE maskeleri (çukurlu karelerin hepsi, çukursuzların %15'i) | https://data.mendeley.com/datasets/t576ydh9v8 |
| ABRA Gem (kampüs kayıtları) | [MIT](../../LICENSE) | `kayit_15-53-25` kaydından 93, `Arducam_123500` kaydından 100 olmak üzere toplam 193 kare. Ekip bunların 153’ünü eğitim, 40’ını doğrulama için ayırdı. Modelin oluşturduğu ön etiketler CVAT’ta gözden geçirildi. | – |

## Makaleler

- Waghmare ve ark., "SANPO: A Scene Understanding, Accessibility and Human Navigation Dataset", WACV 2025.
- Mortimer ve ark., "The GOOSE Dataset for Perception in Unstructured Environments", ICRA 2024 (arXiv:2310.16788).
- Rateke ve von Wangenheim, "Road surface detection and differentiation considering surface damages", Autonomous Robots, 2021.
- Passos ve ark., "Cracks and Potholes in Road Images", Mendeley Data, v4, 2020. doi:10.17632/t576ydh9v8.4
