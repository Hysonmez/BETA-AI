# Yayın öncesi yerel denetim

Bu aşama yalnız MediMotion kapsamındaki teslim belgelerini, kanıtları ve görünür sentetik IMU kaynak etiketini yerel commit için hazırlar. Push, force, PR, form gönderimi, yayın veya yazılım kurulumu yapılmaz. Kart bağlantısı bu aşamanın dışındadır.

## Sürüm ve remote kapsamı

- Origin fetch/push URL: `https://github.com/Emirsw/challenge-01`.
- Salt okunur `ls-remote` kontrolünde uzak varsayılan dal `main`, commit `1ba781830e8b1cc496bdf12de86a9b546e937bd3`.
- Çalışma dalı: `codex/medimotion-speed-bump-fix`; bu dalın upstream'i ayarlı değildir. Outgoing aralığı açıkça `origin/main..HEAD` olarak incelenir.
- Bu hazırlıktan önce iki yerel outgoing commit vardı: `93f61a7` model/çıkarım geliştirmesi, `2a5343c` önce/sonra sonuç belgeleri. İkisi korunur; ilerideki bir yayın yalnız son belge commit'ini değil bu geçmişi de kapsar.
- Sığ Git kopyasının sınırı, canlı remote'da doğrulanan `origin/main` commit'idir. Bu sınıra kadar bütün outgoing commitler, değişen yollar ve benzersiz bloblar denetlenir. Mevcut remote'un bütün eski geçmişinin tarandığı iddia edilmez.

Tam yerel commit kimliği ve outgoing commit/dosya listeleri, repo dışındaki `prepublish-audit-20261219` denetim raporunda tutulur. Böylece bir commit'in kendi hash'ini belgenin içine yazma zorunluluğu oluşmaz.

## Yerel kontroller

- Resmî `olcum/kontrol.py --takim medimotion` statik denetimi ve giriş betiğinin bash sözdizimi kontrolü geçti.
- Mevcut 8 kod testi ile boş sınıf/negatif kare karşılaştırma testi geçti.
- Hazır yerel WSL ortamında gerçek `degerlendir.sh --cpu` girişi ağ yalıtımında çalıştırıldı; 8 görüntü için geçerli `sonuc.json` üretti. Bu yalnız CPU/FP32 işlev kontrolüdür; kart/TIDL doğruluğu, kart FPS'si veya Ubuntu 22.04 referans O1 eşdeğerliği değildir.
- Model paketindeki 9 dosyanın SHA256 listesi doğrulandı. Model dosyaları ile pilotun görüntü ve etiket baytları değiştirilmedi.
- Windows çalışma kopyasındaki bash satır sonları LF'ye çevrildi; takım kapsamındaki `.gitattributes` ile shell/Python satır sonu tutarlılığı belirtildi. Değerlendirme algoritması veya metriği değiştirilmedi.

## Belge tutarlılığı

493/666 iç sonuçları teslim sürümü seçiminde kullanıldı. Bu sonuçlar seçim sonrası bağımsız nihai kanıt değildir; yeni saha/kör son test yoktur. İlk eğitim/test ayrımındaki 31 birebir kopya, kaynak varyantları, 666 havuzundaki kasis AP50 kaybı ve hız maliyeti açıkça raporlanır.

Kartın ölçülen ortamı Ubuntu 24.04'tür; referans Ubuntu 22.04 eşdeğerliği doğrulanmadı. Kayıtlı örnek kaynak 3 FPS'tir; kaynak hızına göre zamanlanan tam kare gösterimi de bu kaynakta en fazla 3 FPS olur. Yüksek FPS kaynakta uçtan uca akış hızı ölçülmedi. Demo IMU'su ve buna bağlı olaylar sentetiktir. Yerel CPU giriş kontrolü bu tarihsel kart ölçümlerine ek bir kart koşusu gibi sunulmaz.

## Gizli bilgi, boyut ve LFS kapsamı

Bütün outgoing commit mesajları/blobları ve aday takım dosyaları; özel anahtar, yaygın erişim belirteci, credential içeren URL ve düz metin secret atama desenleriyle taranır. Eşleşme değerleri raporlara yazılmaz. Bu desen taraması, her türlü kişisel veri veya opak ikili metadata bulunmadığının garantisi değildir.

En büyük önceki outgoing blob, 18.235.068 baytlık `best_ckpt.pth` dosyasıdır. Ön taramada 50/100 MiB üstü dosya veya LFS pointer'ı bulunmadı; model dosyalarında LFS filtresi ayarlı değildir. Git LFS'nin makinede kurulu olması, bu dosyaların LFS ile taşındığı anlamına gelmez. Son commit sonrası bütün outgoing nesneler yeniden denetlenir. [GitHub dosya sınırları](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

## Yayından önce açık kalanlar

Ubuntu 22.04 referans O1'de temiz doğrulama, seçilen sürümle güncel ve kesintisiz 30–90 saniyelik demo, model/veri yeniden dağıtım hakları ve kişisel veri kontrolleri, takım katılım şartları ve sonrasında kullanıcının PR/form işlemleri açık kalır. Bunlar tamamlanmış gibi işaretlenmez. Ayrıntılar [teslim denetiminde](teslim-denetimi.md) ve [yayın planında](yayin-plani.md) bulunur.
