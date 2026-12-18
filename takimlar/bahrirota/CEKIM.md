# AQUA V4.2 için ilk su çekimi

**Boş kap deneyinde her klibin ilk 5 saniyesi boyunca kap tamamen boş, kamera ve ışık sabit olsun.** El işaretini bundan sonra, ölçüm alanı dışında ver. İlk klipte bant kayda başlamadan önce yerinde olsun. Panelde alanı seçip **Boş kap referansı al** düğmesine bas. Su zaten varsa yalnız **Başlat** kullan. [Ayrıntılar](docs/referans.md)

**Önce ham videoyu sakla.** Çekim için O1 randevusu gerekmez. Telefonun normal kamerasıyla çek. Panel kaydı sadece kırpılmış görüntüleri içerir. Tam kadrajdaki cetveli ve sesi orijinal videoda tut.

## Hazırlık

- Sabit telefon, düz yüzlü şeffaf kap, dışarıdan görünen cetvel, beyaz kâğıt, [benekli çıktı](training/benek.html), koyu bant, su ve dökmek için ikinci bir kap hazırla. Benekli sayfayı A4 yatay ve gerçek boyutta yazdır.
- Telefonu yatay, mümkünse 1080p ve 30 kare/sn kullan. Odağı ve pozlamayı sabitle. Kabı önden, deney eşiği hizasına yakın çek. Cetvel sıfırını iç tabanla hizala. Cetvel videoda görünsün, ölçüm alanının dışında kalsın.
- Kabın ağzından en az 3 cm aşağıda bir deney eşiği seç. Üst işaret eşiğin üzerinde olsun. Gerçek değerleri not al. Telefonu sudan ayrı tut. Yandan dağınık ışık kullan. Önce boş kapta 10 sn çekip kayan ışık bantlarını kontrol et.
- Dosya adlarını küçük İngilizce harflerle ver. Her klibi 95 sn altında tut. İlk 5 saniyeyi sabit çek. Senkron için görüntü alanının kenarında kısa bir el işareti yap. Geçiş zamanını videodan ve cetvelden ayrıca belirle.

## Öncelikli üç klip

| Ad | Süre | Çekim | Etiket |
|---|---:|---|---|
| a1 | 60 sn | Boş kapta sabit yatay bant, el gölgesi ve yukarı kayan koyu kâğıt kenarı. Ortada arka planı değiştir. | Tüm klip susuz |
| a2 | 85 sn | Düz arka plan. İlk 5 sn boş kap, su ekle, 15 sn durgun su, yaklaşık 45 sn yavaş dolum ve eşiği geçince durma. | Boş başlangıç, ilk görünen seviye, durma, her cm, eşik geçişi ve son seviye |
| a3 | 85 sn | Benekli sayfayı kabın arkasına sabitle. Aynı dolumu tekrarla. İlk 5 sn tamamen boş kalsın. Düzeneği ve deseni klip boyunca oynatma. | a2 ile aynı |

Vakit kalırsa ayrı videolarda durgun suya parlama, köpük, dalga, aralıklı dolum ve suyu azaltıp eski ıslak izi çek. Kamera ve ışığı yeniden kurduktan sonra diğer bir oturumda b1 dolum, b2 susuz gölge ve b3 aralıklı dolum çek. B kayıtlarını son değerlendirmeye sakla. Ayarlar için yalnız A kayıtlarını kullan.

## Videodan ölçüme

1. [Etiketleme ekranını](training/etiket.html) tarayıcıda aç. Videodaki ölçüm alanını sol üst, sağ üst, sağ alt, sol alt sırasıyla işaretle. Üst ve alt noktalarda aynı yatay cetvel hizalarını seç. Oturum olarak `aksam-a`, bölüm olarak `gelistirme`, klip olarak `a1`, `a2` veya `a3` kullan. B oturumu için `aksam-b` ve `test` seç.
2. Su bulunmayan bölümün başlangıcında **Su yok**, suyun olup olmadığının anlaşılamadığı bölümde **Görünmüyor** seç. İlk ve son anı işaretle. Sayısal değerler arasında doğrusal geçiş var. Kapalı veya susuz bölümden sonra ilk görünür seviyeyi gir. Ölçüm tahminlerini etiket olarak kullanma.
3. JSON'u indir. Örnek komutlar takım klasöründe, Python ortamı etkinken, FFmpeg ve FFprobe ile çalışır. Gerçek dosya yollarını kullan.

```bash
python3 training/kayit.py a1.mp4 a1.json veri
python3 training/kayit.py a2.mp4 a2.json veri
python3 training/kayit.py a3.mp4 a3.json veri
python3 training/gelistirme.py veri/gelistirme sonuclar-aksam
python3 training/desen.py veri/gelistirme/a3.npz
```

4. Dosya karşılaştırması için [Kayit.command](Kayit.command) ile paneli aç. **Video seç** ile aynı videoyu, **Etiket JSON yükle** ile o videonun JSON'unu seç. Başlat'a bas. Yalnız dört köşe ve ölçek bilgileri işleme girer. Cetvel etiketleri modele gönderilmez. Panelde görünen `file-...` klasör adını aşağıdaki komuta yaz.

```bash
python3 training/panel_kiyas.py panel-kayitlari/file-ORNEK veri/gelistirme/a2.npz
```

5. Geliştirme sonuçlarını, ham videoları ve JSON dosyalarını birlikte sakla. Çıktılardaki `susuz_sahte_olcum`, `susuz_takip_olcum`, `yanlis` ve `on_sure_sn` değerlerini incele. Aynı klibi yeniden kullanmak bağımsız deney sayısını artırmaz.
