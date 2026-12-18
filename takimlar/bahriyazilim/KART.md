# O1 üzerinde tekrarlama

O1-03, T3 Gemstone O1 Obsidian, aarch64, Python 3.10.12, NumPy 1.26.4, TI ONNX Runtime 1.15.0. Ölçüm sırasında kurulan paketler `t3-gem-o1-edgeai 11.0-3~ubuntu22.04`, `arm-tidl-j722s 11.0.0-2~ubuntu22.04` ve `t3-onnxruntime 1.15.0-3~ubuntu22.04`. Aşağıdaki komutlar kurulu referans imajını varsayar. Kart ortamını Mac paketleriyle değiştirmeyin.

## Çevrimdışı yarışma ölçümü

Repo kökünde çalıştırın. Referans betiğin ağ yalıtımı ve TIDL erişimi yönetici yetkisi gerektirir. Yetkiyi yalnız güvenilir, incelenmiş bir kopyada kullanın.

```bash
python3 -B olcum/kontrol.py --takim bahriyazilim
sudo python3 -B olcum/calistir.py --takim bahriyazilim
```

Çıktı konumunu son satırda görebilirsiniz. Takım çıktısında `durum.json` çalışmanın başarılı olduğunu, `cikti/ortam.json` seçilen motoru ve girdi özetlerini, `cikti/sonuc.json` metrikleri, `cikti/olcum.csv` her kareyi gösterir. Başarılı bir hızlandırıcı denemesinde motor tidl8, tidl_dogrulanan_cagri 500, tidl_yedek_cpu 0 olmalıdır. CPU tekrarına dönüş varsa hata nedeni ortam dosyasındadır.

## İki motoru ayrı çalıştırma

Aşağıda takım klasöründen başlanır. Çıktılar için yeni dizinler kullanın. Sayılar çalışma yüküne ve sıcaklığa bağlıdır. Bir motorun çalışmaması halinde bu karşılaştırma durur.

```bash
source /opt/t3-edgeai-env
bash kart_kontrol.sh
AQUA_STRICT=1 AQUA_MOTOR=cpu CIKTI_DIZINI="$PWD/sonuclar-cpu" bash degerlendir.sh
sudo bash -c 'source /opt/t3-edgeai-env && AQUA_STRICT=1 AQUA_MOTOR=tidl8 CIKTI_DIZINI="$PWD/sonuclar-tidl8" bash degerlendir.sh'
```

## V5.9 tekrarlı CPU ve TIDL8 karşılaştırması

Takım klasöründe, referans ortamı hazır ve yetkili O1 oturumunda çalıştırın. Çıktı dizini yeni olmalıdır.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 -B training/kart_tekrar.py --motor ikisi --tur 3 --out sonuclar-v59'
sudo bash -c 'source /opt/t3-edgeai-env && python3 -B training/goruntu_egilim.py --motor tidl8 --out sonuclar-v59/goruntu-tidl8.json'
```

İlk komut motor sırasını turlar arasında değiştirir. TIDL8 yerine CPU devreye girerse veya 500 hızlandırıcı çağrısı doğrulanamazsa durur. Özet dosyası `sonuclar-v59/ozet.json` içinde her motorun yapay setteki ortalama gecikmelerinin medyanı, gerçek kesitte üç tekrarın iz eşitliği, iki motorun ortak okumaları, seviye ve durum farkları bulunur. [A3 kısa kesiti](docs/a3k/README.md) pakete dahildir. Bu araç resmî çevrimdışı ölçümü tamamlar. Resmî betiği de repo kökünden ayrıca çalıştırın.

## Ham ağ çıktısını karşılaştırma

Aynı O1 üzerinde, aynı ortamda çalıştırın. İlk 500 girdi standart ön işlemden, sonraki 349 girdi A3 hizalamasından gelir. 10 referans karesi ağ çağrısı üretmez. Dosya adları yeni olmalı.

```bash
sudo bash -c 'source /opt/t3-edgeai-env && python3 -B training/kart_logit_kiyas.py --motor cpu --out ham-cpu.npz'
sudo bash -c 'source /opt/t3-edgeai-env && python3 -B training/kart_logit_kiyas.py --motor tidl8 --out ham-tidl8.npz'
python3 -B training/kart_logit_kiyas.py --kiyas ham-cpu.npz ham-tidl8.npz --out ham-kiyas.json
```

Betik motorları, model özetini, girdi özetini, sürümü ve kare sırasını denetler. TIDL her karede donanım sayacını doğrular. Ham ağ çıktılarının mutlak farkını, şerit tepe uyumunu ve optik kurallar öncesindeki konum farkını raporlar. İki motorun ölçülen doğruluk ve gecikmelerini ayrıca inceleyin. Aynı A3 takip izi tek başına ağ eşdeğerliğini göstermez. NPZ dosyalarını yerel ölçüm klasöründe tutun.

## Web paneli

Aynı klasörde `AQUA_MOTOR=cpu python3 -B src/server.py --port 8765 --uzak` çalıştırın. Sunucu yalnız 127.0.0.1 adresini dinler. Kendi randevunuzda portalın verdiği SSH komutuna hedef adından önce `-L 8765:127.0.0.1:8765` ekleyin. Tarayıcıda http://127.0.0.1:8765 adresini açın. Tünel açık kalmalıdır. Çekim veya dosya okuma ve alan seçimi tarayıcıdadır. Ağ çıkarımı, çizgi kestirimi ve durum hesabı sunucudadır. Kamera iznini yalnız kullanacağınız zaman verin. Deneme bitince kamerayı kapatın ve sunucuyu Ctrl+C ile durdurun.

## Gerçek kayıtla ek çalışmalar

[Ölçek ve kayıt hazırlığı](docs/v51.md) ve [deney sonuçları](docs/o1-03/README.md). Bu bölümdeki komutlar ekibin özel NPZ dosyalarını gerektirir. Bunlar yarışma test setine girmez. Takım klasöründe, gercek/ içinde a1, a2, a3, b1, b2 adlı NPZ dosyaları bulunan ayrı bir kopya ile çalıştırılır. Kendi verinizde alanın ve başlangıç modunun uygunluğunu kontrol edin.

```bash
python3 -B training/saha_v5.py --motor cpu --bos-baslangic --out sonuclar-kuru gercek/a{1,2,3}.npz
python3 -B training/saha_v5.py --motor cpu --benekli-kismi --out sonuclar-kismi gercek/b{1,2}.npz
python3 -B training/tek_akis.py gercek/b1.npz sonuclar-demo.jsonl --motor cpu --akis
python3 -B training/kararlilik51.py cpu 1800 sonuclar-sure
```

TIDL8 kıyasında motor adını tidl8 olarak seçin ve izinli TI ortamında yeni çıktı adları kullanın. Belleğe alınan görüntüler 5 Hz hızında ölçülürken kararlılık betiği her 50 karede bir süreç ve sıcaklık örneği yazar. Tek akış deneyi kayıt zamanına uyar. Toplu karşılaştırmalar kareler arası beklemez. Bilgisayarın tarayıcı veya dosya hazırlama süresi işlem süresine dahil edilmez.
