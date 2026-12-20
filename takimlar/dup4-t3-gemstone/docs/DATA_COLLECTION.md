# Veri toplama planı

Fiziksel redüktör alt montajı henüz görüntülenmemiştir. Bu belge çekim planıdır. Ölçülmüş ışık, milimetre veya skor içermez.

Tek kamera ve tek alt montaj kullanılır. Eğitim girişi sonradan 320×320 olur. Çekim dosyası daha yüksek çözünürlükte kalabilir; küçültme eğitim adımına bırakılır. Bu adım henüz başlatılmaz.

Kişisel yüz ve kimlik görüntüsü alınmaz.

## İki ayrı çekim

Eğitim oturumları ile bağımsız sıralı test oturumları aynı klasöre konmaz.

Eğitim oturumları `training/dataset` ayrımına girer. Amaç, parça kutusunu beş sınıf için çeşitlendirmektir. Bir oturumun bütün kareleri train, validation veya test gruplarından yalnız birine gider.

Bağımsız test, montajın başından kapanışına kadar akan oturumlardır. Kareler `test-seti/session_XXX/frames/` altına zaman sırasıyla konur. Karar noktalarının beklenen hata kodları yalnız `expected.json` içine yazılır. Bu dosya çıkarım klasörüne, Decision, Recover veya Verify koduna kopyalanmaz.

Eski `test-seti/goruntuler/` kare ve daire denemesi bu planın parçası değildir.

## Eğitim çeşitliliği

Her parça için ayrı çekim turu açılır. Aynı oturum kimliği, aynı kurulumun kesintisiz kaydıdır.

- Açılar: düz bakış, hafif üst, sol ve sağ üç çeyrek. Kamera montaj sırasında sabit kalır; açı turları ayrı oturumlardır.
- Işık: dağınık aydınlık, tek yandan gölge, loş ortam. Işık değeri uydurulmaz; koşul adı çekim notuna yazılır.
- Aşamalar: boş yatak, mil, rulman, pul, segman, kapak. Her aşama kendi karesinde etiketlenebilir.
- Eksik parça: pul yok, segman yok, kapak yok. Eksiklik YOLO sınıfı değil, kutunun olmamasıdır.
- Kısmi montaj: rulman yuvaya tam oturmamış. Görüntüde rulman kutusu vardır. `PARTIAL` etiket satırına yazılmaz.
- Sıra ihlali: puldan önce segman, kapak erken kapanmış. İhlal eğitim etiketinin sınıfı değildir. Bağımsız testte E03 yalnız `expected.json` içindedir.
- Örtülme: el, kapak veya komşu parça segmanı veya pulu kapatır. Örtülü parça için kutu uydurulmaz. Görünmüyorsa etiket satırı yazılmaz.

Her etiket dosyası görüntü ile aynı addadır. Satırda yalnız görünen parçanın sınıfı ve normalize kutu vardır.

## Bağımsız test oturumu

Her oturum tek yönlü bir montaj denemesidir. Kareler kronolojiktir. Karar noktası zamanı bir önceki noktadan büyük olmalıdır.

En az iki oturum planlanır: `session_001` ve `session_002`. Biri hatasız kapanışa gider. Diğeri eksik pul, kısmi rulman, sıra ihlali ve erken kapama adımlarını ayrı karar noktalarında taşır. Bu dağılım plan cümlesidir; görüntüler çekilmeden `expected.json` doldurulmaz.

`manifest.json` fiziksel veri geldikten sonra `physical_data_collected: true` olur ve oturum kimliklerini sayar. Toplanmadan önce bu dosya skor üretmek için yazılmaz.

A–D deneyleri aynı oturumları ve aynı karar noktalarını kullanır. Micro F1 hesabı değişmez.
