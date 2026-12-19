# Dolum durunca ön uyarının geri çekilmesi

Amaç, yükseliş kanıtı kaybolduğunda ekranda kalan ön uyarıyı kısaltmak. Çift görüntü modelinin ağırlıkları ve 12 cm eşiği değişmedi. Yeni davranış yalnız çift görüntü seçeneğinde etkin. V5.9 ve resmî ölçüm yolu aynı kaldı.

## Üç yeni dosyada tekrar oynatma

Mac CPU üzerinde aynı boş başlangıç, 5 Hz, on başlangıç karesi, 0–15 cm ve kapalı döngü tahmini ayarları kullanıldı. Süreler, ön uyarı durumundaki örnek sayısının 5'e bölümü. İlk ve güncel sütunları aynı çift görüntü ağını kullanır.

| Kayıt | V5.9 | İlk çift görüntü | Güncel çift görüntü | İlk ön uyarı, ilk → güncel | İlk eşik, ilk → güncel |
|---|---:|---:|---:|---|---|
| Kuru kap | 0 sn | 0 sn | 0 sn | Yok | Yok |
| Dolum | 11,2 sn | 13,8 sn | 12,2 sn | 40,4 → 40,4 sn | 64,2 → 64,2 sn |
| Yaklaşık 10 cm’de duran dolum | 9,6 sn | 14,4 sn | 10,6 sn | 40,4 → 40,4 sn | Yok |

Son kayıtta iki ön uyarı da hâlâ oluşuyor. Son uyarı 65,2 yerine 63,0 sn'de kapanıyor. Toplam süre ilk çift görüntü sürümüne göre %26,4 daha kısa. V5.9'un süresi bir saniye daha kısa kalıyor. Uyarının kapandığı zaman fiziksel durma anını ölçmez.

İki uzun dosya ilk 52 saniyeyi büyük ölçüde paylaşıyor. Tüm kayıtlar benekli fonla ve boş kapla başladı. İlk çözümlemede 14 cm çizgisi üst sınır olarak seçilmişti. Karşılaştırma, 15 cm çizgisine düzeltilen ve ilk raporda da kullanılan ortak alan üzerinde yapıldı. [Önceden belirlenen plan](PROTOKOL.md) sonrasındaki bu çalışma geliştirme deneyidir. Bağımsız saha doğruluğu, fiziksel eşik geçiş zamanı ve başka ortamlara genelleme bilinmiyor. Özel görüntüler paylaşılmıyor.

## Karar ve ölçüm

- [Takipçi](../../src/cift_takip.py), yalnız geri sayım üretilemeyen ve önceki uyarının geçici olarak tutulduğu durumda çalışır. En az 0,4 sn bekledikten sonra son 1,8 sn içinde yeterli, kesintisiz ölçüm arar. Son bölüm kararlıysa ve önceki bölüme göre belirgin yükseliş yoksa ön uyarıyı keser. Eşiğe 0,25 cm veya daha az kalmışsa, koşullu tahmin veya eşik kilidi varsa müdahale etmez. Yeni bir dolum başlarsa normal izleme sürer.
- Birincil ölçüm zayıfsa mevcut görsel şablon eşleşmesiyle aynı karedeki ağ ve optik adayın konumu karşılaştırılır. Aralarında en çok iki satır varsa yardımcı değer ayrıca işaretlenir. Bu sayı şablonu, hız tahminini veya eşik kararını beslemez. CSV'de **uyumlu_yardimci_cm** ve **duraklama** ayrı sütunlardır.
- Kuru kapta 118 karede sıfır sahte seviye. Dolumda ana okuma 349/375, son kayıtta 332/356 olarak kaldı. Dolumda eşik bildiriminden itibaren 63/64 ana okuma var. 71,4 sn'deki boşlukta önceden de bulunan 12,5 cm yardımcı okumayı ağ ve optik aday destekledi. Telemetri bu karede ana ölçümü eksik ve önceki eşik kilidini etkin gösterir.

## Tekrar deneyi

Takım dizininde çalıştırın. Dört yöntem aynı girdiyi alır. cift_ilk önceki takipçiyi, cift güncel takipçiyi çalıştırır. normal klasöründe ayrıca karıştırma kontrolü vardır. Özel klipler için [kayıt hazırlığı](../v51.md) geçerlidir.

```bash
python3 -B training/cift_kiyas.py --stres --out yeni-deney
python3 -B training/cift_kiyas.py --kayit klip.npz --baslangic bos --out yeni-klip
python3 -B training/duraklama_sina.py
```

Önceki beş dosya, A3 kısa kesiti ve bu kesitin yedi dönüşümünde ilk ön uyarı, ilk eşik ve toplam ön uyarı süresi değişmedi. [Yapay seviye dizileri](duraklama-yapay.json) altı senaryoda yirmişer gürültü örneği içerir. Bunlar izleyiciyi sınar, görüntü algılamayı ölçmez. 120 dizide ilk ön uyarılar ve eşik durumları korundu. 20 durup devam etme denemesinin tamamında ön uyarı yeniden geldi. Dalgalı duruşta erken geri çekme yalnız 8/20 dizide çalıştı. Daha sonraki [O1-11 koşusu](../v6/README.md) bu sonuçlardan ayrı raporlandı.
