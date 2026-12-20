# Fiziksel doğrulama formu

Bu form doldurulur. Onay kutusu işaretlenmeden hiçbir satır `configs/assembly_recipe.json` dosyasına yazılmaz. Üretim reçetesi şu an UNVERIFIED, sıra ve bağımlılık listeleri boş, boşluk toleransı null.

| Madde | Gözlem | Kanıt | Onay |
|---|---|---|---|
| Montaj sırası |  |  | hayır |
| Parça bağımlılıkları |  |  | hayır |
| Sökme koşulları |  |  | hayır |
| Takma koşulları |  |  | hayır |
| Kapak erişim koşulları |  |  | hayır |
| Kapatma koşulları |  |  | hayır |
| Rulman boşluk toleransı (mm) ve karşılaştırıcı |  |  | hayır |
| Kalibrasyon (mm/px, ölçü, şerit) |  |  | hayır |
| Doğrulama kanıtları (kare, olay, insan etiketi) |  |  | hayır |

Aynı alanlar `docs/FIZIKSEL_DOGRULAMA_FORMU.json` içinde `onay: false` ve boş ölçülerle durur. `production_write_allowed` false kalır.
