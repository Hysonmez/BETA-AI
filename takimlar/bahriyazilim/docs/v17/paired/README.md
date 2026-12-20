# V1.7’nin kazancı hangi seyirlerden geliyor?

[O1-11 kararlarında](../board/trace.npz) aynı isteği V1.6 ve V1.7 için eşledik. Farklar V1.7 eksi V1.6. İsabet için olumlu öneri, en çok 1,50 °/s hareket ve en çok 900 ms ek bekleme gerekiyor. Aşım, öneri verilen hedefte hareketin sınırı geçmesi. Oranların paydası çekimserlikler dahil tüm istekler. Hareket kazancı ise ilk fırsata göre açısal hız azalmasındaki farktır.

| Grup | Seyir / istek | Net isabet | Net aşım | Hareket kazancı, puan | İsabet oranı farkı, puan | Aşım oranı farkı, puan |
|---|---:|---:|---:|---:|---:|---:|
| Ana kıyas | 10 / 3.286 | +551 | −18 | +3,58 [1,58 … 5,95] | +16,77 [12,36 … 18,73] | −0,55 [−1,32 … −0,20] |
| CANOE, bilinen kesitler | 4 / 1.032 | +82 | −11 | +5,17 [3,26 … 5,79] | +7,95 [5,24 … 19,77] | −1,07 [−4,65 … −0,35] |
| CANOE, ayrı tutulan son kesitler | 2 / 561 | −23 | −18 | +4,28 [4,21 … 5,16] | −4,10 [−6,25 … 18,37] | −3,21 [−4,08 … −3,13] |

- **Ana kıyas.** 629 yeni isabet ve 78 kayıp var. 20-18-07 ve 21-14-08’in her biri net 147 isabet ekliyor. 33 eski aşım kalktı, 15 yeni aşım oluştu. 28-14-50 tek başına net yedi aşım azalması sağladı. Bir seyrin tüm parçalarını sırayla dışarıda bıraktığımızda net isabet kazancı 404–551, aşım azalması 11–18 arasında kaldı.
- **Bilinen CANOE.** Dört seyirde de isabet arttı ve aşım azaldı. 22 eski aşım kalktı, 11 yeni aşım geldi. Net 11 azalmanın altısı 21-11-31’den geliyor. Bu seyrin çıkarılmasıyla net kazanç 78 isabet ve beş aşım azalması.
- **Ayrı tutulan CANOE.** 21 eski aşım kalktı, üç yeni aşım oluştu. 25 yeni isabete karşı 48 kayıp var. 512 istekli 20-18-07’de 16 aşım azaldı ancak 32 isabet kaybedildi. 49 istekli 21-14-08’de iki aşım azaldı ve dokuz isabet eklendi. İki seyirden yeni bir teknenin isabet oranı çıkarılamaz.
- **H2OmniX 01–05.** İki sürüm de hiç öneri üretmedi. Sıfır fark, yöntemin bu durumda güvenilirliğini göstermiyor.

## Belirsizlik ve tekrar

Köşeli parantezler, 10.000 eşli seyir yeniden örneklemesinde %2,5 ve %97,5 yüzdelikleridir. Her grupta seyir sayısı kadar kaynağı eşit olasılıkla, geri koyarak seçtik. Her seçimde iki sürümün ilgili tüm isteklerini birlikte aldık ve oranları tekrar hesapladık. Uzun kayıtların daha fazla isteği var. Tohumlar 171209’dan itibaren [koddaki](../../../training/paired17.py) grup sırasıyla artıyor.

Bu keşifsel inceleme sonuçlardan sonra yapıldı. Aynı seyrin ilk bölümü ve `suffix-` devamı tek birimdir. Yerel sıra numaraları parça içinde eşlenir. Aynı kayıt kimliği başka gruplarda da görülebilir. Bu nedenle gruplar toplanmaz. MITO’nun üç kaydı aynı tekneden gelir. H2OmniX ve CANOE’de de seyirler aynı tekneyi paylaşır. Aralıklar bu kayıtların seçimine duyarlılığı gösterir. İki kaynakta yalnız üç farklı örnek bileşimi mümkündür. Tek kaydı olan Seafar ve 85 km gruplarında aralık vermedik.

[Dokuz grubun sonuçları ve tek seyir çıkarma deneyi](summary.json) için takım klasöründe `python3 -B -m training.paired17` çalıştırın. Komut arşiv özetini doğrular ve kaydedilen sonucu yeniden hesaplayıp karşılaştırır. Ağ bağlantısı ve model çıkarımı gerekmez.
