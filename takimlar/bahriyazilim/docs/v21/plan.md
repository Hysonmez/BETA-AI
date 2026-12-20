# STABIL V2.1 ön değerlendirme planı

V2.0 sonuçları daha önce incelendi. H2OmniX, CANOE ve DIMDA bu geliştirmede geçmişe dönük karşılaştırmalardır. Yeni seyrin doğrulanması hâlinde o seyir, kurallar sabitlenene kadar ayrı tutulacak.

- Eski görev tanımı korunur. Dokuz aday, 1,50 °/s, on hazırlık örneği, on hedef örneği ve en fazla 900 ms. Bir istekte tek erken onay vardır. Pasif kayıt ayrı kalır.
- Altı eksen yoksa V2.0 sonucu korunur. Altı eksende V2.0 paralel izlenir. Eski ana zamanlayıcının olumlu kararı önceliklidir. Yeni yol hafif harekette bu zamanlayıcının ret kararından sonra da çalışabilir.
- Kalibrasyon iki hareket grubunu ayırır. Aynı istek boyunca durum sabittir. Erişilen adaylar için yalnız kapanmış hedefler, her hareket grubu için bir istekte en fazla bir güncelleme yapılır. Son 48 isteğin dışındaki ölçümler unutulur. Kimlik, dosya adı ve hedef değerleri model girdisi olamaz.
- V2.0 ile V2.1 ve aynı V2.1 araması içindeki sabit ayarlar birlikte raporlanır. Karşılaştırma ölçütleri doğru ve hatalı erken öneriler, ulaşılabilir istekler, nokta tahmininin mutlak hatası, Brier hatası ve ilk ölçümden itibaren kazanılan veya kaybedilen önerilerdir. Sabit ve uyarlamalı tahminler aynı gerçekleşmiş hedeflerde de karşılaştırılır.
- Beş eski seyirde başlangıcı kaydırarak duyarlılığı ölçeriz. Örtüşen hedefleri bağımsız deney saymayız. Her tekne, seyir ve veri kesintisinde belleği temizleriz.
