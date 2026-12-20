# test-seti/

Bu klasör, 20 sınıflı Türk İşaret Dili (TİD) zaman-tabanlı hareket tanıma modelinin eğitimi sırasında **hiç kullanılmamış** (`stratified` %20 ayrılmış) **68 adet anonimleştirilmiş** test dizisini içerir.

- `siniflar.txt`: 20 işaret dili sınıfının alfabetik listesi.
- `etiketler.csv`: Her test örneğinin göreli dosya yolu (`dosya`) ve gerçek sınıf etiketi (`sinif`).
- `ornekler/test_0001.npz` – `test_0068.npz`: Her biri yalnızca sayısal 53 eklem koordinat dizisi (11 üst gövde/baş + 2×21 sağ/sol el, `[0, 1]` normalize) ve göreli zaman damgaları içeren sıkıştırılmış NumPy arşivleridir. Ham görüntü, video, yüz veya kişisel kimlik bilgisi içermez (`signer_id: "signer_01"`).
