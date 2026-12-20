# TIDL'de karşılaştığım hatalar ve çözümleri

Bu notlar README'deki "Hızlandırıcıya derleme" bölümünün ayrıntısı. Her hatayı, TIDL çıktısını katman katman ve alt grafik alt grafik CPU FP32 çıktısıyla karşılaştırarak buldum. PC'de TIDL emülatörünü, kartta katman izini kullandım (`training/pc/emu_sg.py`, `emu_kiyas.py`). Aşağıdaki dönüşümlerin hiçbiri FP32 çıktısını değiştirmiyor. Dönüşüm betikleri `training/donusum/`, derleme ve paketleme betikleri `training/pc/` altında, sırası `training/ICERIK.txt` içinde.

## 1. Kenar satır/sütun farkı

Emülatörde 4×4 çekirdekli, dolgu 3'lü Conv'un alt/sağ son çıkış satırı ve sütunu yanlış çıkıyordu (öğrencinin ilk katmanında korelasyon, son satır ve sütun hariç 16 bitte 1,0000, dahil edilince 0,770); hata havuzlama ve sonraki Conv'larla içe yayılıyordu. Kartın katman izi bu satırın kartta doğru hesaplandığını, farkın emülatöre özgü olduğunu gösterdi. Dolgu yine de açık `Pad` düğümüne alındı (`pad_ac.py`). Tam modelde kart haritasının en dış birkaç satırı CPU'dan küçük farklarla hesaplandığı için haritanın en dış 6 piksellik bandı skora katılmıyor (`kenar_bant 6`; CPU'da AUROC'u değiştirmiyor).

## 2. Kırpma katmanında satır aralığı hatası

TIDL dolgusuz Conv'u "iç dolgu + kırpma (Crop)" olarak derlediğinde kart, Conv çıktısını W+1 satır aralığıyla yazıp kırpma katmanında W ile okuyordu (kart izi ve benzetimle doğrulandı, korelasyon 0,9998; derleyici bayrağı `gProcModFlagForOTFOddRes`). Çözüm: kırpma üretmeyen Conv biçimi (`kirpsiz2.py`), 4×4 Conv yerine sıfır dolgulu eşdeğer 5×5 Conv (`k5f2.py`, `duz.py`), bütün ara boyutlar çift.

## 3. C7x bellek sınırı ve havuzlama

Tek parça 16 bit graf C7x DDR yığınını (çekirdek başına 64 MB) aşınca TIDL hata vermeden bozuk çıktı verdi ya da takıldı; 2×2 ortalama havuzlama oturum oluşturmada hata verdi. Çözüm: öğretmen ve öğrenci ayrı ağlar olarak iki C7x çekirdeğine bölündü (`tam_parca.py`), havuzlama derinlemesine 2×2 Conv'a çevrildi (`havuz_conv.py`).

## 4. Öğrenci ilk alt grafiğinde kanal kayması

PCB2-4 öğrenci ağında girdi normalizasyonu + ilk Conv, 16 bitte kanal başına sabit bir kayma üretiyordu (kartta harita korelasyonu PCB3 0,10, PCB2 0,74, PCB4 0,91). Çözüm: öğrenci ağı kanal başına nicemleme ölçeğiyle (`quantization_scale_type 4`) yeniden derlendi; PCB3 kartta korelasyon 0,9998, dört türde en az 0,999.

## 5. ReLU çıkışlı alt grafik

Alt grafiğin çıkışı ReLU olduğunda 16 bit çıktı bozuluyordu (emülatörde de); ReLU'lar `deny_list` ile Arm'a bırakıldı.
