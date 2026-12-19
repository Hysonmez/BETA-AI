# Belgeler

- [veri-atiflari.csv](veri-atiflari.csv): kullanılan her ses kaydının atfı (Xeno-canto no, tür,
  kaydeden, lisans, adres, kullanım yeri). ND hariç Creative Commons lisansları kullanılır (çoğu NC).
  Ham ses repoya girmez; test kliplerinin dışındaki kayıtlar indirme betiğiyle yeniden alınır.
- [hata-analizi.md](hata-analizi.md): test setinde tür bazında hatalar (`training/analiz/hata_analizi.py` üretir).
- [tur-adlari.csv](tur-adlari.csv): türlerin Türkçe adları (canlı demoda kullanılır).
- [kart-kontrol.md](kart-kontrol.md): kart elimize geçince izlenecek ölçüm adımları ve kontrol listesi
  (TIDL sürümü, resmî ölçüm, CPU/TIDL kıyası, mikrofon, enerji, Perch kart gecikmesi).
- [../src/yuk_testi.py](../src/yuk_testi.py): enerji ölçümü için sabit yük (`--saglayici bos|cpu|tidl`, `--sure`, `--yalniz-model`).

## Donanım

Hedef kart T3 Gemstone O1. Kart üstü ölçüm 16 Aralık 2026'da yapıldı (README, Sonuçlar); canlı demo
kartta PC mikrofonundan ağ üzerinden gelen sesle (16 Aralık) ve karta takılı USB mikrofonla (19 Aralık, GStreamer ile;
README, Canlı demo) denendi.
