# Eski şekil denemesinin depo dışı yedeği

Bu plan uygulanmadı. Dosya silinmedi ve taşınmadı. V1.3 dosyaları `takimlar/dup4-t3-gemstone/` içinde kalır.

Yedek klasörü deponun dışındadır:

`C:\Users\MOSTER\Documents\GitHub\dup4-arsiv\sekil-tanima\`

Bu yol `challenge-01` git kökünün kardeşidir. İçine kopyalanan dosya commit edilmez.

## Ne zaman

Yeni `degerlendir.sh` montaj hattını `test-seti/` ile çalıştırıp `sonuc.json` yazana kadar bu kopya yapılmaz. Yeni test seti boş kalmamalıdır. `olcum/kontrol.py --takim dup4-t3-gemstone` yeni halinde de geçmelidir. Ondan önce `test-seti/` veya `model/` boşalırsa şablon denetimi bozulur. Şartname, jürinin test verisini repoda bulmasını ister.

## Yedeklenecekler

Kopya, aşağıdaki göreli yolları korur.

- `degerlendir.sh`
- `src/goruntu.py`
- `src/cikarim.py`
- `src/uygulama.py`
- `src/degerlendir.py`
- `src/README.md`
- `training/sekil.py`
- `training/egit.py`
- `training/test_seti_olustur.py`
- `training/README.md`
- `model/agirliklar.json`
- `test-seti/siniflar.txt`
- `test-seti/README.md`
- `test-seti/goruntuler/kare/` altındaki 12 PNG
- `test-seti/goruntuler/daire/` altındaki 12 PNG

`__pycache__` yedeklenmez.

## Repoda kalacaklar

Şemalar, `examples/`, `configs/class_mapping.json`, `tests/test_contracts.py`, `docs/DATA_CONTRACT.md`, `docs/EVALUATION_PROTOCOL.md`, `AGENTS.md`, `rules/`, `skills/`, `LICENSE`, `requirements.txt` ve `apt.txt` bu yedeğin parçası değildir.

`degerlendir.sh`, `src/`, `model/`, `test-seti/`, `README.md` ve `LICENSE` yarışma klasöründen kalkmaz. Eski betiğin içeriği ancak yeni betik aynı yolda durduktan sonra değişir. Eski ağırlık ve eski görüntüler ancak V1.3 modeli ile sıralı oturum seti yerini doldurduktan sonra repodan çıkar.

## Kopya sırası

1. Yeni değerlendirme betiği ve test seti repoda çalışır durumda olsun.
2. Yukarıdaki dosyaları depo dışındaki yola kopyala. Özgünler yerinde kalsın.
3. Kopyadaki dosya sayısını ve boyutlarını özgünlerle karşılaştır.
4. Karşılaştırma tutarsa, eski görüntü ve ağırlık repodan çıkarılır. Zorunlu klasörler silinmez. Yeni dosyalar aynı klasörlerde kalır.
5. `olcum/kontrol.py` yeniden çalıştırılır. Betiğin kendisi değiştirilmez.

Resmî `olcum/`, `sablon/` ve `.github/` bu yedeğe girmez.
