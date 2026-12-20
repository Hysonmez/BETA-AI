# 19 Aralık 2026 — yerel denetim

Beş bağımsız, salt okunur inceleme. Satırlar inceleme başlangıcındaki
`f3c6958` sürümüne aittir. Ortak kontroller tek oturumda yapıldı.
Bu denetim kart ölçümünden önce yapıldı. Sonraki `62b952e` sürümünün
[gerçek O1 provası ve çevrimdışı tekrarı](o1-sonuclar.md) ayrı raporlandı.

1. **Zaman ve seçim** — `training/veri.py:67–70,114–130`,
   `training/README.md:21–45`, `bagimsiz.py:34–51,63–76`.
   Yerel CSV'de 1.185.366 satır, MD5/SHA256 ve tüm nominal saniyeler eşleşti.
   [Yayıncı kodu](https://zenodo.org/records/3897242/files/calibrate_data.py?download=1)
   saati satırdan üretir. [Makale](https://pmc.ncbi.nlm.nih.gov/articles/PMC7309107/)
   SHT35 ve on günlük deneyi, [Zenodo](https://zenodo.org/records/3897242)
   yaklaşık iki haftayı anlatır. Dosyada 13 tam gün var; fiziksel süreklilik
   ve dönemlerin birebir örtüşmesi doğrulanamıyor. Bölüm araları 90 s;
   özellikler yalnız 0–59, son hedef 89. Doğrudan sızıntı bulgusu yok.
   `5769f7e` seçim kuralı → `2e2527d` dondurma → `228ad69` sonuç.
   İki test gününde her 360 s'de bir alınan 480 girdinin **28.800 çifti ve
   480 etiketi** kaynakla aynı. Bu, aynı odadaki 1.920 pencerenin alt kümesi.
   Tek açılış protokol beyanıdır; Git geçmişi çalıştırma sayısını kanıtlamaz.

2. **Hata ve kapsama** — `docs/test.json:14–40,98–136,516–526,543–569`,
   `training/ufuklar.py:56–89`, `src/puanla.py:35–50`.
   Kayıtlı tam testte +30 MAE / P95 (RH yüzde puanı): son **0,5992 / 1,8681**,
   ortalama10 **0,6795 / 2,1192**, trend30 **0,5041 / 1,6412**, model
   **0,2232 / 0,7788**. Kazanç **0,2809 puan**, göreli **%55,71**.
   Gerçek değişim ≥1,300074 puan olan 207 pencerede model 0,6733 / 2,4182.
   Bu geriye dönük bir gruptur. +30 kapsaması **%89,17**, nokta bazında
   **%90,35**, 30 noktanın birlikte kapsanması **%69,69**. Garanti yok.
   Tam test yeniden çalıştırılmadı; pencere bazında galibiyet kaydedilmemiş.
   417 HDC2010 uyarısı, kartın tipik doğruluk koşullarının SHT35 kayıtlarına
   varsayımsal uygulanmasından kaynaklanır. Uyarılı pencereler puana dahildir.

   **480 örnekte tekrar:** MAE sırasıyla 0,5567 / 0,6312 / 0,4940 / 0,2002.
   Üç basit yöntem bağımsız formülle kontrol edildi. Modelin P95'i 0,6564.
   Trend karşısında 359 kazanç (%74,79), 0 eşitlik, 121 kayıp; MAE
   farkı 0,2938 puan (%59,48). Yüksek değişimde 50 pencere, MAE 0,6627,
   P95 2,2381. Kapsama +30 **%91,88**, nokta **%91,58**, tüm eğri **%72,50**.
   Son ikisi için aynı 480 pencerenin kaynaktaki gelecek 30 okuması kullanıldı.
   Ek oranlar tanımlayıcıdır; seçim, eşikler ve model sabit kaldı.

3. **Sensör ve aktarım** — `src/kaynak.py:32–100`, `model/nem.json:1`,
   `src/izleme.py:63–69`. Son sıcaklığın eğitim sınırları 10,2304–23,7610 °C,
   son nemin %48,2231–84,5258. **Yapay**, 60 sabit girdiyle +30:
   20 °C ve %60 → %60,0713 (+0,0713 puan); 36,7 °C ve %17 → %17,1011
   (+0,1011 puan). İlkinde yalnız iki yayılım sıfır olup eğitim dışında;
   ikincide son seviyeler de dışarıda. İkinci yapay koşul için eski bir
   gözlem kullanıldı. %17 fiziksel olarak mümkün. [TI §6.5](https://www.ti.com/document-viewer/HDC2010/datasheet/GUID-XXXXXXXX-SF0T-XXXX-XXXX-000000227336)
   yoğuşmasız 0–60 °C ve %20–80 RH için tipik ±2 puan belirtir.
   Sınırlar dahildir; uygulama sınırda da uyarır. Bu uyarı SHT35 dosyalarında
   varsayımsaldır. Düzeltme: cihaz ağacı kimliği, ölçek, ofset ve iki saat
   denetimi; [ön prova](../src/README.md) tüm riskli pencereleri raporlar.

4. **Gösterim** — `demo.py:64–69,108–162,187–188`. 0, 59, 60, 67 ve 89
   okuma sonrası yapay I/O hatasında kontrollü deney durdu; ilk iki durumda
   model hiç çağrılmadı. Sonraki okumalar değişince sabit tahmin değişmedi.
   Düzeltme: boş Enter ve terminal kontrolü, önceden sabitlenen trend,
   üç hata ve uyarılar. Gerçek kayıp için ayrı `--izle` akışı 60 gerçek
   okumadan sonra en çok 30 s tahmin eder. Dönüşte yeni geçmiş bekler.
   Kayıp davranışı yalnız birim testleriyle doğrulandı.

5. **Jüri ve teslim** — `degerlendir.sh:4–9`, `src/juri_tahmin.py:27–38`,
   `README.md:92–100,124–163`, `olcum/kontrol.py:184–186`.
   Jüri ve demo aynı `sabitle` işlevini kullanır. Çıkarım CPU'da, TIDL yok.
   MIT şablonu, CC BY 4.0 veri atfı ve AI beyanı mevcut. Başlangıçtaki
   512 dosyada aranan özel yol, e-posta, IP veya erişim anahtarı kalıplarına rastlanmadı.
   Resmî şablon ve iki kontrol betiği [ana depoyla](https://github.com/t3gemstone/challenge-01)
   eşleşti. Windows varsayılan Bash yolu WindowsApps idi. Git Bash ile
   `bash -n` ve Python 3.14.7 şablon denetimi geçti. Kabuk başlatma
   sorununu sözdizimi hatası olarak yorumlamayın. Şartname v1.3 s.3, 6–7,
   [uzak gösterim](https://community.t3gemstone.org/t/1110/2) ve
   [PR açıklaması](https://community.t3gemstone.org/t/1101/2) uyarınca
   gerçek video, README bağlantısı, ana depoya PR ve form teyidi bekliyor.

## Bilgisayarda yalnız şablon denetimi

Repo kökünde Windows PowerShell. Aşağıdaki komut yalnız alt işlemde Git Bash'i
öne alır. Kurulum yapmaz; model çalıştırmaz.

```powershell
powershell -NoProfile -Command {
  $env:PATH = "C:\Program Files\Git\bin;$env:PATH"
  $env:PYTHONDONTWRITEBYTECODE = '1'
  $env:PYTHONUTF8 = '1'
  python olcum/kontrol.py --takim team1010
  exit $LASTEXITCODE
}
```
