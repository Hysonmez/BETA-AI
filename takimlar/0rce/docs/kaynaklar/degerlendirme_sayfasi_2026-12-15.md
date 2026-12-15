<!--
Organizatörün değerlendirme sayfasının arşiv kopyası (README "Değerlendirme ölçütlerine göre kanıt" tablosunun ilk
sütunu buradan aynen alıntılanır; `python3 scripts/check_evidence_map.py --official docs/kaynaklar/degerlendirme_sayfasi_2026-12-15.md`).
Kaynak: https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/evaluation.md
İndirme: 2026-12-15, curl. İndirilen dosyanın SHA-256'sı: 5dc7e2214e5c520eb86b58a6b0512430ba1321febdd3e836b2266fe9bfe46ff4
Değişiklik: yalnızca baştaki YAML ön bilgisi (sitenin otomatik istemcilere arama API'si tarifi), "Documentation Index"
alıntı bloğu ve sondaki barındırma satırı çıkarıldı; aşağıdaki metin indirilen dosyanın 13.–58. satırlarıdır.
Bu sayfanın içeriği organizatöre aittir; burada yalnızca alıntıların denetlenebilmesi için tutulur.
-->

# Değerlendirme ve Teslim

> Jüri Heyeti değerlendirmesi, teslim edilecekler ve demo videosu kuralları

## Değerlendirme

Jüri Heyeti, teslim edilen GitHub reposunu kendi T3 Gemstone O1 kartında kurup çalıştırarak projeyi test eder. Bu
nedenle projenin, repodaki adımlar izlenerek başka bir kullanıcı tarafından tekrar çalıştırılabilir ve aynı
sonuçları verebilir olması gerekir.

> [!NOTE]
>
> Modelin test edilmesi için gerekli olan test verisi, reponun içinde ilgili dizine takım tarafından yüklenmiş
> olmalıdır. Önerilen biçimler için [Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats.md)
> sayfasına bakın.

Takım, geliştirdiği algoritmanın başarımını hangi metrikle ölçtüğünü ve bu metriğin neden uygun olduğunu bildirir.
Doğruluğa odaklanmış bir modelde hız gibi yan metrikler, Jüri Heyeti'nin değerlendirmesinde ikincil referans
olarak alınır.

## Teslim

Başvuru ve teslim, başvuru formu üzerinden tek adımda yapılır.

> [!WARNING]
>
> Son başvuru ve teslim tarihi **20 Aralık 2026, 23.59 (TSİ)**'dir. Bu tarihten sonra teslim kabul edilmez.

### Teslim edilecekler

> [accordion] Açık kaynaklı GitHub reposu
>
> Kaynak kod, model dosyaları (veya HuggingFace/Kaggle bağlantıları), kurulum ve çalıştırma adımları.

> [accordion] Demo videosu
>
> Projenin T3-GEM-O1 üzerinde çalıştığını gösteren video kaydı. Video, model eğitimi sırasında test verisi olarak
> sunulan içeriğin modelin başarımında bir avantaj yaratmadığını da göstermelidir.
>
> * Yapay zekâ modelinin gerçek zamanlı olarak gerçek bir ortamda test edilişini gösterir.
> * YouTube'a liste dışı ya da herkese açık olarak yüklenir. Bağlantı, başvuru formunda paylaşılır.
> * Kart, düzenek ve canlı çalışma anlaşılır bir biçimde gösterilmelidir.
> * Video en az 30, en çok 90 saniye uzunluğunda olmalı; kesintisiz, kurgusuz canlı çalışma çekimi içermelidir.
> * Anlatım ya da altyazı eklenebilir.
