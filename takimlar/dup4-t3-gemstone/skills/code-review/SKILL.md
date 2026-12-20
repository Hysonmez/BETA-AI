# Kod incelemesi

## Skill adı

`code-review`

## Açıklama

Takım klasöründeki bir değişikliği yarışma çerçevesine, güvenlik kurallarına ve V1.3 kararına göre okur. Bulguları hata, uyarı ve öneri olarak ayırır.

## Kullanım koşulları

- Pull request veya kayıt dışı bir fark incelenecekse
- Bir değişikliğin takım klasörü dışına taşıp taşmadığı soruluyorsa

Ürün tasarımını bu inceleme sırasında seçmez.

## Görev kapsamı

- Değişen yolları listeler.
- Resmî dosyaya, `main` dalına ve başka bir takım klasörüne dokunulup dokunulmadığına bakar.
- Gizli bilgi ve kişisel veri için `skills/security/SKILL.md` ölçütlerini uygular.
- Şablonun zorunlu dosyalarının durduğunu ve README başlıklarının silinmediğini kontrol eder.
- Yeni bağımlılığın sürümünün sabitlenip sabitlenmediğine bakar.
- Notebook çıktısının commit'e girip girmediğine bakar.
- V1.3 ile çelişen teknolojiyi işaretler. İlk teslim dışı yığın şunlardır: TensorFlow, Keras, TFLite, MobileNet, Next.js, FastAPI, SQLite.
- Kilitlenmemiş bir ayrıntının kesin cümleyle yazıldığı yerleri işaretler. Kartta koşulmamış TIDL aktarımı bu ayrıntıdır.

## Çalışma prensipleri

- İnceleme, değişikliği kendiliğinden birleştirmez.
- Ayrı bir test çerçevesi kurmayı önermez. Ölçüm girişi `degerlendir.sh` olarak kalır.
- Kartta denenmemiş uyumluluk "uyumlu" diye yazılmaz.
- Yerel deneme kodu, inceleme sırasında silinmez.
- Bulgu, dosya yolu ve beklenen düzeltmeyle yazılır. Üslup kısa tutulur.
- Birleştirme kararı takım kaptanına bırakılır.
