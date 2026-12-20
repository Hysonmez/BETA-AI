# Güvenlik kuralları

## Paylaşılmayanlar

Depoda, notebook'ta, pull request metninde ve commit iletisinde şunlar durmaz:

- API anahtarı, parola, oturum çerezi, özel anahtar
- Kaggle veya bulut kimlik dosyası
- Kişiyi tanımlayan ad-soyad ve kişisel e-posta
- Başka bir üyenin Drive veya hesap parolası

Yarışma şablonu, repoda ad-soyad gibi kişiyi tanımlayabilecek bilgi bulunmamasını ister. Git yazar alanına yazılan ad ve e-posta da bu kapsamdadır. Üyeler GitHub kullanıcı adıyla anılır. Kullanıcı adı yazılana kadar belgeler rol adı kullanır: kaptan, karar motoru, görüntü.

`olcum/kontrol.py` metin dosyalarında AWS erişim anahtarı, belirli API anahtarı kalıpları, Kaggle anahtarı ve özel anahtar bloğu arar. Eşleşme hata sayılır. Denetimin aramadığı bir gizli bilgi de yazılmaz.

## Drive ve Colab

Drive paylaşımı, klasör izni ve üyenin kendi hesabındaki kısayol ile yapılır. Anahtar veya parola notebook hücresine yapıştırılmaz. Notebook çıktısı commit edilmeden önce hesap yolu ve belirteç açısından gözden geçirilir.

## Yerel dosyalar

Kayıt dışı yerel dosyalar silinerek "temizlenmez". Gönderilmeyecekleri `rules/github.md` içinde durur. Gönderilecek kopya ayrıca taranır. Tarama adımları `skills/security/SKILL.md` dosyasındadır.

## Resmî dosyalar

Güvenlik düzeltmesi gerekçesiyle `olcum/` veya başka bir resmî dosya takım dalında değiştirilmez. Böyle bir ihtiyaç ayrı karar olarak kaptana bildirilir.
