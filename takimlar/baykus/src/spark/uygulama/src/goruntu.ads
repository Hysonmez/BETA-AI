--  JPEG/PNG okuma: GID (saf Ada, MIT). Jürinin kartında hiçbir sistem kütüphanesi gerekmez.
--  Rust sürümü `image` kütüphanesini kullanıyor (o da EXIF yönünü uygulamaz); burada da uygulanmaz.

with Drone_Spark.On_Isleme;
with Tampon;

package Goruntu is

   subtype Bayt_Erisim is Tampon.Bayt_Erisim;  --  çok çekirdekli hazırlama (Paralel_Hazirla) aynı türü alır

   --  RGB, satır satır, üst satırdan başlayarak; uzunluk En*Boy*3.
   procedure Oku (Yol : String; Veri : out Bayt_Erisim; En, Boy : out Positive);

   --  Yalnız boyutlar (etiketleri piksele çevirmek için).
   procedure Boyut_Oku (Yol : String; En, Boy : out Positive);

   procedure Serbest (Veri : in out Bayt_Erisim);

end Goruntu;
