--  Canlı kip kare hattı (04.12.2026, canli.adb'den ayrıldı): tespitlerden sonra her karede yapılan iş.
--    yasak bölge süzgeci → takip kipi (eşik + büyük kutu süzgeci + çift eşikli izleyici + rota hayaletleri)
--    → kıpırdamazlık süzgeci → doğrulama katmanları (görünüm + süreklilik + yörünge).
--  Canlı kip (canli.adb) ve video değerlendirmesi (video_olcum.adb) aynı kodu çalıştırır; böylece jürinin video
--  ölçümü canlı kipte ekranda görülen kararın kendisidir.

with Ada.Containers.Doubly_Linked_Lists;
with Ada.Containers.Vectors;
with Drone_Spark.Dogrulama;
with Drone_Spark.Geometri;  use Drone_Spark.Geometri;
with Drone_Spark.Izci;
with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Cizim;

package Canli_Hat is

   --  Kıpırdamazlık süzgeci: kilitli hedef bu kadar sn boyunca bu kadar pikselden az kıpırdarsa sabit
   --  nesnedir (lamba duyu, çivi...): kilit bırakılır, o yer yasaklanır (ekran_dene.py ile aynı kural).
   SABIT_SN  : constant := 4.0;
   SABIT_PX  : constant := 2.0;
   --  Yasaklar kalıcı değil (Rust ile aynı, 29.11.2026): havada asılı gerçek drone'un bölgesi sonsuza dek kör
   --  kalmasın. Skoru bu sınırın üstündeki kıpırdamayan tespit hiç yasaklanmaz (drone yüksek, lamba/çivi düşük).
   YASAK_OMRU        : constant := 30.0;
   YASAK_SKOR_SINIRI : constant := 0.5;
   --  takip.rs: kipin rota "hayalet" ufku, kare alanının bu oranından büyük kutular atılır.
   ROTA_UFKU     : constant := 0.4;
   EN_BUYUK_ALAN : constant := 0.15;

   Kip_Esik : constant Long_Float := Drone_Spark.Izci.Onerilen.Takip_Esigi;

   type Hayalet is record
      Vade : Long_Float;
      K    : Cizim.Kutu4;
   end record;
   package Hayalet_Listesi is new Ada.Containers.Doubly_Linked_Lists (Hayalet);

   type Kip is record
      Iz         : Drone_Spark.Izci.Izci;
      Hayaletler : Hayalet_Listesi.List;
   end record;

   type Yasak_Yer is record
      X, Y, R : Long_Float;
      Te      : Long_Float;   --  eklendiği an
   end record;
   package Yasak_Listesi is new Ada.Containers.Vectors (Positive, Yasak_Yer);

   type Konum_Zaman is record
      T, X, Y : Long_Float;
   end record;
   package Konum_Listesi is new Ada.Containers.Doubly_Linked_Lists (Konum_Zaman);

   type Hat is record
      K              : Kip;
      Yasak          : Yasak_Listesi.Vector;
      Sabit_Gecmis   : Konum_Listesi.List;
      Dogrulama_Acik : Boolean := True;
      Dog            : Drone_Spark.Dogrulama.Dogrulayici;
      Dog_Durum      : Drone_Spark.Dogrulama.Durum;
      Onceki_Izliyor : Boolean := False;
   end record;

   --  Baştan başlat (yeni video / yeni çalışma). Dogrulama False ise katmanlar hiç çalışmaz.
   procedure Ac (H : in out Hat; Dogrulama : Boolean);

   type Kare_Sonucu is record
      Tam_Sayi        : Natural := 0;      --  yasak süzgecinden geçen tespit (Tam_T (1 .. Tam_Sayi))
      Kutu_Sayisi     : Natural := 0;      --  kip eşiğinden geçen kutu (Kutular (1 .. Kutu_Sayisi))
      Secilen         : Tespit;
      Kilit           : Boolean := False;  --  izleyici bu karede kilitli (kıpırdamazlık bırakması ÖNCESİ)
      Onay            : Boolean := False;  --  kilitli ve doğrulama katmanlarının üçü de geçti (katmanlar kapalıysa = Kilit)
      Sinif_Ms        : Long_Float := -1.0; --  sınıflandırıcı süresi (çalışmadıysa < 0)
      Sabit_Birakildi : Boolean := False;
      Sabit_X, Sabit_Y : Long_Float := 0.0;
   end record;

   --  Bir kare. Ham: çözülmüş tespitler (skor >= Kip_Esik); Rgb: En × Boy × 3 bayt (sınıflandırıcı kırpması).
   --  Tam_T ve Kutular en az Ham'ın uzunluğunda olmalı.
   procedure Kare
     (H       : in out Hat;
      T       : Long_Float;
      En, Boy : Positive;
      Ham     : Tespit_Dizisi;
      Rgb     : Bayt_Dizisi;
      Tam_T   : in out Tespit_Dizisi;
      Kutular : in out Tespit_Dizisi;
      S       : out Kare_Sonucu);

end Canli_Hat;
