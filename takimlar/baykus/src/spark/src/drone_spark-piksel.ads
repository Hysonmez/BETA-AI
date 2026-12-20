--  Canlı kip kabuğunun sıcak piksel döngüleri: NV12 → RGB, nokta, saydam dolgu, yarıya küçültme.
--  rust/calistir/src/jpeg.rs `nv12_rgb` ve cizim.rs `nokta`, `dolu`, `yariya` karşılığı (bit bit aynı).
--
--  Önceden uygulama/src (kanıtsız kabuk) içindeydi ve çalışma anı denetimleriyle -O2 derleniyordu; her
--  piksel erişimi sınır/taşma denetiminden geçtiği için Rust'tan yavaştı (NV12 14 ms'ye karşı 9 ms).
--  Burada GNATprove hiçbir girdi için dizi sınırı aşımı, tam sayı taşması ya da aralık dışı değer
--  olmadığını kanıtlar; böylece çekirdeğin geri kalanı gibi -O3 -gnatp (denetimsiz) derlenebilir.
--  Ön koşulları çağıran (kabuk) çalışma anında sınar.

with Interfaces;
with Drone_Spark.On_Isleme;

package Drone_Spark.Piksel with SPARK_Mode is

   subtype Bayt_Dizisi is On_Isleme.Bayt_Dizisi;
   subtype Kenar is On_Isleme.Kenar;                      --  1 .. 8192
   subtype Kenar0 is Natural range 0 .. On_Isleme.En_Buyuk_Kenar;
   subtype Koord is Long_Long_Integer;
   subtype Oran is Float range 0.0 .. 1.0;

   type Renk is array (0 .. 2) of Interfaces.Unsigned_8;

   subtype Uzun is Long_Long_Integer;

   --  NV12 için gereken en az bayt: Boy satır Y + ((Boy - 1) / 2) tam UV satırı + son UV satırında En bayt.
   function Nv12_Uzunlugu (En, Boy, Adim : Kenar) return Uzun is
     (Uzun (Adim) * Uzun (Boy) + Uzun (Adim) * Uzun ((Boy - 1) / 2) + Uzun (En));

   --  NV12 (Y düzlemi + iç içe UV, satır adımı Adim) → RGB (satır satır, piksel başına 3 bayt),
   --  BT.601 sınırlı aralık, OpenCV COLOR_YUV2RGB_NV12 tam sayı katsayıları. Cikti'in ilk En*Boy*3
   --  baytı yazılır.
   procedure Nv12_Rgb
     (Nv12  : Bayt_Dizisi;
      En    : Kenar;
      Boy   : Kenar;
      Adim  : Kenar;
      Cikti : in out Bayt_Dizisi)
   with Pre => En mod 2 = 0
               and then En <= Adim
               and then Uzun (Nv12'Length) >= Nv12_Uzunlugu (En, Boy, Adim)
               and then Uzun (Cikti'Length) >= Uzun (En) * Uzun (Boy) * 3;

   --  (X, Y) görüntü içindeyse pikseli R yapar; dışındaysa hiçbir şey yapmaz.
   procedure Nokta
     (Veri : in out Bayt_Dizisi;
      En   : Kenar0;
      Boy  : Kenar0;
      X, Y : Koord;
      R    : Renk)
   with Inline,
        Pre => Uzun (Veri'Length) >= Uzun (En) * Uzun (Boy) * 3;

   --  [X1, X2) × [Y1, Y2) dikdörtgenini (görüntüyle kesişen kısmı) Saydamlik oranında R ile karıştırır:
   --  v + (r − v) · s, f32, sıfıra doğru kesilir (Rust `as u8`).
   procedure Dolu
     (Veri      : in out Bayt_Dizisi;
      En        : Kenar0;
      Boy       : Kenar0;
      X1, Y1    : Koord;
      X2, Y2    : Koord;
      R         : Renk;
      Saydamlik : Oran)
   with Pre => Uzun (Veri'Length) >= Uzun (En) * Uzun (Boy) * 3;

   --  Çizgi uçları için sınır: kabuk 4 · max(en, boy) dışındaki çizgileri zaten çizmez (en çok 4 · 8192).
   Uc_Siniri : constant := 4 * On_Isleme.En_Buyuk_Kenar;
   subtype Uc is Koord range -Uc_Siniri .. Uc_Siniri;
   subtype Kalinlik is Koord range 0 .. 64;

   --  Kalın çizgi: Bresenham, her noktada Kal × Kal kare (sol üst köşe −Kal/2 kayık).
   procedure Cizgi
     (Veri           : in out Bayt_Dizisi;
      En             : Kenar0;
      Boy            : Kenar0;
      Ax, Ay, Bx, By : Uc;
      Kal            : Kalinlik;
      R              : Renk)
   with Pre => Uzun (Veri'Length) >= Uzun (En) * Uzun (Boy) * 3;

   --  5×7 bitmap yazı tipi (büyük harf, rakam, birkaç işaret). Var = False: karakterin glifi yok.
   type Glif7 is array (0 .. 6) of Interfaces.Unsigned_8;
   procedure Glif (C : Character; G : out Glif7; Var : out Boolean);

   subtype Yazi_Koord is Koord range -2 ** 40 .. 2 ** 40;
   subtype Olcek_Turu is Koord range 0 .. 64;
   En_Uzun_Metin : constant := 65_536;

   --  Metni (X, Y) sol üst köşeden, karakter başına 6 · Olcek ilerleyerek yazar. UTF-8 iki baytlık Türkçe
   --  harfler ASCII karşılığına çevrilir (İı→I, Şş→S, Ğğ→G, Üü→U, Öö→O, Çç→C); başka çok baytlılar boşluk.
   procedure Yazi
     (Veri  : in out Bayt_Dizisi;
      En    : Kenar0;
      Boy   : Kenar0;
      X, Y  : Yazi_Koord;
      Metin : String;
      Olcek : Olcek_Turu;
      R     : Renk)
   with Pre => Uzun (Veri'Length) >= Uzun (En) * Uzun (Boy) * 3
               and then Metin'Length <= En_Uzun_Metin
               and then Metin'Last < Integer'Last - 4;

   --  2×2 ortalama ile yarıya küçültme: (a + b + c + d + 2) / 4.
   procedure Yariya
     (Veri  : Bayt_Dizisi;
      En    : Kenar0;
      Boy   : Kenar0;
      Cikti : in out Bayt_Dizisi)
   with Pre => Uzun (Veri'Length) >= Uzun (En) * Uzun (Boy) * 3
               and then Uzun (Cikti'Length) >= Uzun (En / 2) * Uzun (Boy / 2) * 3;

end Drone_Spark.Piksel;
