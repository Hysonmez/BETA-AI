--  Kare üzerine çizim (RGB, satır satır): kutu, çizgi, yazı. rust/calistir/src/cizim.rs karşılığı;
--  dış kütüphane yok, kartta da aynı kod. Kayan noktadan tam sayıya çevirmeler Rust'taki `as i64` gibi
--  sıfıra doğru keser (Ada'nın yuvarlayan tür dönüşümü kullanılmaz).

with Interfaces;
with Drone_Spark.On_Isleme;
with Tampon;

package Cizim is

   subtype Tam is Long_Long_Integer;

   type Renk is array (0 .. 2) of Interfaces.Unsigned_8;

   --  [x1, y1, x2, y2]
   type Kutu4 is array (0 .. 3) of Long_Float;

   --  Veri: En*Boy*3 bayt (R,G,B), Veri'First konumundan başlar.
   --  Nv12 = True (08.12.2026): Veri sıkı NV12 (Nv12_Piksel); çizimler doğrudan Y/UV'ye yazılır.
   type Tuval is record
      Veri : Tampon.Bayt_Erisim;
      En   : Natural := 0;
      Boy  : Natural := 0;
      Nv12 : Boolean := False;
   end record;

   --  Rust `v as i64`: sıfıra doğru keser, sınır dışını doyurur, NaN → 0.
   function Kes (V : Long_Float) return Tam;

   procedure Nokta (T : Tuval; X, Y : Tam; R : Renk);

   --  [x1, x2) × [y1, y2) dikdörtgenini Saydamlik oranında R ile karıştırır.
   procedure Dolu (T : Tuval; X1, Y1, X2, Y2 : Tam; R : Renk; Saydamlik : Float);

   --  Kalın çizgi (Bresenham, her noktada Kal×Kal kare).
   procedure Cizgi (T : Tuval; Ax, Ay, Bx, By : Long_Float; Kal : Tam; R : Renk);

   procedure Kutu (T : Tuval; K : Kutu4; Kal : Tam; R : Renk);

   --  Kesik çizgili kutu (tahmin edilen konum, yasak bölge).
   procedure Kesik_Kutu (T : Tuval; K : Kutu4; Kal : Tam; R : Renk);

   --  5×7 bitmap yazı (büyük harf; UTF-8 Türkçe harfler ASCII karşılığına çevrilir).
   procedure Yazi (T : Tuval; X, Y : Tam; Metin : String; Olcek : Tam; R : Renk);

   --  Metindeki karakter (UTF-8 kod noktası) sayısı × 6 × Olcek.
   function Yazi_Genisligi (Metin : String; Olcek : Tam) return Tam;

   --  2×2 ortalama ile yarıya küçült. Cikti'Length = (En/2)*(Boy/2)*3 olmalı.
   procedure Yariya
     (Veri  : Drone_Spark.On_Isleme.Bayt_Dizisi;
      En    : Natural;
      Boy   : Natural;
      Cikti : out Drone_Spark.On_Isleme.Bayt_Dizisi);

end Cizim;
