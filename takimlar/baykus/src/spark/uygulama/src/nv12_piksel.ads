--  NV12 görüntü üzerine doğrudan çizim ve NV12'den seçmeli RGB çıkarma (08.12.2026).
--
--  Canlı kipte 1280×720 görüntü önceden tümüyle RGB'ye çevriliyor (34 ms), HUD RGB'ye çiziliyor, yayın için
--  yine NV12'ye çevriliyordu. Bu paketle HUD doğrudan NV12'ye çizilir ve kodlayıcıya NV12 gider; modele
--  yarım çözünürlüklü RGB (Yarim_Rgb), sınıflandırıcıya yalnız kırpma bölgesinin RGB'si (Bolge_Rgb) üretilir.
--
--  NV12 burada sıkıdır: satır adımı = En, önce En × Boy bayt Y, ardından (Boy / 2) satır iç içe U,V.
--  En ve Boy çift olmalı. Çizim işlevleri Drone_Spark.Piksel'in (RGB) karşılıklarıyla aynı geometriyi çizer;
--  renk Y'ye piksel başına, U/V'ye 2×2 blok başına yazılır. Kanıtsız kabuk kodu: girişte sınanır.

with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Drone_Spark.Piksel;

package Nv12_Piksel is

   subtype Tam is Long_Long_Integer;
   subtype Renk is Drone_Spark.Piksel.Renk;

   function Uzunluk (En, Boy : Natural) return Natural is (En * Boy + En * (Boy / 2));

   --  Veri geçerli bir sıkı NV12 tuvali mi (En, Boy çift, > 0; uzunluk yeterli)?
   function Gecerli (V : Bayt_Dizisi; En, Boy : Natural) return Boolean is
     (En > 0 and then Boy > 0 and then En mod 2 = 0 and then Boy mod 2 = 0
      and then En <= 8192 and then Boy <= 8192
      and then V'Length >= Uzunluk (En, Boy));

   procedure Nokta (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; R : Renk);

   --  (X, Y) pikselini R ile A/255 oranında karıştırır (HUD yazı ve disk kenarları).
   procedure Karistir (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; R : Renk; A : Natural);

   --  [X1, X2) × [Y1, Y2) dikdörtgenini Saydamlik oranında R ile karıştırır (U/V her blokta bir kez).
   procedure Dolu (V : in out Bayt_Dizisi; En, Boy : Natural; X1, Y1, X2, Y2 : Tam; R : Renk;
                   Saydamlik : Float);

   --  Kalın çizgi: Drone_Spark.Piksel.Cizgi ile aynı Bresenham ve Kal × Kal kare.
   procedure Cizgi (V : in out Bayt_Dizisi; En, Boy : Natural; Ax, Ay, Bx, By : Tam; Kal : Tam; R : Renk);

   --  5×7 bitmap yazı: Drone_Spark.Piksel.Yazi ile aynı glif ve yerleşim.
   procedure Yazi (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; Metin : String; Olcek : Tam;
                   R : Renk);

   --  Satır adımı Adim olan NV12'yi sıkı NV12'ye kopyalar (Hedef'in ilk Uzunluk (En, Boy) baytı).
   procedure Sikistir (Kaynak : Bayt_Dizisi; En, Boy, Adim : Natural; Hedef : in out Bayt_Dizisi);

   --  Yarım çözünürlüklü RGB, (En / 2) × (Boy / 2) × 3 bayt: her piksel 2×2 Y ortalaması ve o bloğun U,V'si
   --  (Drone_Spark.Piksel.Nv12_Rgb ile aynı tam sayı katsayıları).
   procedure Yarim_Rgb (V : Bayt_Dizisi; En, Boy : Natural; Cikti : in out Bayt_Dizisi);

   --  [X0, X1) × [Y0, Y1) bölgesinin görüntüyle kesişenini tam çözünürlükte, En × Boy × 3 baytlık RGB tuvalin
   --  aynı konumuna yazar; değerler Drone_Spark.Piksel.Nv12_Rgb ile bit bit aynı.
   procedure Bolge_Rgb (V : Bayt_Dizisi; En, Boy : Natural; X0, Y0, X1, Y1 : Tam; Cikti : in out Bayt_Dizisi);

end Nv12_Piksel;
