--  COCO tarzı ortalama kesinlik (AP): rust/cekirdek/src/metrik.rs `ortalama_kesinlik` karşılığı (bit bit aynı).
--  pycocotools COCOeval (iouType="bbox"): tek sınıf, alan "all", görüntü başına en çok 100 tespit,
--  101 noktalı ortalama, kalabalık (iscrowd) mantığı dahil. Hiç (kalabalık olmayan) gerçek kutu yoksa -1.

package Drone_Spark.Metrik with SPARK_Mode is

   type Xywh is record
      X, Y, W, H : Long_Float := 0.0;
   end record;

   type Gercek is record
      Goruntu   : Natural := 0;
      K         : Xywh;
      Kalabalik : Boolean := False;
   end record;

   type Tahmin is record
      Goruntu : Natural := 0;
      Skor    : Long_Float := 0.0;
      K       : Xywh;
   end record;

   type Gercek_Dizisi is array (Positive range <>) of Gercek;
   type Tahmin_Dizisi is array (Positive range <>) of Tahmin;

   --  Kutu değerleri için kanıtlanan aralık (piksel; en, boy negatif olmaz).
   Deger_Siniri : constant := 1.0E6;

   function Gecerli (K : Xywh) return Boolean is
     (K.X in -Deger_Siniri .. Deger_Siniri and then K.Y in -Deger_Siniri .. Deger_Siniri
      and then K.W in 0.0 .. Deger_Siniri and then K.H in 0.0 .. Deger_Siniri);

   En_Cok_Kutu : constant := 100_000_000;

   --  Kanıtlanan: çalışma anı hatası yok; sonuç -1 (gerçek kutu yok) ya da [0, 1].
   function Ortalama_Kesinlik (G : Gercek_Dizisi; T : Tahmin_Dizisi; Iou_Esik : Long_Float) return Long_Float
   with Pre  => G'Length <= En_Cok_Kutu and then T'Length <= En_Cok_Kutu
                and then (for all I in G'Range => Gecerli (G (I).K))
                and then (for all I in T'Range => Gecerli (T (I).K)),
        Post => Ortalama_Kesinlik'Result = -1.0 or else Ortalama_Kesinlik'Result in 0.0 .. 1.0;

end Drone_Spark.Metrik;
