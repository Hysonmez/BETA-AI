--  Kutu örtüşmesi (IoU) ve sınıfsız NMS: rust/cekirdek/src/cozme.rs `iou` ve `nms` karşılığı.

package Drone_Spark.Geometri with SPARK_Mode, Pure is

   --  Piksel koordinatları için güvenli sınır: çözülmüş YOLOX kutuları görüntü dışına taşabilir
   --  (exp(10)·32 ≈ 704 000 model pikseli) ve özgün görüntüye dönüşte oran'a (>= 0,01) bölünür;
   --  ±1e8 bunların hepsini kapsar ve çarpımların (en çok 4e16) taşmadığını kanıtlatır.
   Sinir : constant := 1.0E8;
   subtype Koord is Long_Float range -Sinir .. Sinir;

   type Kutu is record
      X1, Y1, X2, Y2 : Koord := 0.0;
   end record;

   --  Sol üst köşe sağ alt köşenin solunda ve üstünde (boş kutu da olabilir).
   function Duzgun (K : Kutu) return Boolean is (K.X1 <= K.X2 and then K.Y1 <= K.Y2);

   --  Kesişim / birleşim. Kanıtlanan: taşma ve sıfıra bölme yok, sonuç her zaman [0, 1].
   function IoU (A, B : Kutu) return Long_Float
   with Pre  => Duzgun (A) and then Duzgun (B),
        Post => IoU'Result in 0.0 .. 1.0;

   subtype Oran is Long_Float range 0.0 .. 1.0;

   type Tespit is record
      K : Kutu;
      S : Oran := 0.0;  --  güven skoru
   end record;

   type Tespit_Dizisi is array (Positive range <>) of Tespit;
   type Bayrak_Dizisi is array (Positive range <>) of Boolean;

   function Hepsi_Duzgun (D : Tespit_Dizisi) return Boolean is
     (for all I in D'Range => Duzgun (D (I).K));

   --  NMS: `D` skora göre azalan sırada verilir (Rust'ta olduğu gibi sıralama çağıranın işi).
   --  Her kutu, daha önce TUTULMUŞ bir kutuyla IoU >= Esik ise atılır, değilse tutulur.
   --  Kanıtlanan sözleşmeler:
   --    1) en yüksek skorlu (ilk) kutu her zaman tutulur;
   --    2) tutulan kutuların hiçbir ikisi eşik kadar ya da daha çok örtüşmez;
   --    3) atılan her kutuyu, kendisinden önce tutulmuş bir kutu en az eşik kadar örter;
   --    4) Sayi tutulan kutu sayısıdır ve girdi uzunluğunu aşmaz.
   procedure NMS
     (D    : Tespit_Dizisi;
      Esik : Oran;
      Tut  : out Bayrak_Dizisi;
      Sayi : out Natural)
   with
     Pre  => Tut'First = D'First and then Tut'Last = D'Last and then Hepsi_Duzgun (D),
     Post =>
       Sayi <= D'Length
       and then (if D'Length > 0 then Tut (D'First))
       and then (for all I in D'Range =>
                   (for all J in D'Range =>
                      (if I < J and then Tut (I) and then Tut (J)
                       then IoU (D (J).K, D (I).K) < Esik)))
       and then (for all J in D'Range =>
                   (if not Tut (J) then
                      (for some I in D'First .. J - 1 =>
                         Tut (I) and then IoU (D (J).K, D (I).K) >= Esik)));

end Drone_Spark.Geometri;
