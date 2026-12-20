--  Kararlı sıralama (aşağıdan yukarı birleştirmeli): Cozme (skora göre azalan) ve Metrik (görüntü, skor)
--  için ortak. Rust `sort_by` gibi kararlıdır: eşit anahtarlarda giriş sırası korunur. NMS ve mAP sonuçları
--  eşit skorlarda bu sıraya bağlı olduğu için kararlılık şarttır.

package Drone_Spark.Siralama with SPARK_Mode, Pure is

   --  Sıralanan öğe: anahtar ve sıralanan asıl dizideki yeri.
   type Oge is record
      Anahtar : Long_Float := 0.0;
      Indis   : Natural := 0;
   end record;

   type Oge_Dizisi is array (Positive range <>) of Oge;

   function Indisler_Icinde (A : Oge_Dizisi; Alt, Ust : Integer) return Boolean is
     (for all I in A'Range => A (I).Indis in Alt .. Ust);

   --  Anahtara göre ARTAN, kararlı (azalan için anahtarın eksisi verilir).
   --  Kanıtlanan: çalışma anı hatası yok; öğelerin indisleri verilen aralıkta kalır (indisle erişen
   --  çağıranın dizi sınırı kanıtı buna dayanır).
   procedure Sirala (A : in out Oge_Dizisi; Alt, Ust : Integer)
   with Always_Terminates,
        Pre  => A'Last <= Positive'Last / 4 and then Indisler_Icinde (A, Alt, Ust),
        Post => Indisler_Icinde (A, Alt, Ust);

end Drone_Spark.Siralama;
