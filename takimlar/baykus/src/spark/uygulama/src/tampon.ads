--  Büyük görüntü/tensör tamponları (öbekte): canlı kipte kareler iş parçacıkları arasında gösterici
--  ile taşınır, kopyalanmaz.

with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;

package Tampon is

   type Bayt_Erisim  is access all Bayt_Dizisi;
   type Kayan_Erisim is access all Kayan_Dizisi;

   procedure Serbest (B : in out Bayt_Erisim);
   procedure Serbest (K : in out Kayan_Erisim);

   --  B'yi tam N baytlık (0 .. N - 1) yapar; boyu zaten N ise dokunmaz (içerik korunmaz).
   procedure Boyutla (B : in out Bayt_Erisim; N : Positive);

   --  B'nin en az N bayt yeri olmasını sağlar (fazlası kalabilir).
   procedure En_Az (B : in out Bayt_Erisim; N : Positive);

end Tampon;
