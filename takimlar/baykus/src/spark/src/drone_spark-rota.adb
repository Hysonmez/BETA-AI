package body Drone_Spark.Rota with SPARK_Mode is

   function Tahmin (P : Konum; V : Hiz; U : Ufuk) return Long_Float is
   begin
      return P + V * U;
   end Tahmin;

   function Isabet (Tx, Ty, Gx, Gy : Konum; En, Boy : Boyut) return Boolean is
   begin
      return abs (Tx - Gx) <= En / 2.0 and then abs (Ty - Gy) <= Boy / 2.0;
   end Isabet;

end Drone_Spark.Rota;
