--  Rota tahmini ve isabet kuralı: rust/cekirdek/src/kestirim.rs (sabit hız tahmini) ve
--  rust/calistir/src/canli.rs (isabet: gerçek merkez, tahmin kutusunun içinde mi) karşılığı.

package Drone_Spark.Rota with SPARK_Mode, Pure is

   --  Görüntü koordinatı (piksel), hız (piksel/sn) ve tahmin ufku (sn) için kanıtlanan aralıklar.
   subtype Konum is Long_Float range -1.0E5 .. 1.0E5;
   subtype Hiz   is Long_Float range -1.0E5 .. 1.0E5;
   subtype Ufuk  is Long_Float range 0.0 .. 10.0;
   subtype Boyut is Long_Float range 0.0 .. 1.0E5;

   --  Sabit hız: p + v·u. Kanıtlanan: taşma yok, sonuç sınırlı; u = 0 ise tahmin şimdiki konumdur.
   function Tahmin (P : Konum; V : Hiz; U : Ufuk) return Long_Float
   with Post => Tahmin'Result in -1.1E6 .. 1.1E6
                and then (if U = 0.0 then Tahmin'Result = P);

   --  İsabet: gerçek merkez, tahmin merkezli ve hedefin o anki boyundaki kutunun içinde mi
   --  (|dx| <= en/2 ve |dy| <= boy/2). Kanıtlanan: taşma yok; tahmin tam gerçeğin üstündeyse isabet.
   function Isabet (Tx, Ty, Gx, Gy : Konum; En, Boy : Boyut) return Boolean
   with Post => (if Tx = Gx and then Ty = Gy then Isabet'Result);

end Drone_Spark.Rota;
