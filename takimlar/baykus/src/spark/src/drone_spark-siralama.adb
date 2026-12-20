package body Drone_Spark.Siralama with SPARK_Mode is

   procedure Sirala (A : in out Oge_Dizisi; Alt, Ust : Integer) is
      B   : Oge_Dizisi (A'Range) := A;
      Gen : Positive := 1;  --  birleştirilen sıralı parçaların uzunluğu
   begin
      if A'Length <= 1 then
         return;
      end if;
      while Gen < A'Length loop
         pragma Loop_Invariant (Indisler_Icinde (A, Alt, Ust) and then Indisler_Icinde (B, Alt, Ust));
         pragma Loop_Variant (Increases => Gen);
         declare
            Sol : Positive := A'First;
         begin
            loop
               pragma Loop_Invariant (Sol in A'Range);
               pragma Loop_Invariant (Indisler_Icinde (A, Alt, Ust) and then Indisler_Icinde (B, Alt, Ust));
               pragma Loop_Variant (Increases => Sol);
               declare
                  --  A (Sol .. Orta) ve A (Orta + 1 .. Sag) birleştirilip B (Sol .. Sag)'a yazılır.
                  Orta : constant Positive := (if A'Last - Sol >= Gen then Sol + Gen - 1 else A'Last);
                  Sag  : constant Positive := (if A'Last - Orta >= Gen then Orta + Gen else A'Last);
                  I    : Positive := Sol;
                  J    : Positive := Orta + 1;
                  K    : Positive := Sol;
               begin
                  while K <= Sag loop
                     pragma Loop_Invariant (I in Sol .. Orta + 1);
                     pragma Loop_Invariant (J in Orta + 1 .. Sag + 1);
                     pragma Loop_Invariant (K = I + (J - Orta - 1));
                     pragma Loop_Invariant (Indisler_Icinde (B, Alt, Ust));
                     pragma Loop_Variant (Increases => K);
                     --  Kararlılık: eşitlikte soldaki (önceki) öğe önce gelir.
                     if I <= Orta and then (J > Sag or else not (A (J).Anahtar < A (I).Anahtar)) then
                        B (K) := A (I);
                        I := I + 1;
                     else
                        B (K) := A (J);
                        J := J + 1;
                     end if;
                     K := K + 1;
                  end loop;
                  exit when Sag >= A'Last;
                  Sol := Sag + 1;
               end;
            end loop;
         end;
         A := B;
         Gen := (if Gen > A'Length / 2 then A'Length else 2 * Gen);
      end loop;
   end Sirala;

end Drone_Spark.Siralama;
