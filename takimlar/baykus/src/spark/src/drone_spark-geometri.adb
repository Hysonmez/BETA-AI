package body Drone_Spark.Geometri with SPARK_Mode is

   --  Ara değer aralıkları: kanıt aracı kayan noktalı çarpımın üst sınırını kendiliğinden çıkaramıyor,
   --  bu yüzden kenar ve alanlar açıkça sınırlı alt türlerle tutulur (her atama ayrıca kanıtlanır).
   subtype Uzunluk is Long_Float range 0.0 .. 2.0 * Sinir;
   subtype Alan    is Long_Float range 0.0 .. 4.0 * Sinir * Sinir;

   --  Çarpım ayrı bir (satır içine alınmayan) işlevde: GCC -O3 aarch64'te a*b+c'yi tek FMA komutuna
   --  kaynaştırıyor (tek yuvarlama; aralık denetimi bunu engellemiyor), Rust kaynaştırmıyor. Bit bit
   --  aynılık için her çarpım Rust'taki gibi ayrı yuvarlanmalı.
   function Carp (A, B : Uzunluk) return Alan
   with Post => Carp'Result = A * B;
   pragma No_Inline (Carp);

   function Carp (A, B : Uzunluk) return Alan is (A * B);

   --  k / payda, 0 <= k < payda iken [0, 1]'de (bölme ayrı ve küçük bağlamda: kanıt hızlı ve kararlı).
   function Bolum (K : Alan; Payda : Long_Float) return Oran
   with Pre  => Payda > 0.0 and then K < Payda,
        Post => Bolum'Result = K / Payda;

   function Bolum (K : Alan; Payda : Long_Float) return Oran is (K / Payda);

   function IoU (A, B : Kutu) return Long_Float is
      X1 : constant Koord := Long_Float'Max (A.X1, B.X1);
      Y1 : constant Koord := Long_Float'Max (A.Y1, B.Y1);
      X2 : constant Koord := Long_Float'Min (A.X2, B.X2);
      Y2 : constant Koord := Long_Float'Min (A.Y2, B.Y2);
      W  : constant Uzunluk := (if X2 > X1 then X2 - X1 else 0.0);
      H  : constant Uzunluk := (if Y2 > Y1 then Y2 - Y1 else 0.0);
      Ea : constant Uzunluk := A.X2 - A.X1;
      Ha : constant Uzunluk := A.Y2 - A.Y1;
      Eb : constant Uzunluk := B.X2 - B.X1;
      Hb : constant Uzunluk := B.Y2 - B.Y1;
      K      : constant Alan := Carp (W, H);
      Alan_A : constant Alan := Carp (Ea, Ha);
      Alan_B : constant Alan := Carp (Eb, Hb);
      --  Rust ile aynı: payda = alan_a + alan_b - kesişim + 1e-9
      Payda  : constant Long_Float := Alan_A + Alan_B - K + 1.0E-9;
   begin
      --  Matematikte kesişim birleşimden büyük olamaz ve payda her zaman pozitiftir; bu iki dal yalnız
      --  kayan nokta yuvarlamasına karşı koruma (Rust'ta hiç girilmeyen durumlar), sonuç yine [0, 1].
      if Payda <= 0.0 then
         return 0.0;
      elsif K >= Payda then
         return 1.0;
      end if;
      return Bolum (K, Payda);
   end IoU;

   procedure NMS
     (D    : Tespit_Dizisi;
      Esik : Oran;
      Tut  : out Bayrak_Dizisi;
      Sayi : out Natural)
   is
   begin
      Tut := (others => False);
      Sayi := 0;
      for J in D'Range loop
         declare
            Ortusme : Boolean := False;
         begin
            for I in D'First .. J - 1 loop
               if Tut (I) and then IoU (D (J).K, D (I).K) >= Esik then
                  Ortusme := True;
               end if;
               pragma Loop_Invariant
                 (Ortusme = (for some P in D'First .. I =>
                               Tut (P) and then IoU (D (J).K, D (P).K) >= Esik));
            end loop;
            if not Ortusme then
               Tut (J) := True;
               Sayi := Sayi + 1;
            end if;
         end;
         pragma Loop_Invariant (Sayi <= J - D'First + 1);
         pragma Loop_Invariant (Tut (D'First));
         pragma Loop_Invariant (for all P in D'Range => (if P > J then not Tut (P)));
         pragma Loop_Invariant
           (for all P in D'First .. J =>
              (for all Q in D'First .. J =>
                 (if P < Q and then Tut (P) and then Tut (Q)
                  then IoU (D (Q).K, D (P).K) < Esik)));
         pragma Loop_Invariant
           (for all Q in D'First .. J =>
              (if not Tut (Q) then
                 (for some P in D'First .. Q - 1 =>
                    Tut (P) and then IoU (D (Q).K, D (P).K) >= Esik)));
      end loop;
   end NMS;

end Drone_Spark.Geometri;
