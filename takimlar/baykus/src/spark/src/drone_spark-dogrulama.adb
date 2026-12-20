package body Drone_Spark.Dogrulama with SPARK_Mode is

   function Yeni (A : Ayar) return Dogrulayici is
      D : Dogrulayici;
   begin
      D.A := A;
      return D;
   end Yeni;

   --  Halka dizilerde I. öğenin (1 = en eski) yeri.
   function Yer (Bas, I, Boy : Positive) return Positive is
     ((Bas - 1 + I - 1) mod Boy + 1)
   with Pre => Bas <= Boy and then I <= Boy and then Boy <= 64,
        Post => Yer'Result <= Boy;

   procedure Gorulme_Ekle (D : in out Dogrulayici; T : Kestirim.Zaman; Goruldu : Boolean)
   with Post => D.G_N >= 1
   is
   begin
      if D.G_N = Gorulme_Penceresi then
         D.G_Bas := D.G_Bas mod Gorulme_Penceresi + 1;
         D.G_N := D.G_N - 1;
      end if;
      D.G_N := D.G_N + 1;
      D.Gt (Yer (D.G_Bas, D.G_N, Gorulme_Penceresi)) := T;
      D.Gb (Yer (D.G_Bas, D.G_N, Gorulme_Penceresi)) := Goruldu;
      --  pencereden taşan eskiler (en yenisi her zaman kalır)
      while D.G_N > 1 and then T - D.Gt (D.G_Bas) > D.A.Yas_Sn loop
         pragma Loop_Invariant (D.G_N in 2 .. Gorulme_Penceresi);
         pragma Loop_Variant (Decreases => D.G_N);
         D.G_Bas := D.G_Bas mod Gorulme_Penceresi + 1;
         D.G_N := D.G_N - 1;
      end loop;
   end Gorulme_Ekle;

   function Gorulen_Sayisi (D : Dogrulayici) return Natural
   with Post => Gorulen_Sayisi'Result <= D.G_N
   is
      N : Natural := 0;
   begin
      for I in 1 .. D.G_N loop
         pragma Loop_Invariant (N < I);
         if D.Gb (Yer (D.G_Bas, I, Gorulme_Penceresi)) then
            N := N + 1;
         end if;
      end loop;
      return N;
   end Gorulen_Sayisi;

   procedure Kayip (D : in out Dogrulayici; T : Kestirim.Zaman) is
   begin
      Gorulme_Ekle (D, T, False);
      if Gorulen_Sayisi (D) = 0 then
         D.Iz_Var := False;
      end if;
   end Kayip;

   procedure Gorulen
     (D       : in out Dogrulayici;
      T       : Kestirim.Zaman;
      Yeni_Iz : Boolean;
      P       : Oran01;
      Lo      : Log_Oran;
      Sonuc   : out Durum)
   is
   begin
      if Yeni_Iz or else not D.Iz_Var then
         D.Iz_Var := True;
         D.Iz_Bas := T;
         D.P_N := 0;
         D.P_Bas := 1;
         D.Lo_N := 0;
         D.Lo_Bas := 1;
         D.G_N := 0;
         D.G_Bas := 1;
      end if;

      if D.P_N = P_Penceresi then
         D.P_Bas := D.P_Bas mod P_Penceresi + 1;
         D.P_N := D.P_N - 1;
      end if;
      D.P_N := D.P_N + 1;
      D.P (Yer (D.P_Bas, D.P_N, P_Penceresi)) := P;

      if D.Lo_N = Oran_Penceresi then
         D.Lo_Bas := D.Lo_Bas mod Oran_Penceresi + 1;
         D.Lo_N := D.Lo_N - 1;
      end if;
      D.Lo_N := D.Lo_N + 1;
      D.Lo (Yer (D.Lo_Bas, D.Lo_N, Oran_Penceresi)) := Lo;

      Sonuc := (others => <>);

      --  katman 2: görünüm
      declare
         S : Long_Float := 0.0;
      begin
         for I in 1 .. D.P_N loop
            pragma Loop_Invariant (S in 0.0 .. Long_Float (I - 1));
            S := S + D.P (Yer (D.P_Bas, I, P_Penceresi));
         end loop;
         Sonuc.P_Ort := Long_Float'Max (0.0, Long_Float'Min (1.0, S / Long_Float (D.P_N)));
      end;

      --  katman 4: yörünge (en az 3 ölçüde; daha azında oynama 0 sayılır)
      if D.Lo_N >= 3 then
         declare
            S : Long_Float := 0.0;
         begin
            for I in 2 .. D.Lo_N loop
               pragma Loop_Invariant (S in 0.0 .. 16.0 * Long_Float (I - 2));
               S := S + abs (D.Lo (Yer (D.Lo_Bas, I, Oran_Penceresi)) - D.Lo (Yer (D.Lo_Bas, I - 1, Oran_Penceresi)));
            end loop;
            Sonuc.Oynama := Long_Float'Max (0.0, Long_Float'Min (16.0, S / Long_Float (D.Lo_N - 1)));
         end;
      end if;

      --  katman 3: süreklilik
      Gorulme_Ekle (D, T, True);
      Sonuc.Dolu := Long_Float'Max (0.0, Long_Float'Min (1.0, Long_Float (Gorulen_Sayisi (D)) / Long_Float (D.G_N)));
      Sonuc.Yas := (if T >= D.Iz_Bas then T - D.Iz_Bas else 0.0);

      Sonuc.Gorunum := Sonuc.P_Ort >= D.A.P_Esik;
      Sonuc.Sureklilik := Sonuc.Yas >= D.A.Yas_Sn and then Sonuc.Dolu >= D.A.Doluluk;
      Sonuc.Yorunge := Sonuc.Oynama <= D.A.Oynama_Esik;
      Sonuc.Onay := Sonuc.Gorunum and Sonuc.Sureklilik and Sonuc.Yorunge;
   end Gorulen;

end Drone_Spark.Dogrulama;
