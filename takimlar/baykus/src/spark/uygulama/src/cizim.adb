with Interfaces.C;
with Drone_Spark.Piksel;
with Nv12_Piksel;

package body Cizim is

   package P renames Drone_Spark.Piksel;
   use type Tampon.Bayt_Erisim;

   --  Rust f64::hypot ile aynı sonuç için C kitaplığının hypot işlevi.
   function C_Hypot (X, Y : Interfaces.C.double) return Interfaces.C.double
     with Import, Convention => C, External_Name => "hypot";

   function Hypot (X, Y : Long_Float) return Long_Float is
     (Long_Float (C_Hypot (Interfaces.C.double (X), Interfaces.C.double (Y))));

   function Kes (V : Long_Float) return Tam is
   begin
      if not V'Valid then
         return 0;   --  NaN (Rust: 0); sonsuzlar aşağıda doyar ama 'Valid onları da eler
      elsif V >= 9.2E18 then
         return Tam'Last;
      elsif V <= -9.2E18 then
         return Tam'First;
      else
         return Tam (Long_Float'Truncation (V));
      end if;
   end Kes;

   --  Piksel döngüleri kanıtlı SPARK çekirdeğinde (Drone_Spark.Piksel, -O3 -gnatp). Çekirdek denetimsiz
   --  derlendiği için ön koşulu burada sınıyoruz: tuval geçerli değilse çizim yapılmaz.
   function Gecerli (T : Tuval) return Boolean is
     (T.Veri /= null
      and then T.En <= P.Kenar0'Last and then T.Boy <= P.Kenar0'Last
      and then P.Uzun (T.Veri'Length) >= P.Uzun (T.En) * P.Uzun (T.Boy) * 3);

   function Gecerli_Nv12 (T : Tuval) return Boolean is
     (T.Veri /= null and then Nv12_Piksel.Gecerli (T.Veri.all, T.En, T.Boy));

   procedure Nokta (T : Tuval; X, Y : Tam; R : Renk) is
   begin
      if T.Nv12 then
         if Gecerli_Nv12 (T) then
            Nv12_Piksel.Nokta (T.Veri.all, T.En, T.Boy, X, Y, P.Renk (R));
         end if;
      elsif Gecerli (T) then
         P.Nokta (T.Veri.all, T.En, T.Boy, X, Y, P.Renk (R));
      end if;
   end Nokta;

   procedure Dolu (T : Tuval; X1, Y1, X2, Y2 : Tam; R : Renk; Saydamlik : Float) is
   begin
      if T.Nv12 then
         if Gecerli_Nv12 (T) and then Saydamlik in P.Oran then
            Nv12_Piksel.Dolu (T.Veri.all, T.En, T.Boy, X1, Y1, X2, Y2, P.Renk (R), Saydamlik);
         end if;
      elsif Gecerli (T) and then Saydamlik in P.Oran then
         P.Dolu (T.Veri.all, T.En, T.Boy, X1, Y1, X2, Y2, P.Renk (R), Saydamlik);
      end if;
   end Dolu;

   procedure Cizgi (T : Tuval; Ax, Ay, Bx, By : Long_Float; Kal : Tam; R : Renk) is
      X0 : constant Tam := Kes (Ax);
      Y0 : constant Tam := Kes (Ay);
      X1 : constant Tam := Kes (Bx);
      Y1 : constant Tam := Kes (By);
      --  ekran çok dışındaki noktalar (taşmış rota) için sınır
      S  : constant Tam := 4 * Tam (Natural'Max (T.En, T.Boy));
   begin
      if abs X0 > S or else abs Y0 > S or else abs X1 > S or else abs Y1 > S then
         return;
      end if;
      --  Gecerli: En, Boy <= 8192 → S <= 4 · 8192 = Uc_Siniri, uçlar çekirdeğin Uc aralığında.
      if T.Nv12 then
         if Gecerli_Nv12 (T) and then Kal in P.Kalinlik then
            Nv12_Piksel.Cizgi (T.Veri.all, T.En, T.Boy, X0, Y0, X1, Y1, Kal, P.Renk (R));
         end if;
      elsif Gecerli (T) and then Kal in P.Kalinlik then
         P.Cizgi (T.Veri.all, T.En, T.Boy, X0, Y0, X1, Y1, Kal, P.Renk (R));
      end if;
   end Cizgi;

   procedure Kutu (T : Tuval; K : Kutu4; Kal : Tam; R : Renk) is
   begin
      Cizgi (T, K (0), K (1), K (2), K (1), Kal, R);
      Cizgi (T, K (2), K (1), K (2), K (3), Kal, R);
      Cizgi (T, K (2), K (3), K (0), K (3), Kal, R);
      Cizgi (T, K (0), K (3), K (0), K (1), Kal, R);
   end Kutu;

   procedure Kesik_Kutu (T : Tuval; K : Kutu4; Kal : Tam; R : Renk) is
      Parca : constant Long_Float := 8.0 * Long_Float (Kal);
      type Kenar_Ucu is record
         Ax, Ay, Bx, By : Long_Float;
      end record;
      Kenarlar : constant array (1 .. 4) of Kenar_Ucu :=
        ((K (0), K (1), K (2), K (1)),
         (K (2), K (1), K (2), K (3)),
         (K (2), K (3), K (0), K (3)),
         (K (0), K (3), K (0), K (1)));
   begin
      for Kn of Kenarlar loop
         declare
            L  : constant Long_Float := Hypot (Kn.Bx - Kn.Ax, Kn.By - Kn.Ay);
            Nf : constant Long_Float := Long_Float'Ceiling (L / Parca);
            --  Rust: (l / parca).ceil().max(1.0) as usize (NaN → 1)
            N  : constant Natural :=
              (if not Nf'Valid or else Nf < 1.0 then 1
               elsif Nf > 1.0E6 then 1_000_000
               else Natural (Nf));
            I  : Natural := 0;
         begin
            while I < N loop
               declare
                  T0 : constant Long_Float := Long_Float (I) / Long_Float (N);
                  T1 : constant Long_Float := Long_Float'Min (Long_Float (I + 1) / Long_Float (N), 1.0);
               begin
                  Cizgi (T,
                         Kn.Ax + (Kn.Bx - Kn.Ax) * T0, Kn.Ay + (Kn.By - Kn.Ay) * T0,
                         Kn.Ax + (Kn.Bx - Kn.Ax) * T1, Kn.Ay + (Kn.By - Kn.Ay) * T1,
                         Kal, R);
               end;
               I := I + 2;
            end loop;
         end;
      end loop;
   end Kesik_Kutu;

   ---------------------------------------------------------------------------- yazı

   --  UTF-8 öncü baytına göre karakterin bayt uzunluğu.
   function Uzunluk (B : Character) return Positive is
      P : constant Natural := Character'Pos (B);
   begin
      if P < 16#C0# then
         return 1;
      elsif P < 16#E0# then
         return 2;
      elsif P < 16#F0# then
         return 3;
      else
         return 4;
      end if;
   end Uzunluk;

   procedure Yazi (T : Tuval; X, Y : Tam; Metin : String; Olcek : Tam; R : Renk) is
   begin
      --  Glif tablosu ve UTF-8 eşlemesi kanıtlı çekirdekte (Drone_Spark.Piksel.Yazi). Ön koşulu burada sına;
      --  sınır dışı değerlerde (görüntüye hiç düşmeyen konum, aşırı ölçek ya da metin) çizim yapılmaz.
      if T.Nv12 then
         if Gecerli_Nv12 (T) and then Olcek in P.Olcek_Turu
           and then X in P.Yazi_Koord and then Y in P.Yazi_Koord
         then
            Nv12_Piksel.Yazi (T.Veri.all, T.En, T.Boy, X, Y, Metin, Olcek, P.Renk (R));
         end if;
      elsif Gecerli (T) and then Olcek in P.Olcek_Turu
        and then X in P.Yazi_Koord and then Y in P.Yazi_Koord
        and then Metin'Length <= P.En_Uzun_Metin and then Metin'Last < Integer'Last - 4
      then
         P.Yazi (T.Veri.all, T.En, T.Boy, X, Y, Metin, Olcek, P.Renk (R));
      end if;
   end Yazi;

   function Yazi_Genisligi (Metin : String; Olcek : Tam) return Tam is
      N : Tam := 0;
      I : Natural := Metin'First;
   begin
      while I <= Metin'Last loop
         N := N + 1;
         I := I + Uzunluk (Metin (I));
      end loop;
      return N * 6 * Olcek;
   end Yazi_Genisligi;

   procedure Yariya
     (Veri  : Drone_Spark.On_Isleme.Bayt_Dizisi;
      En    : Natural;
      Boy   : Natural;
      Cikti : out Drone_Spark.On_Isleme.Bayt_Dizisi)
   is
   begin
      if En > P.Kenar0'Last or else Boy > P.Kenar0'Last
        or else P.Uzun (Veri'Length) < P.Uzun (En) * P.Uzun (Boy) * 3
        or else P.Uzun (Cikti'Length) < P.Uzun (En / 2) * P.Uzun (Boy / 2) * 3
      then
         raise Constraint_Error with "Yariya: boyut uyumsuz";
      end if;
      P.Yariya (Veri, En, Boy, Cikti);
   end Yariya;

end Cizim;
