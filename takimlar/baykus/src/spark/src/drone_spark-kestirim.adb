package body Drone_Spark.Kestirim with SPARK_Mode is

   --  Ara matrisler için sınırlı alt türler: kanıt aracı her çarpım ve toplamın aralığını bu türlerle
   --  adım adım doğrular. Sınırlar kaba ama kesin: F ve I-KH öğeleri <= 1e10 (dt <= 1e6, kazanç
   --  <= 1e9), P <= 1e20; çarpımlar 1e30 ve 5e40, dört terimli toplamlar 5e30 ve 3e41 içinde kalır.
   subtype M10_Eleman is Long_Float range -1.0E10 .. 1.0E10;
   type Matris_10 is array (Indis, Indis) of M10_Eleman;

   subtype M30_Eleman is Long_Float range -5.0E30 .. 5.0E30;
   type Matris_30 is array (Indis, Indis) of M30_Eleman;

   subtype M41_Eleman is Long_Float range -3.0E41 .. 3.0E41;
   type Matris_41 is array (Indis, Indis) of M41_Eleman;

   subtype Q_Eleman is Long_Float range 0.0 .. 1.0E32;
   type Matris_Q is array (Indis, Indis) of Q_Eleman;

   Kazanc_Siniri : constant := 1.0E9;
   subtype Kazanc_Eleman is Long_Float range -Kazanc_Siniri .. Kazanc_Siniri;
   type Kazanc is array (Indis, Indis range 0 .. 1) of Kazanc_Eleman;

   --  S = H P Hᵀ + R öğeleri ve tersinin öğeleri (|det| >= 1e-12 iken).
   subtype S_Eleman is Long_Float range -1.1E20 .. 1.1E20;
   subtype Ters_Eleman is Long_Float range -2.0E32 .. 2.0E32;

   --  A·B (Rust `carp`: c[i][j] = Σ_k a[i][k]·b[k][j], toplam soldan sağa).
   function Carp_Sol (A : Matris_10; B : Matris_P) return Matris_30
   with Post => True
   is
      C : Matris_30;
   begin
      for I in Indis loop
         for J in Indis loop
            declare
               subtype Carpim is Long_Float range -1.1E30 .. 1.1E30;
               T0 : constant Carpim := A (I, 0) * B (0, J);
               T1 : constant Carpim := A (I, 1) * B (1, J);
               T2 : constant Carpim := A (I, 2) * B (2, J);
               T3 : constant Carpim := A (I, 3) * B (3, J);
            begin
               C (I, J) := ((T0 + T1) + T2) + T3;
            end;
         end loop;
      end loop;
      return C;
   end Carp_Sol;

   function Carp_Sag (A : Matris_30; B : Matris_10) return Matris_41
   with Post => True
   is
      C : Matris_41;
   begin
      for I in Indis loop
         for J in Indis loop
            declare
               subtype Carpim is Long_Float range -6.0E40 .. 6.0E40;
               T0 : constant Carpim := A (I, 0) * B (0, J);
               T1 : constant Carpim := A (I, 1) * B (1, J);
               T2 : constant Carpim := A (I, 2) * B (2, J);
               T3 : constant Carpim := A (I, 3) * B (3, J);
            begin
               C (I, J) := ((T0 + T1) + T2) + T3;
            end;
         end loop;
      end loop;
      return C;
   end Carp_Sag;

   function Devrik (A : Matris_10) return Matris_10
   with Post => True
   is
      C : Matris_10;
   begin
      for I in Indis loop
         for J in Indis loop
            C (I, J) := A (J, I);
         end loop;
      end loop;
      return C;
   end Devrik;

   function Gecis (Dt : Long_Float) return Matris_10
   is ((0 => (1.0, 0.0, Dt, 0.0),
        1 => (0.0, 1.0, 0.0, Dt),
        2 => (0.0, 0.0, 1.0, 0.0),
        3 => (0.0, 0.0, 0.0, 1.0)))
   with Pre => Dt in 0.0 .. Zaman_Siniri;

   --  Beyaz ivme gürültüsü süreç matrisi (Rust `surec`, aynı işlem sırası).
   function Surec (Dt : Long_Float; Ivme : Ivme_Degeri) return Matris_Q
   with Pre => Dt in 0.0 .. Zaman_Siniri
   is
      Q  : constant Long_Float range 0.0 .. 1.1E8  := Ivme * Ivme;
      D2 : constant Long_Float range 0.0 .. 1.1E12 := Dt * Dt;
      D3 : constant Long_Float range 0.0 .. 1.1E18 := Dt * Dt * Dt;
      D4 : constant Long_Float range 0.0 .. 1.1E24 := Dt * Dt * Dt * Dt;
      A  : constant Q_Eleman := Q * D4 / 4.0;
      B  : constant Q_Eleman := Q * D3 / 2.0;
      C  : constant Q_Eleman := Q * D2;
   begin
      return (0 => (A, 0.0, B, 0.0),
              1 => (0.0, A, 0.0, B),
              2 => (B, 0.0, C, 0.0),
              3 => (0.0, B, 0.0, C));
   end Surec;

   procedure Baslat (K : out Kalman; T, X, Y, Ivme_Std, Olcum_Std : Long_Float) is
      Ivme  : constant Ivme_Degeri := Kirp (Ivme_Std, Ivme_Siniri);
      Olcum : constant Olcum_Degeri := Kirp (Olcum_Std, Olcum_Siniri);
      R     : constant Long_Float range 0.0 .. 1.1E6 := Olcum * Olcum;
      Hv    : constant := 300.0 * 300.0;
   begin
      K := (X         => (Kirp (X, Durum_Siniri), Kirp (Y, Durum_Siniri), 0.0, 0.0),
            P         => (0 => (0 => R, others => 0.0),
                          1 => (1 => R, others => 0.0),
                          2 => (2 => Hv, others => 0.0),
                          3 => (3 => Hv, others => 0.0)),
            T         => Zaman_Kirp (T),
            Ivme_Std  => Ivme,
            Olcum_Std => Olcum);
   end Baslat;

   --  KORUMA: sınır aşımında süzgeci o ölçümle, aynı gürültü ayarlarıyla yeniden başlatır.
   procedure Yeniden (K : in out Kalman; T : Zaman; X, Y : Long_Float)
   with Post => True
   is
      Ivme  : constant Long_Float := K.Ivme_Std;
      Olcum : constant Long_Float := K.Olcum_Std;
   begin
      Baslat (K, T, X, Y, Ivme, Olcum);
   end Yeniden;

   --  Dt saniye ilerletir (Rust `ilerlet`). Tasma: sonuç sınır dışı, K değişmedi.
   procedure Ilerlet (K : in out Kalman; Dt : Long_Float; Tasma : out Boolean)
   with Pre => Dt in -Zaman_Siniri .. Zaman_Siniri
   is
   begin
      Tasma := False;
      if Dt <= 0.0 then
         return;
      end if;
      declare
         F    : constant Matris_10 := Gecis (Dt);
         X0   : constant Long_Float := K.X (0) + Dt * K.X (2);
         X1   : constant Long_Float := K.X (1) + Dt * K.X (3);
         Q    : constant Matris_Q := Surec (Dt, K.Ivme_Std);
         FPF  : constant Matris_41 := Carp_Sag (Carp_Sol (F, K.P), Devrik (F));
         Yeni : Matris_P := (others => (others => 0.0));
      begin
         if abs X0 > Durum_Siniri or else abs X1 > Durum_Siniri then
            Tasma := True;
            return;
         end if;
         for I in Indis loop
            for J in Indis loop
               declare
                  V : constant Long_Float := FPF (I, J) + Q (I, J);
               begin
                  if abs V <= P_Siniri then
                     Yeni (I, J) := V;
                  else
                     Tasma := True;
                  end if;
               end;
            end loop;
         end loop;
         if Tasma then
            return;
         end if;
         K.X := (X0, X1, K.X (2), K.X (3));
         K.P := Yeni;
      end;
   end Ilerlet;

   subtype R_Degeri is Long_Float range 0.0 .. 1.1E6;

   --  a / det, |det| >= 1e-12 (S⁻¹ öğesi).
   function Bol (A : S_Eleman; Det : Long_Float) return Ters_Eleman is (A / Det)
   with Pre => abs Det >= 1.0E-12;

   --  K = P Hᵀ S⁻¹ (Rust ile aynı işlemler). Atla: |det| < 1e-12 (Rust bu durumda güncellemez).
   --  Tasma: kazanç |.| > 1e9 (KORUMA).
   procedure Kazanc_Hesapla
     (P : Matris_P; R : R_Degeri; Kz : out Kazanc; Atla, Tasma : out Boolean)
   with Post => True
   is
      S00 : constant S_Eleman := P (0, 0) + R;
      S01 : constant S_Eleman := P (0, 1);
      S10 : constant S_Eleman := P (1, 0);
      S11 : constant S_Eleman := P (1, 1) + R;
      Det : constant Long_Float := S00 * S11 - S01 * S10;
   begin
      Kz := (others => (others => 0.0));
      Tasma := False;
      Atla := abs Det < 1.0E-12;
      if Atla then
         return;
      end if;
      declare
         I00 : constant Ters_Eleman := Bol (S11, Det);
         I01 : constant Ters_Eleman := Bol (-S01, Det);
         I10 : constant Ters_Eleman := Bol (-S10, Det);
         I11 : constant Ters_Eleman := Bol (S00, Det);
      begin
         for I in Indis loop
            declare
               subtype Carpim is Long_Float range -2.1E52 .. 2.1E52;
               A0 : constant Carpim := P (I, 0) * I00;
               A1 : constant Carpim := P (I, 1) * I10;
               B0 : constant Carpim := P (I, 0) * I01;
               B1 : constant Carpim := P (I, 1) * I11;
               A  : constant Long_Float := A0 + A1;
               B  : constant Long_Float := B0 + B1;
            begin
               if abs A <= Kazanc_Siniri and then abs B <= Kazanc_Siniri then
                  Kz (I, 0) := A;
                  Kz (I, 1) := B;
               else
                  Tasma := True;
               end if;
            end;
         end loop;
      end;
   end Kazanc_Hesapla;

   --  x += K y, y = z - H x (Rust ile aynı). Tasma: sonuç |.| > 1e9 (KORUMA).
   procedure Durum_Guncelle
     (X : Durum; Kz : Kazanc; Zx, Zy : Durum_Eleman; Xn : out Durum; Tasma : out Boolean)
   with Post => True
   is
      subtype Fark is Long_Float range -2.0E9 .. 2.0E9;
      Y0 : constant Fark := Zx - X (0);
      Y1 : constant Fark := Zy - X (1);
   begin
      Xn := (others => 0.0);
      Tasma := False;
      for I in Indis loop
         declare
            subtype Carpim is Long_Float range -2.1E18 .. 2.1E18;
            A : constant Carpim := Kz (I, 0) * Y0;
            B : constant Carpim := Kz (I, 1) * Y1;
            V : constant Long_Float := X (I) + (A + B);
         begin
            if abs V <= Durum_Siniri then
               Xn (I) := V;
            else
               Tasma := True;
            end if;
         end;
      end loop;
   end Durum_Guncelle;

   --  I - KH: Rust'taki gibi birim matristen ilk iki sütuna kazanç çıkarılarak (1 - k ya da 0 - k).
   function Ikh_Kur (Kz : Kazanc) return Matris_10
   with Post => True
   is
      C : Matris_10;
   begin
      for I in Indis loop
         for J in Indis loop
            declare
               Birim : constant Long_Float range 0.0 .. 1.0 := (if I = J then 1.0 else 0.0);
            begin
               if J <= 1 then
                  C (I, J) := Birim - Kz (I, J);
               else
                  C (I, J) := Birim;
               end if;
            end;
         end loop;
      end loop;
      return C;
   end Ikh_Kur;

   --  Joseph biçimi: P = (I-KH) P (I-KH)ᵀ + K R Kᵀ. Tasma: |.| > 1e20 (KORUMA).
   procedure Kovaryans_Guncelle
     (P : Matris_P; Kz : Kazanc; R : R_Degeri; Pn : out Matris_P; Tasma : out Boolean)
   with Post => True
   is
      Ikh : constant Matris_10 := Ikh_Kur (Kz);
      JPJ : constant Matris_41 := Carp_Sag (Carp_Sol (Ikh, P), Devrik (Ikh));
   begin
      Pn := (others => (others => 0.0));
      Tasma := False;
      for I in Indis loop
         for J in Indis loop
            declare
               subtype Kare is Long_Float range -1.1E18 .. 1.1E18;
               A : constant Kare := Kz (I, 0) * Kz (J, 0);
               B : constant Kare := Kz (I, 1) * Kz (J, 1);
               V : constant Long_Float := JPJ (I, J) + R * (A + B);
            begin
               if abs V <= P_Siniri then
                  Pn (I, J) := V;
               else
                  Tasma := True;
               end if;
            end;
         end loop;
      end loop;
   end Kovaryans_Guncelle;

   procedure Guncelle (K : in out Kalman; T, X, Y : Long_Float) is
      Tk    : constant Zaman := Zaman_Kirp (T);
      Tasma : Boolean;
      Atla  : Boolean;
      Kz    : Kazanc;
      Xn    : Durum := (others => 0.0);
      Pn    : Matris_P := (others => (others => 0.0));
   begin
      if abs X > Durum_Siniri or else abs Y > Durum_Siniri then
         return;  --  KORUMA: anlamsız ölçüm yok sayılır
      end if;
      Ilerlet (K, Tk - K.T, Tasma);
      if Tasma then
         Yeniden (K, Tk, X, Y);
         return;
      end if;
      K.T := Tk;
      declare
         R : constant R_Degeri := K.Olcum_Std * K.Olcum_Std;
      begin
         Kazanc_Hesapla (K.P, R, Kz, Atla, Tasma);
         if Atla then
            return;  --  Rust: det ≈ 0 ise yalnız ilerletilmiş durum kalır
         end if;
         if not Tasma then
            Durum_Guncelle (K.X, Kz, X, Y, Xn, Tasma);
         end if;
         if not Tasma then
            Kovaryans_Guncelle (K.P, Kz, R, Pn, Tasma);
         end if;
         if Tasma then
            Yeniden (K, Tk, X, Y);
         else
            K.X := Xn;
            K.P := Pn;
         end if;
      end;
   end Guncelle;

   procedure Tahmin (K : Kalman; Ufuk : Long_Float; X, Y : out Long_Float) is
      U : constant Long_Float := Kirp (Ufuk, Ufuk_Siniri);
   begin
      X := K.X (0) + K.X (2) * U;
      Y := K.X (1) + K.X (3) * U;
   end Tahmin;

   procedure Hiz (K : Kalman; Vx, Vy : out Long_Float) is
   begin
      Vx := K.X (2);
      Vy := K.X (3);
   end Hiz;

end Drone_Spark.Kestirim;
