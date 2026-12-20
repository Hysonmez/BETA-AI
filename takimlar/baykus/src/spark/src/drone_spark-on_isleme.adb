package body Drone_Spark.On_Isleme with SPARK_Mode is

   --  Sabit noktalı ağırlık bitleri: OpenCV INTER_RESIZE_COEF_BITS (Rust KATSAYI_BIT = 11).
   Katsayi : constant := 2 ** 11;
   subtype Agirlik is Integer range 0 .. Katsayi;

   --  Ara toplamlar için geniş tam sayı (Rust i32 kullanır ve taşmaz; 64 bitte sonuç aynıdır, taşmazlık
   --  da kendiliğinden kanıtlanır).
   type Genis is range 0 .. 2 ** 40;

   subtype Olcek_Turu is Long_Float range 0.0 .. Long_Float (En_Buyuk_Kenar);

   --  Çarpım ayrı bir (satır içine alınmayan) işlevde: GCC -O3 aarch64'te a*b+c'yi tek FMA komutuna
   --  kaynaştırıyor (tek yuvarlama), Rust kaynaştırmıyor; bit bit aynılık için çarpım ayrı yuvarlanmalı.
   function Carp (A, B : Long_Float) return Long_Float
   with Pre  => A in 0.0 .. 1.0E4 and then B in Olcek_Turu,
        Post => Carp'Result = A * B;
   pragma No_Inline (Carp);

   function Carp (A, B : Long_Float) return Long_Float is (A * B);

   ----------
   -- Oran --
   ----------

   function Oran (En, Boy, Boyut : Kenar) return Long_Float is
      Oy : constant Long_Float := Long_Float (Boyut) / Long_Float (Boy);
      Ox : constant Long_Float := Long_Float (Boyut) / Long_Float (En);
   begin
      return Long_Float'Min (Oy, Ox);
   end Oran;

   ----------------
   -- Yeni_Boyut --
   ----------------

   --  Rust: ((uz as f64 * oran) as usize).max(1). Oran (0, Boyut] aralığında olduğu için T <= Boyut;
   --  O'nun ve T'nin üst sınır dalları yalnız koruma (kanıt aracı kayan noktalı bölmenin tekdüzeliğini
   --  çıkaramıyor; matematikte uz · min(boyut/boy, boyut/en) <= boyut).
   function Olcekli (Uz : Kenar; O : Long_Float; Boyut : Kenar) return Kenar
   with Post => Olcekli'Result <= Boyut
   is
      T : Long_Float;
   begin
      if not (O in Olcek_Turu) then
         return Boyut;
      end if;
      T := Long_Float'Truncation (Long_Float (Uz) * O);
      if T < 1.0 then
         return 1;
      elsif T > Long_Float (Boyut) then
         return Boyut;
      end if;
      return Kenar (T);
   end Olcekli;

   procedure Yeni_Boyut (En, Boy, Boyut : Kenar; Yeni_En, Yeni_Boy : out Kenar) is
      O : constant Long_Float := Oran (En, Boy, Boyut);
   begin
      Yeni_En := Olcekli (En, O, Boyut);
      Yeni_Boy := Olcekli (Boy, O, Boyut);
   end Yeni_Boyut;

   ------------
   -- Doldur --
   ------------

   procedure Doldur (Cikti : out Kayan_Dizisi) is
   begin
      Cikti := (others => 114.0);
   end Doldur;

   procedure Doldur_U8 (Cikti : out Bayt_Dizisi) is
   begin
      Cikti := (others => 114);
   end Doldur_U8;

   -----------
   -- Ornek --
   -----------

   --  OpenCV INTER_LINEAR: kaynak koordinat = (hedef + 0.5) · ölçek − 0.5, kenarda son piksele kenetle.
   --  S0, S1 kaynak konumları; W tam sayılı ağırlık (Rust: (a · 2048 as f32).round() as i32).
   procedure Ornek
     (Hedef   : Natural;
      Olcek   : Long_Float;
      Uzunluk : Kenar;
      S0, S1  : out Natural;
      W       : out Agirlik)
   with Pre  => Hedef < En_Buyuk_Kenar and then Olcek in Olcek_Turu,
        Post => S0 < Uzunluk and then S1 < Uzunluk
   is
      F : constant Long_Float := Carp (Long_Float (Hedef) + 0.5, Olcek) - 0.5;
      S : Long_Float := Long_Float'Floor (F);
      A : Float := Float (F - S);
      R : Float;
      Si : Natural;
   begin
      if S < 0.0 then
         S := 0.0;
         A := 0.0;
      end if;
      --  S tam sayı değerli (⌊f⌋), dönüşüm kesindir (Rust: s as usize).
      Si := Natural (S);
      if Si >= Uzunluk - 1 then
         S0 := Uzunluk - 1;
         S1 := Uzunluk - 1;
         W := 0;
         return;
      end if;
      S0 := Si;
      S1 := Si + 1;
      R := Float'Rounding (A * Float (Katsayi));
      --  a = f − ⌊f⌋ ∈ [0, 1), yani R ∈ [0, 2048]; iki uç dal yalnız koruma.
      if R < 0.0 then
         W := 0;
      elsif R > Float (Katsayi) then
         W := Katsayi;
      else
         W := Agirlik (R);
      end if;
   end Ornek;

   -----------------------
   -- Satirlari_Hazirla --
   -----------------------

   procedure Satirlari_Hazirla
     (Kaynak : Bayt_Dizisi;
      En     : Kenar;
      Boy    : Kenar;
      RGB    : Boolean;
      Boyut  : Kenar;
      Ilk    : Natural;
      Son    : Natural;
      Cikti  : in out Kayan_Dizisi)
   is
      type Sutun is record
         A0, A1 : Natural := 0;   --  kaynak satırı içindeki bayt konumu (x · 3)
         W      : Agirlik := 0;
      end record;

      Yeni_En, Yeni_Boy : Kenar;
      Alan      : constant Positive := Boyut * Boyut;
      Satir_Uz  : constant Positive := En * 3;
      --  Çıktı düzlemleri B, G, R: kaynak pikseldeki konumları
      Kb : constant Natural := (if RGB then 2 else 0);
      Kr : constant Natural := (if RGB then 0 else 2);
      Kg : constant Natural := 1;

      --  (ust · (1 − wy) + alt · wy) / 2^22, yuvarlayarak (Rust karistir ile aynı tam sayı işlemleri).
      function Karistir (P00, P01, P10, P11 : Interfaces.Unsigned_8; Wx, Wy : Agirlik) return Float is
        (Float ((((Genis (P00) * Genis (Katsayi - Wx) + Genis (P01) * Genis (Wx)) * Genis (Katsayi - Wy)
                 + (Genis (P10) * Genis (Katsayi - Wx) + Genis (P11) * Genis (Wx)) * Genis (Wy))
                 + 2 ** 21) / 2 ** 22));
   begin
      Yeni_Boyut (En, Boy, Boyut, Yeni_En, Yeni_Boy);
      if Ilk > Son or else Ilk >= Yeni_Boy then
         return;
      end if;
      declare
         Ne       : constant Kenar := Yeni_En;
         Nb       : constant Kenar := Yeni_Boy;
         Olcek_X  : constant Olcek_Turu := Long_Float (En) / Long_Float (Ne);
         Olcek_Y  : constant Olcek_Turu := Long_Float (Boy) / Long_Float (Nb);
         Sutunlar : array (0 .. Ne - 1) of Sutun := (others => (0, 0, 0));
         Bitis    : constant Natural := Natural'Min (Son, Nb - 1);
      begin
         for X in Sutunlar'Range loop
            declare
               X0, X1 : Natural;
               Wx     : Agirlik;
            begin
               Ornek (X, Olcek_X, En, X0, X1, Wx);
               Sutunlar (X) := (A0 => X0 * 3, A1 => X1 * 3, W => Wx);
            end;
            pragma Loop_Invariant
              (for all P in Sutunlar'Range =>
                 Sutunlar (P).A0 <= Satir_Uz - 3 and then Sutunlar (P).A1 <= Satir_Uz - 3);
         end loop;

         for Y in Ilk .. Bitis loop
            pragma Loop_Invariant
              (for all P in Sutunlar'Range =>
                 Sutunlar (P).A0 <= Satir_Uz - 3 and then Sutunlar (P).A1 <= Satir_Uz - 3);
            declare
               Y0, Y1 : Natural;
               Wy     : Agirlik;
            begin
               Ornek (Y, Olcek_Y, Boy, Y0, Y1, Wy);
               pragma Assert (Y0 * Satir_Uz <= (Boy - 1) * Satir_Uz);
               pragma Assert (Y1 * Satir_Uz <= (Boy - 1) * Satir_Uz);
               pragma Assert ((Boy - 1) * Satir_Uz + Satir_Uz = Kaynak'Length);
               pragma Assert (Y * Boyut <= (Boyut - 1) * Boyut);
               pragma Assert ((Boyut - 1) * Boyut + Boyut = Alan);
               declare
                  B0 : constant Natural := Kaynak'First + Y0 * Satir_Uz;
                  B1 : constant Natural := Kaynak'First + Y1 * Satir_Uz;
                  O  : constant Natural := Cikti'First + Y * Boyut;
               begin
                  for X in Sutunlar'Range loop
                     declare
                        S  : constant Sutun := Sutunlar (X);
                     begin
                        Cikti (O + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kb), Kaynak (B0 + S.A1 + Kb),
                                    Kaynak (B1 + S.A0 + Kb), Kaynak (B1 + S.A1 + Kb), S.W, Wy);
                        Cikti (O + Alan + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kg), Kaynak (B0 + S.A1 + Kg),
                                    Kaynak (B1 + S.A0 + Kg), Kaynak (B1 + S.A1 + Kg), S.W, Wy);
                        Cikti (O + 2 * Alan + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kr), Kaynak (B0 + S.A1 + Kr),
                                    Kaynak (B1 + S.A0 + Kr), Kaynak (B1 + S.A1 + Kr), S.W, Wy);
                     end;
                  end loop;
               end;
            end;
         end loop;
      end;
   end Satirlari_Hazirla;

   --------------------------
   -- Satirlari_Hazirla_U8 --
   --------------------------

   --  Satirlari_Hazirla ile aynı (aynı döngü, aynı tam sayı karışımı); çıktı bayt.
   procedure Satirlari_Hazirla_U8
     (Kaynak : Bayt_Dizisi;
      En     : Kenar;
      Boy    : Kenar;
      RGB    : Boolean;
      Boyut  : Kenar;
      Ilk    : Natural;
      Son    : Natural;
      Cikti  : in out Bayt_Dizisi)
   is
      type Sutun is record
         A0, A1 : Natural := 0;   --  kaynak satırı içindeki bayt konumu (x · 3)
         W      : Agirlik := 0;
      end record;

      Yeni_En, Yeni_Boy : Kenar;
      Alan      : constant Positive := Boyut * Boyut;
      Satir_Uz  : constant Positive := En * 3;
      --  Çıktı düzlemleri B, G, R: kaynak pikseldeki konumları
      Kb : constant Natural := (if RGB then 2 else 0);
      Kr : constant Natural := (if RGB then 0 else 2);
      Kg : constant Natural := 1;

      --  (ust · (1 − wy) + alt · wy) / 2^22, yuvarlayarak (Rust karistir ile aynı tam sayı işlemleri).
      --  Satirlari_Hazirla'daki Karistir ile aynı tam sayı; sonuç zaten ≤ 255, Min yalnız kanıt için (vektörlenir).
      function Bayta (V : Genis) return Interfaces.Unsigned_8 is (Interfaces.Unsigned_8 (Genis'Min (255, V)));
      function Karistir (P00, P01, P10, P11 : Interfaces.Unsigned_8; Wx, Wy : Agirlik)
                         return Interfaces.Unsigned_8 is
        (Bayta ((((Genis (P00) * Genis (Katsayi - Wx) + Genis (P01) * Genis (Wx)) * Genis (Katsayi - Wy)
                 + (Genis (P10) * Genis (Katsayi - Wx) + Genis (P11) * Genis (Wx)) * Genis (Wy))
                 + 2 ** 21) / 2 ** 22));
   begin
      Yeni_Boyut (En, Boy, Boyut, Yeni_En, Yeni_Boy);
      if Ilk > Son or else Ilk >= Yeni_Boy then
         return;
      end if;
      declare
         Ne       : constant Kenar := Yeni_En;
         Nb       : constant Kenar := Yeni_Boy;
         Olcek_X  : constant Olcek_Turu := Long_Float (En) / Long_Float (Ne);
         Olcek_Y  : constant Olcek_Turu := Long_Float (Boy) / Long_Float (Nb);
         Sutunlar : array (0 .. Ne - 1) of Sutun := (others => (0, 0, 0));
         Bitis    : constant Natural := Natural'Min (Son, Nb - 1);
      begin
         for X in Sutunlar'Range loop
            declare
               X0, X1 : Natural;
               Wx     : Agirlik;
            begin
               Ornek (X, Olcek_X, En, X0, X1, Wx);
               Sutunlar (X) := (A0 => X0 * 3, A1 => X1 * 3, W => Wx);
            end;
            pragma Loop_Invariant
              (for all P in Sutunlar'Range =>
                 Sutunlar (P).A0 <= Satir_Uz - 3 and then Sutunlar (P).A1 <= Satir_Uz - 3);
         end loop;

         for Y in Ilk .. Bitis loop
            pragma Loop_Invariant
              (for all P in Sutunlar'Range =>
                 Sutunlar (P).A0 <= Satir_Uz - 3 and then Sutunlar (P).A1 <= Satir_Uz - 3);
            declare
               Y0, Y1 : Natural;
               Wy     : Agirlik;
            begin
               Ornek (Y, Olcek_Y, Boy, Y0, Y1, Wy);
               pragma Assert (Y0 * Satir_Uz <= (Boy - 1) * Satir_Uz);
               pragma Assert (Y1 * Satir_Uz <= (Boy - 1) * Satir_Uz);
               pragma Assert ((Boy - 1) * Satir_Uz + Satir_Uz = Kaynak'Length);
               pragma Assert (Y * Boyut <= (Boyut - 1) * Boyut);
               pragma Assert ((Boyut - 1) * Boyut + Boyut = Alan);
               declare
                  B0 : constant Natural := Kaynak'First + Y0 * Satir_Uz;
                  B1 : constant Natural := Kaynak'First + Y1 * Satir_Uz;
                  O  : constant Natural := Cikti'First + Y * Boyut;
               begin
                  for X in Sutunlar'Range loop
                     declare
                        S  : constant Sutun := Sutunlar (X);
                     begin
                        Cikti (O + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kb), Kaynak (B0 + S.A1 + Kb),
                                    Kaynak (B1 + S.A0 + Kb), Kaynak (B1 + S.A1 + Kb), S.W, Wy);
                        Cikti (O + Alan + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kg), Kaynak (B0 + S.A1 + Kg),
                                    Kaynak (B1 + S.A0 + Kg), Kaynak (B1 + S.A1 + Kg), S.W, Wy);
                        Cikti (O + 2 * Alan + X) :=
                          Karistir (Kaynak (B0 + S.A0 + Kr), Kaynak (B0 + S.A1 + Kr),
                                    Kaynak (B1 + S.A0 + Kr), Kaynak (B1 + S.A1 + Kr), S.W, Wy);
                     end;
                  end loop;
               end;
            end;
         end loop;
      end;
   end Satirlari_Hazirla_U8;

   -------------
   -- Hazirla --
   -------------

   procedure Hazirla
     (Kaynak     : Bayt_Dizisi;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : out Kayan_Dizisi;
      Oran_Sonuc : out Long_Float)
   is
   begin
      Doldur (Cikti);
      --  Yeni_Boy ve sonrası Satirlari_Hazirla içinde atlanır.
      Satirlari_Hazirla (Kaynak, En, Boy, RGB, Boyut, 0, Boyut - 1, Cikti);
      Oran_Sonuc := Oran (En, Boy, Boyut);
   end Hazirla;

end Drone_Spark.On_Isleme;
