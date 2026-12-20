package body Drone_Spark.Izci with SPARK_Mode is

   subtype Tespit is Geometri.Tespit;
   subtype Zaman is Kestirim.Zaman;

   --  Rust f64::hypot ile aynı sonuç için C kitaplığının hypot işlevi (Rust da onu çağırır).
   function Hypot (X, Y : Long_Float) return Long_Float
   with Import, Convention => C, External_Name => "hypot", Global => null;

   --  Hız uydurması ve beklenen merkez için sınırlar (kaba ama kesin; bkz. Dogru_Uydur).
   Egim_Siniri    : constant := 2.0E24;
   Kesisim_Siniri : constant := 3.0E32;
   Tahmin_Siniri  : constant := 4.0E32;

   subtype Bagil_Zaman is Long_Float range -Kestirim.Zaman_Siniri .. Kestirim.Zaman_Siniri;
   type Zaman_Serisi is array (1 .. Gecmis_Uzunlugu) of Bagil_Zaman;
   type Konum_Serisi is array (1 .. Gecmis_Uzunlugu) of Merkez;
   subtype Uydurma_Sayisi is Positive range 3 .. Gecmis_Uzunlugu;

   function Merkez_X (D : Tespit) return Merkez is ((D.K.X1 + D.K.X2) / 2.0);
   function Merkez_Y (D : Tespit) return Merkez is ((D.K.Y1 + D.K.Y2) / 2.0);

   function Eski (Kayip_Siniri : Natural) return Izci_Ayar is
     ((Kayip_Siniri   => Kayip_Siniri,
       Kayip_Suresi   => -1.0,
       Baslatma_Esigi => 0.0,
       Takip_Esigi    => 0.0));

   --  0.3f32 = 0.300000011920928955078125, 0.1f32 = 0.100000001490116119384765625 (tam değerler).
   function Onerilen return Izci_Ayar is
     ((Kayip_Siniri   => 12,
       Kayip_Suresi   => 0.6,
       Baslatma_Esigi => 0.300000011920928955078125,
       Takip_Esigi    => 0.100000001490116119384765625));

   function Yeni (Ayar : Izci_Ayar) return Izci is
      Iz : Izci;
   begin
      Iz.Ayar := Ayar;
      return Iz;
   end Yeni;

   subtype Egim_Degeri is Long_Float range -Egim_Siniri .. Egim_Siniri;
   subtype Kesisim_Degeri is Long_Float range -Kesisim_Siniri .. Kesisim_Siniri;

   --  Küçük bağlamlı yardımcılar (kanıt aracının bölme/çarpma aralığını bulması için).
   function Egim_Bol (Sxy : Long_Float; Sxx : Long_Float) return Egim_Degeri is (Sxy / Sxx)
   with Pre => abs Sxy <= 1.0E21 and then Sxx in 1.0E-3 .. 1.0E19;

   function Kesisim_Hesapla (My : Long_Float; E : Egim_Degeri; Mt : Long_Float)
     return Kesisim_Degeri is (My - E * Mt)
   with Pre => abs My <= 1.0E10 and then abs Mt <= 1.0E8;

   --  En küçük kareler doğrusu: (eğim, kesişim) — Rust `dogru_uydur` (np.polyfit(t, y, 1)).
   --  Girdi sınırları |t| <= 1e6, |y| <= 1e8, en çok 90 nokta. Toplamlar için KORUMA: |Σt| > 1e8,
   --  |Σy| > 1e10, |Σ(t-t̄)(y-ȳ)| > 1e21 ya da Σ(t-t̄)² > 1e19 ise hız yok sayılır. Bu sınırlar
   --  girdi sınırlarından matematiksel olarak aşılamaz (en çok 9e7, 9e9, 3.6e20, 3.6e18), yani
   --  korumalar hiç tetiklenmez; yalnız kanıt aracına toplamın aralığını adım adım verir.
   --  Σ(t-t̄)² < 1e-3 koruması için paket açıklamasına bakın.
   procedure Dogru_Uydur
     (T       : Zaman_Serisi;
      Y       : Konum_Serisi;
      M       : Uydurma_Sayisi;
      Egim    : out Long_Float;
      Kesisim : out Long_Float;
      Var     : out Boolean)
   with Post => (if Var then abs Egim <= Egim_Siniri and then abs Kesisim <= Kesisim_Siniri)
   is
      N   : constant Long_Float := Long_Float (M);
      --  Rust `iter().sum()` -0.0'dan başlar: -0.0 + a = a, yani ilk öğeden başlamakla aynı.
      St  : Long_Float := T (1);
      Sy  : Long_Float := Y (1);
      Sxy : Long_Float := 0.0;
      Sxx : Long_Float := 0.0;
   begin
      Egim := 0.0;
      Kesisim := 0.0;
      Var := False;
      for I in 2 .. M loop
         St := St + T (I);
         Sy := Sy + Y (I);
         if abs St > 1.0E8 or else abs Sy > 1.0E10 then
            return;  --  KORUMA (tetiklenmez)
         end if;
         pragma Loop_Invariant (abs St <= 1.0E8 and then abs Sy <= 1.0E10);
      end loop;
      declare
         Mt : constant Long_Float range -1.0E8 .. 1.0E8 := St / N;
         My : constant Long_Float range -1.0E10 .. 1.0E10 := Sy / N;
      begin
         for I in 1 .. M loop
            declare
               Dt : constant Long_Float range -2.0E8 .. 2.0E8 := T (I) - Mt;
               Dy : constant Long_Float range -2.0E10 .. 2.0E10 := Y (I) - My;
               Pxy : constant Long_Float range -4.1E18 .. 4.1E18 := Dt * Dy;
               Pxx : constant Long_Float range 0.0 .. 4.1E16 := Dt * Dt;
            begin
               Sxy := Sxy + Pxy;
               Sxx := Sxx + Pxx;
            end;
            if abs Sxy > 1.0E21 or else Sxx not in 0.0 .. 1.0E19 then
               return;  --  KORUMA (tetiklenmez)
            end if;
            pragma Loop_Invariant (abs Sxy <= 1.0E21 and then Sxx in 0.0 .. 1.0E19);
         end loop;
         if Sxx < 1.0E-3 then
            return;  --  KORUMA (Rust'ta hiç girilmez; bkz. paket açıklaması)
         end if;
         declare
            E : constant Egim_Degeri := Egim_Bol (Sxy, Sxx);
         begin
            Egim := E;
            Kesisim := Kesisim_Hesapla (My, E, Mt);
            Var := True;
         end;
      end;
   end Dogru_Uydur;

   --  Son Sn saniyelik kayıtlar (Rust `son`): son kayıttan en çok Sn önceki olanlar, sırası korunur.
   procedure Son
     (Iz : Izci; Sn : Long_Float; A : out Kayit_Dizisi; M : out Gecmis_Sayisi)
   with Post => M <= Iz.N
   is
      T0 : Zaman;
   begin
      A := (others => (T => 0.0, Cx => 0.0, Cy => 0.0, W => 0.0, H => 0.0));
      M := 0;
      if Iz.N = 0 then
         return;
      end if;
      T0 := Iz.Gecmis (Iz.N).T;
      for I in 1 .. Iz.N loop
         if T0 - Iz.Gecmis (I).T <= Sn then
            M := M + 1;
            A (M) := Iz.Gecmis (I);
         end if;
         pragma Loop_Invariant (M <= I);
      end loop;
   end Son;

   --  Son ~0,6 sn'den hız (Rust `hiz`): en az 3 kayıt ve >= 0,15 sn gerekir.
   procedure Hiz
     (Iz : Izci; Vx, Vy, X0, Y0 : out Long_Float; Var : out Boolean)
   with Post => (if Var then abs Vx <= Egim_Siniri and then abs Vy <= Egim_Siniri
                   and then abs X0 <= Kesisim_Siniri and then abs Y0 <= Kesisim_Siniri)
   is
      A        : Kayit_Dizisi;
      M        : Gecmis_Sayisi;
      Ts       : Zaman_Serisi := (others => 0.0);
      Xs, Ys   : Konum_Serisi := (others => 0.0);
      T0       : Zaman;
      Vx_Var   : Boolean;
      Vy_Var   : Boolean;
   begin
      Vx := 0.0;
      Vy := 0.0;
      X0 := 0.0;
      Y0 := 0.0;
      Var := False;
      Son (Iz, 0.6, A, M);
      if M < 3 or else A (M).T - A (1).T < 0.15 then
         return;
      end if;
      T0 := A (M).T;
      for I in 1 .. M loop
         Ts (I) := A (I).T - T0;
         Xs (I) := A (I).Cx;
         Ys (I) := A (I).Cy;
      end loop;
      Dogru_Uydur (Ts, Xs, M, Vx, X0, Vx_Var);
      Dogru_Uydur (Ts, Ys, M, Vy, Y0, Vy_Var);
      Var := Vx_Var and then Vy_Var;
   end Hiz;

   procedure Tahmin_Kirpik
     (Iz : Izci; Tk : Zaman; X, Y : out Long_Float; Var : out Boolean)
   with Post => Var = (Iz.N >= 1)
                and then abs X <= Tahmin_Siniri and then abs Y <= Tahmin_Siniri
   is
      Vx, Vy, X0, Y0 : Long_Float;
      Hiz_Var        : Boolean;
   begin
      if Iz.N = 0 then
         X := 0.0;
         Y := 0.0;
         Var := False;
         return;
      end if;
      Var := True;
      declare
         Son_K : constant Kayit := Iz.Gecmis (Iz.N);
      begin
         Hiz (Iz, Vx, Vy, X0, Y0, Hiz_Var);
         if not Hiz_Var then
            X := Son_K.Cx;
            Y := Son_K.Cy;
         else
            declare
               Dt : constant Bagil_Zaman := Tk - Son_K.T;
               Ax : constant Long_Float range -2.1E30 .. 2.1E30 := Vx * Dt;
               Ay : constant Long_Float range -2.1E30 .. 2.1E30 := Vy * Dt;
            begin
               X := X0 + Ax;
               Y := Y0 + Ay;
            end;
         end if;
      end;
   end Tahmin_Kirpik;

   procedure Tahmin (Iz : Izci; T : Long_Float; X, Y : out Long_Float; Var : out Boolean) is
   begin
      Tahmin_Kirpik (Iz, Kestirim.Zaman_Kirp (T), X, Y, Var);
   end Tahmin;

   --  Son görülmeden bu yana uzun süre geçti mi (yarı sınır: yeniden yakalama kipi).
   function Uzun_Kayip (Iz : Izci; Tk : Zaman) return Boolean is
     (if Iz.Ayar.Kayip_Suresi >= 0.0 and then Iz.N >= 1
      then Tk - Iz.Gecmis (Iz.N).T > Iz.Ayar.Kayip_Suresi / 2.0
      else Iz.Kayip > Iz.Ayar.Kayip_Siniri / 2);

   type Secim_Turu is (Yok, Eslesti, Basla);

   procedure Sec
     (Iz      : Izci;
      Tk      : Zaman;
      Kutular : Geometri.Tespit_Dizisi;
      Tur     : out Secim_Turu;
      Secilen : out Tespit)
   is
      Px, Py : Long_Float;
      P_Var  : Boolean;
      Bos    : constant Tespit := (K => (others => 0.0), S => 0.0);
   begin
      Secilen := Bos;
      Tur := Yok;
      Tahmin_Kirpik (Iz, Tk, Px, Py, P_Var);
      if not P_Var or else Uzun_Kayip (Iz, Tk) then
         --  en güvenli (eşitlikte ilk), başlatma eşiğinin üstündekiler arasından
         declare
            Bulundu : Boolean := False;
         begin
            for I in Kutular'Range loop
               if Kutular (I).S >= Iz.Ayar.Baslatma_Esigi
                 and then (not Bulundu or else Kutular (I).S > Secilen.S)
               then
                  Secilen := Kutular (I);
                  Bulundu := True;
               end if;
            end loop;
            if Bulundu then
               Tur := Basla;
            end if;
         end;
         return;
      end if;

      declare
         Son_K : constant Kayit := Iz.Gecmis (Iz.N);
         Kapi  : Long_Float range 0.0 .. 2.0E15 :=
           Long_Float'Max (60.0, 4.0 * Long_Float'Max (Son_K.W, Son_K.H));

         --  [Alt, Ust) güven aralığındaki (Ust_Yok: üst sınır yok) en yakın tespit.
         procedure En_Yakin
           (Alt     : Long_Float;
            Ust_Yok : Boolean;
            Ust     : Long_Float;
            D       : out Long_Float;
            K       : out Tespit;
            Var     : out Boolean)
         with Pre => abs Px <= Tahmin_Siniri and then abs Py <= Tahmin_Siniri
         is
         begin
            D := 0.0;
            K := Bos;
            Var := False;
            for I in Kutular'Range loop
               if Kutular (I).S >= Alt and then (Ust_Yok or else Kutular (I).S < Ust) then
                  declare
                     Di : constant Long_Float :=
                       Hypot (Merkez_X (Kutular (I)) - Px, Merkez_Y (Kutular (I)) - Py);
                  begin
                     if not Var or else Di < D then
                        D := Di;
                        K := Kutular (I);
                        Var := True;
                     end if;
                  end;
               end if;
            end loop;
         end En_Yakin;

         D : Long_Float;
         K : Tespit;
         V : Boolean;
      begin
         if Iz.Ayar.Kayip_Suresi >= 0.0 then
            --  kayıp sürdükçe tahmin hatası büyür: kapıyı biraz aç
            Kapi := Kapi * (1.0 + 2.0 * Long_Float'Max (Tk - Son_K.T, 0.0));
         end if;
         --  önce güçlü tespitler (eski kipte eşikler 0: hepsi), sonra zayıflar daha dar kapıyla
         En_Yakin (Iz.Ayar.Baslatma_Esigi, True, 0.0, D, K, V);
         if V and then D <= Kapi then
            Tur := Eslesti;
            Secilen := K;
            return;
         end if;
         if Iz.Ayar.Takip_Esigi < Iz.Ayar.Baslatma_Esigi then
            En_Yakin (Iz.Ayar.Takip_Esigi, False, Iz.Ayar.Baslatma_Esigi, D, K, V);
            if V and then D <= Kapi * 0.5 then
               Tur := Eslesti;
               Secilen := K;
            end if;
         end if;
      end;
   end Sec;

   function Eslesen_Var
     (Iz : Izci; T : Long_Float; Kutular : Geometri.Tespit_Dizisi) return Boolean
   is
      Tur     : Secim_Turu;
      Secilen : Tespit;
   begin
      Sec (Iz, Kestirim.Zaman_Kirp (T), Kutular, Tur, Secilen);
      pragma Unreferenced (Secilen);
      return Tur = Eslesti;
   end Eslesen_Var;

   function Izliyor (Iz : Izci; T : Long_Float) return Boolean is
     (Iz.N >= 1 and then not Uzun_Kayip (Iz, Kestirim.Zaman_Kirp (T)));

   procedure Guncelle
     (Iz      : in out Izci;
      T       : Long_Float;
      Kutular : Geometri.Tespit_Dizisi;
      Secilen : out Geometri.Tespit;
      Var     : out Boolean)
   is
      Tk  : constant Zaman := Kestirim.Zaman_Kirp (T);
      Tur : Secim_Turu;
   begin
      Sec (Iz, Tk, Kutular, Tur, Secilen);
      if Tur = Basla then
         --  yeniden yakalama: eski izle birleştirme (sahte sıçrama hızı)
         Iz.N := 0;
         Iz.Kalman_Var := False;
      end if;
      Var := Tur /= Yok;
      if Var then
         declare
            Cx : constant Merkez := Merkez_X (Secilen);
            Cy : constant Merkez := Merkez_Y (Secilen);
            W  : constant Boyut := Secilen.K.X2 - Secilen.K.X1;
            H  : constant Boyut := Secilen.K.Y2 - Secilen.K.Y1;
         begin
            if Iz.N = Gecmis_Uzunlugu then
               for I in 1 .. Gecmis_Uzunlugu - 1 loop
                  Iz.Gecmis (I) := Iz.Gecmis (I + 1);
               end loop;
               Iz.N := Gecmis_Uzunlugu - 1;
            end if;
            Iz.N := Iz.N + 1;
            Iz.Gecmis (Iz.N) := (T => Tk, Cx => Cx, Cy => Cy, W => W, H => H);
            Iz.Kayip := 0;
            if Iz.Kalman_Var then
               Kestirim.Guncelle (Iz.Kalman, Tk, Cx, Cy);
            else
               Kestirim.Baslat (Iz.Kalman, Tk, Cx, Cy,
                                Kestirim.Varsayilan_Ivme, Kestirim.Varsayilan_Olcum);
               Iz.Kalman_Var := True;
            end if;
         end;
      else
         if Iz.Kayip < Natural'Last then
            Iz.Kayip := Iz.Kayip + 1;
         end if;
         declare
            Sil : constant Boolean :=
              (if Iz.Ayar.Kayip_Suresi >= 0.0 and then Iz.N >= 1
               then Tk - Iz.Gecmis (Iz.N).T > Iz.Ayar.Kayip_Suresi
               else Iz.Kayip > Iz.Ayar.Kayip_Siniri);
         begin
            if Sil then
               Iz.N := 0;
               Iz.Kalman_Var := False;
            end if;
         end;
      end if;
   end Guncelle;

   procedure Kisa_Tahmin
     (Iz : Izci; Ufuk : Long_Float; X, Y, W, H : out Long_Float; Var : out Boolean) is
   begin
      if Iz.N = 0 or else not Iz.Kalman_Var then
         X := 0.0;
         Y := 0.0;
         W := 0.0;
         H := 0.0;
         Var := False;
         return;
      end if;
      Kestirim.Tahmin (Iz.Kalman, Ufuk, X, Y);
      W := Iz.Gecmis (Iz.N).W;
      H := Iz.Gecmis (Iz.N).H;
      Var := True;
   end Kisa_Tahmin;

   procedure Beklenen_Kutu
     (Iz : Izci; T : Long_Float; X, Y, W, H : out Long_Float; Var : out Boolean) is
   begin
      Tahmin_Kirpik (Iz, Kestirim.Zaman_Kirp (T), X, Y, Var);
      if Var then
         W := Iz.Gecmis (Iz.N).W;
         H := Iz.Gecmis (Iz.N).H;
      else
         W := 0.0;
         H := 0.0;
      end if;
   end Beklenen_Kutu;

   procedure Son_Iz
     (Iz : Izci; Sn : Long_Float; Noktalar : out Nokta_Dizisi; Sayi : out Natural)
   is
      A : Kayit_Dizisi;
      M : Gecmis_Sayisi;
   begin
      Noktalar := (others => (X => 0.0, Y => 0.0));
      Son (Iz, Sn, A, M);
      for I in 1 .. M loop
         Noktalar (I) := (X => A (I).Cx, Y => A (I).Cy);
      end loop;
      Sayi := M;
   end Son_Iz;

end Drone_Spark.Izci;
