with Ada.Numerics.Long_Elementary_Functions;
with Ada.Real_Time;   use Ada.Real_Time;
with Interfaces.C;
with Drone_Spark.Kestirim;
with Ikinci_Asama;

package body Canli_Hat is

   function C_Hypot (X, Y : Interfaces.C.double) return Interfaces.C.double
     with Import, Convention => C, External_Name => "hypot";

   --  Rust f64::hypot ile aynı (libm)
   function Hypot (X, Y : Long_Float) return Long_Float is
     (Long_Float (C_Hypot (Interfaces.C.double (X), Interfaces.C.double (Y))));

   function Ms (A, B : Time) return Long_Float is (Long_Float (To_Duration (B - A)) * 1000.0);

   function Merkez_X (D : Tespit) return Long_Float is ((D.K.X1 + D.K.X2) / 2.0);
   function Merkez_Y (D : Tespit) return Long_Float is ((D.K.Y1 + D.K.Y2) / 2.0);
   function Genislik (D : Tespit) return Long_Float is (D.K.X2 - D.K.X1);
   function Yukseklik (D : Tespit) return Long_Float is (D.K.Y2 - D.K.Y1);

   procedure Kip_Ac (K : in out Kip) is
   begin
      K.Iz := Drone_Spark.Izci.Yeni (Drone_Spark.Izci.Onerilen);
      K.Hayaletler.Clear;
   end Kip_Ac;

   --  takip.rs Kip::adim (kırpmasız): eşik + büyük kutu süzgeci, izleyici güncellemesi, hayalet kaydı.
   procedure Adim
     (K           : in out Kip;
      En, Boy     : Natural;
      T           : Long_Float;
      Tam_T       : Tespit_Dizisi;
      Kutular     : in out Tespit_Dizisi;
      Kutu_Sayisi : out Natural;
      Secilen     : out Tespit;
      Kilit       : out Boolean)
   is
      Sinir : constant Long_Float := EN_BUYUK_ALAN * Long_Float (En) * Long_Float (Boy);
   begin
      Kutu_Sayisi := 0;
      for D of Tam_T loop
         if D.S >= Kip_Esik and then Genislik (D) * Yukseklik (D) <= Sinir then
            Kutu_Sayisi := Kutu_Sayisi + 1;
            Kutular (Kutular'First + Kutu_Sayisi - 1) := D;
         end if;
      end loop;
      Drone_Spark.Izci.Guncelle
        (K.Iz, T, Kutular (Kutular'First .. Kutular'First + Kutu_Sayisi - 1), Secilen, Kilit);
      if Kilit then
         declare
            X, Y, W, H : Long_Float;
            V          : Boolean;
         begin
            Drone_Spark.Izci.Kisa_Tahmin (K.Iz, ROTA_UFKU, X, Y, W, H, V);
            if V then
               K.Hayaletler.Append (Hayalet'(T + ROTA_UFKU, (X - W / 2.0, Y - H / 2.0, X + W / 2.0, Y + H / 2.0)));
            end if;
         end;
      end if;
      while not K.Hayaletler.Is_Empty and then K.Hayaletler.First_Element.Vade < T - 0.05 loop
         K.Hayaletler.Delete_First;
      end loop;
   end Adim;

   procedure Ac (H : in out Hat; Dogrulama : Boolean) is
   begin
      Kip_Ac (H.K);
      H.Yasak.Clear;
      H.Sabit_Gecmis.Clear;
      H.Dogrulama_Acik := Dogrulama;
      H.Dog := Drone_Spark.Dogrulama.Yeni (Drone_Spark.Dogrulama.Onerilen);
      H.Dog_Durum := (others => <>);
      H.Onceki_Izliyor := False;
   end Ac;

   procedure Kare
     (H       : in out Hat;
      T       : Long_Float;
      En, Boy : Positive;
      Ham     : Tespit_Dizisi;
      Rgb     : Bayt_Dizisi;
      Tam_T   : in out Tespit_Dizisi;
      Kutular : in out Tespit_Dizisi;
      S       : out Kare_Sonucu)
   is
   begin
      S := (others => <>);
      --  süresi dolan yasaklar silinir (Rust: yasak.retain)
      declare
         I : Positive := 1;
      begin
         while I <= Natural (H.Yasak.Length) loop
            if T - H.Yasak (I).Te >= YASAK_OMRU then
               H.Yasak.Delete (I);
            else
               I := I + 1;
            end if;
         end loop;
      end;
      --  yasaklı (sabit nesne) yerlerdeki tespitler atılır
      for D of Ham loop
         declare
            Yasakli : Boolean := False;
         begin
            for Y of H.Yasak loop
               if T - Y.Te < YASAK_OMRU and then Hypot (Merkez_X (D) - Y.X, Merkez_Y (D) - Y.Y) < Y.R then
                  Yasakli := True;
                  exit;
               end if;
            end loop;
            if not Yasakli then
               S.Tam_Sayi := S.Tam_Sayi + 1;
               Tam_T (Tam_T'First + S.Tam_Sayi - 1) := D;
            end if;
         end;
      end loop;

      Adim (H.K, En, Boy, T, Tam_T (Tam_T'First .. Tam_T'First + S.Tam_Sayi - 1), Kutular, S.Kutu_Sayisi,
            S.Secilen, S.Kilit);

      --  kıpırdamazlık süzgeci
      if S.Kilit then
         declare
            Cx : constant Long_Float := Merkez_X (S.Secilen);
            Cy : constant Long_Float := Merkez_Y (S.Secilen);
            Ilk, En_Uzak, D : Long_Float;
         begin
            H.Sabit_Gecmis.Append (Konum_Zaman'(T, Cx, Cy));
            while not H.Sabit_Gecmis.Is_Empty and then T - H.Sabit_Gecmis.First_Element.T > SABIT_SN loop
               H.Sabit_Gecmis.Delete_First;
            end loop;
            Ilk := (if H.Sabit_Gecmis.Is_Empty then T else H.Sabit_Gecmis.First_Element.T);
            En_Uzak := 0.0;
            for P of H.Sabit_Gecmis loop
               D := Hypot (P.X - Cx, P.Y - Cy);
               if D > En_Uzak then   --  f64::max gibi NaN'ı yok sayar
                  En_Uzak := D;
               end if;
            end loop;
            if T - Ilk >= SABIT_SN * 0.95 and then En_Uzak < SABIT_PX
              and then Long_Float (S.Secilen.S) < YASAK_SKOR_SINIRI
            then
               H.Yasak.Append
                 (Yasak_Yer'(Cx, Cy, Long_Float'Max (Long_Float'Max (Genislik (S.Secilen), Yukseklik (S.Secilen)), 8.0),
                             T));
               S.Sabit_Birakildi := True;
               S.Sabit_X := Cx;
               S.Sabit_Y := Cy;
               Kip_Ac (H.K);
               H.Sabit_Gecmis.Clear;
            end if;
         end;
      else
         H.Sabit_Gecmis.Clear;
      end if;

      --  doğrulama katmanları (kıpırdamazlık süzgeci kilidi bıraktıysa izleyici yeni başlar)
      if H.Dogrulama_Acik then
         if S.Kilit then
            declare
               use Ada.Numerics.Long_Elementary_Functions;
               C0 : constant Time := Clock;
               P  : Long_Float := 1.0;
               Lo : constant Long_Float :=
                 Long_Float'Max (-8.0, Long_Float'Min (8.0,
                   Log (Long_Float'Max (Genislik (S.Secilen), 1.0) / Long_Float'Max (Yukseklik (S.Secilen), 1.0))));
            begin
               if Ikinci_Asama.Yuklu then
                  P := Long_Float'Max (0.0, Long_Float'Min (1.0, Long_Float
                         (Ikinci_Asama.P_Drone (Rgb, En, Boy, S.Secilen.K))));
                  S.Sinif_Ms := Ms (C0, Clock);
               end if;
               Drone_Spark.Dogrulama.Gorulen
                 (H.Dog, Drone_Spark.Kestirim.Zaman_Kirp (T), not H.Onceki_Izliyor, P, Lo, H.Dog_Durum);
            end;
         else
            Drone_Spark.Dogrulama.Kayip (H.Dog, Drone_Spark.Kestirim.Zaman_Kirp (T));
            H.Dog_Durum := (others => <>);
         end if;
         H.Onceki_Izliyor := Drone_Spark.Izci.Izliyor (H.K.Iz, T);
         S.Onay := S.Kilit and then H.Dog_Durum.Onay;
      else
         S.Onay := S.Kilit;
      end if;
   end Kare;

end Canli_Hat;
