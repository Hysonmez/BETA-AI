with Ada.Numerics.Elementary_Functions;
with Interfaces; use Interfaces;
with Tidl_Rt;

package body Ikinci_Asama is

   Boyut  : constant := 48;
   Baglam : constant := 2.5;
   En_Az  : constant := 24.0;
   Alan   : constant := Boyut * Boyut;

   Us_D   : Float := 1.0;
   Alt_D  : Float := 0.3;
   Acik   : Boolean := False;
   Aday   : Natural := 0;

   procedure Yukle (Artifacts : String; Us : Float := 1.0; Alt : Float := 0.3) is
   begin
      Tidl_Rt.Ikinci_Yukle (Artifacts, 3 * Alan, 3);
      Us_D := Us;
      Alt_D := Alt;
      Acik := True;
   end Yukle;

   function Yuklu return Boolean is (Acik);

   function Aday_Sayisi return Natural is (Aday);

   --  0–255 aralığına yuvarla (Rust f32::round: yarımda sıfırdan uzağa).
   function Bayt (V : Float) return Unsigned_8 is
     (Unsigned_8 (Float'Max (0.0, Float'Min (255.0, Float'Rounding (V)))));

   --  Kırpma: CHW, BGR, 48×48 bayt. rust/calistir/src/ikinci_asama.rs `kirp` ile aynı üç yol.
   procedure Kirp (Veri : Bayt_Dizisi; En, Boy : Positive; K : Drone_Spark.Geometri.Kutu; Cikis : out Bayt_Dizisi) is
      Cx : constant Long_Float := (K.X1 + K.X2) / 2.0;
      Cy : constant Long_Float := (K.Y1 + K.Y2) / 2.0;
      Kf : constant Long_Float := Long_Float'Max (En_Az, Baglam * Long_Float'Max (K.X2 - K.X1, K.Y2 - K.Y1));
      A  : constant Long_Long_Integer := Long_Long_Integer (Long_Float'Unbiased_Rounding (Cx - Kf / 2.0));
      B  : constant Long_Long_Integer := Long_Long_Integer (Long_Float'Unbiased_Rounding (Cy - Kf / 2.0));
      Kk : constant Positive := Positive (Long_Long_Integer'Max (1, Long_Long_Integer
                                           (Long_Float'Unbiased_Rounding (Kf))));
      O  : constant Natural := Cikis'First;

      --  Görüntüdeki piksel (gx, gy) kanal c (0 R, 1 G, 2 B); dışarıda 114.
      function P (Gx, Gy : Long_Long_Integer; C : Natural) return Float is
      begin
         if Gx < 0 or else Gy < 0 or else Gx >= Long_Long_Integer (En) or else Gy >= Long_Long_Integer (Boy) then
            return 114.0;
         end if;
         return Float (Veri (Veri'First + (Natural (Gy) * En + Natural (Gx)) * 3 + C));
      end P;

      procedure Yaz (Ox, Oy : Natural; R, G, Bb : Float) is
      begin
         Cikis (O + Oy * Boyut + Ox) := Bayt (Bb);
         Cikis (O + Alan + Oy * Boyut + Ox) := Bayt (G);
         Cikis (O + 2 * Alan + Oy * Boyut + Ox) := Bayt (R);
      end Yaz;
   begin
      if Kk > 4 * Boyut then
         --  Çok büyük kırpma: her hedef pikselin alanından 4×4 eşit aralıklı örneğin ortalaması.
         declare
            S : constant Long_Float := Long_Float (Kk) / Long_Float (Boyut);
         begin
            for Oy in 0 .. Boyut - 1 loop
               for Ox in 0 .. Boyut - 1 loop
                  declare
                     R, G, Bb : Float := 0.0;
                  begin
                     for J in 0 .. 3 loop
                        declare
                           Gy : constant Long_Long_Integer :=
                             B + Long_Long_Integer (Long_Float'Truncation
                                                      ((Long_Float (Oy) + (Long_Float (J) + 0.5) / 4.0) * S));
                        begin
                           for I in 0 .. 3 loop
                              declare
                                 Gx : constant Long_Long_Integer :=
                                   A + Long_Long_Integer (Long_Float'Truncation
                                                            ((Long_Float (Ox) + (Long_Float (I) + 0.5) / 4.0) * S));
                              begin
                                 R := R + P (Gx, Gy, 0);
                                 G := G + P (Gx, Gy, 1);
                                 Bb := Bb + P (Gx, Gy, 2);
                              end;
                           end loop;
                        end;
                     end loop;
                     Yaz (Ox, Oy, R / 16.0, G / 16.0, Bb / 16.0);
                  end;
               end loop;
            end loop;
         end;
      elsif Kk >= Boyut then
         --  Alan ortalaması (cv2.INTER_AREA ağırlıkları), iki geçiş: yatay, sonra dikey.
         declare
            S : constant Long_Float := Long_Float (Kk) / Long_Float (Boyut);
            type Ag_Dizi is array (0 .. 7) of Natural;
            type Ag_Agir is array (0 .. 7) of Float;
            type Agirlik is record
               N : Natural := 0;
               X : Ag_Dizi := (others => 0);
               W : Ag_Agir := (others => 0.0);
            end record;
            Agirliklar : array (0 .. Boyut - 1) of Agirlik;
            Yatay : array (0 .. Kk - 1, 0 .. Boyut - 1, 0 .. 2) of Float := (others => (others => (others => 0.0)));
         begin
            --  hedef o'nun kapladığı [o·s, (o+1)·s) kaynak aralığı (s < 4 olduğundan en çok 5 kaynak)
            for Oo in 0 .. Boyut - 1 loop
               declare
                  Ba : constant Long_Float := Long_Float (Oo) * S;
                  Bs : constant Long_Float := Long_Float (Oo + 1) * S;
                  X  : Natural := Natural (Long_Float'Floor (Ba));
               begin
                  while Long_Float (X) < Bs and then X < Kk loop
                     declare
                        W : constant Long_Float :=
                          Long_Float'Min (Long_Float (X + 1), Bs) - Long_Float'Max (Long_Float (X), Ba);
                     begin
                        if W > 0.0 then
                           Agirliklar (Oo).X (Agirliklar (Oo).N) := X;
                           Agirliklar (Oo).W (Agirliklar (Oo).N) := Float (W / S);
                           Agirliklar (Oo).N := Agirliklar (Oo).N + 1;
                        end if;
                     end;
                     X := X + 1;
                  end loop;
               end;
            end loop;
            for Y in 0 .. Kk - 1 loop
               for Ox in 0 .. Boyut - 1 loop
                  for C in 0 .. 2 loop
                     declare
                        T : Float := 0.0;
                        Ag : Agirlik renames Agirliklar (Ox);
                     begin
                        for I in 0 .. Ag.N - 1 loop
                           T := T + P (A + Long_Long_Integer (Ag.X (I)), B + Long_Long_Integer (Y), C) * Ag.W (I);
                        end loop;
                        Yatay (Y, Ox, C) := T;
                     end;
                  end loop;
               end loop;
            end loop;
            for Oy in 0 .. Boyut - 1 loop
               for Ox in 0 .. Boyut - 1 loop
                  declare
                     V : array (0 .. 2) of Float := (others => 0.0);
                     Ag : Agirlik renames Agirliklar (Oy);
                  begin
                     for I in 0 .. Ag.N - 1 loop
                        for C in 0 .. 2 loop
                           V (C) := V (C) + Yatay (Ag.X (I), Ox, C) * Ag.W (I);
                        end loop;
                     end loop;
                     Yaz (Ox, Oy, V (0), V (1), V (2));
                  end;
               end loop;
            end loop;
         end;
      else
         --  Büyütme: çift doğrusal (cv2: kaynak = (hedef + 0,5) × ölçek − 0,5, kenarda sınırla).
         declare
            Olcek : constant Long_Float := Long_Float (Kk) / Long_Float (Boyut);
            Son   : constant Long_Float := Long_Float (Kk - 1);
         begin
            for Oy in 0 .. Boyut - 1 loop
               for Ox in 0 .. Boyut - 1 loop
                  declare
                     Sx : constant Long_Float :=
                       Long_Float'Max (0.0, Long_Float'Min (Son, (Long_Float (Ox) + 0.5) * Olcek - 0.5));
                     Sy : constant Long_Float :=
                       Long_Float'Max (0.0, Long_Float'Min (Son, (Long_Float (Oy) + 0.5) * Olcek - 0.5));
                     X0 : constant Long_Long_Integer := Long_Long_Integer (Long_Float'Floor (Sx));
                     Y0 : constant Long_Long_Integer := Long_Long_Integer (Long_Float'Floor (Sy));
                     X1 : constant Long_Long_Integer := Long_Long_Integer'Min (X0 + 1, Long_Long_Integer (Kk - 1));
                     Y1 : constant Long_Long_Integer := Long_Long_Integer'Min (Y0 + 1, Long_Long_Integer (Kk - 1));
                     Fx : constant Float := Float (Sx - Long_Float (X0));
                     Fy : constant Float := Float (Sy - Long_Float (Y0));
                     V  : array (0 .. 2) of Float;
                  begin
                     for C in 0 .. 2 loop
                        declare
                           Ust : constant Float := P (A + X0, B + Y0, C) * (1.0 - Fx) + P (A + X1, B + Y0, C) * Fx;
                           Alt : constant Float := P (A + X0, B + Y1, C) * (1.0 - Fx) + P (A + X1, B + Y1, C) * Fx;
                        begin
                           V (C) := Ust * (1.0 - Fy) + Alt * Fy;
                        end;
                     end loop;
                     Yaz (Ox, Oy, V (0), V (1), V (2));
                  end;
               end loop;
            end loop;
         end;
      end if;
   end Kirp;

   procedure Yeniden
     (Veri   : Bayt_Dizisi;
      En     : Positive;
      Boy    : Positive;
      Tespit : in out Drone_Spark.Geometri.Tespit_Dizisi;
      Sayi   : Natural)
   is
      use Ada.Numerics.Elementary_Functions;
      Kirpma : Bayt_Dizisi (0 .. 3 * Alan - 1);
      L      : Kayan_Dizisi (0 .. 2);
   begin
      if not Acik then
         return;
      end if;
      for I in Tespit'First .. Tespit'First + Sayi - 1 loop
         if Float (Tespit (I).S) >= Alt_D then
            Kirp (Veri, En, Boy, Tespit (I).K, Kirpma);
            Tidl_Rt.Ikinci_Calistir (Kirpma, L);
            declare
               M  : constant Float := Float'Max (L (0), Float'Max (L (1), L (2)));
               E0 : constant Float := Exp (L (0) - M);
               Pd : constant Float := E0 / (E0 + Exp (L (1) - M) + Exp (L (2) - M));
               Ca : constant Float := (if Us_D = 1.0 then Pd else Pd ** Us_D);
            begin
               Tespit (I).S := Drone_Spark.Geometri.Oran
                 (Long_Float'Max (0.0, Long_Float'Min (1.0, Tespit (I).S * Long_Float (Ca))));
            end;
            Aday := Aday + 1;
         end if;
      end loop;
   end Yeniden;

   procedure Kirpma_Bolgesi (K : Drone_Spark.Geometri.Kutu; X0, Y0, X1, Y1 : out Long_Long_Integer) is
      Cx : constant Long_Float := (K.X1 + K.X2) / 2.0;
      Cy : constant Long_Float := (K.Y1 + K.Y2) / 2.0;
      Kf : constant Long_Float := Long_Float'Max (En_Az, Baglam * Long_Float'Max (K.X2 - K.X1, K.Y2 - K.Y1));
      Y  : constant Long_Float := Kf / 2.0 + 3.0;   --  yuvarlama ve çift doğrusal komşu için pay
   begin
      if not Kf'Valid or else not Cx'Valid or else not Cy'Valid or else Kf > 1.0E6 or else abs Cx > 1.0E6
        or else abs Cy > 1.0E6
      then
         X0 := 0; Y0 := 0; X1 := 0; Y1 := 0;
         return;
      end if;
      X0 := Long_Long_Integer (Long_Float'Floor (Cx - Y));
      Y0 := Long_Long_Integer (Long_Float'Floor (Cy - Y));
      X1 := Long_Long_Integer (Long_Float'Ceiling (Cx + Y));
      Y1 := Long_Long_Integer (Long_Float'Ceiling (Cy + Y));
   end Kirpma_Bolgesi;

   function P_Drone
     (Veri : Bayt_Dizisi;
      En   : Positive;
      Boy  : Positive;
      K    : Drone_Spark.Geometri.Kutu) return Float
   is
      use Ada.Numerics.Elementary_Functions;
      Kirpma : Bayt_Dizisi (0 .. 3 * Alan - 1);
      L      : Kayan_Dizisi (0 .. 2);
   begin
      Kirp (Veri, En, Boy, K, Kirpma);
      Tidl_Rt.Ikinci_Calistir (Kirpma, L);
      declare
         M  : constant Float := Float'Max (L (0), Float'Max (L (1), L (2)));
         E0 : constant Float := Exp (L (0) - M);
      begin
         return E0 / (E0 + Exp (L (1) - M) + Exp (L (2) - M));
      end;
   end P_Drone;

end Ikinci_Asama;
