package body Drone_Spark.Piksel with SPARK_Mode is

   use type Interfaces.Unsigned_8;

   --------------
   -- Nv12_Rgb --
   --------------

   procedure Nv12_Rgb
     (Nv12  : Bayt_Dizisi;
      En    : Kenar;
      Boy   : Kenar;
      Adim  : Kenar;
      Cikti : in out Bayt_Dizisi)
   is
      subtype Ara is Integer range -1_000_000 .. 1_000_000;

      function Doygun (V : Ara) return Interfaces.Unsigned_8 is
        (Interfaces.Unsigned_8 (Integer'Max (0, Integer'Min (255, V))));

      --  Aritmetik sağa kaydırma (Rust i32 >> 10): negatiflerde aşağı yuvarlar.
      function Kaydir (V : Ara) return Ara is
        (if V >= 0 then V / 1024 else -((-V + 1023) / 1024));

      N0   : constant Natural := Nv12'First;
      O0   : constant Natural := Cikti'First;
      Uv0  : constant Natural := Adim * Boy;
      Satir : constant Positive := En * 3;
   begin
      pragma Assert (Uzun (Uv0) = Uzun (Adim) * Uzun (Boy));
      for Y in 0 .. Boy - 1 loop
         pragma Assert (Y * Adim <= (Boy - 1) * Adim);
         pragma Assert ((Y / 2) * Adim <= ((Boy - 1) / 2) * Adim);
         pragma Assert (Y * Satir <= (Boy - 1) * Satir);
         pragma Assert (Uzun ((Boy - 1) * Satir) + Uzun (Satir) = Uzun (En) * Uzun (Boy) * 3);
         declare
            Ys  : constant Natural := N0 + Y * Adim;
            Uvs : constant Natural := N0 + Uv0 + (Y / 2) * Adim;
            Os  : constant Natural := O0 + Y * Satir;
         begin
            for X in 0 .. En - 1 loop
               declare
                  Xc : constant Natural := X - X mod 2;
               begin
                  pragma Assert (Xc + 1 <= En - 1);
                  declare
                     Yy : constant Ara := Integer'Max (Integer (Nv12 (Ys + X)) - 16, 0) * 1192;  --  1.164·1024
                     U  : constant Ara := Integer (Nv12 (Uvs + Xc)) - 128;
                     V  : constant Ara := Integer (Nv12 (Uvs + Xc + 1)) - 128;
                  begin
                     Cikti (Os + 3 * X)     := Doygun (Kaydir (Yy + 1634 * V + 512));            --  R
                     Cikti (Os + 3 * X + 1) := Doygun (Kaydir (Yy - 833 * V - 401 * U + 512));   --  G
                     Cikti (Os + 3 * X + 2) := Doygun (Kaydir (Yy + 2066 * U + 512));            --  B
                  end;
               end;
            end loop;
         end;
      end loop;
   end Nv12_Rgb;

   -----------
   -- Nokta --
   -----------

   procedure Nokta
     (Veri : in out Bayt_Dizisi;
      En   : Kenar0;
      Boy  : Kenar0;
      X, Y : Koord;
      R    : Renk)
   is
   begin
      if X >= 0 and then Y >= 0 and then X < Koord (En) and then Y < Koord (Boy) then
         declare
            Xn : constant Natural := Natural (X);
            Yn : constant Natural := Natural (Y);
         begin
            pragma Assert (Yn * En <= (Boy - 1) * En);
            pragma Assert (Uzun ((Boy - 1) * En) + Uzun (En) = Uzun (En) * Uzun (Boy));
            declare
               I : constant Natural := Veri'First + (Yn * En + Xn) * 3;
            begin
               Veri (I)     := R (0);
               Veri (I + 1) := R (1);
               Veri (I + 2) := R (2);
            end;
         end;
      end if;
   end Nokta;

   ----------
   -- Dolu --
   ----------

   procedure Dolu
     (Veri      : in out Bayt_Dizisi;
      En        : Kenar0;
      Boy       : Kenar0;
      X1, Y1    : Koord;
      X2, Y2    : Koord;
      R         : Renk;
      Saydamlik : Oran)
   is
      Xa : constant Koord := Koord'Max (X1, 0);
      Xb : constant Koord := Koord'Min (X2, Koord (En));
      Ya : constant Koord := Koord'Max (Y1, 0);
      Yb : constant Koord := Koord'Min (Y2, Koord (Boy));
   begin
      if Xa >= Xb or else Ya >= Yb then
         return;
      end if;
      for Y in Natural (Ya) .. Natural (Yb) - 1 loop
         pragma Assert (Y * En <= (Boy - 1) * En);
         pragma Assert (Uzun ((Boy - 1) * En) + Uzun (En) = Uzun (En) * Uzun (Boy));
         for X in Natural (Xa) .. Natural (Xb) - 1 loop
            declare
               I : constant Natural := Veri'First + (Y * En + X) * 3;
            begin
               for C in 0 .. 2 loop
                  declare
                     Vf : constant Float := Float (Veri (I + C));
                     Rf : constant Float := Float (R (C));
                     S  : constant Float := Vf + (Rf - Vf) * Saydamlik;   --  −255 .. 510
                     --  Rust `as u8` = sıfıra doğru kes + 0..255 doyur. Float'Truncation GNAT'ta kütüphane çağrısı
                     --  (System.Fat_Flt, piksel başına 3 kez); yerine tek komutluk yuvarlayan dönüşüm: S − 0,5 bu
                     --  aralıkta tam (kayıpsız), Integer (S − 0,5) = ⌊S⌋ (S ≥ 0); S < 0 ve S ≥ 256 doyurmayla aynı.
                     K  : constant Integer := Integer (S - 0.5);
                  begin
                     Veri (I + C) := Interfaces.Unsigned_8 (Integer'Max (0, Integer'Min (255, K)));
                  end;
               end loop;
            end;
         end loop;
      end loop;
   end Dolu;

   -----------
   -- Cizgi --
   -----------

   procedure Cizgi
     (Veri           : in out Bayt_Dizisi;
      En             : Kenar0;
      Boy            : Kenar0;
      Ax, Ay, Bx, By : Uc;
      Kal            : Kalinlik;
      R              : Renk)
   is
      Dx : constant Koord := abs (Bx - Ax);
      Dy : constant Koord := -abs (By - Ay);
      Sx : constant Koord := (if Ax < Bx then 1 else -1);
      Sy : constant Koord := (if Ay < By then 1 else -1);
      H  : constant Koord := Kal / 2;
      X0 : Koord := Ax;
      Y0 : Koord := Ay;
      E  : Koord := Dx + Dy;
      E2 : Koord;
   begin
      --  Bresenham uca max(Dx, −Dy) adımda varır; Dx − Dy bunun üst sınırı (döngü sınırı yalnız kanıt için,
      --  davranış eski sonsuz döngüyle aynı: çıkış yine uca varınca).
      for Adim in 0 .. Dx - Dy loop
         pragma Loop_Invariant (abs E <= (Adim + 1) * 262_144);
         pragma Loop_Invariant (abs (X0 - Ax) <= Adim and then abs (Y0 - Ay) <= Adim);
         for Oy in -H .. Kal - H - 1 loop
            for Ox in -H .. Kal - H - 1 loop
               Nokta (Veri, En, Boy, X0 + Ox, Y0 + Oy, R);
            end loop;
         end loop;
         exit when X0 = Bx and then Y0 = By;
         E2 := 2 * E;
         if E2 >= Dy then
            E := E + Dy;
            X0 := X0 + Sx;
         end if;
         if E2 <= Dx then
            E := E + Dx;
            Y0 := Y0 + Sy;
         end if;
      end loop;
   end Cizgi;

   ----------
   -- Glif --
   ----------

   procedure Glif (C : Character; G : out Glif7; Var : out Boolean) is
      U : constant Character :=
        (if C in 'a' .. 'z' then Character'Val (Character'Pos (C) - 32) else C);
   begin
      Var := True;
      case U is
         when 'A' => G := (16#0E#, 16#11#, 16#11#, 16#1F#, 16#11#, 16#11#, 16#11#);
         when 'B' => G := (16#1E#, 16#11#, 16#11#, 16#1E#, 16#11#, 16#11#, 16#1E#);
         when 'C' => G := (16#0E#, 16#11#, 16#10#, 16#10#, 16#10#, 16#11#, 16#0E#);
         when 'D' => G := (16#1E#, 16#11#, 16#11#, 16#11#, 16#11#, 16#11#, 16#1E#);
         when 'E' => G := (16#1F#, 16#10#, 16#10#, 16#1E#, 16#10#, 16#10#, 16#1F#);
         when 'F' => G := (16#1F#, 16#10#, 16#10#, 16#1E#, 16#10#, 16#10#, 16#10#);
         when 'G' => G := (16#0E#, 16#11#, 16#10#, 16#17#, 16#11#, 16#11#, 16#0F#);
         when 'H' => G := (16#11#, 16#11#, 16#11#, 16#1F#, 16#11#, 16#11#, 16#11#);
         when 'I' => G := (16#0E#, 16#04#, 16#04#, 16#04#, 16#04#, 16#04#, 16#0E#);
         when 'J' => G := (16#07#, 16#02#, 16#02#, 16#02#, 16#02#, 16#12#, 16#0C#);
         when 'K' => G := (16#11#, 16#12#, 16#14#, 16#18#, 16#14#, 16#12#, 16#11#);
         when 'L' => G := (16#10#, 16#10#, 16#10#, 16#10#, 16#10#, 16#10#, 16#1F#);
         when 'M' => G := (16#11#, 16#1B#, 16#15#, 16#15#, 16#11#, 16#11#, 16#11#);
         when 'N' => G := (16#11#, 16#11#, 16#19#, 16#15#, 16#13#, 16#11#, 16#11#);
         when 'O' => G := (16#0E#, 16#11#, 16#11#, 16#11#, 16#11#, 16#11#, 16#0E#);
         when 'P' => G := (16#1E#, 16#11#, 16#11#, 16#1E#, 16#10#, 16#10#, 16#10#);
         when 'Q' => G := (16#0E#, 16#11#, 16#11#, 16#11#, 16#15#, 16#12#, 16#0D#);
         when 'R' => G := (16#1E#, 16#11#, 16#11#, 16#1E#, 16#14#, 16#12#, 16#11#);
         when 'S' => G := (16#0F#, 16#10#, 16#10#, 16#0E#, 16#01#, 16#01#, 16#1E#);
         when 'T' => G := (16#1F#, 16#04#, 16#04#, 16#04#, 16#04#, 16#04#, 16#04#);
         when 'U' => G := (16#11#, 16#11#, 16#11#, 16#11#, 16#11#, 16#11#, 16#0E#);
         when 'V' => G := (16#11#, 16#11#, 16#11#, 16#11#, 16#11#, 16#0A#, 16#04#);
         when 'W' => G := (16#11#, 16#11#, 16#11#, 16#15#, 16#15#, 16#15#, 16#0A#);
         when 'X' => G := (16#11#, 16#11#, 16#0A#, 16#04#, 16#0A#, 16#11#, 16#11#);
         when 'Y' => G := (16#11#, 16#11#, 16#11#, 16#0A#, 16#04#, 16#04#, 16#04#);
         when 'Z' => G := (16#1F#, 16#01#, 16#02#, 16#04#, 16#08#, 16#10#, 16#1F#);
         when '0' => G := (16#0E#, 16#11#, 16#13#, 16#15#, 16#19#, 16#11#, 16#0E#);
         when '1' => G := (16#04#, 16#0C#, 16#04#, 16#04#, 16#04#, 16#04#, 16#0E#);
         when '2' => G := (16#0E#, 16#11#, 16#01#, 16#02#, 16#04#, 16#08#, 16#1F#);
         when '3' => G := (16#1F#, 16#02#, 16#04#, 16#02#, 16#01#, 16#11#, 16#0E#);
         when '4' => G := (16#02#, 16#06#, 16#0A#, 16#12#, 16#1F#, 16#02#, 16#02#);
         when '5' => G := (16#1F#, 16#10#, 16#1E#, 16#01#, 16#01#, 16#11#, 16#0E#);
         when '6' => G := (16#06#, 16#08#, 16#10#, 16#1E#, 16#11#, 16#11#, 16#0E#);
         when '7' => G := (16#1F#, 16#01#, 16#02#, 16#04#, 16#08#, 16#08#, 16#08#);
         when '8' => G := (16#0E#, 16#11#, 16#11#, 16#0E#, 16#11#, 16#11#, 16#0E#);
         when '9' => G := (16#0E#, 16#11#, 16#11#, 16#0F#, 16#01#, 16#02#, 16#0C#);
         when '.' => G := (0, 0, 0, 0, 0, 16#0C#, 16#0C#);
         when ',' => G := (0, 0, 0, 0, 16#0C#, 16#04#, 16#08#);
         when ':' => G := (0, 16#0C#, 16#0C#, 0, 16#0C#, 16#0C#, 0);
         when '%' => G := (16#18#, 16#19#, 16#02#, 16#04#, 16#08#, 16#13#, 16#03#);
         when '+' => G := (0, 16#04#, 16#04#, 16#1F#, 16#04#, 16#04#, 0);
         when '-' => G := (0, 0, 0, 16#1F#, 0, 0, 0);
         when '/' => G := (0, 16#01#, 16#02#, 16#04#, 16#08#, 16#10#, 0);
         when '=' => G := (0, 0, 16#1F#, 0, 16#1F#, 0, 0);
         when '(' => G := (16#02#, 16#04#, 16#08#, 16#08#, 16#08#, 16#04#, 16#02#);
         when ')' => G := (16#08#, 16#04#, 16#02#, 16#02#, 16#02#, 16#04#, 16#08#);
         when ' ' => G := (others => 0);
         when others =>
            G := (others => 0);
            Var := False;
      end case;
   end Glif;

   ----------
   -- Yazi --
   ----------

   procedure Yazi
     (Veri  : in out Bayt_Dizisi;
      En    : Kenar0;
      Boy   : Kenar0;
      X, Y  : Yazi_Koord;
      Metin : String;
      Olcek : Olcek_Turu;
      R     : Renk)
   is
      --  UTF-8 iki baytlık Türkçe harfler → ASCII karşılığı; başka çok baytlılar NUL.
      function Turkce (B1, B2 : Character) return Character is
        (if Character'Pos (B1) = 16#C4# and then Character'Pos (B2) in 16#B0# | 16#B1# then 'I'
         elsif Character'Pos (B1) = 16#C5# and then Character'Pos (B2) in 16#9E# | 16#9F# then 'S'
         elsif Character'Pos (B1) = 16#C4# and then Character'Pos (B2) in 16#9E# | 16#9F# then 'G'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#9C# | 16#BC# then 'U'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#96# | 16#B6# then 'O'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#87# | 16#A7# then 'C'
         else ASCII.NUL);

      --  UTF-8 öncü baytına göre karakterin bayt uzunluğu.
      function Uzunluk (B : Character) return Positive is
        (if Character'Pos (B) < 16#C0# then 1
         elsif Character'Pos (B) < 16#E0# then 2
         elsif Character'Pos (B) < 16#F0# then 3
         else 4)
      with Post => Uzunluk'Result <= 4;

      use type Interfaces.Unsigned_8;

      Cx  : Koord := X;
      I   : Integer := Metin'First;
      G   : Glif7;
      Var : Boolean;
      C   : Character;
      U   : Positive;
   begin
      while I <= Metin'Last loop
         pragma Loop_Invariant (I >= Metin'First);
         pragma Loop_Invariant (Cx >= X and then Cx - X <= 384 * Koord (I - Metin'First));
         U := Uzunluk (Metin (I));
         if U = 2 and then I + 1 <= Metin'Last then
            C := Turkce (Metin (I), Metin (I + 1));
         elsif U = 1 then
            C := Metin (I);
         else
            C := ASCII.NUL;
         end if;
         Glif (C, G, Var);
         if Var then
            for Sat in G'Range loop
               for Sut in Koord range 0 .. 4 loop
                  pragma Assert (Sut * Olcek <= 4 * 64);
                  pragma Assert (Koord (Sat) * Olcek <= 6 * 64);
                  if (G (Sat) and Interfaces.Shift_Right (Interfaces.Unsigned_8'(16#10#), Natural (Sut))) /= 0 then
                     for Oy in 0 .. Olcek - 1 loop
                        for Ox in 0 .. Olcek - 1 loop
                           Nokta (Veri, En, Boy, Cx + Sut * Olcek + Ox, Y + Koord (Sat) * Olcek + Oy, R);
                        end loop;
                     end loop;
                  end if;
               end loop;
            end loop;
         end if;
         Cx := Cx + 6 * Olcek;
         I := I + U;
      end loop;
   end Yazi;

   ------------
   -- Yariya --
   ------------

   procedure Yariya
     (Veri  : Bayt_Dizisi;
      En    : Kenar0;
      Boy   : Kenar0;
      Cikti : in out Bayt_Dizisi)
   is
      E2 : constant Natural := En / 2;
      B2 : constant Natural := Boy / 2;
   begin
      if E2 = 0 or else B2 = 0 then
         return;   --  boş çıktı; boş dizinin sınırları Natural dışında olabilir
      end if;
      pragma Assert (Veri'Length > 0 and then Cikti'Length > 0);
      declare
         V0 : constant Natural := Veri'First;
         C0 : constant Natural := Cikti'First;
      begin
      for Y in 0 .. B2 - 1 loop
         pragma Assert ((2 * Y + 1) * En <= (Boy - 1) * En);
         pragma Assert (Uzun ((Boy - 1) * En) + Uzun (En) = Uzun (En) * Uzun (Boy));
         pragma Assert (Y * E2 <= (B2 - 1) * E2);
         pragma Assert (Uzun ((B2 - 1) * E2) + Uzun (E2) = Uzun (E2) * Uzun (B2));
         declare
            S0 : constant Natural := V0 + (2 * Y) * En * 3;        --  üst kaynak satırı
            S1 : constant Natural := V0 + (2 * Y + 1) * En * 3;    --  alt kaynak satırı
            Ot : constant Natural := C0 + Y * E2 * 3;
         begin
            for X in 0 .. E2 - 1 loop
               for C in 0 .. 2 loop
                  declare
                     A : constant Natural := Natural (Veri (S0 + 6 * X + C));
                     B : constant Natural := Natural (Veri (S0 + 6 * X + 3 + C));
                     D : constant Natural := Natural (Veri (S1 + 6 * X + C));
                     E : constant Natural := Natural (Veri (S1 + 6 * X + 3 + C));
                  begin
                     Cikti (Ot + 3 * X + C) := Interfaces.Unsigned_8 ((A + B + D + E + 2) / 4);
                  end;
               end loop;
            end loop;
         end;
      end loop;
      end;
   end Yariya;

end Drone_Spark.Piksel;
