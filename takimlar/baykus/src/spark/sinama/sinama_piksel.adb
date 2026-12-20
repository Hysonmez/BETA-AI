--  Kanıtlı piksel çekirdeği (Drone_Spark.Piksel) ile eski kanıtsız kabuk kodunun (uygulama/src tjpeg.adb
--  Nv12_Rgb, cizim.adb Nokta/Dolu/Yariya, 26.11.2026 öncesi; birebir kopya aşağıda) rastgele girdilerde
--  BİT BİT aynı sonucu verdiğini sınar. Eski kod Rust (jpeg.rs, cizim.rs) karşılığıydı ve kartta canlıda
--  Rust ile aynı sonuçları veriyordu.
--  Çalıştırma: cd spark/sinama && alr exec -- gprbuild -P sinama_piksel.gpr && ./obj/piksel/sinama_piksel

with Ada.Text_IO;     use Ada.Text_IO;
with Ada.Numerics.Discrete_Random;
with Ada.Numerics.Float_Random;
with Interfaces;      use Interfaces;
with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Drone_Spark.Piksel;

procedure Sinama_Piksel is
   package P renames Drone_Spark.Piksel;

   subtype Bayt is Unsigned_8;
   package Rb is new Ada.Numerics.Discrete_Random (Bayt);
   subtype Kucuk is Integer range 0 .. 1_000_000;
   package Ri is new Ada.Numerics.Discrete_Random (Kucuk);
   Gb : Rb.Generator;
   Gi : Ri.Generator;
   Gf : Ada.Numerics.Float_Random.Generator;

   function Rastgele (A, B : Integer) return Integer is (A + Ri.Random (Gi) mod (B - A + 1));

   type Erisim is access Bayt_Dizisi;

   Hata  : Natural := 0;
   Sayac : Natural := 0;

   procedure Karsilastir (Ad : String; A, B : Bayt_Dizisi) is
   begin
      Sayac := Sayac + 1;
      if A /= B then
         Hata := Hata + 1;
         if Hata <= 10 then
            for I in A'Range loop
               if A (I) /= B (I - A'First + B'First) then
                  Put_Line ("FARK " & Ad & " indis" & I'Image & ": yeni" & A (I)'Image
                            & " eski" & B (I - A'First + B'First)'Image);
                  exit;
               end if;
            end loop;
         end if;
      end if;
   end Karsilastir;

   ------------------------------------------------------------------ eski kod (birebir)
   procedure Eski_Nv12_Rgb (Nv12 : Bayt_Dizisi; En, Boy, Adim : Positive; O : in out Bayt_Dizisi) is
      function Doygun (V : Integer) return Unsigned_8 is
        (Unsigned_8 (Integer'Max (0, Integer'Min (255, V))));
      function Kaydir (V : Integer) return Integer is
        (if V >= 0 then V / 1024 else -((-V + 1023) / 1024));
      N0  : constant Natural := Nv12'First;
      Uv0 : constant Natural := N0 + Adim * Boy;
      O0  : constant Natural := O'First;
   begin
      for Y in 0 .. Boy - 1 loop
         declare
            Ys  : constant Natural := N0 + Y * Adim;
            Uvs : constant Natural := Uv0 + (Y / 2) * Adim;
            Os  : constant Natural := O0 + Y * En * 3;
         begin
            for X in 0 .. En - 1 loop
               declare
                  Yy : constant Integer := Integer'Max (Integer (Nv12 (Ys + X)) - 16, 0) * 1192;
                  Xc : constant Natural := X - X mod 2;
                  U  : constant Integer := Integer (Nv12 (Uvs + Xc)) - 128;
                  V  : constant Integer := Integer (Nv12 (Uvs + Xc + 1)) - 128;
               begin
                  O (Os + X * 3)     := Doygun (Kaydir (Yy + 1634 * V + 512));
                  O (Os + X * 3 + 1) := Doygun (Kaydir (Yy - 833 * V - 401 * U + 512));
                  O (Os + X * 3 + 2) := Doygun (Kaydir (Yy + 2066 * U + 512));
               end;
            end loop;
         end;
      end loop;
   end Eski_Nv12_Rgb;

   subtype Tam is Long_Long_Integer;
   type Renk is array (0 .. 2) of Unsigned_8;

   procedure Eski_Nokta (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; R : Renk) is
   begin
      if X >= 0 and then Y >= 0 and then X < Tam (En) and then Y < Tam (Boy) then
         declare
            I : constant Natural := V'First + (Natural (Y) * En + Natural (X)) * 3;
         begin
            V (I) := R (0); V (I + 1) := R (1); V (I + 2) := R (2);
         end;
      end if;
   end Eski_Nokta;

   procedure Eski_Dolu (Vr : in out Bayt_Dizisi; En, Boy : Natural; X1, Y1, X2, Y2 : Tam; R : Renk;
                        Saydamlik : Float) is
      Xa : constant Tam := Tam'Max (X1, 0);
      Xb : constant Tam := Tam'Min (X2, Tam (En));
      Ya : constant Tam := Tam'Max (Y1, 0);
      Yb : constant Tam := Tam'Min (Y2, Tam (Boy));
   begin
      for Y in Ya .. Yb - 1 loop
         for X in Xa .. Xb - 1 loop
            declare
               I : constant Natural := Vr'First + (Natural (Y) * En + Natural (X)) * 3;
            begin
               for C in 0 .. 2 loop
                  declare
                     V : constant Float := Float (Vr (I + C));
                     S : constant Float := Float'Truncation (V + (Float (R (C)) - V) * Saydamlik);
                  begin
                     Vr (I + C) := Unsigned_8 (Float'Max (0.0, Float'Min (255.0, S)));
                  end;
               end loop;
            end;
         end loop;
      end loop;
   end Eski_Dolu;

   procedure Eski_Yariya (Veri : Bayt_Dizisi; En, Boy : Natural; Cikti : out Bayt_Dizisi) is
      E2 : constant Natural := En / 2;
      B2 : constant Natural := Boy / 2;
      V0 : constant Natural := Veri'First;
      C0 : constant Natural := Cikti'First;
      function Px (Yy, Xx, C : Natural) return Unsigned_32 is
        (Unsigned_32 (Veri (V0 + (Yy * En + Xx) * 3 + C)));
   begin
      for Y in 0 .. B2 - 1 loop
         for X in 0 .. E2 - 1 loop
            for C in 0 .. 2 loop
               Cikti (C0 + (Y * E2 + X) * 3 + C) :=
                 Unsigned_8 ((Px (2 * Y, 2 * X, C) + Px (2 * Y, 2 * X + 1, C)
                              + Px (2 * Y + 1, 2 * X, C) + Px (2 * Y + 1, 2 * X + 1, C) + 2) / 4);
            end loop;
         end loop;
      end loop;
   end Eski_Yariya;

   procedure Eski_Cizgi (V : in out Bayt_Dizisi; En, Boy : Natural; Ax, Ay, Bx, By : Tam; Kal : Tam; R : Renk) is
      X0 : Tam := Ax;
      Y0 : Tam := Ay;
      X1 : constant Tam := Bx;
      Y1 : constant Tam := By;
      Dx : constant Tam := abs (X1 - X0);
      Dy : constant Tam := -abs (Y1 - Y0);
      Sx : constant Tam := (if X0 < X1 then 1 else -1);
      Sy : constant Tam := (if Y0 < Y1 then 1 else -1);
      E  : Tam := Dx + Dy;
      H  : constant Tam := Kal / 2;
      E2 : Tam;
   begin
      loop
         for Oy in -H .. Kal - H - 1 loop
            for Ox in -H .. Kal - H - 1 loop
               Eski_Nokta (V, En, Boy, X0 + Ox, Y0 + Oy, R);
            end loop;
         end loop;
         exit when X0 = X1 and then Y0 = Y1;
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
   end Eski_Cizgi;

   type Glif7 is array (0 .. 6) of Unsigned_8;

   procedure Eski_Glif (C : Character; G : out Glif7; Var : out Boolean) is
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
   end Eski_Glif;

   function Eski_Turkce (B1, B2 : Character) return Character is
      P1 : constant Natural := Character'Pos (B1);
      P2 : constant Natural := Character'Pos (B2);
   begin
      if P1 = 16#C4# and then P2 in 16#B0# | 16#B1# then return 'I';
      elsif P1 = 16#C5# and then P2 in 16#9E# | 16#9F# then return 'S';
      elsif P1 = 16#C4# and then P2 in 16#9E# | 16#9F# then return 'G';
      elsif P1 = 16#C3# and then P2 in 16#9C# | 16#BC# then return 'U';
      elsif P1 = 16#C3# and then P2 in 16#96# | 16#B6# then return 'O';
      elsif P1 = 16#C3# and then P2 in 16#87# | 16#A7# then return 'C';
      else return ASCII.NUL;
      end if;
   end Eski_Turkce;

   function Eski_Uzunluk (B : Character) return Positive is
      Pz : constant Natural := Character'Pos (B);
   begin
      if Pz < 16#C0# then return 1;
      elsif Pz < 16#E0# then return 2;
      elsif Pz < 16#F0# then return 3;
      else return 4;
      end if;
   end Eski_Uzunluk;

   procedure Eski_Yazi (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; Metin : String; Olcek : Tam;
                        R : Renk) is
      Cx  : Tam := X;
      I   : Natural := Metin'First;
      G   : Glif7;
      Var : Boolean;
      C   : Character;
      U   : Positive;
   begin
      while I <= Metin'Last loop
         U := Eski_Uzunluk (Metin (I));
         if U = 2 and then I + 1 <= Metin'Last then
            C := Eski_Turkce (Metin (I), Metin (I + 1));
         elsif U = 1 then
            C := Metin (I);
         else
            C := ASCII.NUL;
         end if;
         Eski_Glif (C, G, Var);
         if Var then
            for Sat in G'Range loop
               for Sut in Tam range 0 .. 4 loop
                  if (G (Sat) and Shift_Right (Unsigned_8'(16#10#), Natural (Sut))) /= 0 then
                     for Oy in 0 .. Olcek - 1 loop
                        for Ox in 0 .. Olcek - 1 loop
                           Eski_Nokta (V, En, Boy, Cx + Sut * Olcek + Ox, Y + Tam (Sat) * Olcek + Oy, R);
                        end loop;
                     end loop;
                  end if;
               end loop;
            end loop;
         end if;
         Cx := Cx + 6 * Olcek;
         I := I + U;
      end loop;
   end Eski_Yazi;

   procedure Doldur (D : in out Bayt_Dizisi) is
   begin
      for B of D loop
         B := Rb.Random (Gb);
      end loop;
   end Doldur;

begin
   Rb.Reset (Gb, 20261126);
   Ri.Reset (Gi, 42);
   Ada.Numerics.Float_Random.Reset (Gf, 7);

   --  NV12: kartta kullanılan 640×360 + rastgele boyutlar, dolgulu satır adımı, rastgele başlangıç indisi
   for Tur in 1 .. 300 loop
      declare
         En   : constant Positive := (if Tur = 1 then 640 else 2 * Rastgele (1, 160));
         Boy  : constant Positive := (if Tur = 1 then 360 else Rastgele (1, 200));
         Adim : constant Positive := (if Tur = 1 then 640 else En + 2 * Rastgele (0, 16));
         Ilk  : constant Natural := Rastgele (0, 50);
         Uz   : constant Natural := Natural (P.Nv12_Uzunlugu (En, Boy, Adim)) + Rastgele (0, 9);
         N    : constant Erisim := new Bayt_Dizisi (Ilk .. Ilk + Uz - 1);
         Yeni : constant Erisim := new Bayt_Dizisi (0 .. En * Boy * 3 - 1);
         Eski : constant Erisim := new Bayt_Dizisi (5 .. 5 + En * Boy * 3 - 1);
      begin
         Doldur (N.all);
         if Tur = 2 then N.all := (others => 0); end if;      --  uç değerler
         if Tur = 3 then N.all := (others => 255); end if;
         P.Nv12_Rgb (N.all, En, Boy, Adim, Yeni.all);
         Eski_Nv12_Rgb (N.all, En, Boy, Adim, Eski.all);
         Karsilastir ("nv12" & En'Image & "x" & Boy'Image, Yeni.all, Eski.all);
      end;
   end loop;

   --  Nokta + Dolu: rastgele tuval, görüntü dışına taşan koordinatlar, saydamlık 0, 0.55, 1 ve rastgele
   for Tur in 1 .. 300 loop
      declare
         En  : constant Natural := Rastgele (0, 120);
         Boy : constant Natural := Rastgele (0, 90);
         Uz  : constant Natural := En * Boy * 3 + Rastgele (0, 6);
         A   : constant Erisim := new Bayt_Dizisi (3 .. 3 + Uz + 2);
         B   : constant Erisim := new Bayt_Dizisi (3 .. 3 + Uz + 2);
      begin
         Doldur (A.all);
         B.all := A.all;
         for K in 1 .. 40 loop
            declare
               R  : constant Renk := (Rb.Random (Gb), Rb.Random (Gb), Rb.Random (Gb));
               X1 : constant Tam := Tam (Rastgele (0, 300)) - 150;
               Y1 : constant Tam := Tam (Rastgele (0, 300)) - 150;
               X2 : constant Tam := X1 + Tam (Rastgele (0, 200)) - 20;
               Y2 : constant Tam := Y1 + Tam (Rastgele (0, 200)) - 20;
               S  : constant Float :=
                 (case K mod 4 is when 0 => 0.0, when 1 => 0.55, when 2 => 1.0,
                  when others => Ada.Numerics.Float_Random.Random (Gf));
            begin
               P.Nokta (A.all, En, Boy, X1, Y1, P.Renk (R));
               Eski_Nokta (B.all, En, Boy, X1, Y1, R);
               P.Dolu (A.all, En, Boy, X1, Y1, X2, Y2, P.Renk (R), S);
               Eski_Dolu (B.all, En, Boy, X1, Y1, X2, Y2, R, S);
            end;
         end loop;
         Karsilastir ("cizim" & En'Image & "x" & Boy'Image, A.all, B.all);
      end;
   end loop;

   --  Dolu karıştırma TAM TARAMA: tüm (V, R) çiftleri × saydamlık değerleri, tek pikselde
   declare
      Saydamliklar : constant array (1 .. 8) of Float :=
        (0.0, 1.0, 0.55, 0.5, 0.25, 0.1, 0.999_999, 1.0E-7);
      A : Bayt_Dizisi (0 .. 2);
      B : Bayt_Dizisi (0 .. 2);
      Fark : Natural := 0;
   begin
      for Tur in 1 .. 8 + 40 loop
         declare
            S : constant Float :=
              (if Tur <= 8 then Saydamliklar (Tur) else Ada.Numerics.Float_Random.Random (Gf));
         begin
            for V in Bayt loop
               for Rr in Bayt loop
                  A := (V, V, V);
                  B := A;
                  P.Dolu (A, 1, 1, 0, 0, 1, 1, P.Renk'(Rr, 0, 255), S);
                  Eski_Dolu (B, 1, 1, 0, 0, 1, 1, Renk'(Rr, 0, 255), S);
                  if A /= B then
                     Fark := Fark + 1;
                  end if;
               end loop;
            end loop;
         end;
      end loop;
      Sayac := Sayac + 1;
      if Fark > 0 then
         Hata := Hata + 1;
         Put_Line ("FARK dolu tam tarama:" & Fark'Image & " piksel");
      end if;
      Put_Line ("dolu tam tarama: 48 saydamlık × 65536 (V, R) çifti × 3 kanal, fark" & Fark'Image);
   end;

   --  Cizgi + Yazi: uçlar görüntü içinde ve dışında (±4·max kenar), kalınlık 0–4, ölçek 0–3,
   --  rastgele metin (küçük/büyük harf, rakam, işaret, glifi olmayan karakter, UTF-8 Türkçe ve 3–4 baytlı)
   declare
      Parcalar : constant array (1 .. 16) of access constant String :=
        (new String'("A"), new String'("z"), new String'("0"), new String'("9"), new String'(" "),
         new String'("%"), new String'("KİLİT"), new String'("ışık"), new String'("ŞĞÜÖÇ"),
         new String'("çğüöş"), new String'("€"), new String'("😀"), new String'("~"), new String'("#"),
         new String'("ROTA (KALMAN/YERINDE) 0.4S %32/13"), new String'("29.0 KARE/SN TIDL 27.7 MS"));
   begin
      for Tur in 1 .. 400 loop
         declare
            En  : constant Natural := Rastgele (0, 160);
            Boy : constant Natural := Rastgele (0, 120);
            Uz  : constant Natural := En * Boy * 3 + Rastgele (0, 6);
            A   : constant Erisim := new Bayt_Dizisi (11 .. 11 + Uz + 2);
            B   : constant Erisim := new Bayt_Dizisi (11 .. 11 + Uz + 2);
            S   : constant Tam := 4 * Tam (Natural'Max (En, Boy));
            function Uc_Rastgele return Tam is
              (if S = 0 then 0 else Tam (Rastgele (0, Integer (2 * S))) - S);
         begin
            Doldur (A.all);
            B.all := A.all;
            for K in 1 .. 25 loop
               declare
                  R   : constant Renk := (Rb.Random (Gb), Rb.Random (Gb), Rb.Random (Gb));
                  Ax  : constant Tam := Uc_Rastgele;
                  Ay  : constant Tam := Uc_Rastgele;
                  Bx  : constant Tam := Uc_Rastgele;
                  By  : constant Tam := Uc_Rastgele;
                  Kal : constant Tam := Tam (Rastgele (0, 4));
               begin
                  P.Cizgi (A.all, En, Boy, Ax, Ay, Bx, By, Kal, P.Renk (R));
                  Eski_Cizgi (B.all, En, Boy, Ax, Ay, Bx, By, Kal, R);
               end;
            end loop;
            for K in 1 .. 6 loop
               declare
                  R     : constant Renk := (Rb.Random (Gb), Rb.Random (Gb), Rb.Random (Gb));
                  X     : constant Tam := Tam (Rastgele (0, 400)) - 200;
                  Y     : constant Tam := Tam (Rastgele (0, 300)) - 150;
                  Olcek : constant Tam := Tam (Rastgele (0, 3));
                  Metin : constant String :=
                    Parcalar (Rastgele (1, 16)).all & Parcalar (Rastgele (1, 16)).all
                    & Parcalar (Rastgele (1, 16)).all;
               begin
                  P.Yazi (A.all, En, Boy, X, Y, Metin, Olcek, P.Renk (R));
                  Eski_Yazi (B.all, En, Boy, X, Y, Metin, Olcek, R);
                  --  yarım kalmış UTF-8 (son bayt kesik) ve 1'den başlamayan dizin
                  if Metin'Length > 1 then
                     declare
                        Kirpik : constant String (5 .. 5 + Metin'Length - 2) :=
                          Metin (Metin'First .. Metin'Last - 1);
                     begin
                        P.Yazi (A.all, En, Boy, X, Y + 9, Kirpik, Olcek, P.Renk (R));
                        Eski_Yazi (B.all, En, Boy, X, Y + 9, Kirpik, Olcek, R);
                     end;
                  end if;
               end;
            end loop;
            Karsilastir ("cizgi+yazi" & En'Image & "x" & Boy'Image, A.all, B.all);
         end;
      end loop;
   end;

   --  Yariya: tek/çift boyutlar
   for Tur in 1 .. 300 loop
      declare
         En   : constant Natural := (if Tur = 1 then 1920 else Rastgele (0, 200));
         Boy  : constant Natural := (if Tur = 1 then 1080 else Rastgele (0, 150));
         V    : constant Erisim := new Bayt_Dizisi (7 .. 7 + Natural'Max (En * Boy * 3, 1) - 1);
         Yeni : constant Erisim := new Bayt_Dizisi (0 .. Natural'Max ((En / 2) * (Boy / 2) * 3, 1) - 1);
         Eski : constant Erisim := new Bayt_Dizisi (0 .. Natural'Max ((En / 2) * (Boy / 2) * 3, 1) - 1);
      begin
         Doldur (V.all);
         Yeni.all := (others => 0);
         Eski.all := (others => 0);
         P.Yariya (V.all, En, Boy, Yeni.all);
         Eski_Yariya (V.all, En, Boy, Eski.all);
         Karsilastir ("yariya" & En'Image & "x" & Boy'Image, Yeni.all, Eski.all);
      end;
   end loop;

   Put_Line ("piksel sınaması:" & Sayac'Image & " karşılaştırma," & Hata'Image & " fark");
   if Hata > 0 then
      raise Program_Error with "kanıtlı piksel çekirdeği eski kodla aynı değil";
   end if;
end Sinama_Piksel;
