with Interfaces; use Interfaces;

package body Nv12_Piksel is

   package P renames Drone_Spark.Piksel;

   subtype Bayt is Unsigned_8;

   function Doygun (V : Integer) return Bayt is (Bayt (Integer'Max (0, Integer'Min (255, V))));

   --  Aritmetik sağa kaydırma (>> 10): negatiflerde aşağı yuvarlar (Piksel.Nv12_Rgb ile aynı).
   function Kaydir (V : Integer) return Integer is
     (if V >= 0 then V / 1024 else -((-V + 1023) / 1024));

   --  RGB → YUV (BT.601 sınırlı aralık; çözücünün ve Nv12_Rgb'nin tersi).
   type Yuv is record
      Y, U, V : Integer;
   end record;

   function Donustur (R : Renk) return Yuv is
      Rr : constant Integer := Integer (R (0));
      Gg : constant Integer := Integer (R (1));
      Bb : constant Integer := Integer (R (2));
      function Bol (X : Integer) return Integer is (if X >= 0 then X / 256 else -((-X + 255) / 256));
   begin
      return (Y => 16 + Bol (66 * Rr + 129 * Gg + 25 * Bb + 128),
              U => 128 + Bol (-38 * Rr - 74 * Gg + 112 * Bb + 128),
              V => 128 + Bol (112 * Rr - 94 * Gg - 18 * Bb + 128));
   end Donustur;

   procedure Rgb_Yaz (Yd, U, V : Integer; Cikti : in out Bayt_Dizisi; I : Natural) with Inline is
      Yy : constant Integer := Integer'Max (Yd - 16, 0) * 1192;   --  1.164·1024
      Uu : constant Integer := U - 128;
      Vv : constant Integer := V - 128;
   begin
      Cikti (I)     := Doygun (Kaydir (Yy + 1634 * Vv + 512));
      Cikti (I + 1) := Doygun (Kaydir (Yy - 833 * Vv - 401 * Uu + 512));
      Cikti (I + 2) := Doygun (Kaydir (Yy + 2066 * Uu + 512));
   end Rgb_Yaz;

   function Icinde (En, Boy : Natural; X, Y : Tam) return Boolean is
     (X >= 0 and then Y >= 0 and then X < Tam (En) and then Y < Tam (Boy));

   function Y_Yeri (V : Bayt_Dizisi; En : Natural; X, Y : Tam) return Natural is
     (V'First + Natural (Y) * En + Natural (X));

   function Uv_Yeri (V : Bayt_Dizisi; En, Boy : Natural; X, Y : Tam) return Natural is
     (V'First + En * Boy + Natural (Y / 2) * En + Natural (X / 2) * 2);

   ---------------------------------------------------------------------------- çizim
   --  Tuval önceden sınanmış (Gecerli) çağıranlar için: dönüştürülmüş rengi yazar, görüntü dışını atlar.
   procedure Yaz_Yuv (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; C : Yuv) with Inline is
   begin
      if Icinde (En, Boy, X, Y) then
         declare
            pragma Suppress (All_Checks);   --  Icinde + Gecerli: indisler V içinde
            Iu : constant Natural := Uv_Yeri (V, En, Boy, X, Y);
         begin
            V (Y_Yeri (V, En, X, Y)) := Bayt (C.Y);
            V (Iu) := Bayt (C.U);
            V (Iu + 1) := Bayt (C.V);
         end;
      end if;
   end Yaz_Yuv;

   --  Donustur'un 0..255'e doyurulmuş hâli (Yaz_Yuv doğrudan bayt yazar).
   function Yuv_Bayt (R : Renk) return Yuv is
      C : constant Yuv := Donustur (R);
   begin
      return (Y => Integer (Doygun (C.Y)), U => Integer (Doygun (C.U)), V => Integer (Doygun (C.V)));
   end Yuv_Bayt;

   procedure Nokta (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; R : Renk) is
   begin
      if Gecerli (V, En, Boy) and then Icinde (En, Boy, X, Y) then
         declare
            C  : constant Yuv := Donustur (R);
            Iu : constant Natural := Uv_Yeri (V, En, Boy, X, Y);
         begin
            V (Y_Yeri (V, En, X, Y)) := Doygun (C.Y);
            V (Iu) := Doygun (C.U);
            V (Iu + 1) := Doygun (C.V);
         end;
      end if;
   end Nokta;

   --  Karistir yazı kenarlarında piksel başına çağrılır: son rengin YUV karşılığı saklanır (çizim tek iş
   --  parçacığında, ana döngüde).
   Son_Renk : Renk := (0, 0, 0);
   Son_Yuv  : Yuv := Yuv_Bayt ((0, 0, 0));

   procedure Karistir (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; R : Renk; A : Natural) is
      Aa : constant Integer := Integer (Natural'Min (A, 255));
      function K (Eski : Bayt; Hedef : Integer) return Bayt is
        (Bayt (Integer (Eski) + ((Hedef - Integer (Eski)) * Aa) / 255)) with Inline;
   begin
      if Aa = 0 or else not Icinde (En, Boy, X, Y) or else V'Length < Uzunluk (En, Boy) then
         return;
      end if;
      if not P."=" (R, Son_Renk) then
         Son_Renk := R;
         Son_Yuv := Yuv_Bayt (R);
      end if;
      declare
         pragma Suppress (All_Checks);   --  Icinde + uzunluk sınandı; K sonucu 0..255 (Hedef doyurulmuş)
         C  : constant Yuv := Son_Yuv;
         Iy : constant Natural := Y_Yeri (V, En, X, Y);
         Iu : constant Natural := Uv_Yeri (V, En, Boy, X, Y);
      begin
         V (Iy) := K (V (Iy), C.Y);
         V (Iu) := K (V (Iu), C.U);
         V (Iu + 1) := K (V (Iu + 1), C.V);
      end;
   end Karistir;

   procedure Dolu (V : in out Bayt_Dizisi; En, Boy : Natural; X1, Y1, X2, Y2 : Tam; R : Renk;
                   Saydamlik : Float)
   is
      Xa : constant Tam := Tam'Max (X1, 0);
      Xb : constant Tam := Tam'Min (X2, Tam (En));
      Ya : constant Tam := Tam'Max (Y1, 0);
      Yb : constant Tam := Tam'Min (Y2, Tam (Boy));
      --  Saydamlık 0..256 tam sayıya: piksel başına kayan nokta (Float'Truncation kütüphane çağrısı) yok.
      S  : constant Integer := Integer (Float'Max (0.0, Float'Min (1.0, Saydamlik)) * 256.0);
      function K (Eski : Bayt; Hedef : Integer) return Bayt is
        (Bayt (Integer (Eski) + ((Hedef - Integer (Eski)) * S) / 256)) with Inline;
   begin
      if not Gecerli (V, En, Boy) or else Xa >= Xb or else Ya >= Yb then
         return;
      end if;
      declare
         pragma Suppress (All_Checks);   --  Xa..Xb, Ya..Yb görüntü içinde; K sonucu 0..255 (Hedef doyurulmuş)
         C : constant Yuv := Yuv_Bayt (R);
      begin
         for Y in Ya .. Yb - 1 loop
            for X in Xa .. Xb - 1 loop
               declare
                  I : constant Natural := Y_Yeri (V, En, X, Y);
               begin
                  V (I) := K (V (I), C.Y);
               end;
            end loop;
         end loop;
         --  U/V: dikdörtgenin dokunduğu her 2×2 blok bir kez.
         for By in Ya / 2 .. (Yb - 1) / 2 loop
            for Bx in Xa / 2 .. (Xb - 1) / 2 loop
               declare
                  I : constant Natural := Uv_Yeri (V, En, Boy, 2 * Bx, 2 * By);
               begin
                  V (I) := K (V (I), C.U);
                  V (I + 1) := K (V (I + 1), C.V);
               end;
            end loop;
         end loop;
      end;
   end Dolu;

   procedure Cizgi (V : in out Bayt_Dizisi; En, Boy : Natural; Ax, Ay, Bx, By : Tam; Kal : Tam; R : Renk) is
      Dx : constant Tam := abs (Bx - Ax);
      Dy : constant Tam := -abs (By - Ay);
      Sx : constant Tam := (if Ax < Bx then 1 else -1);
      Sy : constant Tam := (if Ay < By then 1 else -1);
      H  : constant Tam := Kal / 2;
      X0 : Tam := Ax;
      Y0 : Tam := Ay;
      E  : Tam := Dx + Dy;
      E2 : Tam;
      Cy : constant Yuv := Yuv_Bayt (R);
   begin
      if not Gecerli (V, En, Boy) or else Kal < 0 or else Kal > 64 then
         return;
      end if;
      for Adim in 0 .. Dx - Dy loop
         for Oy in -H .. Kal - H - 1 loop
            for Ox in -H .. Kal - H - 1 loop
               Yaz_Yuv (V, En, Boy, X0 + Ox, Y0 + Oy, Cy);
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

   procedure Yazi (V : in out Bayt_Dizisi; En, Boy : Natural; X, Y : Tam; Metin : String; Olcek : Tam;
                   R : Renk)
   is
      function Turkce (B1, B2 : Character) return Character is
        (if Character'Pos (B1) = 16#C4# and then Character'Pos (B2) in 16#B0# | 16#B1# then 'I'
         elsif Character'Pos (B1) = 16#C5# and then Character'Pos (B2) in 16#9E# | 16#9F# then 'S'
         elsif Character'Pos (B1) = 16#C4# and then Character'Pos (B2) in 16#9E# | 16#9F# then 'G'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#9C# | 16#BC# then 'U'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#96# | 16#B6# then 'O'
         elsif Character'Pos (B1) = 16#C3# and then Character'Pos (B2) in 16#87# | 16#A7# then 'C'
         else ASCII.NUL);
      function Uz (B : Character) return Positive is
        (if Character'Pos (B) < 16#C0# then 1
         elsif Character'Pos (B) < 16#E0# then 2
         elsif Character'Pos (B) < 16#F0# then 3
         else 4);
      Cx  : Tam := X;
      I   : Integer := Metin'First;
      G   : P.Glif7;
      Var : Boolean;
      C   : Character;
      U   : Positive;
      Cr  : constant Yuv := Yuv_Bayt (R);
   begin
      if not Gecerli (V, En, Boy) or else Olcek < 0 or else Olcek > 64 then
         return;
      end if;
      while I <= Metin'Last loop
         U := Uz (Metin (I));
         if U = 2 and then I + 1 <= Metin'Last then
            C := Turkce (Metin (I), Metin (I + 1));
         elsif U = 1 then
            C := Metin (I);
         else
            C := ASCII.NUL;
         end if;
         P.Glif (C, G, Var);
         if Var then
            for Sat in G'Range loop
               for Sut in Tam range 0 .. 4 loop
                  if (G (Sat) and Shift_Right (Unsigned_8'(16#10#), Natural (Sut))) /= 0 then
                     for Oy in 0 .. Olcek - 1 loop
                        for Ox in 0 .. Olcek - 1 loop
                           Yaz_Yuv (V, En, Boy, Cx + Sut * Olcek + Ox, Y + Tam (Sat) * Olcek + Oy, Cr);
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

   ---------------------------------------------------------------------------- dönüşüm
   procedure Sikistir (Kaynak : Bayt_Dizisi; En, Boy, Adim : Natural; Hedef : in out Bayt_Dizisi) is
      K0 : constant Natural := Kaynak'First;
      H0 : constant Natural := Hedef'First;
   begin
      if En = 0 or else Boy = 0 or else En mod 2 /= 0 or else Boy mod 2 /= 0 or else Adim < En
        or else Kaynak'Length < Adim * Boy + Adim * (Boy / 2 - 1) + En
        or else Hedef'Length < Uzunluk (En, Boy)
      then
         raise Constraint_Error with "Nv12_Piksel.Sikistir: boyut uyumsuz";
      end if;
      if Adim = En then
         Hedef (H0 .. H0 + Uzunluk (En, Boy) - 1) := Kaynak (K0 .. K0 + Uzunluk (En, Boy) - 1);
         return;
      end if;
      for Y in 0 .. Boy - 1 loop
         Hedef (H0 + Y * En .. H0 + Y * En + En - 1) := Kaynak (K0 + Y * Adim .. K0 + Y * Adim + En - 1);
      end loop;
      for Y in 0 .. Boy / 2 - 1 loop
         Hedef (H0 + En * Boy + Y * En .. H0 + En * Boy + Y * En + En - 1) :=
           Kaynak (K0 + Adim * Boy + Y * Adim .. K0 + Adim * Boy + Y * Adim + En - 1);
      end loop;
   end Sikistir;

   procedure Yarim_Rgb (V : Bayt_Dizisi; En, Boy : Natural; Cikti : in out Bayt_Dizisi) is
      E2 : constant Natural := En / 2;
      B2 : constant Natural := Boy / 2;
   begin
      if not Gecerli (V, En, Boy) or else Cikti'Length < E2 * B2 * 3 then
         raise Constraint_Error with "Nv12_Piksel.Yarim_Rgb: boyut uyumsuz";
      end if;
      declare
         --  Boyutlar yukarıda sınandı: aşağıdaki indisler V ve Cikti içinde kalır.
         pragma Suppress (All_Checks);
         V0 : constant Natural := V'First;
         O0 : constant Natural := Cikti'First;
         Uv : constant Natural := V0 + En * Boy;
      begin
         for Y in 0 .. B2 - 1 loop
            declare
               S0 : constant Natural := V0 + 2 * Y * En;
               S1 : constant Natural := S0 + En;
               Su : constant Natural := Uv + Y * En;
               So : constant Natural := O0 + Y * E2 * 3;
            begin
               for X in 0 .. E2 - 1 loop
                  declare
                     Ya : constant Integer :=
                       (Integer (V (S0 + 2 * X)) + Integer (V (S0 + 2 * X + 1))
                        + Integer (V (S1 + 2 * X)) + Integer (V (S1 + 2 * X + 1)) + 2) / 4;
                  begin
                     Rgb_Yaz (Ya, Integer (V (Su + 2 * X)), Integer (V (Su + 2 * X + 1)), Cikti, So + 3 * X);
                  end;
               end loop;
            end;
         end loop;
      end;
   end Yarim_Rgb;

   procedure Bolge_Rgb (V : Bayt_Dizisi; En, Boy : Natural; X0, Y0, X1, Y1 : Tam; Cikti : in out Bayt_Dizisi) is
      Xa : constant Tam := Tam'Max (X0, 0);
      Xb : constant Tam := Tam'Min (X1, Tam (En));
      Ya : constant Tam := Tam'Max (Y0, 0);
      Yb : constant Tam := Tam'Min (Y1, Tam (Boy));
   begin
      if not Gecerli (V, En, Boy) or else Cikti'Length < En * Boy * 3 then
         raise Constraint_Error with "Nv12_Piksel.Bolge_Rgb: boyut uyumsuz";
      end if;
      if Xa >= Xb or else Ya >= Yb then
         return;
      end if;
      declare
         pragma Suppress (All_Checks);
         V0 : constant Natural := V'First;
         O0 : constant Natural := Cikti'First;
      begin
         for Y in Natural (Ya) .. Natural (Yb) - 1 loop
            declare
               Sy : constant Natural := V0 + Y * En;
               Su : constant Natural := V0 + En * Boy + (Y / 2) * En;
               So : constant Natural := O0 + Y * En * 3;
            begin
               for X in Natural (Xa) .. Natural (Xb) - 1 loop
                  declare
                     Xc : constant Natural := X - X mod 2;
                  begin
                     Rgb_Yaz (Integer (V (Sy + X)), Integer (V (Su + Xc)), Integer (V (Su + Xc + 1)),
                              Cikti, So + 3 * X);
                  end;
               end loop;
            end;
         end loop;
      end;
   end Bolge_Rgb;

end Nv12_Piksel;
