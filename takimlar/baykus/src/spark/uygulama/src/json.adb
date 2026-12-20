with Ada.Strings.Unbounded;   use Ada.Strings.Unbounded;
with Ada.Strings.Fixed;
with Ada.Text_IO;
with Ada.Streams.Stream_IO;
with Ada.Long_Float_Text_IO;
with Ada.Exceptions;

package body Json is

   function Sayi (V : Long_Float; Ondalik : Natural) return String is
      K : Long_Float := 1.0;
   begin
      if not V'Valid or else abs V > 1.0E15 then
         return "0.0";
      end if;
      for I in 1 .. Ondalik loop
         K := K * 10.0;
      end loop;
      declare
         R : constant Long_Float := Long_Float'Rounding (V * K) / K;
         S : String (1 .. 40);
      begin
         Ada.Long_Float_Text_IO.Put (S, R, Aft => Ondalik, Exp => 0);
         declare
            T : constant String := Ada.Strings.Fixed.Trim (S, Ada.Strings.Both);
            Son : Natural := T'Last;
         begin
            if Ada.Strings.Fixed.Index (T, ".") > 0 then
               while T (Son) = '0' and then T (Son - 1) /= '.' loop
                  Son := Son - 1;
               end loop;
            end if;
            return T (T'First .. Son);
         end;
      end;
   end Sayi;

   function Tam (V : Natural) return String is
      S : constant String := V'Image;
   begin
      return S (S'First + 1 .. S'Last);
   end Tam;

   ---------------------------------------------------------------------------- küçük JSON çözümleyici
   type Tur is (T_Nesne, T_Dizi, T_Metin, T_Sayi, T_Dogru_Yanlis, T_Bos);

   Gecersiz : exception;

   procedure Dogrula_Ve_Isaretle (Yol : String; Kademe : Integer; Gecerli : out Boolean;
                                  Neden : out String; Neden_Uzun : out Natural) is
      Metin : Unbounded_String;
      I     : Positive := 1;
      Ek_Ac : Natural := 0;      --  ek_metrikler nesnesinin '{' konumu
      Kok_Kapa : Natural := 0;   --  kök nesnenin '}' konumu
      Hata  : Unbounded_String;

      function C return Character is (if I <= Length (Metin) then Element (Metin, I) else ASCII.NUL);
      procedure Bosluk is
      begin
         while I <= Length (Metin) and then C in ' ' | ASCII.HT | ASCII.LF | ASCII.CR loop
            I := I + 1;
         end loop;
      end Bosluk;
      procedure Bekle (Ch : Character) is
      begin
         Bosluk;
         if C /= Ch then
            raise Gecersiz with "'" & Ch & "' bekleniyordu";
         end if;
         I := I + 1;
      end Bekle;

      function Metin_Oku return String is
         S : Unbounded_String;
      begin
         Bekle ('"');
         while C /= '"' loop
            if I > Length (Metin) then
               raise Gecersiz with "metin bitmedi";
            end if;
            if C = '\' then
               I := I + 1;
            end if;
            Append (S, C);
            I := I + 1;
         end loop;
         I := I + 1;
         return To_String (S);
      end Metin_Oku;

      procedure Deger (T : out Tur; Sayi_Deger : out Long_Float; Metin_Deger : out Unbounded_String;
                       Derinlik : Natural; Ust_Anahtar : String);

      procedure Nesne (Derinlik : Natural) is
         T  : Tur;
         SD : Long_Float;
         MD : Unbounded_String;
         Gorulen_Ad, Gorulen_Deger : Boolean := False;
      begin
         Bekle ('{');
         Bosluk;
         if C = '}' then
            if Derinlik = 0 then
               Kok_Kapa := I;
            end if;
            I := I + 1;
            if Derinlik = 0 then
               raise Gecersiz with "metrik_adi boş ya da metin değil";
            end if;
            return;
         end if;
         loop
            declare
               Anahtar : constant String := Metin_Oku;
            begin
               Bekle (':');
               Bosluk;
               if Derinlik = 0 and then Anahtar = "ek_metrikler" then
                  if C /= '{' then
                     raise Gecersiz with "ek_metrikler nesne değil";
                  end if;
                  Ek_Ac := I;
               end if;
               Deger (T, SD, MD, Derinlik + 1, (if Derinlik = 0 then Anahtar else "ek:" & Anahtar));
               if Derinlik = 0 then
                  if Anahtar = "metrik_adi" then
                     if T /= T_Metin or else Ada.Strings.Fixed.Trim (To_String (MD), Ada.Strings.Both) = "" then
                        raise Gecersiz with "metrik_adi boş ya da metin değil";
                     end if;
                     Gorulen_Ad := True;
                  elsif Anahtar = "metrik_degeri" then
                     if T /= T_Sayi then
                        raise Gecersiz with "metrik_degeri sonlu bir sayı değil";
                     end if;
                     Gorulen_Deger := True;
                  elsif Anahtar = "fps" or else Anahtar = "gecikme_ort_ms" or else Anahtar = "gecikme_p95_ms"
                    or else Anahtar = "ornek_sayisi"
                  then
                     if T /= T_Sayi and then T /= T_Bos then
                        raise Gecersiz with Anahtar & " sayı değil";
                     end if;
                  end if;
               end if;
            end;
            Bosluk;
            exit when C = '}';
            Bekle (',');
            Bosluk;
         end loop;
         if Derinlik = 0 then
            Kok_Kapa := I;
            if not Gorulen_Ad then
               raise Gecersiz with "metrik_adi boş ya da metin değil";
            elsif not Gorulen_Deger then
               raise Gecersiz with "metrik_degeri sonlu bir sayı değil";
            end if;
         end if;
         I := I + 1;
      end Nesne;

      procedure Deger (T : out Tur; Sayi_Deger : out Long_Float; Metin_Deger : out Unbounded_String;
                       Derinlik : Natural; Ust_Anahtar : String) is
      begin
         Bosluk;
         Sayi_Deger := 0.0;
         Metin_Deger := Null_Unbounded_String;
         case C is
            when '{' =>
               T := T_Nesne;
               if Ust_Anahtar = "ek_metrikler" then
                  --  ek_metrikler: ad → sayı
                  Bekle ('{');
                  Bosluk;
                  if C /= '}' then
                     loop
                        declare
                           Ad : constant String := Metin_Oku;
                           T2 : Tur;
                           S2 : Long_Float;
                           M2 : Unbounded_String;
                        begin
                           Bekle (':');
                           Deger (T2, S2, M2, Derinlik + 1, "ek:" & Ad);
                           if T2 /= T_Sayi then
                              raise Gecersiz with "ek_metrikler." & Ad & " sayı değil";
                           end if;
                        end;
                        Bosluk;
                        exit when C = '}';
                        Bekle (',');
                        Bosluk;
                     end loop;
                  end if;
                  I := I + 1;
               else
                  Nesne (Derinlik);
               end if;
            when '[' =>
               T := T_Dizi;
               I := I + 1;
               Bosluk;
               if C /= ']' then
                  loop
                     declare
                        T2 : Tur;
                        S2 : Long_Float;
                        M2 : Unbounded_String;
                     begin
                        Deger (T2, S2, M2, Derinlik + 1, "");
                     end;
                     Bosluk;
                     exit when C = ']';
                     Bekle (',');
                  end loop;
               end if;
               I := I + 1;
            when '"' =>
               T := T_Metin;
               Metin_Deger := To_Unbounded_String (Metin_Oku);
            when 't' | 'f' =>
               T := T_Dogru_Yanlis;
               while C in 'a' .. 'z' loop
                  I := I + 1;
               end loop;
            when 'n' =>
               T := T_Bos;
               while C in 'a' .. 'z' loop
                  I := I + 1;
               end loop;
            when '-' | '0' .. '9' =>
               T := T_Sayi;
               declare
                  Bas : constant Positive := I;
               begin
                  while C in '-' | '+' | '.' | 'e' | 'E' | '0' .. '9' loop
                     I := I + 1;
                  end loop;
                  declare
                     S : constant String := Slice (Metin, Bas, I - 1);
                  begin
                     Sayi_Deger := Long_Float'Value
                       ((if Ada.Strings.Fixed.Index (S, ".") = 0 and then Ada.Strings.Fixed.Index (S, "e") = 0
                           and then Ada.Strings.Fixed.Index (S, "E") = 0 then S & ".0" else S));
                  exception
                     when others => raise Gecersiz with "sayı okunamadı: " & S;
                  end;
               end;
            when others =>
               raise Gecersiz with "beklenmeyen karakter";
         end case;
      end Deger;
   begin
      Neden := (others => ' ');
      Neden_Uzun := 0;
      Gecerli := False;
      declare
         use Ada.Streams.Stream_IO;
         F : File_Type;
         Ch : Character;
      begin
         Open (F, In_File, Yol);
         while not End_Of_File (F) loop
            Character'Read (Stream (F), Ch);
            Append (Metin, Ch);
         end loop;
         Close (F);
      exception
         when others =>
            Hata := To_Unbounded_String (Yol & " okunamadı");
            raise Gecersiz;
      end;
      Bosluk;
      if C /= '{' then
         raise Gecersiz with "sonuç bir JSON nesnesi değil";
      end if;
      Nesne (0);
      --  ek_metrikler.kademe ekle
      declare
         Ek : constant String := """kademe"": " & Ada.Strings.Fixed.Trim (Kademe'Image, Ada.Strings.Both);
      begin
         if Ek_Ac > 0 then
            declare
               J : Positive := Ek_Ac + 1;
            begin
               while J <= Length (Metin) and then Element (Metin, J) in ' ' | ASCII.LF | ASCII.CR | ASCII.HT loop
                  J := J + 1;
               end loop;
               if Element (Metin, J) = '}' then
                  Insert (Metin, Ek_Ac + 1, Ek);
               else
                  Insert (Metin, Ek_Ac + 1, Ek & ", ");
               end if;
            end;
         else
            Insert (Metin, Kok_Kapa, ", ""ek_metrikler"": {" & Ek & "}");
         end if;
      end;
      declare
         F : Ada.Text_IO.File_Type;
      begin
         Ada.Text_IO.Create (F, Ada.Text_IO.Out_File, Yol);
         Ada.Text_IO.Put (F, To_String (Metin));
         Ada.Text_IO.Close (F);
      end;
      Gecerli := True;
   exception
      when E : Gecersiz =>
         declare
            M : constant String :=
              (if Length (Hata) > 0 then To_String (Hata)
               else Ada.Exceptions.Exception_Message (E));
         begin
            Neden_Uzun := Natural'Min (M'Length, Neden'Length);
            Neden (Neden'First .. Neden'First + Neden_Uzun - 1) := M (M'First .. M'First + Neden_Uzun - 1);
         end;
   end Dogrula_Ve_Isaretle;

end Json;
