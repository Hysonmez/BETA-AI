--  Kaynak UTF-8; metin sabitlerindeki Türkçe harfler bayt bayt (UTF-8) kalsın (canli.adb ile aynı).
pragma Wide_Character_Encoding (BRACKETS);

with Ada.Calendar;
with Ada.Calendar.Formatting;
with Ada.Calendar.Time_Zones;
with Ada.Numerics;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Text_IO;
with Interfaces;
with Hud_Yazi;
with Nv12_Piksel;
with Tampon;

package body Hud is

   use Interfaces;
   use type Tampon.Bayt_Erisim;
   use type Cizim.Tam;
   package M renames Ada.Numerics.Long_Elementary_Functions;
   subtype Tam is Cizim.Tam;
   subtype Renk is Cizim.Renk;

   YESIL      : constant Renk := (40, 230, 60);
   YESIL_KOYU : constant Renk := (16, 70, 28);
   YESIL_ACIK : constant Renk := (210, 255, 215);
   SARI       : constant Renk := (255, 205, 0);
   SARI_KOYU  : constant Renk := (80, 62, 0);
   SARI_ACIK  : constant Renk := (255, 240, 190);
   TURUNCU    : constant Renk := (255, 150, 0);
   BEYAZ      : constant Renk := (235, 240, 240);
   CAMGOBEGI  : constant Renk := (80, 220, 255);
   SOLUK      : constant Renk := (150, 175, 185);
   CERCEVE    : constant Renk := (60, 120, 135);
   KOYU       : constant Renk := (6, 12, 16);
   NISANGAH   : constant Renk := (200, 230, 235);
   GRI        : constant Renk := (120, 130, 135);

   ---------------------------------------------------------------------------- sayı biçimi
   --  Ondalık virgüllü sayı (Türkçe): Virgul (3.42, 1) = "3,4".
   function Virgul (V : Long_Float; Basamak : Natural) return String is
      Carpan : constant Long_Float := 10.0 ** Basamak;
      Vv     : constant Long_Float := (if V'Valid then abs V else 0.0);
      N      : constant Long_Long_Integer :=
        Long_Long_Integer (Long_Float'Rounding (Long_Float'Min (Vv, 1.0E12) * Carpan));
      Tamsayi : constant String := Long_Long_Integer'Image (N / Long_Long_Integer (Carpan));
      Kesir   : String := Long_Long_Integer'Image (N mod Long_Long_Integer (Carpan) + Long_Long_Integer (Carpan));
      Isaret  : constant String := (if V < 0.0 and then N /= 0 then "-" else "");
   begin
      if Basamak = 0 then
         return Isaret & Tamsayi (Tamsayi'First + 1 .. Tamsayi'Last);
      end if;
      Kesir (Kesir'First + 1) := ',';   --  " 1xx" → " ,xx"
      return Isaret & Tamsayi (Tamsayi'First + 1 .. Tamsayi'Last) & Kesir (Kesir'First + 1 .. Kesir'Last);
   end Virgul;

   function Doldur (N : Natural; Uzunluk : Positive) return String is
      S : constant String := Natural'Image (N);
      G : constant String := S (S'First + 1 .. S'Last);
   begin
      return (if G'Length < Uzunluk then (1 .. Uzunluk - G'Length => '0') & G else G);
   end Doldur;

   ---------------------------------------------------------------------------- piksel
   function Gecerli (T : Cizim.Tuval) return Boolean is
     (T.Veri /= null and then T.En > 0 and then T.Boy > 0
      and then (if T.Nv12 then Nv12_Piksel.Gecerli (T.Veri.all, T.En, T.Boy)
                else Long_Long_Integer (T.Veri'Length)
                       >= Long_Long_Integer (T.En) * Long_Long_Integer (T.Boy) * 3));

   --  (X, Y) pikselini R ile A/255 oranında karıştırır.
   procedure Karistir (T : Cizim.Tuval; X, Y : Tam; R : Renk; A : Natural) with Inline is
   begin
      if X < 0 or else Y < 0 or else X >= Tam (T.En) or else Y >= Tam (T.Boy) or else A = 0 then
         return;
      end if;
      if T.Nv12 then
         Nv12_Piksel.Karistir (T.Veri.all, T.En, T.Boy, X, Y, Nv12_Piksel.Renk (R), A);
         return;
      end if;
      declare
         I : constant Natural := T.Veri'First + (Natural (Y) * T.En + Natural (X)) * 3;
      begin
         for C in 0 .. 2 loop
            declare
               Eski : constant Integer := Integer (T.Veri (I + C));
               Yeni : constant Integer := Eski + ((Integer (R (C)) - Eski) * Integer'Min (A, 255)) / 255;
            begin
               T.Veri (I + C) := Unsigned_8 (Yeni);
            end;
         end loop;
      end;
   end Karistir;

   procedure Disk (T : Cizim.Tuval; Cx, Cy, Yaricap : Long_Float; R : Renk; A : Natural := 255) is
      Ry : constant Long_Float := Long_Float'Max (Yaricap, 0.5);
      X0 : constant Tam := Cizim.Kes (Cx - Ry - 1.0);
      X1 : constant Tam := Cizim.Kes (Cx + Ry + 1.0);
      Y0 : constant Tam := Cizim.Kes (Cy - Ry - 1.0);
      Y1 : constant Tam := Cizim.Kes (Cy + Ry + 1.0);
   begin
      if X1 < 0 or else Y1 < 0 or else X0 > Tam (T.En) or else Y0 > Tam (T.Boy) then
         return;
      end if;
      for Y in Y0 .. Y1 loop
         for X in X0 .. X1 loop
            declare
               Dx : constant Long_Float := Long_Float (X) + 0.5 - Cx;
               Dy : constant Long_Float := Long_Float (Y) + 0.5 - Cy;
               D  : constant Long_Float := M.Sqrt (Dx * Dx + Dy * Dy);
               K  : constant Long_Float := Long_Float'Min (1.0, Long_Float'Max (0.0, Ry + 0.5 - D));
            begin
               if K > 0.0 then
                  Karistir (T, X, Y, R, Natural (K * Long_Float (A)));
               end if;
            end;
         end loop;
      end loop;
   end Disk;

   --  Kenar yumuşatmalı ince halka.
   procedure Halka (T : Cizim.Tuval; Cx, Cy, Yaricap, Kalinlik : Long_Float; R : Renk) is
      Dis : constant Long_Float := Yaricap + Kalinlik / 2.0;
      X0  : constant Tam := Cizim.Kes (Cx - Dis - 1.0);
      X1  : constant Tam := Cizim.Kes (Cx + Dis + 1.0);
      Y0  : constant Tam := Cizim.Kes (Cy - Dis - 1.0);
      Y1  : constant Tam := Cizim.Kes (Cy + Dis + 1.0);
   begin
      if X1 < 0 or else Y1 < 0 or else X0 > Tam (T.En) or else Y0 > Tam (T.Boy) then
         return;
      end if;
      for Y in Y0 .. Y1 loop
         for X in X0 .. X1 loop
            declare
               Dx : constant Long_Float := Long_Float (X) + 0.5 - Cx;
               Dy : constant Long_Float := Long_Float (Y) + 0.5 - Cy;
               D  : constant Long_Float := abs (M.Sqrt (Dx * Dx + Dy * Dy) - Yaricap);
               K  : constant Long_Float := Long_Float'Min (1.0, Long_Float'Max (0.0, Kalinlik / 2.0 + 0.5 - D));
            begin
               if K > 0.0 then
                  Karistir (T, X, Y, R, Natural (K * 255.0));
               end if;
            end;
         end loop;
      end loop;
   end Halka;

   function Kal (V : Long_Float) return Tam is (Tam'Max (1, Tam'Min (64, Cizim.Kes (V + 0.5))));

   procedure Kesik_Cizgi (T : Cizim.Tuval; Ax, Ay, Bx, By, Parca : Long_Float; Kl : Tam; R : Renk) is
      L : constant Long_Float := M.Sqrt ((Bx - Ax) ** 2 + (By - Ay) ** 2);
      N : constant Natural := Natural (Long_Float'Min (2000.0, Long_Float'Floor (L / Long_Float'Max (Parca, 1.0))));
      I : Natural := 0;
   begin
      while I < N loop
         declare
            T0 : constant Long_Float := Long_Float (I) / Long_Float (N);
            T1 : constant Long_Float := Long_Float (I + 1) / Long_Float (N);
         begin
            Cizim.Cizgi (T, Ax + (Bx - Ax) * T0, Ay + (By - Ay) * T0, Ax + (Bx - Ax) * T1, Ay + (By - Ay) * T1,
                         Kl, R);
         end;
         I := I + 2;
      end loop;
   end Kesik_Cizgi;

   --  Köşe parantezleri: her köşede L uzunluğunda iki kol.
   procedure Kose (T : Cizim.Tuval; X1, Y1, X2, Y2, L : Long_Float; Kl : Tam; R : Renk) is
   begin
      Cizim.Cizgi (T, X1, Y1, X1 + L, Y1, Kl, R);
      Cizim.Cizgi (T, X1, Y1, X1, Y1 + L, Kl, R);
      Cizim.Cizgi (T, X2, Y1, X2 - L, Y1, Kl, R);
      Cizim.Cizgi (T, X2, Y1, X2, Y1 + L, Kl, R);
      Cizim.Cizgi (T, X1, Y2, X1 + L, Y2, Kl, R);
      Cizim.Cizgi (T, X1, Y2, X1, Y2 - L, Kl, R);
      Cizim.Cizgi (T, X2, Y2, X2 - L, Y2, Kl, R);
      Cizim.Cizgi (T, X2, Y2, X2, Y2 - L, Kl, R);
   end Kose;

   procedure Saydam (T : Cizim.Tuval; X1, Y1, X2, Y2 : Long_Float; R : Renk; Opaklik : Float) is
   begin
      Cizim.Dolu (T, Cizim.Kes (X1), Cizim.Kes (Y1), Cizim.Kes (X2), Cizim.Kes (Y2), R, Opaklik);
   end Saydam;

   procedure Ince_Kutu (T : Cizim.Tuval; X1, Y1, X2, Y2 : Long_Float; R : Renk) is
   begin
      Cizim.Kutu (T, (X1, Y1, X2, Y2), 1, R);
   end Ince_Kutu;

   ---------------------------------------------------------------------------- yazı
   subtype Boyut is Hud_Yazi.Boyut_Indisi;

   --  İstenen piksel boyutuna en yakın gömülü boyut.
   function Boyut_Sec (Piksel : Long_Float) return Boyut is
      En_Iyi : Boyut := Boyut'First;
      Fark   : Long_Float := Long_Float'Last;
   begin
      for B in Boyut loop
         declare
            D : constant Long_Float := abs (Long_Float (Hud_Yazi.Boyutlar (B).Piksel) - Piksel);
         begin
            if D < Fark then
               Fark := D;
               En_Iyi := B;
            end if;
         end;
      end loop;
      return En_Iyi;
   end Boyut_Sec;

   function Karakter_Sayisi (Metin : String) return Natural is
      N : Natural := 0;
   begin
      for C of Metin loop
         if Character'Pos (C) < 16#80# or else Character'Pos (C) >= 16#C0# then
            N := N + 1;
         end if;
      end loop;
      return N;
   end Karakter_Sayisi;

   function Genislik (Metin : String; B : Boyut) return Long_Float is
     (Long_Float (Karakter_Sayisi (Metin) * Hud_Yazi.Boyutlar (B).Hucre_En));

   function Yukseklik (B : Boyut) return Long_Float is (Long_Float (Hud_Yazi.Boyutlar (B).Hucre_Boy));

   function Glif (Kod : Natural) return Hud_Yazi.Glif_Indisi is
      use type Hud_Yazi.Glif_Indisi;
   begin
      if Kod in 32 .. 126 then
         return Hud_Yazi.Glif_Indisi (Kod - 31);
      end if;
      for I in Hud_Yazi.Glif_Indisi'(96) .. Hud_Yazi.Glif_Indisi'Last loop
         if Hud_Yazi.Kodlar (I) = Kod then
            return I;
         end if;
      end loop;
      return Hud_Yazi.Glif_Indisi (Character'Pos ('?') - 31);
   end Glif;

   --  (X, Y): satırın sol üst köşesi.
   procedure Yazi (T : Cizim.Tuval; X, Y : Long_Float; Metin : String; B : Boyut; R : Renk;
                   Opaklik : Long_Float := 1.0)
   is
      Bk  : Hud_Yazi.Boyut_Kaydi renames Hud_Yazi.Boyutlar (B);
      Hucre : constant Natural := Bk.Hucre_En * Bk.Hucre_Boy;
      Op  : constant Natural := Natural (Long_Float'Max (0.0, Long_Float'Min (1.0, Opaklik)) * 256.0);
      Sx  : Tam := Cizim.Kes (Long_Float'Rounding (X));
      Sy  : constant Tam := Cizim.Kes (Long_Float'Rounding (Y));
      I   : Natural := Metin'First;
   begin
      if not Gecerli (T) then
         return;
      end if;
      while I <= Metin'Last loop
         declare
            B0  : constant Natural := Character'Pos (Metin (I));
            Kod : Natural;
            Uz  : Positive;
         begin
            if B0 < 16#80# then
               Kod := B0;
               Uz := 1;
            elsif B0 < 16#E0# and then I + 1 <= Metin'Last then
               Kod := (B0 mod 32) * 64 + Character'Pos (Metin (I + 1)) mod 64;
               Uz := 2;
            elsif B0 < 16#F0# and then I + 2 <= Metin'Last then
               Kod := (B0 mod 16) * 4096 + (Character'Pos (Metin (I + 1)) mod 64) * 64
                      + Character'Pos (Metin (I + 2)) mod 64;
               Uz := 3;
            else
               Kod := Character'Pos ('?');
               Uz := 1;
            end if;
            if Kod /= 32 and then Sx + Tam (Bk.Hucre_En) > 0 and then Sx < Tam (T.En) then
               declare
                  Bas : constant Natural := Bk.Baslangic + (Natural (Glif (Kod)) - 1) * Hucre;
               begin
                  for Gy in 0 .. Bk.Hucre_Boy - 1 loop
                     for Gx in 0 .. Bk.Hucre_En - 1 loop
                        declare
                           A : constant Natural := Natural (Hud_Yazi.Veri (Bas + Gy * Bk.Hucre_En + Gx));
                        begin
                           if A > 0 then
                              Karistir (T, Sx + Tam (Gx), Sy + Tam (Gy), R, A * Op / 256);
                           end if;
                        end;
                     end loop;
                  end loop;
               end;
            end if;
            Sx := Sx + Tam (Bk.Hucre_En);
            I := I + Uz;
         end;
      end loop;
   end Yazi;

   ---------------------------------------------------------------------------- ana çizim
   procedure Ciz (T : Cizim.Tuval; G : Girdi; Iz : Nokta_Dizisi; Kaynak : String) is
      W  : constant Long_Float := Long_Float (T.En);
      H  : constant Long_Float := Long_Float (T.Boy);
      S  : constant Long_Float := H / 720.0;
      function P (V : Long_Float) return Long_Float is (V * S);

      B_Logo  : constant Boyut := Boyut_Sec (22.0 * S);
      B_Rozet : constant Boyut := Boyut_Sec (18.0 * S);
      B_Orta  : constant Boyut := Boyut_Sec (15.0 * S);
      B_Kucuk : constant Boyut := Boyut_Sec (13.0 * S);

      Ust_H : constant Long_Float := Long_Float'Max (P (40.0), Yukseklik (B_Logo) + P (12.0));
      Alt_H : constant Long_Float := Long_Float'Max (P (36.0), Yukseklik (B_Orta) + P (12.0));
      Kenar : constant Long_Float := P (16.0);
      Kl1   : constant Tam := Kal (P (1.0));
      Kl2   : constant Tam := Kal (P (2.0));
      Kl3   : constant Tam := Kal (P (3.0));

      Kilitli_Mi : constant Boolean := G.Durum /= Ariyor;
      Ana_Renk   : constant Renk := (case G.Durum is
                                     when Onayli | Kilitli => YESIL,
                                     when Aday => SARI,
                                     when Ariyor => SOLUK);

      --  kameranın odak uzaklığı (piksel), açısal konum/hız için
      Odak : constant Long_Float :=
        (W / 2.0) / M.Tan (Long_Float'Max (10.0, Long_Float'Min (170.0, G.Yatay_Aci)) * Ada.Numerics.Pi / 360.0);
      function Derece (Px : Long_Float) return Long_Float is (M.Arctan (Px / Odak) * 180.0 / Ada.Numerics.Pi);

      Cx : constant Long_Float := (G.Kutu (0) + G.Kutu (2)) / 2.0;
      Cy : constant Long_Float := (G.Kutu (1) + G.Kutu (3)) / 2.0;

      -- panel ölçüleri
      Pn_Ic   : constant Long_Float := P (12.0);
      Pn_W    : constant Long_Float := 36.0 * Long_Float (Hud_Yazi.Boyutlar (B_Kucuk).Hucre_En) + 2.0 * Pn_Ic;
      Satir   : constant Long_Float := Yukseklik (B_Kucuk) + P (7.0);
      Pn_H    : constant Long_Float := Pn_Ic + Yukseklik (B_Orta) + P (10.0) + 5.0 * Satir + P (10.0)
                                       + Satir + Yukseklik (B_Kucuk) + P (8.0) + Pn_Ic;
      --  panel sol altta: drone çoğunlukla gökyüzünde (karenin üst yarısı), panel onu kapatmasın
      Pn_X    : constant Long_Float := Kenar + P (8.0);
      Pn_Y    : constant Long_Float := H - Alt_H - P (20.0) - Pn_H;
   begin
      if not Gecerli (T) then
         return;
      end if;

      ------------------------------------------------------------------ şeritler ve çerçeve köşeleri
      Saydam (T, 0.0, 0.0, W, Ust_H, KOYU, 0.62);
      Saydam (T, 0.0, H - Alt_H, W, H, KOYU, 0.62);
      declare
         L : constant Long_Float := P (28.0);
         Ax : constant Long_Float := P (12.0);
         Ay1 : constant Long_Float := Ust_H + P (12.0);
         Ay2 : constant Long_Float := H - Alt_H - P (12.0);
      begin
         Cizim.Cizgi (T, Ax, Ay1, Ax + L, Ay1, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, Ax, Ay1, Ax, Ay1 + L, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, W - Ax, Ay1, W - Ax - L, Ay1, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, W - Ax, Ay1, W - Ax, Ay1 + L, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, Ax, Ay2, Ax + L, Ay2, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, Ax, Ay2, Ax, Ay2 - L, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, W - Ax, Ay2, W - Ax - L, Ay2, Kl2, CAMGOBEGI);
         Cizim.Cizgi (T, W - Ax, Ay2, W - Ax, Ay2 - L, Kl2, CAMGOBEGI);
      end;

      ------------------------------------------------------------------ üst şerit
      declare
         Ly : constant Long_Float := (Ust_H - Yukseklik (B_Logo)) / 2.0;
         Logo : constant String := "BAYKUŞ";
         Alt_Baslik : constant String := "DRONE TESPİT · AM67A C7x";
         Rozet : constant String :=
           (case G.Durum is
              when Ariyor  => "● ARIYOR",
              when Kilitli => "● KİLİTLİ",
              when Aday    => "● KİLİTLİ · DOĞRULANIYOR",
              when Onayli  => "● KİLİTLİ · ONAYLI DRONE");
         Rw : constant Long_Float := Genislik (Rozet, B_Rozet);
         Rh : constant Long_Float := Yukseklik (B_Rozet);
         Rx : constant Long_Float := W / 2.0 - Rw / 2.0;
         Ry : constant Long_Float := (Ust_H - Rh) / 2.0;
         Saat : String (1 .. 8) := "--:--:--";
         Sag_Metin : constant String :=
           Virgul (G.Fps, 1) & " FPS   TIDL " & Virgul (G.Tidl_Ms, 1) & " ms   "
           & (if G.Sicaklik >= 0.0 then Virgul (G.Sicaklik, 0) & " °C   " else "");
      begin
         begin
            declare
               Im : constant String := Ada.Calendar.Formatting.Image
                 (Ada.Calendar.Clock, Time_Zone => Ada.Calendar.Time_Zones.UTC_Time_Offset);
            begin
               Saat := Im (Im'Last - 7 .. Im'Last);
            end;
         exception
            when others => null;
         end;
         Yazi (T, Kenar, Ly, Logo, B_Logo, CAMGOBEGI);
         Yazi (T, Kenar + Genislik (Logo, B_Logo) + P (12.0), (Ust_H - Yukseklik (B_Kucuk)) / 2.0 + P (1.0),
               Alt_Baslik, B_Kucuk, SOLUK);
         --  rozet
         case G.Durum is
            when Ariyor =>
               Saydam (T, Rx - P (12.0), Ry - P (2.0), Rx + Rw + P (12.0), Ry + Rh + P (2.0), KOYU, 0.5);
            when Aday =>
               Saydam (T, Rx - P (12.0), Ry - P (2.0), Rx + Rw + P (12.0), Ry + Rh + P (2.0), SARI_KOYU, 0.9);
            when others =>
               Saydam (T, Rx - P (12.0), Ry - P (2.0), Rx + Rw + P (12.0), Ry + Rh + P (2.0), YESIL_KOYU, 0.9);
         end case;
         Cizim.Kutu (T, (Rx - P (12.0), Ry - P (2.0), Rx + Rw + P (12.0), Ry + Rh + P (2.0)), Kl2, Ana_Renk);
         declare
            Yanik : constant Boolean := not Kilitli_Mi
              or else Long_Long_Integer (Long_Float'Floor (G.Zaman * 2.0)) mod 2 = 0;   --  kilitliyken 1 Hz yanıp söner
            Nokta_Siz : constant String := Rozet (Rozet'First + 3 .. Rozet'Last);   --  "●" 3 bayt
            Hc : constant Long_Float := Long_Float (Hud_Yazi.Boyutlar (B_Rozet).Hucre_En);
            Metin_Rengi : constant Renk := (case G.Durum is
                                              when Ariyor => SOLUK,
                                              when Aday => SARI_ACIK,
                                              when others => YESIL_ACIK);
         begin
            if Yanik then
               Yazi (T, Rx, Ry, "●", B_Rozet, Ana_Renk);
            end if;
            Yazi (T, Rx + Hc, Ry, Nokta_Siz, B_Rozet, Metin_Rengi);
         end;
         declare
            Tum : constant String := Sag_Metin & Saat;
         begin
            Yazi (T, W - Kenar - Genislik (Tum, B_Orta), (Ust_H - Yukseklik (B_Orta)) / 2.0, Tum, B_Orta, BEYAZ);
         end;
      end;

      ------------------------------------------------------------------ nişangâh
      declare
         Mx : constant Long_Float := W / 2.0;
         My : constant Long_Float := H / 2.0;
         A1 : constant Long_Float := P (10.0);
         A2 : constant Long_Float := P (34.0);
      begin
         --  koyu kenar: açık arka planda da seçilsin
         Cizim.Cizgi (T, Mx - A2 - 1.0, My, Mx - A1 + 1.0, My, Kl2 + 2, KOYU);
         Cizim.Cizgi (T, Mx + A1 - 1.0, My, Mx + A2 + 1.0, My, Kl2 + 2, KOYU);
         Cizim.Cizgi (T, Mx, My - A2 - 1.0, Mx, My - A1 + 1.0, Kl2 + 2, KOYU);
         Cizim.Cizgi (T, Mx, My + A1 - 1.0, Mx, My + A2 + 1.0, Kl2 + 2, KOYU);
         Disk (T, Mx, My, P (3.5), KOYU);
         Cizim.Cizgi (T, Mx - A2, My, Mx - A1, My, Kl2, NISANGAH);
         Cizim.Cizgi (T, Mx + A1, My, Mx + A2, My, Kl2, NISANGAH);
         Cizim.Cizgi (T, Mx, My - A2, Mx, My - A1, Kl2, NISANGAH);
         Cizim.Cizgi (T, Mx, My + A1, Mx, My + A2, Kl2, NISANGAH);
         Disk (T, Mx, My, P (2.0), NISANGAH);
         if Kilitli_Mi then
            Kesik_Cizgi (T, Mx, My, Cx, Cy, P (6.0), Kl1 + 2, KOYU);
            Kesik_Cizgi (T, Mx, My, Cx, Cy, P (6.0), Kl1, (120, 200, 220));
         end if;
      end;

      ------------------------------------------------------------------ geçmiş iz, rota, hedef işareti
      if Kilitli_Mi then
         for I in Iz'Range loop
            declare
               K : constant Long_Float :=
                 (if Iz'Length > 1 then Long_Float (I - Iz'First) / Long_Float (Iz'Length - 1) else 1.0);
               --  eski noktalar koyulaşır
               R : constant Renk := (Unsigned_8 (30.0 + (80.0 - 30.0) * K), Unsigned_8 (30.0 + (220.0 - 30.0) * K),
                                     Unsigned_8 (30.0 + (255.0 - 30.0) * K));
            begin
               Disk (T, Iz (I).X, Iz (I).Y, P (2.2), R, Natural (90.0 + 165.0 * K));
            end;
         end loop;

         declare
            Ox : Long_Float := Cx;
            Oy : Long_Float := Cy;
         begin
            for I in 1 .. G.Rota_Sayisi loop
               Cizim.Cizgi (T, Ox, Oy, G.Rota (I).X, G.Rota (I).Y, Kl2, TURUNCU);
               Ox := G.Rota (I).X;
               Oy := G.Rota (I).Y;
            end loop;
            for I in 1 .. G.Rota_Sayisi loop
               Saydam (T, G.Rota (I).X - P (3.0), G.Rota (I).Y - P (3.0), G.Rota (I).X + P (4.0),
                       G.Rota (I).Y + P (4.0), TURUNCU, 1.0);
            end loop;
            if G.Rota_Sayisi >= 1 then
               Halka (T, G.Rota (1).X, G.Rota (1).Y, P (12.0), P (1.2), TURUNCU);
            end if;
         end;

         declare
            Pad : constant Long_Float := P (8.0);
            X1  : constant Long_Float := G.Kutu (0) - Pad;
            Y1  : constant Long_Float := G.Kutu (1) - Pad;
            X2  : constant Long_Float := G.Kutu (2) + Pad;
            Y2  : constant Long_Float := G.Kutu (3) + Pad;
            L   : constant Long_Float := Long_Float'Min (P (16.0), Long_Float'Min (X2 - X1, Y2 - Y1) / 2.5);
            Ct  : constant Long_Float := P (3.0);
            Cu  : constant Long_Float := P (10.0);
            Etiket : constant String :=
              "HDF-" & Doldur (G.Hedef_No mod 100, 2) & "  "
              & (case G.Durum is
                   when Aday => "ADAY ",
                   when Onayli => "DRONE ",
                   when others => "")
              & Virgul (G.Skor, 2);
            Ew  : constant Long_Float := Genislik (Etiket, B_Orta) + P (16.0);
            Eh  : constant Long_Float := Yukseklik (B_Orta) + P (8.0);
            Ex  : Long_Float := X2 + P (26.0);
            Ey  : Long_Float := Y1 - P (16.0) - Eh;
            Bag_X, Bag_Y : Long_Float;
            Sagda : Boolean := True;
         begin
            Kose (T, X1, Y1, X2, Y2, L, Kl3, Ana_Renk);
            Cizim.Cizgi (T, Cx, Y1 - Cu, Cx, Y1 - Ct, Kl2, Ana_Renk);
            Cizim.Cizgi (T, Cx, Y2 + Ct, Cx, Y2 + Cu, Kl2, Ana_Renk);
            Cizim.Cizgi (T, X1 - Cu, Cy, X1 - Ct, Cy, Kl2, Ana_Renk);
            Cizim.Cizgi (T, X2 + Ct, Cy, X2 + Cu, Cy, Kl2, Ana_Renk);
            --  etiket: sağ üstte; panele ya da kenara çarparsa sol üste, şeride çarparsa alta
            if Ex + Ew > W - Kenar then
               Sagda := False;
            end if;
            if not Sagda then
               Ex := X1 - P (26.0) - Ew;
            end if;
            if Ey < Ust_H + P (6.0) then
               Ey := Y2 + P (16.0);
            end if;
            Bag_X := (if Sagda then Ex else Ex + Ew);
            Bag_Y := (if Ey > Y2 then Ey else Ey + Eh);
            Cizim.Cizgi (T, (if Sagda then X2 else X1), (if Ey > Y2 then Y2 else Y1), Bag_X, Bag_Y, Kl1, Ana_Renk);
            Saydam (T, Ex, Ey, Ex + Ew, Ey + Eh, (if G.Durum = Aday then SARI_KOYU else (8, 30, 14)), 0.85);
            Ince_Kutu (T, Ex, Ey, Ex + Ew, Ey + Eh, Ana_Renk);
            Yazi (T, Ex + P (8.0), Ey + P (4.0), Etiket, B_Orta,
                  (if G.Durum = Aday then SARI_ACIK else YESIL_ACIK));
         end;
      end if;

      ------------------------------------------------------------------ hedef paneli
      declare
         Y  : Long_Float := Pn_Y + Pn_Ic;
         Xs : constant Long_Float := Pn_X + Pn_Ic;
         Xe : constant Long_Float := Pn_X + Pn_W - Pn_Ic;
         Tire : constant String := "—";

         procedure Satir_Yaz (Ad, Deger : String) is
         begin
            Yazi (T, Xs, Y, Ad, B_Kucuk, SOLUK);
            Yazi (T, Xe - Genislik (Deger, B_Kucuk), Y, Deger, B_Kucuk, (if Kilitli_Mi then BEYAZ else GRI));
            Y := Y + Satir;
         end Satir_Yaz;
      begin
         Saydam (T, Pn_X, Pn_Y, Pn_X + Pn_W, Pn_Y + Pn_H, KOYU, 0.58);
         Ince_Kutu (T, Pn_X, Pn_Y, Pn_X + Pn_W, Pn_Y + Pn_H, CERCEVE);
         Yazi (T, Xs, Y, (if Kilitli_Mi then "HEDEF  HDF-" & Doldur (G.Hedef_No mod 100, 2) else "HEDEF  —"),
               B_Orta, CAMGOBEGI);
         if not Kilitli_Mi then
            Yazi (T, Xe - Genislik ("ARANIYOR", B_Kucuk), Y + P (2.0), "ARANIYOR", B_Kucuk, SOLUK);
         end if;
         Y := Y + Yukseklik (B_Orta) + P (4.0);
         Cizim.Cizgi (T, Xs, Y, Xe, Y, 1, CERCEVE);
         Y := Y + P (6.0);

         --  güven: değer + çubuk
         Yazi (T, Xs, Y, "GÜVEN", B_Kucuk, SOLUK);
         declare
            Bw : constant Long_Float := (Xe - Xs) * 0.45;
            Bx : constant Long_Float := Xe - Bw;
            By : constant Long_Float := Y + Yukseklik (B_Kucuk) * 0.2;
            Bh : constant Long_Float := Yukseklik (B_Kucuk) * 0.6;
            Sk : constant Long_Float := Long_Float'Max (0.0, Long_Float'Min (1.0, G.Skor));
            Dg : constant String := (if Kilitli_Mi then Virgul (G.Skor, 2) else Tire);
         begin
            Ince_Kutu (T, Bx, By, Xe, By + Bh, CERCEVE);
            if Kilitli_Mi then
               Saydam (T, Bx + 1.0, By + 1.0, Bx + 1.0 + (Bw - 2.0) * Sk, By + Bh, Ana_Renk, 1.0);
            end if;
            Yazi (T, Bx - P (8.0) - Genislik (Dg, B_Kucuk), Y, Dg, B_Kucuk, (if Kilitli_Mi then BEYAZ else GRI));
         end;
         Y := Y + Satir;

         if Kilitli_Mi then
            declare
               Bw : constant Long_Float := G.Kutu (2) - G.Kutu (0);
               Bh : constant Long_Float := G.Kutu (3) - G.Kutu (1);
               Az : constant Long_Float := Derece (Cx - W / 2.0);
               El : constant Long_Float := Derece (H / 2.0 - Cy);
            begin
               Satir_Yaz ("KİLİT SÜRESİ", Virgul (G.Kilit_Sn, 1) & " sn");
               Satir_Yaz ("BOYUT", Virgul (Bw, 0) & " × " & Virgul (Bh, 0) & " px");
               Satir_Yaz ("AÇISAL HIZ",
                          (if G.Hiz_Var then Virgul (Derece (G.Hiz_Px_Sn), 1) & " °/sn" else Tire));
               Satir_Yaz ("KONUM",
                          (if Az >= 0.0 then "SAĞ " else "SOL ") & Virgul (abs Az, 1) & "°  "
                          & (if El >= 0.0 then "YUKARI " else "AŞAĞI ") & Virgul (abs El, 1) & "°");
            end;
         else
            Satir_Yaz ("KİLİT SÜRESİ", Tire);
            Satir_Yaz ("BOYUT", Tire);
            Satir_Yaz ("AÇISAL HIZ", Tire);
            Satir_Yaz ("KONUM", Tire);
         end if;

         Y := Y + P (2.0);
         Cizim.Cizgi (T, Xs, Y, Xe, Y, 1, CERCEVE);
         Y := Y + P (8.0);
         Yazi (T, Xs, Y, "DOĞRULAMA", B_Kucuk, SOLUK);
         if not G.Dogrulama_Acik then
            Yazi (T, Xe - Genislik ("KAPALI", B_Kucuk), Y, "KAPALI", B_Kucuk, GRI);
         end if;
         Y := Y + Satir;
         if G.Dogrulama_Acik then
            declare
               Hc : constant Long_Float := Long_Float (Hud_Yazi.Boyutlar (B_Kucuk).Hucre_En);
               X  : Long_Float := Xs + P (4.0);
               type Katman is record
                  Ad : access constant String;
                  Gecti : Boolean;
               end record;
               A1 : aliased constant String := "GÖRÜNÜM";
               A2 : aliased constant String := "SÜREKLİLİK";
               A3 : aliased constant String := "KANAT";
               Katmanlar : constant array (1 .. 3) of Katman :=
                 ((A1'Access, G.Gorunum), (A2'Access, G.Sureklilik), (A3'Access, G.Yorunge));
            begin
               for Kt of Katmanlar loop
                  declare
                     Isaret : constant String := (if not Kilitli_Mi then "–" elsif Kt.Gecti then "✓" else "✗");
                     Metin  : constant String := Isaret & " " & Kt.Ad.all;
                     Tw     : constant Long_Float := Genislik (Metin, B_Kucuk);
                     R      : constant Renk := (if not Kilitli_Mi then GRI elsif Kt.Gecti then YESIL else SARI);
                  begin
                     Ince_Kutu (T, X - P (4.0), Y - P (3.0), X + Tw + P (4.0), Y + Yukseklik (B_Kucuk) + P (1.0), R);
                     Yazi (T, X, Y - P (1.0), Metin, B_Kucuk, R);
                     X := X + Tw + Hc + P (6.0);
                  end;
               end loop;
            end;
         end if;
      end;

      ------------------------------------------------------------------ alt şerit
      declare
         Y  : constant Long_Float := H - Alt_H + (Alt_H - Yukseklik (B_Orta)) / 2.0;
         Yk : constant Long_Float := H - Alt_H + (Alt_H - Yukseklik (B_Kucuk)) / 2.0;
         X  : Long_Float := Kenar;
         Bas : constant String := "ROTA İSABETİ  ";
         Deger : constant String :=
           "0,4 sn  " & (if G.Isabet_N > 0 then "%" & Virgul (G.Isabet, 0) else "—") & "  ";
         Taban : constant String :=
           (if G.Isabet_N > 0 then "(yerinde tahmin %" & Virgul (G.Yerinde, 0) & ", n=" & Virgul (Long_Float (G.Isabet_N), 0)
              & ")"
            else "");
         Sag : constant String :=
           "KAYNAK " & Kaynak & " " & Virgul (W, 0) & "×" & Virgul (H, 0) & "   KARE #" & Doldur (G.Kare_No, 6);
      begin
         Yazi (T, X, Y, Bas, B_Orta, SOLUK);
         X := X + Genislik (Bas, B_Orta);
         Yazi (T, X, Y, Deger, B_Orta, TURUNCU);
         X := X + Genislik (Deger, B_Orta);
         Yazi (T, X, Yk, Taban, B_Kucuk, SOLUK);
         Yazi (T, W - Kenar - Genislik (Sag, B_Kucuk), Yk, Sag, B_Kucuk, SOLUK);
      end;
   end Ciz;

   procedure Diger_Hedef (T : Cizim.Tuval; K : Cizim.Kutu4) is
      S : constant Long_Float := Long_Float (T.Boy) / 720.0;
      L : constant Long_Float := Long_Float'Min (8.0 * S, Long_Float'Min (K (2) - K (0), K (3) - K (1)) / 2.0);
   begin
      if Gecerli (T) then
         Kose (T, K (0), K (1), K (2), K (3), Long_Float'Max (L, 2.0), 1, (170, 170, 170));
      end if;
   end Diger_Hedef;

   function Sicaklik_Oku return Long_Float is
      use Ada.Text_IO;
      En_Yuksek : Long_Float := -1.0;
   begin
      for I in 0 .. 15 loop
         declare
            Yol : constant String := "/sys/class/thermal/thermal_zone" & Doldur (I, 1) & "/temp";
            F   : File_Type;
         begin
            Open (F, In_File, Yol);
            declare
               Satir : constant String := Get_Line (F);
            begin
               Close (F);
               En_Yuksek := Long_Float'Max (En_Yuksek, Long_Float (Integer'Value (Satir)) / 1000.0);
            end;
         exception
            when Name_Error =>
               exit;   --  bölgeler 0'dan ardışık
            when others =>
               if Is_Open (F) then
                  Close (F);
               end if;
         end;
      end loop;
      return En_Yuksek;
   end Sicaklik_Oku;

end Hud;
