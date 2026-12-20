with Ada.Characters.Handling; use Ada.Characters.Handling;
with Ada.Containers.Indefinite_Vectors;
with Ada.Directories;         use Ada.Directories;
with Ada.Real_Time;           use Ada.Real_Time;
with Ada.Text_IO;             use Ada.Text_IO;
with Ada.Unchecked_Deallocation;
with Drone_Spark.Cozme;
with Drone_Spark.Geometri;    use Drone_Spark.Geometri;
with Drone_Spark.On_Isleme;   use Drone_Spark.On_Isleme;
with Canli_Hat;
with Goruntu;
with Json;
with Paralel_Hazirla;
with Sigorta;
with Tampon;
with Tidl_Rt;

package body Video_Olcum is

   use type Tampon.Kayan_Erisim;
   use type Tampon.Bayt_Erisim;

   package Yol_Listesi is new Ada.Containers.Indefinite_Vectors (Positive, String);
   package Sirala is new Yol_Listesi.Generic_Sorting;

   type Tespit_Erisim is access Tespit_Dizisi;
   procedure Bosalt is new Ada.Unchecked_Deallocation (Tespit_Dizisi, Tespit_Erisim);

   IOU_ESIGI : constant := 0.5;

   function Ms (A, B : Time) return Long_Float is (Long_Float (To_Duration (B - A)) * 1000.0);

   procedure Listele (Klasor : String; Tur : File_Kind; L : out Yol_Listesi.Vector) is
      Arama : Search_Type;
      Oge   : Directory_Entry_Type;
      Suzgec : Filter_Type := [others => False];
   begin
      Suzgec (Tur) := True;
      L.Clear;
      if not Exists (Klasor) then
         return;
      end if;
      Start_Search (Arama, Klasor, "", Suzgec);
      while More_Entries (Arama) loop
         Get_Next_Entry (Arama, Oge);
         declare
            Ad : constant String := Simple_Name (Oge);
         begin
            if Ad /= "." and then Ad /= ".." and then Ad (Ad'First) /= '.'
              and then (Tur = Directory or else To_Lower (Extension (Ad)) in "jpg" | "jpeg" | "png")
            then
               L.Append (Full_Name (Oge));
            end if;
         end;
      end loop;
      End_Search (Arama);
      Sirala.Sort (L);
   end Listele;

   --  bilgi.txt: "fps N" ve "tur drone|kus"
   procedure Bilgi_Oku (Yol : String; Fps : out Long_Float; Kus : out Boolean; Gecerli : out Boolean) is
      F : File_Type;
      Tur_Var : Boolean := False;
   begin
      Fps := 0.0;
      Kus := False;
      Gecerli := False;
      if not Exists (Yol) then
         return;
      end if;
      Open (F, In_File, Yol);
      while not End_Of_File (F) loop
         declare
            L : constant String := Get_Line (F);
         begin
            if L'Length > 4 and then L (L'First .. L'First + 3) = "fps " then
               Fps := Long_Float'Value (L (L'First + 4 .. L'Last));
            elsif L'Length > 4 and then L (L'First .. L'First + 3) = "tur " then
               Kus := L (L'First + 4 .. L'Last) = "kus";
               Tur_Var := Kus or else L (L'First + 4 .. L'Last) = "drone";
            end if;
         end;
      end loop;
      Close (F);
      Gecerli := Tur_Var and then Fps > 0.0;
   exception
      when Constraint_Error | Data_Error =>
         if Is_Open (F) then
            Close (F);
         end if;
         Gecerli := False;
   end Bilgi_Oku;

   --  YOLO etiketindeki ilk 0. sınıf kutusu (piksel). Yoksa Var = False.
   procedure Etiket_Oku (Yol : String; En, Boy : Positive; K : out Kutu; Var : out Boolean) is
      F : File_Type;
   begin
      Var := False;
      K := (others => 0.0);
      if not Exists (Yol) then
         return;
      end if;
      Open (F, In_File, Yol);
      while not End_Of_File (F) and then not Var loop
         declare
            L : constant String := Get_Line (F);
            D : array (1 .. 5) of Long_Float := (others => 0.0);
            N : Natural := 0;
            I : Natural := L'First;
            J : Natural;
         begin
            while I <= L'Last and then N < 5 loop
               while I <= L'Last and then L (I) in ' ' | ASCII.HT | ASCII.CR loop
                  I := I + 1;
               end loop;
               exit when I > L'Last;
               J := I;
               while J <= L'Last and then L (J) not in ' ' | ASCII.HT | ASCII.CR loop
                  J := J + 1;
               end loop;
               N := N + 1;
               D (N) := Long_Float'Value (L (I .. J - 1));
               I := J;
            end loop;
            if N = 5 and then D (1) = 0.0 and then D (4) > 0.0 and then D (5) > 0.0 then
               declare
                  E : constant Long_Float := Long_Float (En);
                  B : constant Long_Float := Long_Float (Boy);
               begin
                  K := (X1 => (D (2) - D (4) / 2.0) * E, Y1 => (D (3) - D (5) / 2.0) * B,
                        X2 => (D (2) + D (4) / 2.0) * E, Y2 => (D (3) + D (5) / 2.0) * B);
                  Var := True;
               end;
            end if;
         end;
      end loop;
      Close (F);
   exception
      when Constraint_Error =>
         if Is_Open (F) then
            Close (F);
         end if;
         Var := False;
   end Etiket_Oku;

   procedure Olc (Kok : String; Boyut : Positive; Sure_Siniri : Duration; R : out Sonuc) is
      Basla   : constant Time := Clock;
      Klipler : Yol_Listesi.Vector;
      Aday_Siniri : constant Positive := Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) / 6;
      Giris   : Tampon.Kayan_Erisim := null;
      Giris_B : Tampon.Bayt_Erisim := null;
      Bayt_Yolu : constant Boolean := Tidl_Rt.Giris_Uint8;
      Cikis   : Tampon.Kayan_Erisim := new Kayan_Dizisi (0 .. Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) - 1);
      Ham     : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
      Tam_T   : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
      Kutular : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
      H       : Canli_Hat.Hat;
      Ilk_Kare : Boolean := True;
   begin
      R := (others => <>);
      if Bayt_Yolu then
         Giris_B := new Bayt_Dizisi (0 .. 3 * Boyut * Boyut - 1);
      else
         Giris := new Kayan_Dizisi (0 .. 3 * Boyut * Boyut - 1);
      end if;
      Listele (Kok, Directory, Klipler);
      for Klip of Klipler loop
         declare
            Fps     : Long_Float;
            Kus     : Boolean;
            Gecerli : Boolean;
            Kareler : Yol_Listesi.Vector;
            --  klip ara toplamları (klip yarıda kalırsa sonuca katılmaz)
            K       : Sonuc;
            Acc_Top : Long_Float := 0.0;
            Ilk_Gt  : Long_Float := -1.0;
            Ilk_Onay : Long_Float := -1.0;
            Yarim   : Boolean := False;
         begin
            Bilgi_Oku (Compose (Klip, "bilgi.txt"), Fps, Kus, Gecerli);
            Listele (Compose (Klip, "kareler"), Ordinary_File, Kareler);
            if not Gecerli or else Kareler.Is_Empty then
               Put_Line (Standard_Error, "video: atlandı (bilgi.txt ya da kare yok): " & Simple_Name (Klip));
            else
               Canli_Hat.Ac (H, Dogrulama => True);
               for I in 1 .. Natural (Kareler.Length) loop
                  if Sigorta.Durdurulsun then
                     raise Program_Error with "video ölçümü sinyalle durduruldu";
                  end if;
                  if To_Duration (Clock - Basla) > Sure_Siniri then
                     Yarim := True;
                     exit;
                  end if;
                  Sigorta.Dokun;
                  declare
                     T       : constant Long_Float := Long_Float (I - 1) / Fps;
                     Veri    : Goruntu.Bayt_Erisim;
                     En, Boy : Positive;
                     Oran    : Long_Float;
                     Sayi    : Natural;
                     Ks      : Canli_Hat.Kare_Sonucu;
                     Gk      : Kutu;
                     Gt      : Boolean;
                     Ortusme : Long_Float := 0.0;
                     B0, B1  : Time;
                  begin
                     Goruntu.Oku (Kareler (I), Veri, En, Boy);
                     B0 := Clock;
                     if Bayt_Yolu then
                        Paralel_Hazirla.Hazirla_U8 (Veri, En, Boy, True, Boyut, Giris_B, Oran);
                        Tidl_Rt.Calistir_U8 (Giris_B.all, Cikis.all);
                     else
                        Paralel_Hazirla.Hazirla (Veri, En, Boy, True, Boyut, Giris, Oran);
                        Tidl_Rt.Calistir (Giris.all, Cikis.all);
                     end if;
                     for V of Cikis.all loop
                        V := Float'Max (-Drone_Spark.Cozme.Cikis_Siniri, Float'Min (Drone_Spark.Cozme.Cikis_Siniri, V));
                     end loop;
                     Drone_Spark.Cozme.Coz (Cikis.all, Boyut, Float (Canli_Hat.Kip_Esik), 0.65, Oran, Ham.all, Sayi);
                     Canli_Hat.Kare (H, T, En, Boy, Ham (1 .. Sayi), Veri.all, Tam_T.all, Kutular.all, Ks);
                     B1 := Clock;
                     if Ilk_Kare then
                        Ilk_Kare := False;   --  ısınma: süreye katılmaz
                     else
                        K.Sure_Top_Ms := K.Sure_Top_Ms + Ms (B0, B1);
                        K.Sure_N := K.Sure_N + 1;
                     end if;
                     Etiket_Oku (Compose (Compose (Klip, "etiketler"), Base_Name (Kareler (I)), "txt"), En, Boy, Gk, Gt);
                     Goruntu.Serbest (Veri);
                     K.Kare := K.Kare + 1;
                     if Kus then
                        K.Kus_Kare := K.Kus_Kare + 1;
                        K.Kus_Kilit := K.Kus_Kilit + Boolean'Pos (Ks.Kilit);
                        K.Kus_Onay := K.Kus_Onay + Boolean'Pos (Ks.Onay);
                     elsif Gt then
                        if Ilk_Gt < 0.0 then
                           Ilk_Gt := T;
                        end if;
                        if Ks.Kilit and then Duzgun (Ks.Secilen.K) and then Duzgun (Gk) then
                           Ortusme := IoU (Ks.Secilen.K, Gk);
                        end if;
                        K.Gt_Kare := K.Gt_Kare + 1;
                        Acc_Top := Acc_Top + Ortusme;
                        if Ks.Kilit and then Ortusme >= IOU_ESIGI then
                           K.Takip_Isabet := K.Takip_Isabet + 1;
                           if Ks.Onay then
                              K.Onay_Isabet := K.Onay_Isabet + 1;
                              if Ilk_Onay < 0.0 then
                                 Ilk_Onay := T;
                              end if;
                           end if;
                        end if;
                     else
                        K.Bos_Kare := K.Bos_Kare + 1;
                        K.Bos_Kilit := K.Bos_Kilit + Boolean'Pos (Ks.Kilit);
                        K.Bos_Onay := K.Bos_Onay + Boolean'Pos (Ks.Onay);
                        if not Ks.Kilit then
                           Acc_Top := Acc_Top + 1.0;
                        end if;
                     end if;
                  end;
               end loop;
               if Yarim then
                  R.Tamamlandi := False;
                  Put_Line (Standard_Error, "video: süre sınırı doldu, " & Simple_Name (Klip) & " ve sonrası atlandı");
                  exit;
               end if;
               --  klip bitti: toplamlara kat
               R.Kare := R.Kare + K.Kare;
               R.Sure_Top_Ms := R.Sure_Top_Ms + K.Sure_Top_Ms;
               R.Sure_N := R.Sure_N + K.Sure_N;
               if Kus then
                  R.Kus_Klip := R.Kus_Klip + 1;
                  R.Kus_Kare := R.Kus_Kare + K.Kus_Kare;
                  R.Kus_Kilit := R.Kus_Kilit + K.Kus_Kilit;
                  R.Kus_Onay := R.Kus_Onay + K.Kus_Onay;
               else
                  R.Drone_Klip := R.Drone_Klip + 1;
                  R.Gt_Kare := R.Gt_Kare + K.Gt_Kare;
                  R.Takip_Isabet := R.Takip_Isabet + K.Takip_Isabet;
                  R.Onay_Isabet := R.Onay_Isabet + K.Onay_Isabet;
                  R.Bos_Kare := R.Bos_Kare + K.Bos_Kare;
                  R.Bos_Kilit := R.Bos_Kilit + K.Bos_Kilit;
                  R.Bos_Onay := R.Bos_Onay + K.Bos_Onay;
                  R.Antiuav_Top := R.Antiuav_Top + Acc_Top / Long_Float (K.Kare);
                  if Ilk_Onay >= 0.0 and then Ilk_Gt >= 0.0 then
                     R.Ilk_Onay_Top := R.Ilk_Onay_Top + (Ilk_Onay - Ilk_Gt);
                     R.Ilk_Onay_N := R.Ilk_Onay_N + 1;
                  end if;
               end if;
               Put_Line (Standard_Error, "video: " & Simple_Name (Klip) & (if Kus then " (kuş)" else "") & ","
                         & Json.Tam (K.Kare) & " kare"
                         & (if Kus then ", kilit" & Json.Tam (K.Kus_Kilit) & ", onay" & Json.Tam (K.Kus_Onay)
                            else ", drone görünen" & Json.Tam (K.Gt_Kare) & ", takip" & Json.Tam (K.Takip_Isabet)
                                 & ", onay" & Json.Tam (K.Onay_Isabet) & ", boş karede onay" & Json.Tam (K.Bos_Onay)));
            end if;
         end;
      end loop;
      Bosalt (Ham);
      Bosalt (Tam_T);
      Bosalt (Kutular);
      Tampon.Serbest (Cikis);
      if Giris /= null then
         Tampon.Serbest (Giris);
      end if;
      if Giris_B /= null then
         Tampon.Serbest (Giris_B);
      end if;
   end Olc;

   function Ek_Metrikler (R : Sonuc) return String is
      function Oran (A, B : Natural) return String is
        (Json.Sayi ((if B = 0 then 0.0 else Long_Float (A) / Long_Float (B)), 4));
      function Satir (Ad, Deger : String) return String is
        ("," & ASCII.LF & "    ""video_" & Ad & """: " & Deger);
      Fps : constant Long_Float :=
        (if R.Sure_N > 0 and then R.Sure_Top_Ms > 0.0 then 1000.0 * Long_Float (R.Sure_N) / R.Sure_Top_Ms else 0.0);
   begin
      if R.Drone_Klip + R.Kus_Klip = 0 then
         return "";
      end if;
      return
        (if R.Drone_Klip > 0 then
           Satir ("antiuav_dogrulugu", Json.Sayi (R.Antiuav_Top / Long_Float (R.Drone_Klip), 4))
           & Satir ("bos_karede_yanlis_onay_orani", Oran (R.Bos_Onay, R.Bos_Kare))
           & Satir ("drone_klip_sayisi", Json.Tam (R.Drone_Klip))
         else "")
        & Satir ("fps", Json.Sayi (Fps, 1))
        & (if R.Ilk_Onay_N > 0 then Satir ("ilk_onay_ort_sn", Json.Sayi (R.Ilk_Onay_Top / Long_Float (R.Ilk_Onay_N), 2))
           else "")
        & Satir ("kare_sayisi", Json.Tam (R.Kare))
        & (if R.Kus_Klip > 0 then
             Satir ("kus_klip_sayisi", Json.Tam (R.Kus_Klip))
             & Satir ("kus_yanlis_kilit_orani", Oran (R.Kus_Kilit, R.Kus_Kare))
             & Satir ("kus_yanlis_onay_orani", Oran (R.Kus_Onay, R.Kus_Kare))
           else "")
        & (if R.Drone_Klip > 0 then
             Satir ("onay_orani", Oran (R.Onay_Isabet, R.Gt_Kare))
             & Satir ("takip_orani", Oran (R.Takip_Isabet, R.Gt_Kare))
           else "")
        & Satir ("tamamlandi", (if R.Tamamlandi then "1" else "0"));
   end Ek_Metrikler;

end Video_Olcum;
