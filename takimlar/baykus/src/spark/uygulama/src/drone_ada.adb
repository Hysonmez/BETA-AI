--  drone_ada: drone tespitinin Ada/SPARK sürümü (Rust `drone` ile aynı komutlar ve çıktı biçimi).
--
--    drone_ada degerlendir --test-seti <YOLO klasörü> --artifacts <TIDL klasörü>
--                          [--sonuc sonuc.json] [--bekci-sn 120] [--esik 0.001] [--boyut 640] [--sinir N]
--                          [--video <klasör>|yok] [--video-sure 360]
--      video: varsayılan <test-seti>/video; varsa canlı kip hattı klipler üzerinde ölçülür (Video_Olcum) ve
--      sonuc.json ek_metrikler'e video_* olarak eklenir. Ana sonuç (mAP) ÖNCE yazılır: video kısmı hata verir ya
--      da süre aşılırsa geçerli sonuç yine durur.
--    drone_ada sonuc-dogrula --dosya sonuc.json --kademe N
--    drone_ada canli ...   (canli.adb)
--
--  Matematik (ön işleme, çözme+NMS, mAP, takip, rota) SPARK ile kanıtlanmış Drone_Spark paketlerinde;
--  burası yalnız dosya, hızlandırıcı ve zamanlama kabuğu.

pragma Unreserve_All_Interrupts;

with Ada.Command_Line;     use Ada.Command_Line;
with Ada.Text_IO;          use Ada.Text_IO;
with Ada.Real_Time;        use Ada.Real_Time;
with Ada.Directories;
with Ada.Exceptions;
with Ada.Containers.Vectors;
with Ada.Containers.Generic_Array_Sort;
with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Drone_Spark.Cozme;
with Drone_Spark.Geometri;
with Drone_Spark.Metrik;
with Goruntu;
with Paralel_Hazirla;
with Tampon;
with Json;
with Sigorta;
with Test_Seti;
with Tidl_Rt;
with Ikinci_Asama;
with Canli;
with Video_Olcum;
with GNAT.OS_Lib;

procedure Drone_Ada is

   Kullanim_Hatasi : exception;

   function Arg (Ad : String; Varsayilan : String := "") return String is
   begin
      for I in 2 .. Argument_Count - 1 loop
         if Argument (I) = "--" & Ad then
            return Argument (I + 1);
         end if;
      end loop;
      return Varsayilan;
   end Arg;

   function Var (Ad : String) return Boolean is (Arg (Ad) /= "");

   procedure Kullanim is
   begin
      Put_Line (Standard_Error, "kullanım:");
      Put_Line (Standard_Error, "  drone_ada degerlendir --test-seti <YOLO klasörü> --artifacts <klasör> "
                & "[--sonuc sonuc.json] [--bekci-sn 120] [--esik 0.001] [--boyut 640] [--sinir N] "
                & "[--ikinci <sınıflandırıcı klasörü>] [--ikinci-us 1.0] [--ikinci-alt 0.3] "
                & "[--video <klasör>|yok] [--video-sure 360]");
      Put_Line (Standard_Error, "  drone_ada sonuc-dogrula --dosya sonuc.json --kademe N");
      Put_Line (Standard_Error, "  drone_ada canli --artifacts <klasör> [--kaynak pocket|telefon] [--cihaz /dev/video2] "
                & "[--port 18765] [--yayin HOST:PORT] [--kare N] [--sonuc canli_ozet.json]");
   end Kullanim;

   ---------------------------------------------------------------------------- değerlendirme
   type Ms_Dizisi is array (Positive range <>) of Long_Float;
   procedure Sirala is new Ada.Containers.Generic_Array_Sort (Positive, Long_Float, Ms_Dizisi);
   package Ms_Listesi is new Ada.Containers.Vectors (Positive, Long_Float);
   package Tahmin_Listesi is new Ada.Containers.Vectors
     (Positive, Drone_Spark.Metrik.Tahmin, Drone_Spark.Metrik."=");

   function Ort (V : Ms_Listesi.Vector) return Long_Float is
      T : Long_Float := 0.0;
   begin
      if V.Is_Empty then
         return 0.0;
      end if;
      for X of V loop
         T := T + X;
      end loop;
      return T / Long_Float (V.Length);
   end Ort;

   function Yuzde_95 (V : Ms_Listesi.Vector) return Long_Float is
   begin
      if V.Is_Empty then
         return 0.0;
      end if;
      declare
         D : Ms_Dizisi (1 .. Natural (V.Length));
      begin
         for I in D'Range loop
            D (I) := V (I);
         end loop;
         Sirala (D);
         return D (1 + Natural (Long_Float'Rounding (0.95 * Long_Float (D'Length - 1))));
      end;
   end Yuzde_95;

   function Ms (A, B : Time) return Long_Float is (Long_Float (To_Duration (B - A)) * 1000.0);

   procedure Degerlendir is
      Boyut    : constant Positive := Positive'Value (Arg ("boyut", "640"));
      Esik     : constant Float := Float'Value (Arg ("esik", "0.001"));
      Sinir    : constant Natural := Natural'Value (Arg ("sinir", Natural'Image (Natural'Last)));
      Sonuc_Yolu : constant String := Arg ("sonuc", "sonuc.json");
      Bekci_Sn : constant Duration := Duration'Value (Arg ("bekci-sn", "120"));
      Goruntuler : Test_Seti.Yol_Listesi.Vector;
      Gercek     : Test_Seti.Gercek_Listesi.Vector;
      Tahminler  : Tahmin_Listesi.Vector;
      T_On, T_Cik, T_Coz, T_Top : Ms_Listesi.Vector;
      Alarm_3, Alarm_5 : Natural := 0;   --  en yüksek skoru 0,3 / 0,5 üstünde olan görüntü (yanlış alarm ölçümü)
   begin
      if not Var ("test-seti") then
         raise Kullanim_Hatasi with "--test-seti gerekli";
      elsif not Var ("artifacts") then
         raise Kullanim_Hatasi with "--artifacts gerekli (Ada sürümünde CPU yedeği yok; o iş Rust'ta)";
      end if;
      Test_Seti.Oku (Arg ("test-seti"), Goruntuler, Gercek);
      if Natural (Goruntuler.Length) > Sinir then
         Goruntuler.Set_Length (Ada.Containers.Count_Type (Sinir));
         declare
            Kalan : Test_Seti.Gercek_Listesi.Vector;
         begin
            for G of Gercek loop
               if G.Goruntu <= Sinir then
                  Kalan.Append (G);
               end if;
            end loop;
            Gercek := Kalan;
         end;
      end if;
      Put_Line (Standard_Error, Json.Tam (Natural (Goruntuler.Length)) & " görüntü, "
                & Json.Tam (Natural (Gercek.Length)) & " kutu");

      Sigorta.Bekci_Baslat (Bekci_Sn, "değerlendirme");
      Tidl_Rt.Yukle (Arg ("artifacts"), Boyut);
      Sigorta.Dokun;
      Put_Line (Standard_Error, "arka uç: TIDL (C7x/MMA), Ada");
      --  30.11.2026: --ikinci <klasör> kuş/arka plan sınıflandırıcısı (ikinci TIDL oturumu; Rust --ikinci ile aynı).
      if Var ("ikinci") then
         Ikinci_Asama.Yukle (Arg ("ikinci"), Float'Value (Arg ("ikinci-us", "1.0")),
                             Float'Value (Arg ("ikinci-alt", "0.3")));
         Sigorta.Dokun;
      end if;

      declare
         Giris  : constant Tampon.Kayan_Erisim := new Kayan_Dizisi (0 .. 3 * Boyut * Boyut - 1);
         --  uint8 girişli derlemede hazırlama baytı doğrudan yazar (30.11.2026: çevirme + 4 kat bellek trafiği yok).
         Giris_B : constant Tampon.Bayt_Erisim :=
           (if Tidl_Rt.Giris_Uint8 then new Bayt_Dizisi (0 .. 3 * Boyut * Boyut - 1) else null);
         Bayt_Yolu : constant Boolean := Tidl_Rt.Giris_Uint8;
         Cikis  : Kayan_Dizisi (0 .. Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) - 1);
         Tespit : Drone_Spark.Geometri.Tespit_Dizisi (1 .. Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) / 6);
         Sayi   : Natural;
         Oran   : Long_Float;
      begin
         for I in 1 .. Natural (Goruntuler.Length) loop
            if Sigorta.Durdurulsun then
               Tidl_Rt.Kapat;
               raise Program_Error with "sinyalle durduruldu:" & Natural'Image (I - 1) & " /"
                 & Natural'Image (Natural (Goruntuler.Length)) & " görüntü işlendi, sonuç dosyası yazılmadı";
            end if;
            Sigorta.Dokun;
            declare
               Veri    : Goruntu.Bayt_Erisim;
               En, Boy : Positive;
               B0, B1, B2, B3 : Time;
            begin
               Goruntu.Oku (Goruntuler (I), Veri, En, Boy);
               B0 := Clock;
               --  Rust gibi çok çekirdekli; her parça kanıtlı Satirlari_Hazirla, sonuç tek çekirdekliyle bit bit aynı
               if Bayt_Yolu then
                  Paralel_Hazirla.Hazirla_U8 (Veri, En, Boy, True, Boyut, Giris_B, Oran);
               else
                  Paralel_Hazirla.Hazirla (Veri, En, Boy, True, Boyut, Giris, Oran);
               end if;
               B1 := Clock;
               if Bayt_Yolu then
                  Tidl_Rt.Calistir_U8 (Giris_B.all, Cikis);
               else
                  Tidl_Rt.Calistir (Giris.all, Cikis);
               end if;
               --  Çekirdeğin kanıtlı aralığı (±1e4): gerçek logit'ler birkaç onluk, kırpma sonucu değiştirmez.
               for V of Cikis loop
                  V := Float'Max (-Drone_Spark.Cozme.Cikis_Siniri, Float'Min (Drone_Spark.Cozme.Cikis_Siniri, V));
               end loop;
               B2 := Clock;
               Drone_Spark.Cozme.Coz (Cikis, Boyut, Esik, 0.65, Oran, Tespit, Sayi);
               if Ikinci_Asama.Yuklu then
                  Ikinci_Asama.Yeniden (Veri.all, En, Boy, Tespit, Sayi);
               end if;
               B3 := Clock;
               Goruntu.Serbest (Veri);
               if I > 1 then
                  --  ilk kare ısınma: süre istatistiğine katılmaz
                  T_On.Append (Ms (B0, B1));
                  T_Cik.Append (Ms (B1, B2));
                  T_Coz.Append (Ms (B2, B3));
                  T_Top.Append (Ms (B0, B3));
               end if;
               declare
                  En_Yuksek : Long_Float := 0.0;
               begin
                  for K in 1 .. Sayi loop
                     En_Yuksek := Long_Float'Max (En_Yuksek, Tespit (K).S);
                  end loop;
                  if En_Yuksek >= 0.3 then
                     Alarm_3 := Alarm_3 + 1;
                  end if;
                  if En_Yuksek >= 0.5 then
                     Alarm_5 := Alarm_5 + 1;
                  end if;
               end;
               for K in 1 .. Sayi loop
                  declare
                     T : constant Drone_Spark.Geometri.Tespit := Tespit (K);
                  begin
                     Tahminler.Append
                       (Drone_Spark.Metrik.Tahmin'(Goruntu => I, Skor => T.S,
                         K       => Drone_Spark.Metrik.Xywh'
                           (X => T.K.X1, Y => T.K.Y1,
                            W => T.K.X2 - T.K.X1,
                            H => T.K.Y2 - T.K.Y1)));
                  end;
               end loop;
            end;
            if I mod 200 = 0 then
               Put_Line (Standard_Error, Json.Tam (I) & "/" & Json.Tam (Natural (Goruntuler.Length)) & " görüntü");
            end if;
         end loop;
      end;
      if Ikinci_Asama.Yuklu then
         Put_Line (Standard_Error, "ikinci aşama:" & Natural'Image (Ikinci_Asama.Aday_Sayisi) & " aday");
      end if;
      Put_Line (Standard_Error, "alarm:" & Natural'Image (Natural (Goruntuler.Length)) & " görüntü, skor≥0,3"
                & Natural'Image (Alarm_3) & ", skor≥0,5" & Natural'Image (Alarm_5));

      declare
         G : Drone_Spark.Metrik.Gercek_Dizisi (1 .. Natural (Gercek.Length));
         T : Drone_Spark.Metrik.Tahmin_Dizisi (1 .. Natural (Tahminler.Length));
      begin
         for I in G'Range loop
            G (I) := Gercek (I);
         end loop;
         for I in T'Range loop
            T (I) := Tahminler (I);
         end loop;
         declare
            Ap50    : constant Long_Float := Long_Float (Drone_Spark.Metrik.Ortalama_Kesinlik (G, T, 0.5));
            Gecikme : constant Long_Float := Ort (T_Top);
            --  Alan sırası Rust'taki gibi alfabetik (serde_json); sondaki satır sonu da yok. Video: "video_*" alanları.
            function Metin (Video : String) return String is
              ("{" & ASCII.LF
               & "  ""ek_metrikler"": {" & ASCII.LF
               & "    ""cikarim_ort_ms"": " & Json.Sayi (Ort (T_Cik), 2) & "," & ASCII.LF
               & "    ""cozme_nms_ort_ms"": " & Json.Sayi (Ort (T_Coz), 3) & "," & ASCII.LF
               & "    ""guven_esigi"": " & Json.Sayi (Long_Float (Esik), 4) & "," & ASCII.LF
               & "    ""on_isleme_ort_ms"": " & Json.Sayi (Ort (T_On), 2) & Video & ASCII.LF
               & "  }," & ASCII.LF
               & "  ""fps"": " & (if Gecikme > 0.0 then Json.Sayi (1000.0 / Gecikme, 1) else "0.0") & ","
               & ASCII.LF
               & "  ""gecikme_ort_ms"": " & Json.Sayi (Gecikme, 2) & "," & ASCII.LF
               & "  ""gecikme_p95_ms"": " & Json.Sayi (Yuzde_95 (T_Top), 2) & "," & ASCII.LF
               & "  ""metrik_adi"": ""mAP@0.5""," & ASCII.LF
               & "  ""metrik_degeri"": " & Json.Sayi (Ap50, 4) & "," & ASCII.LF
               & "  ""ornek_sayisi"": " & Json.Tam (Natural (Goruntuler.Length)) & ASCII.LF
               & "}");

            procedure Yaz (Yol, M : String) is
               F : File_Type;
            begin
               Create (F, Out_File, Yol);
               Put (F, M);
               Close (F);
            end Yaz;

            Video_Kok : constant String :=
              Arg ("video", Ada.Directories.Compose (Arg ("test-seti"), "video"));
         begin
            declare
               Klasor : constant String := Ada.Directories.Containing_Directory (Ada.Directories.Full_Name (Sonuc_Yolu));
            begin
               if not Ada.Directories.Exists (Klasor) then
                  Ada.Directories.Create_Path (Klasor);
               end if;
            end;
            Yaz (Sonuc_Yolu, Metin (""));

            --  video ölçümü (ana sonuç yazıldıktan sonra)
            if Video_Kok /= "yok" and then Ada.Directories.Exists (Video_Kok) then
               begin
                  declare
                     R    : Video_Olcum.Sonuc;
                  begin
                     Put_Line (Standard_Error, "video ölçümü: " & Video_Kok);
                     Video_Olcum.Olc (Video_Kok, Boyut, Duration'Value (Arg ("video-sure", "360")), R);
                     declare
                        Ek_M  : constant String := Video_Olcum.Ek_Metrikler (R);
                        Gecici : constant String := Sonuc_Yolu & ".video";
                        Tamam : Boolean;
                     begin
                        if Ek_M /= "" then
                           Yaz (Gecici, Metin (Ek_M));
                           --  rename(2): sonuç dosyası hiçbir an yarım kalmaz
                           GNAT.OS_Lib.Rename_File (Gecici, Sonuc_Yolu, Tamam);
                           if not Tamam then
                              Put_Line (Standard_Error, "UYARI: video sonucu yazılamadı (ana sonuç duruyor)");
                           end if;
                        end if;
                     end;
                  end;
               exception
                  when E : others =>
                     Put_Line (Standard_Error, "UYARI: video ölçümü yarıda kaldı (ana sonuç duruyor): "
                               & Ada.Exceptions.Exception_Message (E));
               end;
            end if;
            Tidl_Rt.Kapat;
            declare
               F : File_Type;
            begin
               Open (F, In_File, Sonuc_Yolu);
               while not End_Of_File (F) loop
                  Put_Line (Get_Line (F));
               end loop;
               Close (F);
            end;
         end;
      end;
   end Degerlendir;

   procedure Sonuc_Dogrula is
      Gecerli : Boolean;
      Neden   : String (1 .. 300);
      Uzun    : Natural;
   begin
      if not Var ("dosya") then
         raise Kullanim_Hatasi with "--dosya gerekli";
      end if;
      Json.Dogrula_Ve_Isaretle (Arg ("dosya"), Integer'Value (Arg ("kademe", "0")), Gecerli, Neden, Uzun);
      if Gecerli then
         Put_Line ("geçerli (kademe " & Arg ("kademe", "0") & " işlendi)");
      else
         Put_Line (Standard_Error, "GEÇERSİZ: " & Neden (1 .. Uzun));
         Set_Exit_Status (1);
      end if;
   end Sonuc_Dogrula;

begin
   Sigorta.Sinyalleri_Yakala;
   if Argument_Count < 1 then
      Kullanim;
      Set_Exit_Status (2);
      return;
   end if;
   declare
      Komut : constant String := Argument (1);
   begin
      if Komut = "degerlendir" then
         Degerlendir;
      elsif Komut = "sonuc-dogrula" then
         Sonuc_Dogrula;
      elsif Komut = "canli" then
         Canli.Calistir;
      else
         Kullanim;
         Set_Exit_Status (2);
      end if;
   end;
   Sigorta.Bekci_Durdur;
exception
   when E : Kullanim_Hatasi =>
      Sigorta.Bekci_Durdur;
      Put_Line (Standard_Error, "hata: " & Ada.Exceptions.Exception_Message (E));
      Kullanim;
      Set_Exit_Status (2);
   when E : others =>
      if Tidl_Rt.Yuklu then
         Tidl_Rt.Kapat;
      end if;
      Sigorta.Bekci_Durdur;
      Put_Line (Standard_Error, "hata: " & Ada.Exceptions.Exception_Message (E));
      Set_Exit_Status (1);
end Drone_Ada;
