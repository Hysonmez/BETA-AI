--  Kaynak UTF-8; metin sabitlerindeki Türkçe harfler bayt bayt (UTF-8 olarak) çıksın diye: -gnatW8 altında
--  Latin-1 dışı harfler derlenmez, Latin-1 içindekiler tek bayta (UTF-8 olmayan) dönerdi.
pragma Wide_Character_Encoding (BRACKETS);

with Ada.Command_Line;
with Ada.Containers.Doubly_Linked_Lists;
with Ada.Containers.Vectors;
with Ada.Exceptions;
with Ada.Numerics.Long_Elementary_Functions;
with Ada.Real_Time;                 use Ada.Real_Time;
with Ada.Streams.Stream_IO;
with Ada.Strings.Unbounded;         use Ada.Strings.Unbounded;
with Ada.Text_IO;                   use Ada.Text_IO;
with Ada.Unchecked_Deallocation;
with GNAT.OS_Lib;
with Drone_Spark.Cozme;
with Drone_Spark.Geometri;          use Drone_Spark.Geometri;
with Drone_Spark.Izci;
with Drone_Spark.On_Isleme;         use Drone_Spark.On_Isleme;
with Canli_Hat;
with Cizim;
with Gst;
with Hud;
with Ikinci_Asama;
with Nv12_Piksel;
with Json;
with Paralel_Hazirla;
with Sigorta;
with Tampon;
with Tidl_Rt;
with Tjpeg;

package body Canli is

   Ayar_Hatasi : exception;

   --  Rota tahmin ufukları (sn) ve isabet ölçümünde tahminin geç kalma payı (rota_olcer.py ile aynı).
   type Ufuk_Indisi is range 1 .. 4;
   UFUK_SURELERI   : constant array (Ufuk_Indisi) of Long_Float := (0.4, 0.8, 1.0, 1.5);
   GEC_KALMA : constant := 0.1;
   --  HUD'da çizilen rota noktaları (sn)
   HUD_UFUKLARI : constant array (1 .. 2) of Long_Float := (0.4, 0.8);
   --  Kıpırdamazlık, yasak bölge, takip kipi ve doğrulama katmanları: Canli_Hat (video değerlendirmesiyle ortak).
   --  Ölçü listeleri sınırlı (Rust: Orneklem): saatlerce süren canlı kipte sınırsız büyüyordu. Süre özetleri
   --  ve rota ortancası son PENCERE örnekten; rota isabet oranı ve n tüm çalışmanın.
   PENCERE   : constant := 9000;   --  ~5 dk @ 30 kare/sn
   --  takip.rs: NMS eşiği.
   NMS       : constant := 0.65;

   YESIL   : constant Cizim.Renk := (40, 230, 60);
   TURUNCU : constant Cizim.Renk := (255, 150, 0);
   GRI     : constant Cizim.Renk := (170, 170, 170);
   KIRMIZI : constant Cizim.Renk := (255, 40, 40);
   SARI    : constant Cizim.Renk := (255, 220, 0);
   BEYAZ   : constant Cizim.Renk := (255, 255, 255);
   SIYAH   : constant Cizim.Renk := (0, 0, 0);

   --  Rgb24 (08.12.2026): renk dönüşümü boru hattında (ör. tiovxcolorconvert, C7x) yapılmış hazır RGB kare.
   type Bicim_Turu is (Jpeg, Nv12, Rgb24);

   function Ms (A, B : Time) return Long_Float is (Long_Float (To_Duration (B - A)) * 1000.0);

   ---------------------------------------------------------------------------- seçenekler
   --  Rust ayar_oku gibi: 2. argümandan sonra "--ad değer" çiftleri; aynı ad iki kez verilirse sonuncusu.
   procedure Argumanlari_Denetle is
      use Ada.Command_Line;
      I : Positive := 2;
   begin
      while I <= Argument_Count loop
         declare
            A : constant String := Argument (I);
         begin
            if A'Length < 2 or else A (A'First .. A'First + 1) /= "--" then
               raise Ayar_Hatasi with "beklenmeyen argüman: " & A;
            elsif I + 1 > Argument_Count then
               raise Ayar_Hatasi with A & " için değer yok";
            end if;
         end;
         I := I + 2;
      end loop;
   end Argumanlari_Denetle;

   function Arg (Ad : String; Varsayilan : String := "") return String is
      use Ada.Command_Line;
      I : Positive := 2;
      Son : Natural := 0;
   begin
      while I + 1 <= Argument_Count loop
         if Argument (I) = "--" & Ad then
            Son := I + 1;
         end if;
         I := I + 2;
      end loop;
      return (if Son = 0 then Varsayilan else Argument (Son));
   end Arg;

   function Var (Ad : String) return Boolean is
      use Ada.Command_Line;
      I : Positive := 2;
   begin
      while I + 1 <= Argument_Count loop
         if Argument (I) = "--" & Ad then
            return True;
         end if;
         I := I + 2;
      end loop;
      return False;
   end Var;

   function Sayi_Oku (Ad : String; Varsayilan : Natural) return Natural is
   begin
      if not Var (Ad) then
         return Varsayilan;
      end if;
      return Natural'Value (Arg (Ad));
   exception
      when Constraint_Error =>
         raise Ayar_Hatasi with "--" & Ad & " negatif olmayan tam sayı olmalı: " & Arg (Ad);
   end Sayi_Oku;

   ---------------------------------------------------------------------------- metin biçimleri
   --  Rust "{:G.P}" karşılığı: P ondalık (eşitlikte çifte yuvarlama), G genişliğe soldan boşlukla.
   function Ondalik (V : Long_Float; P : Natural; G : Natural := 0) return String is
      function Doldur (S : String) return String is
        ((if S'Length < G then (1 .. G - S'Length => ' ') else "") & S);
   begin
      if not V'Valid then
         return Doldur ("NaN");
      elsif abs V >= 1.0E15 then
         return Doldur (Long_Float'Image (V));
      end if;
      declare
         K : Long_Long_Integer := 1;
      begin
         for I in 1 .. P loop
            K := K * 10;
         end loop;
         declare
            N     : constant Long_Long_Integer :=
              Long_Long_Integer (Long_Float'Unbiased_Rounding (abs V * Long_Float (K)));
            Tam_K : constant String := Long_Long_Integer'Image (N / K);
            Kesir : constant String := Long_Long_Integer'Image (K + N mod K);   --  " 1xx": baştaki sıfırlar
            Isaret : constant String := (if V < 0.0 then "-" else "");
         begin
            if P = 0 then
               return Doldur (Isaret & Tam_K (Tam_K'First + 1 .. Tam_K'Last));
            else
               return Doldur (Isaret & Tam_K (Tam_K'First + 1 .. Tam_K'Last) & "."
                              & Kesir (Kesir'First + 2 .. Kesir'Last));
            end if;
         end;
      end;
   end Ondalik;

   function Tam (N : Natural) return String renames Json.Tam;

   --  JSON metni (tırnaklı, kaçışlı). serde_json gibi ASCII dışı baytlar olduğu gibi kalır.
   function Metin (S : String) return String is
      R : Unbounded_String := To_Unbounded_String ("""");
   begin
      for C of S loop
         case C is
            when '"' => Append (R, "\""");
            when '\' => Append (R, "\\");
            when ASCII.LF => Append (R, "\n");
            when ASCII.CR => Append (R, "\r");
            when ASCII.HT => Append (R, "\t");
            when ASCII.NUL .. ASCII.BS | ASCII.VT | ASCII.FF | ASCII.SO .. ASCII.US =>
               declare
                  Onaltilik : constant String := "0123456789abcdef";
                  P : constant Natural := Character'Pos (C);
               begin
                  Append (R, "\u00" & Onaltilik (P / 16 + 1) & Onaltilik (P mod 16 + 1));
               end;
            when others => Append (R, C);
         end case;
      end loop;
      Append (R, """");
      return To_String (R);
   end Metin;

   --  serde_json::to_string_pretty biçiminde nesne (2 boşluk girinti; serde_json Map anahtar sırasına göre
   --  sıralı yazar, çağıran alanları sıralı verir). G: nesnenin açıldığı satırın girintisi.
   type Alan is record
      Anahtar, Deger : Unbounded_String;
   end record;
   type Alan_Dizisi is array (Positive range <>) of Alan;

   function A (Anahtar, Deger : String) return Alan is
     ((To_Unbounded_String (Anahtar), To_Unbounded_String (Deger)));

   function Nesne (Alanlar : Alan_Dizisi; G : Natural) return String is
      R : Unbounded_String;
      Ic : constant String := (1 .. G + 2 => ' ');
   begin
      if Alanlar'Length = 0 then
         return "{}";
      end if;
      Append (R, "{" & ASCII.LF);
      for I in Alanlar'Range loop
         Append (R, Ic & Metin (To_String (Alanlar (I).Anahtar)) & ": " & To_String (Alanlar (I).Deger));
         if I < Alanlar'Last then
            Append (R, ",");
         end if;
         Append (R, ASCII.LF);
      end loop;
      Append (R, (1 .. G => ' ') & "}");
      return To_String (R);
   end Nesne;

   ---------------------------------------------------------------------------- ölçüler
   package Kayan_Listesi is new Ada.Containers.Vectors (Positive, Long_Float);
   package Kayan_Siralama is new Kayan_Listesi.Generic_Sorting;

   function Sirali (V : Kayan_Listesi.Vector) return Kayan_Listesi.Vector is
      S : Kayan_Listesi.Vector := V;
   begin
      Kayan_Siralama.Sort (S);
      return S;
   end Sirali;

   procedure Sinirli_Ekle (V : in out Kayan_Listesi.Vector; X : Long_Float) is
   begin
      if Natural (V.Length) >= PENCERE then
         V.Delete_First;
      end if;
      V.Append (X);
   end Sinirli_Ekle;

   type Olcu is record
      Hata   : Kayan_Listesi.Vector;   --  son PENCERE hata
      Sayi   : Natural := 0;           --  toplam ölçü
      Isabet : Natural := 0;
   end record;

   procedure Ekle (O : in out Olcu; Dx, Dy, W, H : Long_Float) is
   begin
      Sinirli_Ekle (O.Hata, Ada.Numerics.Long_Elementary_Functions.Sqrt (Dx * Dx + Dy * Dy));
      O.Sayi := O.Sayi + 1;
      if abs Dx <= W / 2.0 and then abs Dy <= H / 2.0 then
         O.Isabet := O.Isabet + 1;
      end if;
   end Ekle;

   function Olcu_Json (O : Olcu; G : Natural) return String is
      N : constant Natural := O.Sayi;
      W : constant Natural := Natural (O.Hata.Length);
   begin
      if N = 0 then
         return Nesne ((A ("isabet", "0.0"), A ("n", "0"), A ("ortanca_hata_px", "0.0")), G);
      end if;
      declare
         S : constant Kayan_Listesi.Vector := Sirali (O.Hata);
      begin
         return Nesne ((A ("isabet", Json.Sayi (Long_Float (O.Isabet) / Long_Float (N), 3)),
                        A ("n", Tam (N)),
                        A ("ortanca_hata_px", Json.Sayi (S (W / 2 + 1), 1))), G);
      end;
   end Olcu_Json;

   function Yuzde (O : Olcu) return Long_Float is
     (if O.Sayi = 0 then 0.0 else 100.0 * Long_Float (O.Isabet) / Long_Float (O.Sayi));

   --  Bir ufuk için bekleyen tahminler ve ölçüler: Kalman (sabit hız) ve "yerinde kalır" (taban çizgisi).
   type Bekleyen is record
      Vade   : Long_Float;
      Kx, Ky : Long_Float;   --  Kalman tahmini
      Yx, Yy : Long_Float;   --  tahmin anındaki konum (yerinde kalır)
   end record;
   package Bekleyen_Listesi is new Ada.Containers.Doubly_Linked_Lists (Bekleyen);

   type Ufuk is record
      Sn       : Long_Float := 0.0;
      Bekleyen : Bekleyen_Listesi.List;
      Kalman   : Olcu;
      Yerinde  : Olcu;
   end record;

   function Sure_Ozeti (V : Kayan_Listesi.Vector; G : Natural) return String is
   begin
      if V.Is_Empty then
         return "null";
      end if;
      declare
         S   : constant Kayan_Listesi.Vector := Sirali (V);
         N   : constant Positive := Natural (S.Length);
         Top : Long_Float := 0.0;
         P95 : constant Natural := Natural'Min (Natural (Long_Float'Truncation (Long_Float (N) * 0.95)), N - 1);
      begin
         for X of S loop
            Top := Top + X;
         end loop;
         return Nesne ((A ("ort_ms", Json.Sayi (Top / Long_Float (N), 2)),
                        A ("p95_ms", Json.Sayi (S (P95 + 1), 2))), G);
      end;
   end Sure_Ozeti;

   --  Son (en çok) 30 değerin ortalaması.
   function Son_30_Ort (V : Kayan_Listesi.Vector) return Long_Float is
      N   : constant Natural := Natural'Min (30, Natural (V.Length));
      Top : Long_Float := 0.0;
   begin
      if N = 0 then
         return 0.0;
      end if;
      for I in Natural (V.Length) - N + 1 .. Natural (V.Length) loop
         Top := Top + V (I);
      end loop;
      return Top / Long_Float (N);
   end Son_30_Ort;

   ---------------------------------------------------------------------------- tespit yardımcıları
   function Merkez_X (D : Tespit) return Long_Float is ((D.K.X1 + D.K.X2) / 2.0);
   function Merkez_Y (D : Tespit) return Long_Float is ((D.K.Y1 + D.K.Y2) / 2.0);
   function Genislik (D : Tespit) return Long_Float is (D.K.X2 - D.K.X1);
   function Yukseklik (D : Tespit) return Long_Float is (D.K.Y2 - D.K.Y1);
   function Dort (K : Kutu) return Cizim.Kutu4 is ((K.X1, K.Y1, K.X2, K.Y2));

   type Tespit_Erisim is access Tespit_Dizisi;
   procedure Bosalt is new Ada.Unchecked_Deallocation (Tespit_Dizisi, Tespit_Erisim);

   Kip_Esik : constant Long_Float := Canli_Hat.Kip_Esik;

   ---------------------------------------------------------------------------- kamera → ana döngü
   --  Kamera görevinin ana döngüye verdiği hazır kare.
   type Hazir is record
      T            : Long_Float := 0.0;
      Yakalama     : Time;
      Rgb          : Tampon.Bayt_Erisim;
      En, Boy      : Natural := 0;
      Chw          : Tampon.Kayan_Erisim;
      Chw8         : Tampon.Bayt_Erisim;   --  uint8 girişli derlemede bayt giriş (Chw yerine)
      Oran         : Long_Float := 1.0;
      Sure_Cek     : Long_Float := 0.0;
      Sure_Coz     : Long_Float := 0.0;
      Sure_Hazirla : Long_Float := 0.0;
   end record;
   type Hazir_Erisim is access Hazir;
   procedure Bosalt is new Ada.Unchecked_Deallocation (Hazir, Hazir_Erisim);

   procedure Serbest (H : in out Hazir_Erisim) is
   begin
      if H /= null then
         Tampon.Serbest (H.Rgb);
         Tampon.Serbest (H.Chw);
         Tampon.Serbest (H.Chw8);
         Bosalt (H);
      end if;
   end Serbest;

   --  Tek kare kapasiteli "en taze kare" yuvası: yazan eskisini ezer, okuyan bekler.
   protected type Yuva_Turu is
      procedure Koy (H : Hazir_Erisim; Eski : out Hazir_Erisim);
      procedure Bitir;
      entry Al (H : out Hazir_Erisim);
      function Ezilen return Natural;
      function Bitti_Mi return Boolean;
   private
      Kare          : Hazir_Erisim;
      Ezilen_Sayisi : Natural := 0;
      Bitti         : Boolean := False;
   end Yuva_Turu;

   protected body Yuva_Turu is
      procedure Koy (H : Hazir_Erisim; Eski : out Hazir_Erisim) is
      begin
         Eski := Kare;
         if Kare /= null then
            Ezilen_Sayisi := Ezilen_Sayisi + 1;
         end if;
         Kare := H;
      end Koy;

      procedure Bitir is
      begin
         Bitti := True;
      end Bitir;

      entry Al (H : out Hazir_Erisim) when Kare /= null or else Bitti is
      begin
         H := Kare;
         Kare := null;
      end Al;

      function Ezilen return Natural is (Ezilen_Sayisi);
      function Bitti_Mi return Boolean is (Bitti);
   end Yuva_Turu;

   ---------------------------------------------------------------------------- ana yordam
   procedure Calistir is
      Boyut       : Kenar;
      Kare_Siniri : Natural;
      Bicim       : Bicim_Turu;
      Tanim       : Unbounded_String;
      Kaynak_Adi  : Unbounded_String;
      Yayin       : Unbounded_String;
      Bit_Hizi    : Natural;
      Donanim_Renk : Boolean := False;   --  --donanim-renk: yayında RGB→NV12 C7x'te (tiovxcolorconvert)
      --  --nv12-hud 1 (08.12.2026, yalnız --bicim nv12): görüntü RGB'ye çevrilmez. Model yarım çözünürlüklü RGB
      --  alır, sınıflandırıcıya yalnız kutu çevresi çevrilir, HUD doğrudan NV12'ye çizilir, yayına NV12 gider.
      Nv12_Hud : Boolean := False;
      Sinif_Rgb : Tampon.Bayt_Erisim;   --  NV12 kipte sınıflandırıcı kırpması için seçmeli RGB tuval
      Sonuc_Yolu  : Unbounded_String;
      --  --kare-gunlugu: kare başına CSV (saha ölçümü için: araclar/saha_olcum.py)
      Gunluk      : Ada.Text_IO.File_Type;
      Gunluk_Acik : Boolean := False;

      Giris_Hat : Gst.Boru_Hatti;
      Cikis_Hat : Gst.Boru_Hatti;
      Cozucu    : Tjpeg.Cozucu;
      Tamam     : Boolean;

      Basla    : constant Time := Clock;
      Ufuklar  : array (Ufuk_Indisi) of Ufuk;
      S_Cek, S_Coz, S_Haz, S_Cik, S_Takip, S_Ciz, S_Yay, S_Uc : Kayan_Listesi.Vector;
      Olculen_Sayi : Natural := 0;   --  S_Uc sınırlı; ölçülen kare sayısı ayrıca
      Islenen, Kilitli, Kilit_Sayisi, Tespitli : Natural := 0;
      Onceki_Kilit : Boolean := False;

      --  Doğrulama katmanları (Drone_Spark.Dogrulama): kilitli hedef görünüm + süreklilik + yörünge kapılarından
      --  geçince "onaylı drone". --ikinci verilmezse katman 2 kapalıdır (p = 1).
      Dogrulama_Acik : Boolean := True;
      Hd             : Canli_Hat.Hat;
      Onayli, Ret_Gorunum, Ret_Sureklilik, Ret_Yorunge : Natural := 0;
      S_Sinif        : Kayan_Listesi.Vector;

      package Zaman_Listesi is new Ada.Containers.Doubly_Linked_Lists (Long_Float);
      Fps_Pencere : Zaman_Listesi.List;

      Ilk_T_Var : Boolean := False;
      Ilk_T     : Long_Float := 0.0;
      Son_T     : Long_Float := 0.0;

      Yuva : Yuva_Turu;

      --  HUD (--hud var|yok): kilitli hedefin geçmiş izi, kilit başlangıcı, kart sıcaklığı
      Hud_Acik        : Boolean := True;
      Hud_Kaynak      : Unbounded_String;   --  alt şeritteki kaynak adı (--kaynak-adi)
      Yatay_Aci       : Long_Float := 69.0;
      Sicaklik        : Long_Float := -1.0;
      Kilit_Baslangic : Long_Float := 0.0;
      package Iz_Listesi is new Ada.Containers.Doubly_Linked_Lists (Hud.Nokta, Hud."=");
      Iz_Zaman        : Zaman_Listesi.List;
      Iz              : Iz_Listesi.List;

      procedure Bitir_Ve_Cik (Kod : Integer) is
      begin
         Flush (Standard_Output);
         Flush (Standard_Error);
         GNAT.OS_Lib.OS_Exit (Kod);
      end Bitir_Ve_Cik;

   begin
      Argumanlari_Denetle;
      if not Var ("artifacts") then
         raise Ayar_Hatasi with "--artifacts gerekli (Ada sürümünde CPU yedeği yok)";
      end if;
      declare
         B : constant Natural := Sayi_Oku ("boyut", 640);
      begin
         if B not in Kenar then
            raise Ayar_Hatasi with "--boyut 1 .. 8192 olmalı";
         end if;
         Boyut := B;
      end;
      Kare_Siniri := Sayi_Oku ("kare", 0);
      declare
         Kaynak : constant String := Arg ("kaynak", "pocket");
      begin
         if Var ("boru") then
            declare
               Bc : constant String := Arg ("bicim", "jpeg");
            begin
               if Bc = "jpeg" then
                  Bicim := Jpeg;
               elsif Bc = "nv12" then
                  Bicim := Nv12;
               elsif Bc = "rgb" then
                  Bicim := Rgb24;
               else
                  raise Ayar_Hatasi with "bilinmeyen --bicim " & Bc & " (jpeg, nv12, rgb)";
               end if;
            end;
            Tanim := To_Unbounded_String (Arg ("boru"));
            Kaynak_Adi := To_Unbounded_String ("boru");
         elsif Kaynak = "pocket" then
            Tanim := To_Unbounded_String
              ("v4l2src device=" & Arg ("cihaz", "/dev/video2")
               & " ! image/jpeg,width=1920,height=1080,framerate=30/1"
               & " ! appsink name=al max-buffers=1 drop=true sync=false");
            Bicim := Jpeg;
            Kaynak_Adi := To_Unbounded_String (Kaynak);
         elsif Kaynak = "telefon" then
            Tanim := To_Unbounded_String
              ("tcpclientsrc host=127.0.0.1 port=" & Arg ("port", "18765")
               & " ! h264parse ! v4l2h264dec ! tiovxmultiscaler"
               & " ! video/x-raw,format=NV12,width=640,height=360 ! appsink name=al max-buffers=1 drop=true"
               & " sync=false");
            Bicim := Nv12;
            Kaynak_Adi := To_Unbounded_String (Kaynak);
         else
            raise Ayar_Hatasi with "bilinmeyen --kaynak " & Kaynak
              & " (pocket, telefon) ya da --boru ""<gst> ! appsink name=al""";
         end if;
      end;
      Yayin := To_Unbounded_String (Arg ("yayin"));   --  HOST:PORT
      Bit_Hizi := Sayi_Oku ("bit-hizi", 2_500_000);
      Donanim_Renk := Var ("donanim-renk");
      Nv12_Hud := Var ("nv12-hud");
      if Nv12_Hud and then Bicim /= Nv12 then
         raise Ayar_Hatasi with "--nv12-hud yalnız --bicim nv12 (ya da --kaynak telefon) ile";
      end if;
      Sonuc_Yolu := To_Unbounded_String (Arg ("sonuc", "canli_ozet.json"));
      if Var ("kare-gunlugu") then
         Ada.Text_IO.Create (Gunluk, Ada.Text_IO.Out_File, Arg ("kare-gunlugu"));
         Put_Line (Gunluk, "kare,zaman_sn,durum,skor,cx,cy,en,boy");
         Gunluk_Acik := True;
      end if;

      Gst.Yukle;
      if Bicim = Jpeg then
         Tjpeg.Ac (Cozucu);   --  Rust'ta kamera iş parçacığında açılır; burada eksikse hemen ve açık iletiyle
      end if;
      Tidl_Rt.Yukle (Arg ("artifacts"), Boyut);
      if Arg ("dogrulama", "var") = "yok" then
         Dogrulama_Acik := False;
      elsif Arg ("dogrulama", "var") /= "var" then
         raise Ayar_Hatasi with "--dogrulama var|yok";
      end if;
      if Dogrulama_Acik and then Var ("ikinci") then
         Ikinci_Asama.Yukle (Arg ("ikinci"));   --  asıl modelden SONRA (aynı TIDL bağlamı)
      end if;
      if Arg ("hud", "var") = "yok" then
         Hud_Acik := False;
      elsif Arg ("hud", "var") /= "var" then
         raise Ayar_Hatasi with "--hud var|yok";
      end if;
      if Var ("yatay-aci") then
         begin
            Yatay_Aci := Long_Float'Value (Arg ("yatay-aci"));
         exception
            when Constraint_Error =>
               raise Ayar_Hatasi with "--yatay-aci derece olmalı: " & Arg ("yatay-aci");
         end;
         if Yatay_Aci not in 10.0 .. 170.0 then
            raise Ayar_Hatasi with "--yatay-aci 10 .. 170 olmalı";
         end if;
      --  Verilmezse kaynağa göre, üretici verisinden hesaplanan yatay görüş açısı (ölçülmedi):
      --  telefon: Xiaomi 14T Pro ana kamera, 23 mm eşdeğer, 4:3 algılayıcının 16:9 kesiti, sabitleme kapalı,
      --  yakınlaştırma 1,0 → 2·atan(17,3 / 23) ≈ 74°. pocket: DJI Osmo Pocket 4, 20 mm eşdeğer → ≈ 84°.
      elsif To_String (Kaynak_Adi) = "telefon" then
         Yatay_Aci := 74.0;
      elsif To_String (Kaynak_Adi) = "pocket" then
         Yatay_Aci := 84.0;
      end if;
      Hud_Kaynak := To_Unbounded_String
        (Arg ("kaynak-adi",
              (if To_String (Kaynak_Adi) = "telefon" then "TELEFON"
               elsif To_String (Kaynak_Adi) = "pocket" then "USB KAMERA"
               else "GSTREAMER")));
      Sicaklik := Hud.Sicaklik_Oku;
      Canli_Hat.Ac (Hd, Dogrulama_Acik);
      for U in Ufuk_Indisi loop
         Ufuklar (U).Sn := UFUK_SURELERI (U);
      end loop;
      Giris_Hat := Gst.Giris (To_String (Tanim));
      Put_Line (Standard_Error, "kaynak: " & To_String (Kaynak_Adi) & ASCII.LF & "  " & To_String (Tanim));

      declare
         Aday_Siniri : constant Positive := Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) / 6;
         Cikis       : Tampon.Kayan_Erisim := new Kayan_Dizisi (0 .. Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) - 1);
         Ham         : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
         Tam_T       : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
         Kutular     : Tespit_Erisim := new Tespit_Dizisi (1 .. Aday_Siniri);
         H           : Hazir_Erisim;
         Esik_03     : constant Long_Float := Long_Float (Float'(0.3));   --  Rust: f32 skor >= 0.3 (f32)

         ------------------------------------------------------------------- kamera görevi
         task Kamera;
         task body Kamera is
            Ham_Kare : Tampon.Bayt_Erisim;
            Rgb      : Tampon.Bayt_Erisim;   --  --nv12-hud'da sıkı NV12 görüntü (adı eski: RGB)
            Yarim    : Tampon.Bayt_Erisim;   --  --nv12-hud: modele giden yarım çözünürlüklü RGB
            Uzunluk, Ke, Kb, En, Boy : Natural;
            Geldi    : Boolean;
            T0, T1, T2, T3, Yakalama : Time;
            Yeni, Eski : Hazir_Erisim;
            Oran     : Long_Float;
         begin
            while not Sigorta.Durdurulsun loop
               T0 := Clock;
               Gst.Cek (Giris_Hat, 2.0, Ham_Kare, Uzunluk, Ke, Kb, Geldi);
               if not Geldi then
                  Put_Line (Standard_Error, "kameradan kare gelmedi (2 sn)");
                  exit;
               end if;
               Yakalama := Clock;
               T1 := Yakalama;
               En := 0;
               Boy := 0;
               if Uzunluk > 0 then
                  case Bicim is
                     when Jpeg =>
                        Tjpeg.Coz (Cozucu, Ham_Kare (Ham_Kare'First .. Ham_Kare'First + Uzunluk - 1), 2,
                                   Rgb, En, Boy);
                     when Nv12 =>
                        if Ke > 0 and then Kb > 0 then
                           declare
                              Adim_B : constant Natural := Uzunluk * 2 / (3 * Kb);
                           begin
                              if Nv12_Hud then
                                 if Adim_B >= Ke and then Ke mod 2 = 0 and then Kb mod 2 = 0
                                   and then Adim_B * Kb + Adim_B * (Kb / 2 - 1) + Ke <= Uzunluk
                                 then
                                    Tampon.Boyutla (Rgb, Nv12_Piksel.Uzunluk (Ke, Kb));
                                    Nv12_Piksel.Sikistir (Ham_Kare (Ham_Kare'First .. Ham_Kare'First + Uzunluk - 1),
                                                          Ke, Kb, Adim_B, Rgb.all);
                                    Tampon.Boyutla (Yarim, (Ke / 2) * (Kb / 2) * 3);
                                    Nv12_Piksel.Yarim_Rgb (Rgb.all, Ke, Kb, Yarim.all);
                                    En := Ke;
                                    Boy := Kb;
                                 end if;
                              elsif Adim_B >= Ke and then Adim_B * Kb + Adim_B * ((Kb + 1) / 2) <= Uzunluk then
                                 Tjpeg.Nv12_Rgb (Ham_Kare (Ham_Kare'First .. Ham_Kare'First + Uzunluk - 1),
                                                 Ke, Kb, Adim_B, Rgb);
                                 En := Ke;
                                 Boy := Kb;
                              end if;
                           end;
                        end if;
                     when Rgb24 =>
                        --  Hazır RGB: satır adımı dolgulu olabilir (Uzunluk / Kb); dolgusuz satırlara kopyala.
                        if Ke > 0 and then Kb > 0 and then Uzunluk / Kb >= 3 * Ke then
                           declare
                              Adim_B : constant Natural := Uzunluk / Kb;
                              Sat    : constant Natural := 3 * Ke;
                              K      : constant Natural := Ham_Kare'First;
                           begin
                              Tampon.Boyutla (Rgb, Sat * Kb);
                              if Adim_B = Sat then
                                 Rgb (Rgb'First .. Rgb'First + Sat * Kb - 1) := Ham_Kare (K .. K + Sat * Kb - 1);
                              else
                                 for Y in 0 .. Kb - 1 loop
                                    Rgb (Rgb'First + Y * Sat .. Rgb'First + Y * Sat + Sat - 1) :=
                                      Ham_Kare (K + Y * Adim_B .. K + Y * Adim_B + Sat - 1);
                                 end loop;
                              end if;
                              En := Ke;
                              Boy := Kb;
                           end;
                        end if;
                  end case;
               end if;
               if En > 0 and then Boy > 0 then
                  T2 := Clock;
                  Yeni := new Hazir;
                  if Nv12_Hud then
                     --  Model girişi yarım çözünürlükten: kutular yarım görüntü ölçeğinde çıkar; oran yarıya
                     --  inince Cozme kutuları tam görüntüye (En × Boy) çevirir (kutu_ozgun = kutu_model / oran).
                     if Tidl_Rt.Giris_Uint8 then
                        Yeni.Chw8 := new Bayt_Dizisi (0 .. 3 * Boyut * Boyut - 1);
                        Paralel_Hazirla.Hazirla_U8 (Yarim, En / 2, Boy / 2, True, Boyut, Yeni.Chw8, Oran);
                     else
                        Yeni.Chw := new Kayan_Dizisi (0 .. 3 * Boyut * Boyut - 1);
                        Paralel_Hazirla.Hazirla (Yarim, En / 2, Boy / 2, True, Boyut, Yeni.Chw, Oran);
                     end if;
                     Oran := Oran / 2.0;
                  elsif Tidl_Rt.Giris_Uint8 then
                     --  Jüri yolundaki gibi bayt giriş: kayan dizi yazılmaz, TIDL'de çevrilmez (08.12.2026).
                     Yeni.Chw8 := new Bayt_Dizisi (0 .. 3 * Boyut * Boyut - 1);
                     Paralel_Hazirla.Hazirla_U8 (Rgb, En, Boy, True, Boyut, Yeni.Chw8, Oran);
                  else
                     Yeni.Chw := new Kayan_Dizisi (0 .. 3 * Boyut * Boyut - 1);
                     Paralel_Hazirla.Hazirla (Rgb, En, Boy, True, Boyut, Yeni.Chw, Oran);
                  end if;
                  T3 := Clock;
                  Yeni.T := Long_Float (To_Duration (Yakalama - Basla));
                  Yeni.Yakalama := Yakalama;
                  Yeni.Rgb := new Bayt_Dizisi'(Rgb.all);
                  Yeni.En := En;
                  Yeni.Boy := Boy;
                  Yeni.Oran := Oran;
                  Yeni.Sure_Cek := Ms (T0, T1);
                  Yeni.Sure_Coz := Ms (T1, T2);
                  Yeni.Sure_Hazirla := Ms (T2, T3);
                  Yuva.Koy (Yeni, Eski);
                  Serbest (Eski);
               end if;
            end loop;
            Yuva.Bitir;
         exception
            when E : others =>
               --  Rust'ta hata iş parçacığıyla sessizce biter; burada iletisi yazılır.
               Put_Line (Standard_Error, "kamera görevi durdu: " & Ada.Exceptions.Exception_Message (E));
               Yuva.Bitir;
         end Kamera;

         T_Kare, Fps : Long_Float;
         A0, A1, A2, A3, A4 : Time;
         Ham_Sayi, Tam_Sayi, Kutu_Sayisi : Natural;
         Secilen : Tespit;
         Kilit   : Boolean;
      begin
         loop
            exit when Sigorta.Durdurulsun or else (Kare_Siniri > 0 and then Islenen >= Kare_Siniri);
            H := null;
            select
               Yuva.Al (H);
            or
               delay 3.0;
            end select;
            if H = null then
               exit when Kamera'Terminated or else Yuva.Bitti_Mi;
            else
               T_Kare := H.T;
               A0 := Clock;
               if not Tampon."=" (H.Chw8, null) then
                  Tidl_Rt.Calistir_U8 (H.Chw8.all, Cikis.all);
               else
                  Tidl_Rt.Calistir (H.Chw.all, Cikis.all);
               end if;
               Drone_Spark.Cozme.Coz (Cikis.all, Boyut, Float (Kip_Esik), NMS, H.Oran, Ham.all, Ham_Sayi);
               A1 := Clock;
               declare
                  Ks : Canli_Hat.Kare_Sonucu;
               begin
                  if Nv12_Hud then
                     --  Sınıflandırıcı RGB kırpar: yalnız adayların çevresini NV12'den çevir (değerler eski
                     --  tam kare dönüşümüyle bit bit aynı).
                     Tampon.Boyutla (Sinif_Rgb, H.En * H.Boy * 3);
                     for I in 1 .. Ham_Sayi loop
                        declare
                           Bx0, By0, Bx1, By1 : Long_Long_Integer;
                        begin
                           Ikinci_Asama.Kirpma_Bolgesi (Ham (I).K, Bx0, By0, Bx1, By1);
                           Nv12_Piksel.Bolge_Rgb (H.Rgb.all, H.En, H.Boy, Bx0, By0, Bx1, By1, Sinif_Rgb.all);
                        end;
                     end loop;
                     Canli_Hat.Kare (Hd, T_Kare, H.En, H.Boy, Ham (1 .. Ham_Sayi), Sinif_Rgb.all, Tam_T.all,
                                     Kutular.all, Ks);
                  else
                     Canli_Hat.Kare (Hd, T_Kare, H.En, H.Boy, Ham (1 .. Ham_Sayi), H.Rgb.all, Tam_T.all,
                                     Kutular.all, Ks);
                  end if;
                  Tam_Sayi := Ks.Tam_Sayi;
                  Kutu_Sayisi := Ks.Kutu_Sayisi;
                  Secilen := Ks.Secilen;
                  Kilit := Ks.Kilit;
                  if Ks.Sabit_Birakildi then
                     Put_Line (Standard_Error, "sabit nesne bırakıldı: (" & Ondalik (Ks.Sabit_X, 0) & ", "
                               & Ondalik (Ks.Sabit_Y, 0) & ") — o yer yasaklandı");
                  end if;
                  if Ks.Sinif_Ms >= 0.0 then
                     Sinirli_Ekle (S_Sinif, Ks.Sinif_Ms);
                  end if;
               end;
               if Kilit and then not Onceki_Kilit then
                  Kilit_Sayisi := Kilit_Sayisi + 1;
                  Kilit_Baslangic := T_Kare;
                  Iz.Clear;
                  Iz_Zaman.Clear;
               end if;
               if Kilit then
                  Iz.Append (Hud.Nokta'(Merkez_X (Secilen), Merkez_Y (Secilen)));
                  Iz_Zaman.Append (T_Kare);
                  while not Iz_Zaman.Is_Empty and then (T_Kare - Iz_Zaman.First_Element > 1.0 or else Natural (Iz.Length) > 45)
                  loop
                     Iz_Zaman.Delete_First;
                     Iz.Delete_First;
                  end loop;
               end if;
               if Islenen mod 30 = 0 then
                  Sicaklik := Hud.Sicaklik_Oku;
               end if;
               Onceki_Kilit := Kilit;
               if Islenen >= 10 then
                  if Kilit then
                     Kilitli := Kilitli + 1;
                  end if;
                  if (for some I in 1 .. Tam_Sayi => Tam_T (I).S >= Esik_03) then
                     Tespitli := Tespitli + 1;
                  end if;
                  if Dogrulama_Acik and then Kilit then
                     if Hd.Dog_Durum.Onay then
                        Onayli := Onayli + 1;
                     end if;
                     if not Hd.Dog_Durum.Gorunum then
                        Ret_Gorunum := Ret_Gorunum + 1;
                     end if;
                     if not Hd.Dog_Durum.Sureklilik then
                        Ret_Sureklilik := Ret_Sureklilik + 1;
                     end if;
                     if not Hd.Dog_Durum.Yorunge then
                        Ret_Yorunge := Ret_Yorunge + 1;
                     end if;
                  end if;
               end if;
               if Gunluk_Acik then
                  Put_Line (Gunluk, Tam (Islenen) & "," & Ondalik (T_Kare, 3) & ","
                            & (if not Kilit then "ARIYOR"
                               elsif not Dogrulama_Acik then "KILITLI"
                               elsif Hd.Dog_Durum.Onay then "ONAYLI"
                               else "ADAY")
                            & ","
                            & (if Kilit
                               then Ondalik (Secilen.S, 3) & "," & Ondalik (Merkez_X (Secilen), 1) & ","
                                    & Ondalik (Merkez_Y (Secilen), 1) & "," & Ondalik (Genislik (Secilen), 1) & ","
                                    & Ondalik (Yukseklik (Secilen), 1)
                               else ",,,,"));
               end if;

               --  rota: vadesi gelen tahminleri ölç, yenilerini ekle
               if Kilit then
                  declare
                     Cx : constant Long_Float := Merkez_X (Secilen);
                     Cy : constant Long_Float := Merkez_Y (Secilen);
                     W  : constant Long_Float := Genislik (Secilen);
                     Hh : constant Long_Float := Yukseklik (Secilen);
                     X, Y, Tw, Th : Long_Float;
                     V  : Boolean;
                     B  : Bekleyen;
                  begin
                     for U of Ufuklar loop
                        while not U.Bekleyen.Is_Empty and then U.Bekleyen.First_Element.Vade <= T_Kare + 1.0E-9 loop
                           B := U.Bekleyen.First_Element;
                           U.Bekleyen.Delete_First;
                           if T_Kare - B.Vade <= GEC_KALMA then
                              Ekle (U.Kalman, B.Kx - Cx, B.Ky - Cy, W, Hh);
                              Ekle (U.Yerinde, B.Yx - Cx, B.Yy - Cy, W, Hh);
                           end if;
                        end loop;
                        Drone_Spark.Izci.Kisa_Tahmin (Hd.K.Iz, U.Sn, X, Y, Tw, Th, V);
                        if V then
                           U.Bekleyen.Append (Canli.Bekleyen'(T_Kare + U.Sn, X, Y, Cx, Cy));
                        end if;
                     end loop;
                  end;
               else
                  for U of Ufuklar loop
                     while not U.Bekleyen.Is_Empty and then T_Kare - U.Bekleyen.First_Element.Vade > GEC_KALMA loop
                        U.Bekleyen.Delete_First;
                     end loop;
                  end loop;
               end if;
               A2 := Clock;

               --  çizim
               Fps_Pencere.Append (T_Kare);
               while not Fps_Pencere.Is_Empty and then T_Kare - Fps_Pencere.First_Element > 2.0 loop
                  Fps_Pencere.Delete_First;
               end loop;
               Fps := (if Natural (Fps_Pencere.Length) > 1
                       then Long_Float (Natural (Fps_Pencere.Length) - 1)
                            / Long_Float'Max (T_Kare - Fps_Pencere.First_Element, 1.0E-6)
                       else 0.0);
               declare
                  En    : constant Natural := H.En;
                  Boy   : constant Natural := H.Boy;
                  Olcek : constant Cizim.Tam := (if En >= 900 then 2 else 1);
                  Tv    : constant Cizim.Tuval := (Veri => H.Rgb, En => En, Boy => Boy, Nv12 => Nv12_Hud);
                  Rota_Yazi : Unbounded_String := To_Unbounded_String ("ROTA (KALMAN/YERINDE) ");
               begin
                  if Hud_Acik then
                     declare
                        G : Hud.Girdi;
                        X, Y, Tw, Th : Long_Float;
                        V : Boolean;
                        Iz_Dizi : Hud.Nokta_Dizisi (1 .. Natural (Iz.Length));
                        J : Natural := 0;
                     begin
                        for I in 1 .. Kutu_Sayisi loop
                           if not Kilit or else Kutular (I).K /= Secilen.K then
                              Hud.Diger_Hedef (Tv, Dort (Kutular (I).K));
                           end if;
                        end loop;
                        G.Fps := Fps;
                        G.Tidl_Ms := Son_30_Ort (S_Cik);
                        G.Sicaklik := Sicaklik;
                        G.Durum := (if not Kilit then Hud.Ariyor
                                    elsif not Dogrulama_Acik then Hud.Kilitli
                                    elsif Hd.Dog_Durum.Onay then Hud.Onayli
                                    else Hud.Aday);
                        G.Dogrulama_Acik := Dogrulama_Acik;
                        G.Zaman := T_Kare;
                        G.Kare_No := Islenen;
                        G.Yatay_Aci := Yatay_Aci;
                        G.Hedef_No := Kilit_Sayisi;
                        G.Isabet := Yuzde (Ufuklar (1).Kalman);
                        G.Yerinde := Yuzde (Ufuklar (1).Yerinde);
                        G.Isabet_N := Ufuklar (1).Kalman.Sayi;
                        if Kilit then
                           G.Kutu := Dort (Secilen.K);
                           G.Skor := Secilen.S;
                           G.Kilit_Sn := T_Kare - Kilit_Baslangic;
                           G.Gorunum := Hd.Dog_Durum.Gorunum;
                           G.Sureklilik := Hd.Dog_Durum.Sureklilik;
                           G.Yorunge := Hd.Dog_Durum.Yorunge;
                           for U of HUD_UFUKLARI loop
                              Drone_Spark.Izci.Kisa_Tahmin (Hd.K.Iz, U, X, Y, Tw, Th, V);
                              if V then
                                 G.Rota_Sayisi := G.Rota_Sayisi + 1;
                                 G.Rota (G.Rota_Sayisi) := (X, Y);
                                 if G.Rota_Sayisi = 1 then
                                    G.Hiz_Px_Sn := Ada.Numerics.Long_Elementary_Functions.Sqrt
                                      ((X - Merkez_X (Secilen)) ** 2 + (Y - Merkez_Y (Secilen)) ** 2) / U;
                                    G.Hiz_Var := True;
                                 end if;
                              end if;
                           end loop;
                           for P of Iz loop
                              J := J + 1;
                              Iz_Dizi (J) := P;
                           end loop;
                        end if;
                        Hud.Ciz (Tv, G, Iz_Dizi (1 .. J), To_String (Hud_Kaynak));
                     end;
                     goto Cizim_Bitti;
                  end if;
                  for Y of Hd.Yasak loop
                     Cizim.Kesik_Kutu (Tv, (Y.X - Y.R, Y.Y - Y.R, Y.X + Y.R, Y.Y + Y.R), 1, KIRMIZI);
                  end loop;
                  for I in 1 .. Kutu_Sayisi loop
                     if not Kilit or else Kutular (I).K /= Secilen.K then
                        Cizim.Kutu (Tv, Dort (Kutular (I).K), 1, GRI);
                     end if;
                  end loop;
                  for Hy of Hd.K.Hayaletler loop
                     if abs (Hy.Vade - T_Kare) < 0.05 then
                        Cizim.Kesik_Kutu (Tv, Hy.K, 1, TURUNCU);
                     end if;
                  end loop;
                  if Kilit then
                     declare
                        Onay : constant Boolean := not Dogrulama_Acik or else Hd.Dog_Durum.Onay;
                        Rk   : constant Cizim.Renk := (if Onay then YESIL else SARI);
                        Etiket : constant String :=
                          (if not Dogrulama_Acik then Ondalik (Secilen.S, 2)
                           elsif Onay then "DRONE " & Ondalik (Secilen.S, 2)
                           else "ADAY " & Ondalik (Secilen.S, 2)
                                & (if Hd.Dog_Durum.Gorunum then "" else " GORUNUM")
                                & (if Hd.Dog_Durum.Sureklilik then "" else " SURE")
                                & (if Hd.Dog_Durum.Yorunge then "" else " KANAT"));
                     begin
                        Cizim.Kutu (Tv, Dort (Secilen.K), 2, Rk);
                        Cizim.Yazi (Tv, Cizim.Kes (Secilen.K.X1), Cizim.Kes (Secilen.K.Y1) - 9 * Olcek,
                                    Etiket, Olcek, Rk);
                     end;
                     declare
                        Ox : Long_Float := Merkez_X (Secilen);
                        Oy : Long_Float := Merkez_Y (Secilen);
                        X, Y, Tw, Th : Long_Float;
                        V  : Boolean;
                     begin
                        for U of UFUK_SURELERI loop
                           Drone_Spark.Izci.Kisa_Tahmin (Hd.K.Iz, U, X, Y, Tw, Th, V);
                           if V then
                              Cizim.Cizgi (Tv, Ox, Oy, X, Y, 1, TURUNCU);
                              Cizim.Dolu (Tv, Cizim.Kes (X) - 2, Cizim.Kes (Y) - 2, Cizim.Kes (X) + 3,
                                          Cizim.Kes (Y) + 3, TURUNCU, 1.0);
                              Ox := X;
                              Oy := Y;
                           end if;
                        end loop;
                     end;
                  end if;
                  Cizim.Dolu (Tv, 0, 0, Cizim.Tam (En), 10 * Olcek + 4, SIYAH, 0.55);
                  Cizim.Yazi (Tv, 4, 2,
                              Ondalik (Fps, 1, 4) & " KARE/SN  TIDL " & Ondalik (Son_30_Ort (S_Cik), 1, 4) & " MS  "
                              & (if not Kilit then "ARIYOR"
                                 elsif not Dogrulama_Acik then "KILIT"
                                 elsif Hd.Dog_Durum.Onay then "ONAYLI DRONE"
                                 else "ADAY"),
                              Olcek, BEYAZ);
                  for U in Ufuk_Indisi loop
                     if U > Ufuk_Indisi'First then
                        Append (Rota_Yazi, "  ");
                     end if;
                     Append (Rota_Yazi, Ondalik (Ufuklar (U).Sn, 1) & "S %" & Ondalik (Yuzde (Ufuklar (U).Kalman), 0)
                             & "/" & Ondalik (Yuzde (Ufuklar (U).Yerinde), 0));
                  end loop;
                  Cizim.Dolu (Tv, 0, Cizim.Tam (Boy) - 10 * Olcek - 4, Cizim.Tam (En), Cizim.Tam (Boy), SIYAH, 0.55);
                  Cizim.Yazi (Tv, 4, Cizim.Tam (Boy) - 9 * Olcek - 2, To_String (Rota_Yazi), Olcek, TURUNCU);
                  <<Cizim_Bitti>>
               end;
               A3 := Clock;

               --  yayın
               if Length (Yayin) > 0 then
                  if not Gst.Acik (Cikis_Hat) then
                     declare
                        Hedef : constant String := To_String (Yayin);
                        Iki_Nokta : Natural := 0;
                     begin
                        for I in reverse Hedef'Range loop
                           if Hedef (I) = ':' then
                              Iki_Nokta := I;
                              exit;
                           end if;
                        end loop;
                        if Iki_Nokta = 0 then
                           raise Ayar_Hatasi with "--yayin HOST:PORT biçiminde olmalı";
                        end if;
                        declare
                           Host : constant String := Hedef (Hedef'First .. Iki_Nokta - 1);
                           Port : constant String := Hedef (Iki_Nokta + 1 .. Hedef'Last);
                           Yt   : constant String :=
                             "appsrc name=ver is-live=true do-timestamp=true format=time "
                             & "caps=video/x-raw,format=" & (if Nv12_Hud then "NV12" else "RGB")
                             & ",width=" & Tam (H.En) & ",height=" & Tam (H.Boy)
                             --  NV12: renk uzayı açıkça BT.601 (çizim ve çözücüyle aynı). Etiketsiz kalınca araya
                             --  giren videoconvert her karede bt709'a matris dönüşümü yapıyordu (tek çekirdek %84).
                             & (if Nv12_Hud then ",colorimetry=bt601,interlace-mode=progressive" else "")
                             & ",framerate=30/1 "
                             & "! queue max-size-buffers=2 leaky=downstream ! "
                             & (if Nv12_Hud then ""
                                elsif Donanim_Renk then "tiovxcolorconvert ! "
                                else "videoconvert ! ")
                             & "video/x-raw,format=NV12 "
                             & "! v4l2h264enc extra-controls=""controls,frame_level_rate_control_enable=1,video_bitrate=" & Tam (Bit_Hizi)
                             & ",video_gop_size=30"" "
                             & "! h264parse config-interval=1 ! mpegtsmux ! udpsink host=" & Host & " port=" & Port
                             & " sync=false";
                        begin
                           Put_Line (Standard_Error, "yayın: udp://" & Host & ":" & Port
                                     & "  (Mac: ffplay -fflags nobuffer -flags low_delay udp://@:" & Port & ")");
                           Cikis_Hat := Gst.Cikis (Yt);
                        end;
                     end;
                  end if;
                  begin
                     Gst.It (Cikis_Hat, H.Rgb.all);
                  exception
                     when E : Gst.Gst_Hatasi =>
                        Put_Line (Standard_Error, "yayın hatası: " & Ada.Exceptions.Exception_Message (E));
                  end;
               end if;
               A4 := Clock;

               if Islenen >= 10 then
                  --  ilk 10 kare ısınma
                  Sinirli_Ekle (S_Cek, H.Sure_Cek);
                  Sinirli_Ekle (S_Coz, H.Sure_Coz);
                  Sinirli_Ekle (S_Haz, H.Sure_Hazirla);
                  Sinirli_Ekle (S_Cik, Ms (A0, A1));
                  Sinirli_Ekle (S_Takip, Ms (A1, A2));
                  Sinirli_Ekle (S_Ciz, Ms (A2, A3));
                  Sinirli_Ekle (S_Yay, Ms (A3, A4));
                  Sinirli_Ekle (S_Uc, Ms (H.Yakalama, A4));
                  Olculen_Sayi := Olculen_Sayi + 1;
                  if not Ilk_T_Var then
                     Ilk_T := T_Kare;
                     Ilk_T_Var := True;
                  end if;
                  Son_T := T_Kare;
               else
                  Sinirli_Ekle (S_Cik, Ms (A0, A1));
                  if Islenen = 9 then
                     S_Cik.Clear;
                  end if;
               end if;
               Islenen := Islenen + 1;
               if Islenen mod 150 = 0 then
                  Put_Line (Standard_Error, Tam (Islenen) & " kare, " & Ondalik (Fps, 1) & " kare/sn, kilitli "
                            & Tam (Kilitli));
               end if;
               Serbest (H);
            end if;
         end loop;
         if Sigorta.Durdurulsun then
            --  Ctrl-C/SIGTERM: telefon akışını önce biz keselim; kaynak EOS üretsin, kod çözücü boşalsın.
            declare
               N : constant Natural := Gst.Tcp_Soketlerini_Kes with Unreferenced;
            begin
               null;
            end;
         end if;
         Sigorta.Dur;
         if Gst.Acik (Cikis_Hat) then
            Gst.Kapat (Cikis_Hat, 3.0, Tamam);
            if not Tamam then
               Put_Line (Standard_Error, "UYARI: yayın boru hattı 3 sn içinde kapanmadı");
            end if;
         end if;
         Tampon.Serbest (Cikis);
         Bosalt (Ham);
         Bosalt (Tam_T);
         Bosalt (Kutular);
         --  blok bitişinde kamera görevi beklenir (Rust kamera.join)
      exception
         when others =>
            Sigorta.Dur;   --  kamera görevi en çok 2 sn içinde durur; blok ondan sonra bırakılır
            if Gst.Acik (Cikis_Hat) then
               Gst.Kapat (Cikis_Hat, 3.0, Tamam);
            end if;
            raise;
      end;

      ---------------------------------------------------------------------------- özet
      declare
         Olculen : constant Natural := Olculen_Sayi;
         Sure    : constant Long_Float := Long_Float'Max (Son_T - (if Ilk_T_Var then Ilk_T else Son_T), 1.0E-6);
         Rota    : Alan_Dizisi (1 .. 4);
      begin
         for U in Ufuk_Indisi loop
            Rota (Positive (U)) :=
              A (Ondalik (Ufuklar (U).Sn, 1),
                 Nesne ((A ("kalman", Olcu_Json (Ufuklar (U).Kalman, 6)),
                         A ("yerinde_kalir", Olcu_Json (Ufuklar (U).Yerinde, 6))), 4));
         end loop;
         declare
            Ozet : constant String := Nesne
              ((A ("atlanan_eski_kare", Tam (Yuva.Ezilen)),
                A ("boru_hatti", Metin (To_String (Tanim))),
                A ("dogrulama", Nesne
                   ((A ("acik", (if Dogrulama_Acik then "true" else "false")),
                     A ("gorunum_katmani", (if Ikinci_Asama.Yuklu then "true" else "false")),
                     A ("onayli_kare", Tam (Onayli)),
                     A ("ret_gorunum", Tam (Ret_Gorunum)),
                     A ("ret_sureklilik", Tam (Ret_Sureklilik)),
                     A ("ret_yorunge", Tam (Ret_Yorunge)),
                     A ("siniflayici", Sure_Ozeti (S_Sinif, 4))), 2)),
                A ("islenen_kare", Tam (Islenen)),
                A ("islenen_kare_sn",
                   Json.Sayi (Long_Float (Natural'Max (Olculen, 1) - 1) / Sure, 1)),
                A ("kaynak", Metin (To_String (Kaynak_Adi))),
                A ("kilit_sayisi", Tam (Kilit_Sayisi)),
                A ("kilitli_kare", Tam (Kilitli)),
                A ("olculen_kare", Tam (Olculen)),
                A ("rota", Nesne (Rota, 2)),
                A ("sureler", Nesne
                   ((A ("cizim", Sure_Ozeti (S_Ciz, 4)),
                     A ("cozme", Sure_Ozeti (S_Coz, 4)),
                     A ("hazirlama", Sure_Ozeti (S_Haz, 4)),
                     A ("kamera_bekleme", Sure_Ozeti (S_Cek, 4)),
                     A ("takip_rota", Sure_Ozeti (S_Takip, 4)),
                     A ("tidl_ve_cozme", Sure_Ozeti (S_Cik, 4)),
                     A ("uctan_uca_karttaki", Sure_Ozeti (S_Uc, 4)),
                     A ("yayin", Sure_Ozeti (S_Yay, 4))), 2)),
                A ("tespitli_kare_esik_0_3", Tam (Tespitli)),
                A ("yasaklanan_sabit_nesne", Tam (Natural (Hd.Yasak.Length)))), 0);
            F : Ada.Streams.Stream_IO.File_Type;
         begin
            --  Rust std::fs::write gibi: dosya sonunda satır sonu yok
            Ada.Streams.Stream_IO.Create (F, Ada.Streams.Stream_IO.Out_File, To_String (Sonuc_Yolu));
            String'Write (Ada.Streams.Stream_IO.Stream (F), Ozet);
            Ada.Streams.Stream_IO.Close (F);
            Put_Line (Ozet);
            Put_Line (Standard_Error, "özet → " & To_String (Sonuc_Yolu));
         end;
      end;
      if Gunluk_Acik then
         Ada.Text_IO.Close (Gunluk);
      end if;

      --  hızlandırıcıyı (TIDLRT_delete) boru hatlarından bağımsız, önce serbest bırak
      Tidl_Rt.Kapat;
      if Bicim = Jpeg then
         Tjpeg.Kapat (Cozucu);
      end if;
      Gst.Kapat (Giris_Hat, 3.0, Tamam);
      if not Tamam then
         Put_Line (Standard_Error,
                   "UYARI: giriş boru hattı 3 sn içinde kapanmadı (ölçekleyici); süreç yine de çıkıyor");
      end if;
      if Gst.Takilan_Var then
         --  Takılı kapanış görevi Ada'nın program sonu görev beklemesini kilitlemesin
         Bitir_Ve_Cik (0);
      end if;
   exception
      when E : others =>
         Sigorta.Dur;
         if Tidl_Rt.Yuklu then
            Tidl_Rt.Kapat;
         end if;
         if Gst.Acik (Giris_Hat) then
            Gst.Kapat (Giris_Hat, 3.0, Tamam);
         end if;
         if Gst.Takilan_Var then
            Put_Line (Standard_Error, "hata: " & Ada.Exceptions.Exception_Information (E));
            Put_Line (Standard_Error, "UYARI: boru hattı 3 sn içinde kapanmadı; süreç yine de çıkıyor");
            Bitir_Ve_Cik (1);
         end if;
         raise;
   end Calistir;

end Canli;
