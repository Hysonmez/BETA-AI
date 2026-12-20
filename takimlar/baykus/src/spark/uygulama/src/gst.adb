--  Kaynak UTF-8; metin sabitlerindeki Türkçe harfler bayt bayt (UTF-8 olarak) çıksın diye: -gnatW8 altında
--  Latin-1 dışı harfler derlenmez, Latin-1 içindekiler tek bayta (UTF-8 olmayan) dönerdi.
pragma Wide_Character_Encoding (BRACKETS);

with Ada.Calendar;
with Ada.Unchecked_Conversion;
with Interfaces;            use Interfaces;
with Interfaces.C;          use Interfaces.C;
with Interfaces.C.Strings;  use Interfaces.C.Strings;
with Dinamik;

package body Gst is

   use type System.Address;

   GST_STATE_NULL    : constant := 1;
   GST_STATE_PLAYING : constant := 4;
   GST_MAP_READ      : constant := 1;
   GST_SECOND        : constant := 1_000_000_000;

   type GError is record
      Domain  : Unsigned_32;
      Code    : int;
      Message : chars_ptr;
   end record with Convention => C;
   type GError_Erisim is access all GError with Convention => C;

   type Ptr_Dizisi4 is array (0 .. 3) of System.Address with Convention => C;

   --  GstMapInfo (GStreamer 1.x, 64 bit): memory, flags, data, size, maxsize, user_data[4], _gst_reserved[4].
   type Map_Info is record
      Memory    : System.Address := System.Null_Address;
      Flags     : int := 0;
      Data      : System.Address := System.Null_Address;
      Size      : size_t := 0;
      Maxsize   : size_t := 0;
      User_Data : Ptr_Dizisi4 := (others => System.Null_Address);
      Reserved  : Ptr_Dizisi4 := (others => System.Null_Address);
   end record with Convention => C;

   --  İşlev türleri (C çağrı kuralı)
   type Init_Fn is access procedure (Argc, Argv : System.Address) with Convention => C;
   type Parse_Launch_Fn is access function (Tanim : chars_ptr; Hata : access GError_Erisim) return System.Address
     with Convention => C;
   type Set_State_Fn is access function (E : System.Address; Durum : int) return int with Convention => C;
   type Get_By_Name_Fn is access function (Bin : System.Address; Ad : chars_ptr) return System.Address
     with Convention => C;
   type Unref_Fn is access procedure (N : System.Address) with Convention => C;
   type Ptr_Ptr_Fn is access function (N : System.Address) return System.Address with Convention => C;
   type Caps_Structure_Fn is access function (Caps : System.Address; I : unsigned) return System.Address
     with Convention => C;
   type Structure_Int_Fn is access function (St : System.Address; Ad : chars_ptr; Deger : access int) return int
     with Convention => C;
   type Buffer_Map_Fn is access function (B : System.Address; Bilgi : access Map_Info; Bayrak : int) return int
     with Convention => C;
   type Buffer_Unmap_Fn is access procedure (B : System.Address; Bilgi : access Map_Info) with Convention => C;
   type Buffer_New_Allocate_Fn is access function (A : System.Address; Boyut : size_t; P : System.Address)
     return System.Address with Convention => C;
   type Buffer_Fill_Fn is access function (B : System.Address; Konum : size_t; Kaynak : System.Address;
                                           Boyut : size_t) return size_t with Convention => C;
   type Pull_Sample_Fn is access function (Sink : System.Address; Sure : Unsigned_64) return System.Address
     with Convention => C;
   type Push_Buffer_Fn is access function (Src, B : System.Address) return int with Convention => C;
   type End_Of_Stream_Fn is access function (Src : System.Address) return int with Convention => C;
   type Send_Event_Fn is access function (E, Olay : System.Address) return int with Convention => C;
   type Event_New_Eos_Fn is access function return System.Address with Convention => C;
   type Is_Eos_Fn is access function (Sink : System.Address) return int with Convention => C;

   function Al is new Ada.Unchecked_Conversion (System.Address, Init_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Parse_Launch_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Set_State_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Get_By_Name_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Unref_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Ptr_Ptr_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Caps_Structure_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Structure_Int_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Buffer_Map_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Buffer_Unmap_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Buffer_New_Allocate_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Buffer_Fill_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Pull_Sample_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Push_Buffer_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, End_Of_Stream_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Send_Event_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Event_New_Eos_Fn);
   function Al is new Ada.Unchecked_Conversion (System.Address, Is_Eos_Fn);

   procedure Memcpy (Hedef, Kaynak : System.Address; N : size_t)
     with Import, Convention => C, External_Name => "memcpy";

   --  Kütüphaneler süreç boyunca açık kalır.
   Yuklendi : Boolean := False;

   Parse_Launch        : Parse_Launch_Fn;
   Set_State           : Set_State_Fn;
   Get_By_Name         : Get_By_Name_Fn;
   Object_Unref        : Unref_Fn;
   Mini_Unref          : Unref_Fn;
   Sample_Buffer       : Ptr_Ptr_Fn;
   Sample_Caps         : Ptr_Ptr_Fn;
   Caps_Structure      : Caps_Structure_Fn;
   Structure_Int       : Structure_Int_Fn;
   Buffer_Map          : Buffer_Map_Fn;
   Buffer_Unmap        : Buffer_Unmap_Fn;
   Buffer_New_Allocate : Buffer_New_Allocate_Fn;
   Buffer_Fill         : Buffer_Fill_Fn;
   Pull_Sample         : Pull_Sample_Fn;
   Push_Buffer         : Push_Buffer_Fn;
   End_Of_Stream       : End_Of_Stream_Fn;
   Send_Event          : Send_Event_Fn;
   Event_New_Eos       : Event_New_Eos_Fn;
   Sink_Is_Eos         : Is_Eos_Fn;

   function Ac (Ad : String) return Dinamik.Kutuphane is
      K : constant Dinamik.Kutuphane := Dinamik.Ac (Ad);
   begin
      if not Dinamik.Acik (K) then
         raise Gst_Hatasi with Ad & " açılamadı (GStreamer kurulu mu?): " & Dinamik.Son_Hata;
      end if;
      return K;
   end Ac;

   procedure Yukle is
   begin
      if Yuklendi then
         return;
      end if;
      declare
         Cekirdek : constant Dinamik.Kutuphane := Ac ("libgstreamer-1.0.so.0");
         App      : constant Dinamik.Kutuphane := Ac ("libgstapp-1.0.so.0");
         function S (K : Dinamik.Kutuphane; Ad : String) return System.Address is
         begin
            return Dinamik.Sembol (K, Ad);
         exception
            when Program_Error =>
               raise Gst_Hatasi with Ad & " bulunamadı";
         end S;
         Init : constant Init_Fn := Al (S (Cekirdek, "gst_init"));
      begin
         Parse_Launch        := Al (S (Cekirdek, "gst_parse_launch"));
         Set_State           := Al (S (Cekirdek, "gst_element_set_state"));
         Get_By_Name         := Al (S (Cekirdek, "gst_bin_get_by_name"));
         Object_Unref        := Al (S (Cekirdek, "gst_object_unref"));
         Mini_Unref          := Al (S (Cekirdek, "gst_mini_object_unref"));
         Sample_Buffer       := Al (S (Cekirdek, "gst_sample_get_buffer"));
         Sample_Caps         := Al (S (Cekirdek, "gst_sample_get_caps"));
         Caps_Structure      := Al (S (Cekirdek, "gst_caps_get_structure"));
         Structure_Int       := Al (S (Cekirdek, "gst_structure_get_int"));
         Buffer_Map          := Al (S (Cekirdek, "gst_buffer_map"));
         Buffer_Unmap        := Al (S (Cekirdek, "gst_buffer_unmap"));
         Buffer_New_Allocate := Al (S (Cekirdek, "gst_buffer_new_allocate"));
         Buffer_Fill         := Al (S (Cekirdek, "gst_buffer_fill"));
         Pull_Sample         := Al (S (App, "gst_app_sink_try_pull_sample"));
         Push_Buffer         := Al (S (App, "gst_app_src_push_buffer"));
         End_Of_Stream       := Al (S (App, "gst_app_src_end_of_stream"));
         Send_Event          := Al (S (Cekirdek, "gst_element_send_event"));
         Event_New_Eos       := Al (S (Cekirdek, "gst_event_new_eos"));
         Sink_Is_Eos         := Al (S (App, "gst_app_sink_is_eos"));
         Init (System.Null_Address, System.Null_Address);
         Yuklendi := True;
      end;
   end Yukle;

   function Acik (B : Boru_Hatti) return Boolean is (B.Hat /= System.Null_Address);

   --  `gst-launch` sözdizimiyle bir boru hattı kurar ve başlatır. Ad öğesi (appsink/appsrc) döndürülür.
   function Kur (Tanim : String; Ad : String; Appsrc : Boolean) return Boru_Hatti is
      T    : chars_ptr := New_String (Tanim);
      Hata : aliased GError_Erisim := null;
      Hat  : constant System.Address := Parse_Launch (T, Hata'Access);
      Oge  : System.Address;
   begin
      Free (T);
      if Hat = System.Null_Address then
         declare
            Ileti : constant String :=
              (if Hata = null or else Hata.Message = Null_Ptr then "bilinmeyen hata" else Value (Hata.Message));
         begin
            raise Gst_Hatasi with "GStreamer boru hattı kurulamadı: " & Ileti & ASCII.LF & "  " & Tanim;
         end;
      end if;
      declare
         A : chars_ptr := New_String (Ad);
      begin
         Oge := Get_By_Name (Hat, A);
         Free (A);
      end;
      if Oge = System.Null_Address then
         Object_Unref (Hat);
         raise Gst_Hatasi with "boru hattında '" & Ad & "' adlı öğe yok";
      end if;
      if Set_State (Hat, GST_STATE_PLAYING) = 0 then
         Object_Unref (Oge);
         Object_Unref (Hat);
         raise Gst_Hatasi with "boru hattı başlatılamadı (GST_STATE_CHANGE_FAILURE)" & ASCII.LF & "  " & Tanim;
      end if;
      return (Hat => Hat, Oge => Oge, Appsrc => Appsrc);
   end Kur;

   function Giris (Tanim : String) return Boru_Hatti is (Kur (Tanim, "al", False));
   function Cikis (Tanim : String) return Boru_Hatti is (Kur (Tanim, "ver", True));

   procedure Cek
     (B           : Boru_Hatti;
      Zaman_Asimi : Duration;
      Veri        : in out Tampon.Bayt_Erisim;
      Uzunluk     : out Natural;
      En, Boy     : out Natural;
      Var         : out Boolean)
   is
      Ornek : constant System.Address :=
        Pull_Sample (B.Oge, Unsigned_64 (Long_Float (Zaman_Asimi) * Long_Float (GST_SECOND)));
      E, H  : aliased int := 0;
   begin
      Uzunluk := 0;
      En := 0;
      Boy := 0;
      Var := False;
      if Ornek = System.Null_Address then
         return;
      end if;
      declare
         Caps : constant System.Address := Sample_Caps (Ornek);
         R    : int with Unreferenced;
      begin
         if Caps /= System.Null_Address then
            declare
               St : constant System.Address := Caps_Structure (Caps, 0);
               W  : chars_ptr := New_String ("width");
               Hh : chars_ptr := New_String ("height");
            begin
               if St /= System.Null_Address then
                  R := Structure_Int (St, W, E'Access);
                  R := Structure_Int (St, Hh, H'Access);
               end if;
               Free (W);
               Free (Hh);
            end;
         end if;
      end;
      declare
         Tampon_G : constant System.Address := Sample_Buffer (Ornek);
         Bilgi    : aliased Map_Info;
      begin
         if Tampon_G /= System.Null_Address and then Buffer_Map (Tampon_G, Bilgi'Access, GST_MAP_READ) /= 0 then
            if Bilgi.Size > 0 and then Bilgi.Data /= System.Null_Address then
               Uzunluk := Natural (Bilgi.Size);
               Tampon.En_Az (Veri, Uzunluk);
               Memcpy (Veri (Veri'First)'Address, Bilgi.Data, Bilgi.Size);
            end if;
            Buffer_Unmap (Tampon_G, Bilgi'Access);
         end if;
      end;
      Mini_Unref (Ornek);
      En := Natural (int'Max (E, 0));
      Boy := Natural (int'Max (H, 0));
      Var := True;
   end Cek;

   procedure It (B : Boru_Hatti; Veri : Bayt_Dizisi) is
      Tamp : constant System.Address :=
        Buffer_New_Allocate (System.Null_Address, size_t (Veri'Length), System.Null_Address);
      Yazilan : size_t with Unreferenced;
      R       : int;
   begin
      if Tamp = System.Null_Address then
         raise Gst_Hatasi with "GStreamer tampon ayrılamadı";
      end if;
      if Veri'Length > 0 then
         Yazilan := Buffer_Fill (Tamp, 0, Veri (Veri'First)'Address, size_t (Veri'Length));
      end if;
      R := Push_Buffer (B.Oge, Tamp);   --  tampon sahipliği appsrc'ye geçer
      if R /= 0 then
         raise Gst_Hatasi with "appsrc kareyi almadı (GstFlowReturn" & int'Image (R) & ")";
      end if;
   end It;

   ---------------------------------------------------------------------------- kapanış
   protected type Isaret is
      procedure Ver;
      entry Bekle;
   private
      Oldu : Boolean := False;
   end Isaret;

   protected body Isaret is
      procedure Ver is
      begin
         Oldu := True;
      end Ver;
      entry Bekle when Oldu is
      begin
         null;
      end Bekle;
   end Isaret;

   type Isaret_Erisim is access Isaret;

   protected Sayac is
      procedure Arttir;
      procedure Azalt;
      function Deger return Natural;
   private
      N : Natural := 0;
   end Sayac;

   protected body Sayac is
      procedure Arttir is
      begin
         N := N + 1;
      end Arttir;
      procedure Azalt is
      begin
         if N > 0 then
            N := N - 1;
         end if;
      end Azalt;
      function Deger return Natural is (N);
   end Sayac;

   task type Kapatici is
      entry Basla (Hat, Oge : System.Address; Bitti : Isaret_Erisim);
   end Kapatici;

   task body Kapatici is
      H, O : System.Address;
      I    : Isaret_Erisim;
      R    : int with Unreferenced;
   begin
      accept Basla (Hat, Oge : System.Address; Bitti : Isaret_Erisim) do
         H := Hat;
         O := Oge;
         I := Bitti;
      end Basla;
      R := Set_State (H, GST_STATE_NULL);
      Object_Unref (O);
      Object_Unref (H);
      I.Ver;
      Sayac.Azalt;
   end Kapatici;

   type Kapatici_Erisim is access Kapatici;

   procedure Kapat (B : in out Boru_Hatti; Sinir : Duration; Tamam : out Boolean) is
      R : int with Unreferenced;
      I : Isaret_Erisim;
      K : Kapatici_Erisim;
   begin
      Tamam := True;
      if not Acik (B) then
         return;
      end if;
      if not B.Appsrc and then Tcp_Soketlerini_Kes > 0 then
         --  Telefon kaynağı: bağlantı kesildi, kaynak kendi EOS'unu üretir. Kod çözücü elindeki kareleri
         --  bitirsin diye EOS gelene kadar (en çok 2 sn) kalan kareler çekilip atılır (Rust BoruHatti::kapat).
         declare
            use Ada.Calendar;
            Son : constant Time := Clock + 2.0;
            O   : System.Address;
         begin
            while Clock < Son loop
               O := Pull_Sample (B.Oge, GST_SECOND / 5);
               if O /= System.Null_Address then
                  Mini_Unref (O);
               elsif Sink_Is_Eos (B.Oge) /= 0 then
                  exit;
               end if;
            end loop;
         end;
      end if;
      if B.Appsrc then
         R := End_Of_Stream (B.Oge);
      else
         R := Send_Event (B.Hat, Event_New_Eos.all);
      end if;
      delay 0.15;
      I := new Isaret;
      Sayac.Arttir;
      K := new Kapatici;
      K.Basla (B.Hat, B.Oge, I);
      B := (others => <>);
      select
         I.Bekle;
         Tamam := True;
      or
         delay Sinir;
         Tamam := False;
      end select;
   end Kapat;

   function Takilan_Var return Boolean is (Sayac.Deger > 0);

   function Tcp_Soketlerini_Kes return Natural is
      function Getsockopt (Fd, Seviye, Ad : int; Deger : System.Address; Uzunluk : access unsigned) return int
        with Import, Convention => C, External_Name => "getsockopt";
      function Getsockname (Fd : int; Adres : System.Address; Uzunluk : access unsigned) return int
        with Import, Convention => C, External_Name => "getsockname";
      function Shutdown (Fd, Nasil : int) return int
        with Import, Convention => C, External_Name => "shutdown";
      SOL_SOCKET  : constant := 1;
      SO_TYPE     : constant := 3;
      SOCK_STREAM : constant := 1;
      AF_INET     : constant := 2;
      AF_INET6    : constant := 10;
      SHUT_RDWR   : constant := 2;
      N : Natural := 0;
   begin
      for Fd in int range 3 .. 1023 loop
         declare
            Tip   : aliased int := 0;
            L     : aliased unsigned := int'Size / 8;
            Adres : aliased array (1 .. 64) of Unsigned_16 := (others => 0);
            Al_U  : aliased unsigned := 128;
            R     : int with Unreferenced;
         begin
            if Getsockopt (Fd, SOL_SOCKET, SO_TYPE, Tip'Address, L'Access) = 0
              and then Tip = SOCK_STREAM
              and then Getsockname (Fd, Adres'Address, Al_U'Access) = 0
              and then (Adres (1) = AF_INET or else Adres (1) = AF_INET6)
            then
               --  Daha önce kapatılmış soket hata döndürebilir; önemli olan kaynağın TCP kullandığı.
               R := Shutdown (Fd, SHUT_RDWR);
               N := N + 1;
            end if;
         end;
      end loop;
      return N;
   end Tcp_Soketlerini_Kes;

end Gst;
