with Ada.Directories;
with Ada.Environment_Variables;
with Ada.Streams;           use Ada.Streams;
with Ada.Streams.Stream_IO;
with Ada.Text_IO;
with Ada.Unchecked_Conversion;
with Interfaces;            use Interfaces;
with Interfaces.C;          use Interfaces.C;
with Interfaces.C.Strings;  use Interfaces.C.Strings;
with System;                use System;
with Dinamik;

package body Tidl_Rt is

   String_Size : constant := 512;
   TIDLRT_UINT8    : constant := 0;
   TIDLRT_FLOAT32  : constant := 6;
   TIDLRT_LT_NCHW  : constant := 0;

   type Ad_Dizisi is array (0 .. String_Size - 1) of char with Convention => C;
   type I32_6 is array (0 .. 5) of Integer_32 with Convention => C;
   type I32_5 is array (0 .. 4) of Integer_32 with Convention => C;
   type I32_4 is array (0 .. 3) of Integer_32 with Convention => C;

   type Tensor is record
      Name         : Ad_Dizisi;
      Element_Type : Integer_32;
      Num_Dim      : Integer_32;
      Dim_Values   : I32_6;
      Pitch        : I32_5;
      Pad_Values   : I32_4;
      Ptr          : System.Address;
      Data_Offset  : Integer_32;
      Layout       : Unsigned_32;
      Zero_Point   : Integer_32;
      Scale        : Float;
      Mem_Type     : Unsigned_32;
      Buffer_Size  : Integer_32;
   end record with Convention => C;
   for Tensor use record
      Name         at   0 range 0 .. 4095;
      Element_Type at 512 range 0 .. 31;
      Num_Dim      at 516 range 0 .. 31;
      Dim_Values   at 520 range 0 .. 191;
      Pitch        at 544 range 0 .. 159;
      Pad_Values   at 564 range 0 .. 127;
      Ptr          at 584 range 0 .. 63;
      Data_Offset  at 592 range 0 .. 31;
      Layout       at 596 range 0 .. 31;
      Zero_Point   at 600 range 0 .. 31;
      Scale        at 604 range 0 .. 31;
      Mem_Type     at 608 range 0 .. 31;
      Buffer_Size  at 612 range 0 .. 31;
   end record;
   for Tensor'Size use 616 * 8;

   type Perf_Stats is record
      A, B, C, D, E, F : Unsigned_64 := 0;
   end record with Convention => C;

   type Params is record
      Net_Ptr                      : System.Address;
      Io_Buf_Desc_Ptr              : System.Address;
      Net_Capacity                 : Integer_32;
      Io_Capacity                  : Integer_32;
      Flow_Ctrl                    : Unsigned_32;
      Trace_Log_Level              : Integer_32;
      Trace_Write_Level            : Integer_32;
      Dump_Net_Init_Backup_Data    : Integer_32;
      Trace_Base_Name              : Ad_Dizisi;
      Quant_Range_Expansion_Factor : Float;
      Quant_Range_Update_Factor    : Float;
      Max_Pre_Empt_Delay           : Float;
      Tidl_Vprintf                 : System.Address;
      Tidl_Write_Bin_To_File       : System.Address;
      Tidl_Read_Bin_From_File      : System.Address;
      Stats                        : System.Address;
      Target_Priority              : int;
      Core_Num                     : Unsigned_32;
      Core_Start_Idx               : Integer_32;
      Release_Io_Tensors_At_Create : Integer_32;
      Trace_Subgraph_Name          : Ad_Dizisi;
      Force_Negative_Test          : Unsigned_32;
      Temp_Buffer_Dir              : Ad_Dizisi;
   end record with Convention => C;
   for Params use record
      Net_Ptr                      at    0 range 0 .. 63;
      Io_Buf_Desc_Ptr              at    8 range 0 .. 63;
      Net_Capacity                 at   16 range 0 .. 31;
      Io_Capacity                  at   20 range 0 .. 31;
      Flow_Ctrl                    at   24 range 0 .. 31;
      Trace_Log_Level              at   28 range 0 .. 31;
      Trace_Write_Level            at   32 range 0 .. 31;
      Dump_Net_Init_Backup_Data    at   36 range 0 .. 31;
      Trace_Base_Name              at   40 range 0 .. 4095;
      Quant_Range_Expansion_Factor at  552 range 0 .. 31;
      Quant_Range_Update_Factor    at  556 range 0 .. 31;
      Max_Pre_Empt_Delay           at  560 range 0 .. 31;
      Tidl_Vprintf                 at  568 range 0 .. 63;
      Tidl_Write_Bin_To_File       at  576 range 0 .. 63;
      Tidl_Read_Bin_From_File      at  584 range 0 .. 63;
      Stats                        at  592 range 0 .. 63;
      Target_Priority              at  600 range 0 .. 31;
      Core_Num                     at  604 range 0 .. 31;
      Core_Start_Idx               at  608 range 0 .. 31;
      Release_Io_Tensors_At_Create at  612 range 0 .. 31;
      Trace_Subgraph_Name          at  616 range 0 .. 4095;
      Force_Negative_Test          at 1128 range 0 .. 31;
      Temp_Buffer_Dir              at 1132 range 0 .. 4095;
   end record;
   for Params'Size use 1648 * 8;

   --  Rust gibi: yapılar TIDLRT_set*Default'tan önce sıfırla doldurulur (fonksiyonun dokunmadığı alan çöp kalmasın).
   type Params_Baytlari is array (1 .. 1648) of Unsigned_8;
   type Tensor_Baytlari is array (1 .. 616) of Unsigned_8;
   function Sifir_Params is new Ada.Unchecked_Conversion (Params_Baytlari, Params);
   function Sifir_Tensor is new Ada.Unchecked_Conversion (Tensor_Baytlari, Tensor);
   type Tensor_Dizisi is array (Positive range <>) of aliased System.Address with Convention => C;

   type Set_Params_Fn is access function (P : access Params) return int with Convention => C;
   type Create_Fn is access function (P : access Params; T : access System.Address) return int with Convention => C;
   type Invoke_Fn is access function (T : System.Address; Gir, Cik : System.Address) return int
     with Convention => C;
   type Tensor_Default_Fn is access function (T : access Tensor) return int with Convention => C;
   type Delete_Fn is access function (T : System.Address) return int with Convention => C;

   function Adr_Set is new Ada.Unchecked_Conversion (System.Address, Set_Params_Fn);
   function Adr_Create is new Ada.Unchecked_Conversion (System.Address, Create_Fn);
   function Adr_Invoke is new Ada.Unchecked_Conversion (System.Address, Invoke_Fn);
   function Adr_Tdef is new Ada.Unchecked_Conversion (System.Address, Tensor_Default_Fn);
   function Adr_Delete is new Ada.Unchecked_Conversion (System.Address, Delete_Fn);

   type Bayt_Erisim is access Stream_Element_Array;
   type Kayan_Erisim is access Kayan_Dizisi;

   --  Durum (süreç başına tek model)
   Kutuphane      : Dinamik.Kutuphane := Dinamik.Bos;
   Invoke         : Invoke_Fn;
   Tensor_Default : Tensor_Default_Fn;
   Delete         : Delete_Fn;
   Tutamac        : System.Address := System.Null_Address;
   Ag, Io         : Bayt_Erisim;
   Istatistik     : aliased Perf_Stats;
   --  TIDL'in kendi zaman damgaları (Perf_Stats): giriş kopyası, C7x işleme, çıkış kopyası. Toplamlar Kapat'ta
   --  DRONE_TIDL_ISTAT tanımlıysa yazılır (birim TIDL'in saatidir; duvar saatiyle oranlanarak yorumlanır).
   Top_Giris, Top_Islem, Top_Cikis : Long_Float := 0.0;
   Istat_Sayi : Natural := 0;
   Giris_Kopya    : Kayan_Erisim;
   --  uint8 girişli derleme (artifacts/giris_uint8 işareti, araclar/onnx_uint8_giris.py): arabellek 4 kat küçük,
   --  float32→sabit nokta çevirisi ana işlemcide yapılmaz. İşaret yoksa float32 (eski derlemeler).
   type Bayt_Dizisi_U8 is array (Natural range <>) of aliased Unsigned_8 with Convention => C;
   type Bayt_U8_Erisim is access Bayt_Dizisi_U8;
   Giris_U8       : Bayt_U8_Erisim;
   Cikis_Tampon   : Kayan_Erisim;

   type Cikis_Bilgisi is record
      Ad       : String (1 .. 8);
      Ad_Uzun  : Natural;
      Bas, Uzn : Natural;
   end record;
   Duzen : array (1 .. 9) of Cikis_Bilgisi;

   --  İkinci oturum (sınıflandırıcı)
   Tutamac_2   : System.Address := System.Null_Address;
   Ag_2, Io_2  : Bayt_Erisim;
   Istat_2     : aliased Perf_Stats;
   Giris_2     : Bayt_U8_Erisim;
   Cikis_2     : Kayan_Erisim;

   procedure Ad_Yaz (Hedef : out Ad_Dizisi; Ad : String) is
   begin
      Hedef := (others => nul);
      for I in Ad'Range loop
         exit when I - Ad'First >= String_Size - 1;
         Hedef (I - Ad'First) := To_C (Ad (I));
      end loop;
   end Ad_Yaz;

   function Dosya_Oku_Tum (Yol : String) return Bayt_Erisim is
      use Ada.Streams.Stream_IO;
      F : File_Type;
      B : Bayt_Erisim;
      Son : Stream_Element_Offset;
   begin
      Open (F, In_File, Yol);
      B := new Stream_Element_Array (1 .. Stream_Element_Offset (Size (F)));
      Read (F, B.all, Son);
      Close (F);
      return B;
   exception
      when others =>
         raise Tidl_Hatasi with Yol & " okunamadı";
   end Dosya_Oku_Tum;

   --  TI'nin TIDL_readBinFromFile karşılığı: dosyayı verilen arabelleğe oku (C'den çağrılır).
   function Dosya_Oku (Ad : chars_ptr; Adres : System.Address; Boyut, Adet : int) return int
     with Convention => C;
   function Dosya_Oku (Ad : chars_ptr; Adres : System.Address; Boyut, Adet : int) return int is
      use Ada.Streams.Stream_IO;
      Yol : constant String := Value (Ad);
      N   : constant Stream_Element_Offset := Stream_Element_Offset (Boyut) * Stream_Element_Offset (Adet);
      F   : File_Type;
   begin
      Open (F, In_File, Yol);
      declare
         Hedef : Stream_Element_Array (1 .. Stream_Element_Offset'Min (N, Stream_Element_Offset (Size (F))))
           with Import, Address => Adres;
         Son : Stream_Element_Offset;
      begin
         Read (F, Hedef, Son);
      end;
      Close (F);
      return 0;
   exception
      when others =>
         return -1;
   end Dosya_Oku;

   function Kutuphane_Ac return Dinamik.Kutuphane is
      Adaylar : constant array (1 .. 3) of access constant String :=
        (new String'("libvx_tidl_rt.so"), new String'("/usr/lib/libvx_tidl_rt.so"),
         new String'("/usr/lib/libvx_tidl_rt.so.1.0"));
      K : Dinamik.Kutuphane;
   begin
      if Ada.Environment_Variables.Exists ("DRONE_TIDL_LIB") then
         K := Dinamik.Ac (Ada.Environment_Variables.Value ("DRONE_TIDL_LIB"));
         if Dinamik.Acik (K) then
            Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error,
              "TIDL kütüphanesi: " & Ada.Environment_Variables.Value ("DRONE_TIDL_LIB"));
            return K;
         end if;
      end if;
      for A of Adaylar loop
         K := Dinamik.Ac (A.all);
         if Dinamik.Acik (K) then
            Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error, "TIDL kütüphanesi: " & A.all);
            return K;
         end if;
      end loop;
      raise Tidl_Hatasi with "libvx_tidl_rt.so açılamadı (" & Dinamik.Son_Hata
        & "). Yapay zekâ paketi (t3-gem-o1-edgeai) kurulu mu? DRONE_TIDL_LIB ile yol verilebilir.";
   end Kutuphane_Ac;

   procedure Yukle (Artifacts : String; Boyut : Positive) is
      use Ada.Directories;
      Set_Params : Set_Params_Fn;
      Create     : Create_Fn;
      P          : aliased Params := Sifir_Params ((others => 0));
      T          : aliased System.Address := System.Null_Address;
      Durum      : int;
      Konum      : Natural := 0;
      Adim       : constant array (1 .. 3) of Positive := (8, 16, 32);
      Kanal      : constant array (1 .. 3) of Positive := (4, 1, 1);
   begin
      Kutuphane := Kutuphane_Ac;
      Set_Params := Adr_Set (Dinamik.Sembol (Kutuphane, "TIDLRT_setParamsDefault"));
      Create := Adr_Create (Dinamik.Sembol (Kutuphane, "TIDLRT_create"));
      Invoke := Adr_Invoke (Dinamik.Sembol (Kutuphane, "TIDLRT_invoke"));
      Tensor_Default := Adr_Tdef (Dinamik.Sembol (Kutuphane, "TIDLRT_setTensorDefault"));
      Delete := Adr_Delete (Dinamik.Sembol (Kutuphane, "TIDLRT_delete"));

      Ag := Dosya_Oku_Tum (Compose (Artifacts, "subgraph_0_tidl_net.bin"));
      Io := Dosya_Oku_Tum (Compose (Artifacts, "subgraph_0_tidl_io_1.bin"));

      if Set_Params (P'Access) /= 0 then
         raise Tidl_Hatasi with "TIDLRT_setParamsDefault başarısız";
      end if;
      P.Stats := Istatistik'Address;
      P.Net_Capacity := Integer_32 (Ag'Length);
      P.Net_Ptr := Ag (Ag'First)'Address;
      P.Io_Capacity := Integer_32 (Io'Length);
      P.Io_Buf_Desc_Ptr := Io (Io'First)'Address;
      P.Tidl_Read_Bin_From_File := Dosya_Oku'Address;
      P.Trace_Log_Level :=
        (if Ada.Environment_Variables.Exists ("DRONE_TIDL_IZ")
         then Integer_32'Value (Ada.Environment_Variables.Value ("DRONE_TIDL_IZ")) else 0);
      P.Trace_Write_Level := 0;
      --  Hızlandırıcı çekirdeği (AM67A'da iki C7x): DRONE_TIDL_CORE_NUM / DRONE_TIDL_CORE_START verilmezse
      --  TIDLRT_setParamsDefault'un değerleri kalır. Seçilen değerler her zaman yazılır (hangi çekirdek?).
      if Ada.Environment_Variables.Exists ("DRONE_TIDL_CORE_NUM") then
         P.Core_Num := Unsigned_32'Value (Ada.Environment_Variables.Value ("DRONE_TIDL_CORE_NUM"));
      end if;
      if Ada.Environment_Variables.Exists ("DRONE_TIDL_CORE_START") then
         P.Core_Start_Idx := Integer_32'Value (Ada.Environment_Variables.Value ("DRONE_TIDL_CORE_START"));
      end if;
      Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error,
        "TIDL çekirdek ayarı: core_num" & P.Core_Num'Image & ", core_start_idx" & P.Core_Start_Idx'Image
        & ", target_priority" & P.Target_Priority'Image);
      Ad_Yaz (P.Trace_Subgraph_Name, "subgraph_0");

      Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error, "TIDLRT_create çağrılıyor (model hızlandırıcıya yükleniyor)…");
      Durum := Create (P'Access, T'Access);
      if Durum /= 0 or else T = System.Null_Address then
         raise Tidl_Hatasi with "TIDLRT_create başarısız (durum" & Durum'Image
           & "). Hızlandırıcı çekirdekleri çalışıyor mu (ls /sys/class/remoteproc), sudo ile mi çalıştırıldı?";
      end if;
      Tutamac := T;

      for S in 1 .. 3 loop
         declare
            N : constant Natural := Boyut / Adim (S);
         begin
            for C in 1 .. 3 loop
               declare
                  Kok : constant String :=
                    (case C is when 1 => "kutu", when 2 => "guven", when others => "sinif");
                  Sayi : constant String := Adim (S)'Image;
                  Ad   : constant String := Kok & Sayi (Sayi'First + 1 .. Sayi'Last);
                  I    : constant Positive := 3 * (S - 1) + C;
               begin
                  Duzen (I).Ad := (others => ' ');
                  Duzen (I).Ad (1 .. Ad'Length) := Ad;
                  Duzen (I).Ad_Uzun := Ad'Length;
                  Duzen (I).Bas := Konum;
                  Duzen (I).Uzn := Kanal (C) * N * N;
                  Konum := Konum + Duzen (I).Uzn;
               end;
            end loop;
         end;
      end loop;
      Giris_Kopya := new Kayan_Dizisi (0 .. 3 * Boyut * Boyut - 1);
      if Exists (Compose (Artifacts, "giris_uint8")) then
         Giris_U8 := new Bayt_Dizisi_U8 (0 .. 3 * Boyut * Boyut - 1);
         Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error, "TIDL girişi: uint8");
      end if;
      Cikis_Tampon := new Kayan_Dizisi (0 .. Konum - 1);
   end Yukle;

   --  Giris_B boş değilse bayt giriş oradan doğrudan verilir (Giris kullanılmaz); değilse Giris (kayan sayı).
   procedure Calistir_Ortak (Giris : Kayan_Dizisi; Giris_B : System.Address; Cikislar : out Kayan_Dizisi) is
      Gt  : aliased Tensor := Sifir_Tensor ((others => 0));
      Ct  : array (1 .. 9) of aliased Tensor := (others => Sifir_Tensor ((others => 0)));
      Gir : aliased Tensor_Dizisi (1 .. 1);
      Cik : aliased Tensor_Dizisi (1 .. 9);
      Durum : int;

      procedure Hazirla_T (T : in out Tensor; Ad : String; Adres : System.Address; Boyut : Integer_32;
                           Tip : Integer_32 := TIDLRT_FLOAT32) is
         Tmp : aliased Tensor := T;
      begin
         if Tensor_Default (Tmp'Access) /= 0 then
            raise Tidl_Hatasi with "TIDLRT_setTensorDefault başarısız";
         end if;
         Tmp.Layout := TIDLRT_LT_NCHW;
         Tmp.Buffer_Size := Boyut;
         Ad_Yaz (Tmp.Name, Ad);
         Tmp.Element_Type := Tip;
         Tmp.Ptr := Adres;
         T := Tmp;
      end Hazirla_T;
   begin
      if Tutamac = System.Null_Address then
         raise Tidl_Hatasi with "model yüklenmedi";
      end if;
      if Giris_B /= System.Null_Address then
         --  Bayt giriş doğrudan (Calistir_U8): çeviri ve kopya yok.
         Hazirla_T (Gt, "images", Giris_B, Integer_32 (Giris_U8'Length), TIDLRT_UINT8);
      elsif Giris_U8 /= null then
         --  Ön işleme 0–255 tam sayı değerli kayan sayı üretir; doğrudan bayta çevrilir (kayıp yok).
         --  Unsigned_8 (Float) GNAT'ta yuvarlama kodu üretir, vektörlenmez (~4 ms). Bunun yerine 2**23 hilesi:
         --  0 ≤ x < 2**23 tam sayısı için x + 2**23'ün bit deseninin alt baytı x'in kendisidir.
         declare
            pragma Suppress (All_Checks);
            function Bit is new Ada.Unchecked_Conversion (Float, Unsigned_32);
            Fark : constant Integer := Giris'First - Giris_U8'First;
         begin
            for I in Giris_U8'Range loop
               Giris_U8 (I) := Unsigned_8 (Bit (Giris (I + Fark) + 8_388_608.0) and 16#FF#);
            end loop;
         end;
         Hazirla_T (Gt, "images", Giris_U8 (Giris_U8'First)'Address, Integer_32 (Giris_U8'Length), TIDLRT_UINT8);
      else
         Giris_Kopya.all := Giris;
         Hazirla_T (Gt, "images", Giris_Kopya (Giris_Kopya'First)'Address, Integer_32 (Giris_Kopya'Length));
      end if;
      for I in 1 .. 9 loop
         Hazirla_T (Ct (I), Duzen (I).Ad (1 .. Duzen (I).Ad_Uzun),
                    Cikis_Tampon (Duzen (I).Bas)'Address, -1);
         Cik (I) := Ct (I)'Address;
      end loop;
      Gir (1) := Gt'Address;
      Durum := Invoke (Tutamac, Gir (1)'Address, Cik (1)'Address);
      if Durum /= 0 then
         raise Tidl_Hatasi with "TIDLRT_invoke başarısız (durum" & Durum'Image & ")";
      end if;
      Cikislar := Cikis_Tampon.all;
      if Istat_Sayi < Natural'Last then
         Top_Giris := Top_Giris + Long_Float (Istatistik.B - Istatistik.A);
         Top_Islem := Top_Islem + Long_Float (Istatistik.D - Istatistik.C);
         Top_Cikis := Top_Cikis + Long_Float (Istatistik.F - Istatistik.E);
         Istat_Sayi := Istat_Sayi + 1;
      end if;
   end Calistir_Ortak;

   procedure Calistir (Giris : Kayan_Dizisi; Cikislar : out Kayan_Dizisi) is
   begin
      Calistir_Ortak (Giris, System.Null_Address, Cikislar);
   end Calistir;

   function Giris_Uint8 return Boolean is (Giris_U8 /= null);

   procedure Calistir_U8 (Giris : Bayt_Dizisi; Cikislar : out Kayan_Dizisi) is
      Bos : constant Kayan_Dizisi (1 .. 0) := (others => 0.0);
   begin
      if Giris'Length /= Giris_U8'Length then
         raise Tidl_Hatasi with "bayt giriş uzunluğu yanlış";
      end if;
      Calistir_Ortak (Bos, Giris (Giris'First)'Address, Cikislar);
   end Calistir_U8;

   procedure Kapat is
      Durum : int with Unreferenced;
   begin
      if Ada.Environment_Variables.Exists ("DRONE_TIDL_ISTAT") and then Istat_Sayi > 0 then
         declare
            N : constant Long_Float := Long_Float (Istat_Sayi);
         begin
            Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error,
              "TIDL istatistik (" & Istat_Sayi'Image & " çağrı, ortalama, TIDL saat birimi): giriş kopyası"
              & Long_Float'Image (Top_Giris / N) & ", C7x işleme" & Long_Float'Image (Top_Islem / N)
              & ", çıkış kopyası" & Long_Float'Image (Top_Cikis / N));
         end;
      end if;
      if Tutamac_2 /= System.Null_Address then
         Durum := Delete (Tutamac_2);
         Tutamac_2 := System.Null_Address;
      end if;
      if Tutamac /= System.Null_Address then
         Durum := Delete (Tutamac);
         Tutamac := System.Null_Address;
      end if;
   end Kapat;

   function Yuklu return Boolean is (Tutamac /= System.Null_Address);

   function Ikinci_Yuklu return Boolean is (Tutamac_2 /= System.Null_Address);

   procedure Ikinci_Yukle (Artifacts : String; Giris_Uzun, Cikis_Uzun : Positive) is
      use Ada.Directories;
      Set_Params : Set_Params_Fn;
      Create     : Create_Fn;
      P          : aliased Params := Sifir_Params ((others => 0));
      T          : aliased System.Address := System.Null_Address;
      Durum      : int;
   begin
      if not Dinamik.Acik (Kutuphane) then
         raise Tidl_Hatasi with "ikinci model: önce asıl model yüklenmeli";
      end if;
      if not Exists (Compose (Artifacts, "giris_uint8")) then
         raise Tidl_Hatasi with "ikinci model uint8 girişli derlenmeli (" & Artifacts & "/giris_uint8 yok)";
      end if;
      Set_Params := Adr_Set (Dinamik.Sembol (Kutuphane, "TIDLRT_setParamsDefault"));
      Create := Adr_Create (Dinamik.Sembol (Kutuphane, "TIDLRT_create"));
      Ag_2 := Dosya_Oku_Tum (Compose (Artifacts, "subgraph_0_tidl_net.bin"));
      Io_2 := Dosya_Oku_Tum (Compose (Artifacts, "subgraph_0_tidl_io_1.bin"));
      if Set_Params (P'Access) /= 0 then
         raise Tidl_Hatasi with "TIDLRT_setParamsDefault başarısız (ikinci model)";
      end if;
      P.Stats := Istat_2'Address;
      P.Net_Capacity := Integer_32 (Ag_2'Length);
      P.Net_Ptr := Ag_2 (Ag_2'First)'Address;
      P.Io_Capacity := Integer_32 (Io_2'Length);
      P.Io_Buf_Desc_Ptr := Io_2 (Io_2'First)'Address;
      P.Tidl_Read_Bin_From_File := Dosya_Oku'Address;
      P.Trace_Log_Level := 0;
      P.Trace_Write_Level := 0;
      Ad_Yaz (P.Trace_Subgraph_Name, "subgraph_0");
      Durum := Create (P'Access, T'Access);
      if Durum /= 0 or else T = System.Null_Address then
         raise Tidl_Hatasi with "TIDLRT_create başarısız (ikinci model, durum" & Durum'Image & ")";
      end if;
      Tutamac_2 := T;
      Giris_2 := new Bayt_Dizisi_U8 (0 .. Giris_Uzun - 1);
      Cikis_2 := new Kayan_Dizisi (0 .. Cikis_Uzun - 1);
      Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error, "ikinci model yüklendi: " & Artifacts);
   end Ikinci_Yukle;

   procedure Ikinci_Calistir (Kirpma : Bayt_Dizisi; Logit : out Kayan_Dizisi) is
      Gt, Ct : aliased Tensor := Sifir_Tensor ((others => 0));
      Gir, Cik : aliased Tensor_Dizisi (1 .. 1);
      Durum : int;
   begin
      if Tutamac_2 = System.Null_Address then
         raise Tidl_Hatasi with "ikinci model yüklenmedi";
      elsif Kirpma'Length /= Giris_2'Length or else Logit'Length /= Cikis_2'Length then
         raise Tidl_Hatasi with "ikinci model: giriş/çıkış uzunluğu yanlış";
      end if;
      for I in Kirpma'Range loop
         Giris_2 (Giris_2'First + (I - Kirpma'First)) := Kirpma (I);
      end loop;
      if Tensor_Default (Gt'Access) /= 0 or else Tensor_Default (Ct'Access) /= 0 then
         raise Tidl_Hatasi with "TIDLRT_setTensorDefault başarısız";
      end if;
      Gt.Layout := TIDLRT_LT_NCHW;
      Gt.Buffer_Size := Integer_32 (Giris_2'Length);
      Ad_Yaz (Gt.Name, "kirpma");
      Gt.Element_Type := TIDLRT_UINT8;
      Gt.Ptr := Giris_2 (Giris_2'First)'Address;
      Ct.Layout := TIDLRT_LT_NCHW;
      Ct.Buffer_Size := -1;
      Ad_Yaz (Ct.Name, "logit");
      Ct.Element_Type := TIDLRT_FLOAT32;
      Ct.Ptr := Cikis_2 (Cikis_2'First)'Address;
      Gir (1) := Gt'Address;
      Cik (1) := Ct'Address;
      Durum := Invoke (Tutamac_2, Gir (1)'Address, Cik (1)'Address);
      if Durum /= 0 then
         raise Tidl_Hatasi with "TIDLRT_invoke başarısız (ikinci model, durum" & Durum'Image & ")";
      end if;
      Logit := Cikis_2.all;
   end Ikinci_Calistir;

end Tidl_Rt;
