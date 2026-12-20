--  Kaynak UTF-8; metin sabitlerindeki Türkçe harfler bayt bayt (UTF-8 olarak) çıksın diye: -gnatW8 altında
--  Latin-1 dışı harfler derlenmez, Latin-1 içindekiler tek bayta (UTF-8 olmayan) dönerdi.
pragma Wide_Character_Encoding (BRACKETS);

with Ada.Unchecked_Conversion;
with Interfaces;
with Interfaces.C; use Interfaces.C;
with Dinamik;
with Drone_Spark.Piksel;

package body Tjpeg is

   use type System.Address;

   TJPF_RGB       : constant := 0;
   TJFLAG_FASTDCT : constant := 2048;

   type Init_Fn is access function return System.Address with Convention => C;
   type Baslik_Fn is access function
     (T : System.Address; Jpeg : System.Address; Uzun : unsigned_long;
      En, Boy, Alt, Renk : access int) return int with Convention => C;
   type Coz_Fn is access function
     (T : System.Address; Jpeg : System.Address; Uzun : unsigned_long; Hedef : System.Address;
      En, Adim, Boy, Bicim, Bayrak : int) return int with Convention => C;
   type Yok_Et_Fn is access function (T : System.Address) return int with Convention => C;

   function To_Init is new Ada.Unchecked_Conversion (System.Address, Init_Fn);
   function To_Baslik is new Ada.Unchecked_Conversion (System.Address, Baslik_Fn);
   function To_Coz is new Ada.Unchecked_Conversion (System.Address, Coz_Fn);
   function To_Yok_Et is new Ada.Unchecked_Conversion (System.Address, Yok_Et_Fn);

   --  Kütüphane süreç boyunca açık kalır (bir kez yüklenir).
   Kutuphane : Dinamik.Kutuphane := Dinamik.Bos;
   F_Baslik  : Baslik_Fn;
   F_Coz     : Coz_Fn;
   F_Yok_Et  : Yok_Et_Fn;
   F_Init    : Init_Fn;

   procedure Yukle is
   begin
      if Dinamik.Acik (Kutuphane) then
         return;
      end if;
      Kutuphane := Dinamik.Ac ("libturbojpeg.so.0", Dinamik.RTLD_NOW);
      if not Dinamik.Acik (Kutuphane) then
         raise Jpeg_Hatasi with "libturbojpeg.so.0 açılamadı (kartta: sudo apt install libturbojpeg): "
           & Dinamik.Son_Hata;
      end if;
      F_Init   := To_Init (Dinamik.Sembol (Kutuphane, "tjInitDecompress"));
      F_Baslik := To_Baslik (Dinamik.Sembol (Kutuphane, "tjDecompressHeader3"));
      F_Coz    := To_Coz (Dinamik.Sembol (Kutuphane, "tjDecompress2"));
      F_Yok_Et := To_Yok_Et (Dinamik.Sembol (Kutuphane, "tjDestroy"));
   end Yukle;

   procedure Ac (C : out Cozucu) is
   begin
      Yukle;
      C.Tutamac := F_Init.all;
      if C.Tutamac = System.Null_Address then
         raise Jpeg_Hatasi with "tjInitDecompress başarısız";
      end if;
   end Ac;

   procedure Kapat (C : in out Cozucu) is
      R : int with Unreferenced;
   begin
      if C.Tutamac /= System.Null_Address then
         R := F_Yok_Et (C.Tutamac);
         C.Tutamac := System.Null_Address;
      end if;
   end Kapat;

   procedure Coz
     (C      : Cozucu;
      Jpeg   : Bayt_Dizisi;
      Bolen  : Positive;
      Cikti  : in out Tampon.Bayt_Erisim;
      En     : out Natural;
      Boy    : out Natural)
   is
      E, H, Alt, Renk : aliased int := 0;
      B : constant int := int (Bolen);
   begin
      En := 0;
      Boy := 0;
      if Jpeg'Length = 0
        or else F_Baslik (C.Tutamac, Jpeg (Jpeg'First)'Address, unsigned_long (Jpeg'Length),
                          E'Access, H'Access, Alt'Access, Renk'Access) /= 0
        or else E <= 0 or else H <= 0
      then
         raise Jpeg_Hatasi with "JPEG başlığı okunamadı";
      end if;
      --  TurboJPEG ölçekli boyutu yukarı yuvarlar: TJSCALED(d, 1/b) = (d + b - 1) / b
      declare
         Se : constant int := (E + B - 1) / B;
         Sh : constant int := (H + B - 1) / B;
      begin
         Tampon.Boyutla (Cikti, Natural (Se) * Natural (Sh) * 3);
         if F_Coz (C.Tutamac, Jpeg (Jpeg'First)'Address, unsigned_long (Jpeg'Length),
                   Cikti (Cikti'First)'Address, Se, 0, Sh, TJPF_RGB, TJFLAG_FASTDCT) /= 0
         then
            raise Jpeg_Hatasi with "JPEG çözülemedi";
         end if;
         En := Natural (Se);
         Boy := Natural (Sh);
      end;
   end Coz;

   procedure Nv12_Rgb
     (Nv12  : Bayt_Dizisi;
      En    : Positive;
      Boy   : Positive;
      Adim  : Positive;
      Cikti : in out Tampon.Bayt_Erisim)
   is
      package P renames Drone_Spark.Piksel;
   begin
      --  Kanıtlı çekirdek denetimsiz (-gnatp) derlenir: ön koşulu burada çalışma anında sına.
      if En > En_Buyuk_Kenar or else Boy > En_Buyuk_Kenar or else Adim > En_Buyuk_Kenar
        or else En mod 2 /= 0 or else Adim < En
        or else P.Uzun (Nv12'Length) < P.Nv12_Uzunlugu (En, Boy, Adim)
      then
         raise Jpeg_Hatasi with "NV12 kare boyutu uyumsuz (en" & En'Image & ", boy" & Boy'Image
           & ", adım" & Adim'Image & ", bayt" & Nv12'Length'Image & ")";
      end if;
      Tampon.Boyutla (Cikti, En * Boy * 3);
      P.Nv12_Rgb (Nv12, En, Boy, Adim, Cikti.all);
   end Nv12_Rgb;

end Tjpeg;
