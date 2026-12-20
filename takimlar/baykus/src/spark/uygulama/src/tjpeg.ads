--  libjpeg-turbo (TurboJPEG API, libturbojpeg.so.0) ile JPEG çözme; çalışma anında açılır
--  (rust/calistir/src/jpeg.rs karşılığı). Kartta JPEG çözen donanım yok (Wave5 yalnız H.264/HEVC).
--  TurboJPEG DCT aşamasında 1/2 ölçekte çözebildiği için 1080p MJPEG kare doğrudan 960×540 elde edilir.
--  Kartta: `sudo apt install libturbojpeg`.

with System;
with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Tampon;

package Tjpeg is

   Jpeg_Hatasi : exception;

   type Cozucu is private;

   --  Kütüphaneyi açar ve çözücü tutamacı oluşturur; yoksa Jpeg_Hatasi (Türkçe ileti).
   procedure Ac (C : out Cozucu);
   procedure Kapat (C : in out Cozucu);

   --  JPEG'i RGB olarak çözer; Bolen 1, 2, 4 ya da 8 (DCT ölçekleme). Cikti tam En*Boy*3 bayta
   --  boyutlanır (gerekirse yeniden ayrılır). Hata: Jpeg_Hatasi.
   procedure Coz
     (C      : Cozucu;
      Jpeg   : Bayt_Dizisi;
      Bolen  : Positive;
      Cikti  : in out Tampon.Bayt_Erisim;
      En     : out Natural;
      Boy    : out Natural);

   --  NV12 (Y düzlemi + iç içe UV) → RGB, BT.601 sınırlı aralık (OpenCV COLOR_YUV2RGB_NV12 katsayıları).
   --  Adim: satır başına bayt (çözücü hizalama yapmış olabilir). Cikti tam En*Boy*3 bayta boyutlanır.
   procedure Nv12_Rgb
     (Nv12  : Bayt_Dizisi;
      En    : Positive;
      Boy   : Positive;
      Adim  : Positive;
      Cikti : in out Tampon.Bayt_Erisim);

private
   type Cozucu is record
      Tutamac : System.Address := System.Null_Address;
   end record;
end Tjpeg;
