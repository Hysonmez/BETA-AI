--  GStreamer'ı çalışma anında açan ince katman (libgstreamer-1.0 / libgstapp-1.0, dlopen):
--  rust/calistir/src/gst.rs karşılığı. Kartın video donanımı (Wave5 H.264/HEVC çözücü-kodlayıcı), görüntü
--  ölçekleyicisi (VPAC, tiovx eklentileri) ve V4L2 kameraları GStreamer üzerinden kullanılır. Derleme anında
--  GStreamer'a bağlanmaz; kütüphane yalnız `drone_ada canli` çalışınca yüklenir.

with System;
with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Tampon;

package Gst is

   Gst_Hatasi : exception;

   --  Kütüphaneleri açar ve gst_init çağırır (bir kez). Yoksa Gst_Hatasi (Türkçe ileti).
   procedure Yukle;

   --  Çalışan bir boru hattı ve uygulama tarafındaki öğesi (appsink ya da appsrc). Değer olarak
   --  kopyalanabilir (yalnız göstericiler); appsink/appsrc çağrıları GStreamer'da iş parçacığı güvenli.
   type Boru_Hatti is private;

   function Acik (B : Boru_Hatti) return Boolean;

   --  Girişli boru hattı: sonunda `appsink name=al` olmalı.
   function Giris (Tanim : String) return Boru_Hatti;

   --  Çıkışlı boru hattı: başında `appsrc name=ver` olmalı.
   function Cikis (Tanim : String) return Boru_Hatti;

   --  appsink'ten bir kare çeker (en çok Zaman_Asimi bekler). Akış bittiyse ya da kare yoksa Var = False.
   --  Baytlar Veri (0 .. Uzunluk - 1) içine kopyalanır (Veri gerekirse büyütülür); En/Boy caps'ten
   --  (yoksa 0).
   procedure Cek
     (B           : Boru_Hatti;
      Zaman_Asimi : Duration;
      Veri        : in out Tampon.Bayt_Erisim;
      Uzunluk     : out Natural;
      En, Boy     : out Natural;
      Var         : out Boolean);

   --  appsrc'ye bir kare iter (kopyalar; zaman damgasını appsrc `do-timestamp=true` ile kendisi koyar).
   --  Olmazsa Gst_Hatasi.
   procedure It (B : Boru_Hatti; Veri : Bayt_Dizisi);

   --  Boru hattını "akış bitti" (EOS) gönderip kapatır; kapanış Sinir içinde bitmezse beklemeden döner
   --  (Tamam = False). Kartın ölçekleyici eklentisi (tiovxmultiscaler) EOS'suz NULL geçişinde
   --  takılabiliyor (25.11.2026); gst-launch -e gibi önce EOS gönderilir, kapanış ayrı görevde yapılır.
   --  B kapandıktan sonra açık değildir.
   procedure Kapat (B : in out Boru_Hatti; Sinir : Duration; Tamam : out Boolean);

   --  Sürecin açık TCP soketlerini (AF_INET/AF_INET6, SOCK_STREAM) iki yönde kapatır; kaç tane bulduğunu
   --  döndürür. Süreçte TCP yalnız telefon kaynağının tcpclientsrc'si kullanır; kapatılan soketi okuyan
   --  tcpclientsrc akışı EOS ile bitirir. Yarım işle kapatılan wave5 kod çözücü süreci öldürülemez bırakıyordu
   --  (01.12.2026); akışı önce kesmek kamera uygulamasının durmasıyla aynı, sorunsuz yoldur.
   function Tcp_Soketlerini_Kes return Natural;

   --  Kapat'ın sınırı aşıp arkada takılı bıraktığı görev var mı? Varsa süreç, Ada'nın görev bekleyişine
   --  takılmamak için GNAT.OS_Lib.OS_Exit ile bitirilmelidir (Rust'ta ayrık iş parçacığı süreçle ölür).
   function Takilan_Var return Boolean;

private

   type Boru_Hatti is record
      Hat    : System.Address := System.Null_Address;
      Oge    : System.Address := System.Null_Address;
      Appsrc : Boolean := False;
   end record;

end Gst;
