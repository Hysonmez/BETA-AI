--  `drone_ada canli`: kartta canlı kamera → hazırlama → TIDL (C7x/MMA) → takip → çok ufuklu rota tahmini
--  ve isabet ölçümü → çizim → (isteğe bağlı) Mac'e canlı yayın. rust/calistir/src/canli.rs karşılığı
--  (aynı seçenekler, varsayılanlar, ölçümler ve özet JSON alanları).
--
--    drone_ada canli --artifacts <klasör> [--kaynak pocket|telefon] [--cihaz /dev/video2] [--port 18765]
--                    [--yayin HOST:PORT] [--bit-hizi 2500000] [--kare N] [--sonuc canli_ozet.json]
--                    [--boyut 640] [--boru "<gst> ! appsink name=al" --bicim jpeg|nv12]
--
--  Kaynaklar:
--    pocket  : V4L2 UVC MJPEG 1920×1080 → libjpeg-turbo ile DCT'de yarım boy (960×540) çözme
--    telefon : Gemstone Kamera uygulaması (adb forward tcp:<port> tcp:8765) H.264 → Wave5 donanım çözücü →
--              VPAC ölçekleyici (tiovxmultiscaler) 640×360 NV12 → RGB
--  İki görev: kamera (çek + çöz + hazırla) ve ana (TIDL + takip + rota + çizim + yayın). Ana döngü her zaman
--  en taze kareyi alır; yetişemediği kareler atlanır (gecikme birikmez).
--  Yayın: H.264 (Wave5 kodlayıcı) MPEG-TS, UDP. Mac'te: `ffplay -fflags nobuffer -flags low_delay udp://@:5000`

package Canli is

   --  Seçenekleri Ada.Command_Line'dan kendisi okur (1. argüman "canli"). Hatada istisna fırlatır
   --  (drone_ada ana yordamı iletiyi yazar, hızlandırıcıyı kapatır).
   procedure Calistir;

end Canli;
