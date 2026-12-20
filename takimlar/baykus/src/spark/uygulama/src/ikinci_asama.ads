--  İkinci aşama sınıflandırıcı (drone / kuş / diğer): rust/calistir/src/ikinci_asama.rs karşılığı (30.11.2026).
--  Tespit adaylarını (skor >= Alt) çevresiyle kare kırpar (kenar = 2,5 × max(w, h), en az 24 px, görüntü dışı 114
--  gri), 48×48'e indirir (eğitimdeki cv2.INTER_AREA ağırlıkları; büyütmede çift doğrusal), BGR CHW bayt olarak
--  ikinci TIDL oturumuna verir; skor × p(drone)^Us. Amaç kuşu drone sanmayı azaltmak.

with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Drone_Spark.Geometri;

package Ikinci_Asama is

   procedure Yukle (Artifacts : String; Us : Float := 1.0; Alt : Float := 0.3);

   function Yuklu return Boolean;

   --  Veri: En × Boy × 3 bayt (RGB). Tespit (1 .. Sayi) skorları yerinde düzeltilir.
   procedure Yeniden
     (Veri   : Bayt_Dizisi;
      En     : Positive;
      Boy    : Positive;
      Tespit : in out Drone_Spark.Geometri.Tespit_Dizisi;
      Sayi   : Natural);

   function Aday_Sayisi return Natural;

   --  Kirp'in okuyacağı görüntü bölgesi [X0, X1) × [Y0, Y1) (kenar payıyla; görüntüye kırpılmamış). NV12 canlı
   --  kipte yalnız bu bölge RGB'ye çevrilir (08.12.2026).
   procedure Kirpma_Bolgesi (K : Drone_Spark.Geometri.Kutu; X0, Y0, X1, Y1 : out Long_Long_Integer);

   --  Tek kutu için p(drone) (canlı kip doğrulama katmanı 2; skor değiştirilmez). Veri RGB.
   function P_Drone
     (Veri : Bayt_Dizisi;
      En   : Positive;
      Boy  : Positive;
      K    : Drone_Spark.Geometri.Kutu) return Float;

end Ikinci_Asama;
