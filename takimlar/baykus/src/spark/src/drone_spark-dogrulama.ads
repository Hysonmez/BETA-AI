--  Canlı kip doğrulama katmanları (04.12.2026): kilitli hedef "onaylı drone" sayılmadan önce üç ek kapı.
--
--    1 tespit      izleyici kilitli (Izci; başlatma 0,3 / takip 0,1)                      — çağıranda
--    2 görünüm     son P_Penceresi karedeki sınıflandırıcı p(drone) ortalaması >= P_Esik
--    3 süreklilik  iz yaşı >= Yas_Sn ve son Yas_Sn içindeki karelerin >= Doluluk'unda görüldü
--    4 yörünge     kutu en/boy oranının (ln) kareden kareye ortalama oynaması <= Oynama_Esik
--                  (kuşun kanat çırpması silüeti sürekli değiştirir; drone gövdesi sabit kalır)
--
--  Eşikler ayar verisinde seçildi (sınıflandırıcı eğitiminde ve jüri testinde yok): Halmstad doğrulama videoları
--  (10 kuş, 23 drone) + 04.12.2026'dan beri Anti-UAV300 doğrulama dizileri (26 oturum, 3900 kare). Oynama eşiği
--  0,06 → 0,08: yalnız Halmstad'da seçilen 0,06 başka kamerada gerçek drone'u reddediyordu (Anti-UAV doğrulama onayı
--  %64,5 → %79,4; Halmstad kuş onayı %0 → %1,5). Kural: kuş onayı <= %2 iken drone onayı en yüksek.
--  araclar/katman_olc.py + araclar/katman_karar.py. Kural Python'daki (katman_karar.py) ile aynıdır.
--  Kanıt: hiçbir girdi için çalışma anı hatası yok (dizi sınırı, taşma, sıfıra bölme, aralık).

with Drone_Spark.Geometri;
with Drone_Spark.Kestirim;

package Drone_Spark.Dogrulama with SPARK_Mode is

   P_Penceresi       : constant := 15;
   Oran_Penceresi    : constant := 30;
   --  Süreklilik penceresindeki en çok kare (Yas_Sn × kare hızı; 0,5 sn × 120 kare/sn'ye yeter).
   Gorulme_Penceresi : constant := 64;

   subtype Oran01   is Geometri.Oran;
   subtype Log_Oran is Long_Float range -8.0 .. 8.0;
   subtype Oynama_Degeri is Long_Float range 0.0 .. 16.0;

   type Ayar is record
      P_Esik      : Oran01 := 0.3;
      Yas_Sn      : Long_Float range 0.0 .. 10.0 := 0.5;
      Doluluk     : Oran01 := 0.7;
      Oynama_Esik : Oynama_Degeri := 0.08;
   end record;

   function Onerilen return Ayar is (others => <>);

   type Durum is record
      Gorunum    : Boolean := False;   --  katman 2
      Sureklilik : Boolean := False;   --  katman 3
      Yorunge    : Boolean := False;   --  katman 4
      Onay       : Boolean := False;   --  2 ∧ 3 ∧ 4
      P_Ort      : Oran01 := 0.0;
      Oynama     : Oynama_Degeri := 0.0;
      Dolu       : Oran01 := 0.0;
      Yas        : Long_Float range 0.0 .. Kestirim.Zaman_Siniri := 0.0;
   end record;

   type Dogrulayici is private with Default_Initial_Condition;

   function Yeni (A : Ayar) return Dogrulayici;

   --  Kilitsiz kare: süreklilik penceresine "görülmedi" yazılır; pencerede hiç görülme kalmadıysa iz biter.
   procedure Kayip (D : in out Dogrulayici; T : Kestirim.Zaman);

   --  Kilitli kare. Yeni_Iz: izleyici bu karede yeni hedefe başladı (önceki karede iz yoktu).
   --  P: sınıflandırıcının p(drone)'u; Lo: ln(kutu eni / kutu boyu), çağıran [-8, 8]'e kırpar.
   procedure Gorulen
     (D       : in out Dogrulayici;
      T       : Kestirim.Zaman;
      Yeni_Iz : Boolean;
      P       : Oran01;
      Lo      : Log_Oran;
      Sonuc   : out Durum)
   with Post => Sonuc.Onay = (Sonuc.Gorunum and Sonuc.Sureklilik and Sonuc.Yorunge);

private

   type P_Dizisi    is array (1 .. P_Penceresi) of Oran01;
   type Oran_Dizisi is array (1 .. Oran_Penceresi) of Log_Oran;
   type Zaman_Dizisi is array (1 .. Gorulme_Penceresi) of Kestirim.Zaman;
   type Bayrak_Dizisi is array (1 .. Gorulme_Penceresi) of Boolean;

   type Dogrulayici is record
      A        : Ayar;
      Iz_Var   : Boolean := False;
      Iz_Bas   : Kestirim.Zaman := 0.0;
      P        : P_Dizisi := (others => 0.0);
      P_N      : Natural range 0 .. P_Penceresi := 0;
      P_Bas    : Positive range 1 .. P_Penceresi := 1;   --  en eski öğe
      Lo       : Oran_Dizisi := (others => 0.0);
      Lo_N     : Natural range 0 .. Oran_Penceresi := 0;
      Lo_Bas   : Positive range 1 .. Oran_Penceresi := 1;
      Gt       : Zaman_Dizisi := (others => 0.0);
      Gb       : Bayrak_Dizisi := (others => False);
      G_N      : Natural range 0 .. Gorulme_Penceresi := 0;
      G_Bas    : Positive range 1 .. Gorulme_Penceresi := 1;
   end record;

end Drone_Spark.Dogrulama;
