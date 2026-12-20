--  Kısa ufuklu rota tahmini: sabit hız Kalman filtresi — rust/cekirdek/src/kestirim.rs `KalmanCV`
--  karşılığı. Durum [x, y, vx, vy] (piksel, piksel/sn), ölçüm [x, y]. Bütün kayan nokta işlemleri
--  Rust'takiyle aynı sırada yapılır: normal kullanımda sonuç Rust'la bit bit aynıdır
--  (sinama/sinama_izci.adb ile denetlenir).
--
--  Kanıtlanan: hiçbir girdi için çalışma anı hatası (taşma, aralık dışı değer) yok. Bunun için durum
--  ve kovaryans sınırlı alt türlerde tutulur; sınırlar fiziksel değerlerin çok üstündedir. Rust'ta
--  olmayan KORUMALAR (yalnız anlamsız girdilerde devreye girer, normal kullanımda hiç girilmez):
--    * zaman 0 .. 1e6 sn, ivme gürültüsü |.| <= 1e4, ölçüm gürültüsü |.| <= 1e3, ilk konum
--      |.| <= 1e9 aralığına kırpılır; tahmin ufku |.| <= 1e6 sn'ye kırpılır;
--    * |ölçüm| > 1e9 piksel ise ölçüm yok sayılır (durum değişmez);
--    * ilerletme ya da güncelleme sonrası konum/hız |.| > 1e9, kovaryans |.| > 1e20 ya da Kalman
--      kazancı |.| > 1e9 olursa süzgeç o ölçümle yeniden başlatılır (Baslat). Normal kullanımda
--      kovaryans en çok ~1e12 (dakikalarca kayıp), kazanç ~1e2 mertebesindedir.

package Drone_Spark.Kestirim with SPARK_Mode is

   Varsayilan_Ivme  : constant := 400.0;
   Varsayilan_Olcum : constant := 2.0;

   --  Kanıt sınırları (yukarıdaki açıklamaya bakın).
   Zaman_Siniri : constant := 1.0E6;
   Durum_Siniri : constant := 1.0E9;
   Ivme_Siniri  : constant := 1.0E4;
   Olcum_Siniri : constant := 1.0E3;
   Ufuk_Siniri  : constant := 1.0E6;

   subtype Zaman is Long_Float range 0.0 .. Zaman_Siniri;

   function Zaman_Kirp (T : Long_Float) return Zaman is
     (if T < 0.0 then 0.0 elsif T > Zaman_Siniri then Zaman_Siniri else T);

   --  [-S, S] aralığına kırpma.
   function Kirp (V, S : Long_Float) return Long_Float is
     (if V < -S then -S elsif V > S then S else V)
   with Pre => S >= 0.0;

   type Kalman is private with Default_Initial_Condition;

   --  İlk ölçümle başlatır (hız bilinmiyor: 0, belirsizliği büyük).
   procedure Baslat (K : out Kalman; T, X, Y, Ivme_Std, Olcum_Std : Long_Float);

   --  T anındaki ölçümle günceller (önce o ana kadar ilerletir; Joseph biçimi).
   procedure Guncelle (K : in out Kalman; T, X, Y : Long_Float);

   --  Son güncellemeden Ufuk sn sonraki beklenen konum.
   procedure Tahmin (K : Kalman; Ufuk : Long_Float; X, Y : out Long_Float)
   with Post => abs X <= 2.0E15 and then abs Y <= 2.0E15;

   --  Son güncellemenin zamanı.
   function Son_Zaman (K : Kalman) return Zaman;

   --  Kestirilen hız (piksel/sn).
   procedure Hiz (K : Kalman; Vx, Vy : out Long_Float)
   with Post => abs Vx <= Durum_Siniri and then abs Vy <= Durum_Siniri;

private

   type Indis is range 0 .. 3;

   P_Siniri : constant := 1.0E20;

   subtype Durum_Eleman is Long_Float range -Durum_Siniri .. Durum_Siniri;
   type Durum is array (Indis) of Durum_Eleman;

   subtype P_Eleman is Long_Float range -P_Siniri .. P_Siniri;
   type Matris_P is array (Indis, Indis) of P_Eleman;

   subtype Ivme_Degeri  is Long_Float range -Ivme_Siniri .. Ivme_Siniri;
   subtype Olcum_Degeri is Long_Float range -Olcum_Siniri .. Olcum_Siniri;

   type Kalman is record
      X         : Durum := (others => 0.0);
      P         : Matris_P := (others => (others => 0.0));
      T         : Zaman := 0.0;
      Ivme_Std  : Ivme_Degeri := Varsayilan_Ivme;
      Olcum_Std : Olcum_Degeri := Varsayilan_Olcum;
   end record;

   function Son_Zaman (K : Kalman) return Zaman is (K.T);

end Drone_Spark.Kestirim;
