--  Canlı kip ekran göstergesi (HUD): üst/alt şerit, durum rozeti, köşe parantezli hedef işareti, nişangâh,
--  geçmiş iz, rota tahmini, hedef paneli. Yazılar Hud_Yazi'daki gömülü yazı tipiyle kenar yumuşatmalı
--  çizilir. Tüm ölçüler 720 satırlık kareye göre tasarlandı ve kare yüksekliğiyle ölçeklenir.

with Cizim;

package Hud is

   type Durum_Turu is (Ariyor, Kilitli, Aday, Onayli);

   type Nokta is record
      X, Y : Long_Float := 0.0;
   end record;
   type Nokta_Dizisi is array (Positive range <>) of Nokta;

   type Girdi is record
      Fps            : Long_Float := 0.0;
      Tidl_Ms        : Long_Float := 0.0;
      Sicaklik       : Long_Float := -1.0;   --  °C; < 0 bilinmiyor
      Durum          : Durum_Turu := Ariyor;
      Kutu           : Cizim.Kutu4 := (others => 0.0);   --  Durum /= Ariyor iken seçilen hedef
      Skor           : Long_Float := 0.0;
      Hedef_No       : Natural := 0;
      Kilit_Sn       : Long_Float := 0.0;
      Hiz_Px_Sn      : Long_Float := 0.0;
      Hiz_Var        : Boolean := False;
      Dogrulama_Acik : Boolean := True;
      Gorunum, Sureklilik, Yorunge : Boolean := False;
      Rota           : Nokta_Dizisi (1 .. 2);   --  0,4 sn ve 0,8 sn tahmini
      Rota_Sayisi    : Natural := 0;
      Isabet, Yerinde : Long_Float := 0.0;   --  0,4 sn rota isabeti (%), yerinde kalır tabanı (%)
      Isabet_N       : Natural := 0;
      Kare_No        : Natural := 0;
      Zaman          : Long_Float := 0.0;   --  kare zamanı (sn): yanıp sönme
      Yatay_Aci      : Long_Float := 69.0;  --  kameranın yatay görüş açısı (derece)
   end record;

   --  Iz: kilitli hedefin geçmiş merkezleri, eskiden yeniye. Kaynak: alt şeritte gösterilecek kaynak adı.
   procedure Ciz (T : Cizim.Tuval; G : Girdi; Iz : Nokta_Dizisi; Kaynak : String);

   --  Seçilmemiş tespitler için ince gri köşe işareti.
   procedure Diger_Hedef (T : Cizim.Tuval; K : Cizim.Kutu4);

   --  /sys/class/thermal altındaki en yüksek sıcaklık (°C); okunamazsa -1.
   function Sicaklik_Oku return Long_Float;

end Hud;
