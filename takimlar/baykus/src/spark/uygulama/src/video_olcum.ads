--  Video değerlendirmesi (04.12.2026): test-seti/video/<klip>/ kliplerini canlı kip hattından (Canli_Hat:
--  izleyici + kıpırdamazlık + doğrulama katmanları) kare kare geçirir; sonuç jürinin sonuc.json'una ek metrik.
--
--  Klip biçimi: bilgi.txt ("fps N", "tur drone|kus"), kareler/*.jpg (ada göre sıralı), etiketler/<ad>.txt (YOLO;
--  dosya yoksa o karede drone yok). Zaman kare sırasından gelir (i / fps): sonuç kartın hızından bağımsızdır.
--  Tespit eşiği canlı kipinki (izleyici takip eşiği), ikinci aşama yeniden puanlama YOK (canlı kipte de yok);
--  sınıflandırıcı yüklüyse yalnız doğrulama katmanı 2 (görünüm) için kullanılır.
--
--  Ölçüler (drone klipleri, drone'un etiketli olduğu kareler):
--    takip oranı    izleyici kilitli ve kutu gerçek kutuyla IoU >= 0,5
--    onay oranı     ayrıca doğrulama katmanlarından geçmiş ("ONAYLI DRONE")
--    Anti-UAV doğruluğu  resmi tanım (Anti-UAV yarışması): kare başına drone varsa IoU (kilit yoksa 0), yoksa
--                   kilit yoksa 1; klip başı ortalama, kliplerin ortalaması
--    boş karede yanlış onay  drone klibinde drone'un görünmediği karelerde "onaylı" oranı
--    ilk onay       drone'un ilk göründüğü kareden ilk doğru onaya kadar geçen sn (onaylanan kliplerin ortalaması)
--  Kuş klipleri (tur kus): kilit ve onay oranı = yanlış alarm.

package Video_Olcum is

   type Sonuc is record
      Drone_Klip, Kus_Klip, Kare : Natural := 0;
      Gt_Kare, Takip_Isabet, Onay_Isabet : Natural := 0;
      Bos_Kare, Bos_Kilit, Bos_Onay : Natural := 0;
      Kus_Kare, Kus_Kilit, Kus_Onay : Natural := 0;
      Antiuav_Top  : Long_Float := 0.0;   --  drone kliplerinin doğruluk toplamı
      Ilk_Onay_Top : Long_Float := 0.0;
      Ilk_Onay_N   : Natural := 0;
      Sure_Top_Ms  : Long_Float := 0.0;   --  hazırlama + çıkarım + çözme + hat (JPEG okuma hariç)
      Sure_N       : Natural := 0;
      Tamamlandi   : Boolean := True;     --  süre sınırı dolmadan tüm klipler bitti
   end record;

   --  TIDL (ve varsa ikinci aşama) yüklü olmalı. Süre sınırı dolarsa yarım klip atılır, bitenler raporlanır.
   procedure Olc (Kok : String; Boyut : Positive; Sure_Siniri : Duration; R : out Sonuc);

   --  sonuc.json ek_metrikler satırları (her biri ",\n    \"video_...\": sayı"); klip yoksa boş.
   function Ek_Metrikler (R : Sonuc) return String;

end Video_Olcum;
