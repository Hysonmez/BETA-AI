--  Jürinin sonuc.json biçimi: yazma yardımcıları ve `sonuc-dogrula` denetimi
--  (repos/challenge-01/olcum/calistir.py sonucu_dogrula kuralları; Rust main.rs sonuc_gecerli ile aynı).

package Json is

   --  Sonlu değilse 0; K ondalığa yuvarlar, sondaki sıfırları atar (ör. 0.9671, 28.2, 61.57).
   function Sayi (V : Long_Float; Ondalik : Natural) return String;
   function Tam (V : Natural) return String;

   --  Dosyayı denetler; geçerliyse ek_metrikler'e "kademe": Kademe ekleyip yazar ve True döner.
   --  Geçersizse Neden'i doldurur, dosyaya dokunmaz.
   procedure Dogrula_Ve_Isaretle (Yol : String; Kademe : Integer; Gecerli : out Boolean;
                                  Neden : out String; Neden_Uzun : out Natural);

end Json;
