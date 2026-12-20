--  Takılmaya karşı iki sigorta (rust/calistir/src/sigorta.rs ile aynı davranış):
--  - Sinyal: SIGHUP/SIGINT/SIGTERM yakalanır, döngüler Durdurulsun ile görüp temiz çıkar (TIDLRT_delete);
--    ikinci sinyalde 128+sinyal koduyla hemen çıkılır.
--  - Bekçi: ayrı bir görev son ilerleme anını izler; Sinir saniye ilerleme yoksa 124 koduyla çıkar.

package Sigorta is

   procedure Sinyalleri_Yakala;
   function Durdurulsun return Boolean;
   procedure Dur;

   --  Sinir_Sn <= 0 ise bekçi kapalı (Dokun yine çağrılabilir).
   procedure Bekci_Baslat (Sinir_Sn : Duration; Is_Adi : String);
   procedure Dokun;

   --  Program biterken bekçi görevini kaldırır (yoksa Ada ana programı görevi bekler).
   procedure Bekci_Durdur;

end Sigorta;
