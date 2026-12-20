with Ada.Real_Time;  use Ada.Real_Time;
with Ada.Text_IO;
with Interfaces.C;   use Interfaces.C;
with System;

package body Sigorta is

   Durdur : Boolean := False with Atomic, Volatile;

   type Isleyici is access procedure (Sig : int) with Convention => C;

   function C_Signal (Sig : int; Fn : Isleyici) return System.Address
     with Import, Convention => C, External_Name => "signal";
   procedure C_Exit (Kod : int) with Import, Convention => C, External_Name => "_exit", No_Return;

   procedure Yakala (Sig : int) with Convention => C;
   procedure Yakala (Sig : int) is
   begin
      if Durdur then
         C_Exit (128 + Sig);
      end if;
      Durdur := True;
   end Yakala;

   procedure Sinyalleri_Yakala is
      Eski : System.Address with Unreferenced;
   begin
      for S in int'(1) .. 15 loop
         if S = 1 or else S = 2 or else S = 15 then
            Eski := C_Signal (S, Yakala'Access);
         end if;
      end loop;
   end Sinyalleri_Yakala;

   function Durdurulsun return Boolean is (Durdur);

   procedure Dur is
   begin
      Durdur := True;
   end Dur;

   --  Son ilerleme anı: milisaniye (Atomic 64 bit).
   T0     : constant Time := Clock;
   Son_Ms : Long_Long_Integer := 0 with Atomic, Volatile;

   function Simdi_Ms return Long_Long_Integer is
     (Long_Long_Integer (To_Duration (Clock - T0) * 1000.0));

   procedure Dokun is
   begin
      Son_Ms := Simdi_Ms;
   end Dokun;

   task type Bekci_Gorevi (Sinir_Ms : Long_Long_Integer) is
      entry Ad (S : String);
   end Bekci_Gorevi;

   task body Bekci_Gorevi is
      Is_Adi : String (1 .. 64) := (others => ' ');
      Uzun   : Natural := 0;
      Sonraki : Time := Clock;
   begin
      accept Ad (S : String) do
         Uzun := Natural'Min (S'Length, Is_Adi'Length);
         Is_Adi (1 .. Uzun) := S (S'First .. S'First + Uzun - 1);
      end Ad;
      loop
         Sonraki := Sonraki + Milliseconds (500);
         delay until Sonraki;
         declare
            Bekleme : constant Long_Long_Integer := Simdi_Ms - Son_Ms;
         begin
            if Bekleme > Sinir_Ms then
               Ada.Text_IO.Put_Line (Ada.Text_IO.Standard_Error,
                 "BEKÇİ: " & Is_Adi (1 .. Uzun) & Long_Long_Integer'Image (Bekleme / 1000)
                 & " sn'dir ilerlemiyor (sınır" & Long_Long_Integer'Image (Sinir_Ms / 1000)
                 & " sn); hızlandırıcı ya da kütüphane takılmış olabilir. Çıkılıyor (kod 124).");
               C_Exit (124);
            end if;
         end;
      end loop;
   end Bekci_Gorevi;

   type Bekci_Erisim is access Bekci_Gorevi;
   Bekci : Bekci_Erisim;

   procedure Bekci_Baslat (Sinir_Sn : Duration; Is_Adi : String) is
   begin
      Dokun;
      if Sinir_Sn > 0.0 then
         Bekci := new Bekci_Gorevi (Long_Long_Integer (Sinir_Sn * 1000.0));
         Bekci.Ad (Is_Adi);
      end if;
   end Bekci_Baslat;

   procedure Bekci_Durdur is
   begin
      if Bekci /= null then
         abort Bekci.all;
         Bekci := null;
      end if;
   end Bekci_Durdur;

end Sigorta;
