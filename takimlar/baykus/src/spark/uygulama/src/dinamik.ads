--  C kütüphanelerini çalışma anında açma (dlopen/dlsym). Kartın TIDL, GStreamer ve libturbojpeg
--  kütüphaneleri derleme anında bağlanmaz; Rust sürümündeki libloading'in karşılığı.

with System;

package Dinamik is

   --  Linux (kart) değerleri; macOS'ta RTLD_GLOBAL farklıdır ama orada bu kütüphaneler zaten yok.
   RTLD_NOW    : constant := 2;
   RTLD_GLOBAL : constant := 16#100#;

   type Kutuphane is private;
   Bos : constant Kutuphane;

   --  Açar; açılamazsa Bos döner ve Hata metnini doldurur.
   function Ac (Ad : String; Bayrak : Integer := RTLD_NOW + RTLD_GLOBAL) return Kutuphane;
   function Acik (K : Kutuphane) return Boolean;
   --  Sembol adresi; bulunamazsa Program_Error (iletide sembol adı).
   function Sembol (K : Kutuphane; Ad : String) return System.Address;
   function Son_Hata return String;

private
   type Kutuphane is new System.Address;
   Bos : constant Kutuphane := Kutuphane (System.Null_Address);
end Dinamik;
