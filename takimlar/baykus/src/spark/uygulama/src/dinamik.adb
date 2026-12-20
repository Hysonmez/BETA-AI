with Interfaces.C;         use Interfaces.C;
with Interfaces.C.Strings; use Interfaces.C.Strings;

package body Dinamik is

   use type System.Address;

   function dlopen (Ad : chars_ptr; Bayrak : int) return System.Address
     with Import, Convention => C, External_Name => "dlopen";
   function dlsym (K : System.Address; Ad : chars_ptr) return System.Address
     with Import, Convention => C, External_Name => "dlsym";
   function dlerror return chars_ptr
     with Import, Convention => C, External_Name => "dlerror";

   function Ac (Ad : String; Bayrak : Integer := RTLD_NOW + RTLD_GLOBAL) return Kutuphane is
      C_Ad : chars_ptr := New_String (Ad);
      A    : constant System.Address := dlopen (C_Ad, int (Bayrak));
   begin
      Free (C_Ad);
      return Kutuphane (A);
   end Ac;

   function Acik (K : Kutuphane) return Boolean is (System.Address (K) /= System.Null_Address);

   function Sembol (K : Kutuphane; Ad : String) return System.Address is
      C_Ad : chars_ptr := New_String (Ad);
      A    : constant System.Address := dlsym (System.Address (K), C_Ad);
   begin
      Free (C_Ad);
      if A = System.Null_Address then
         raise Program_Error with Ad & " sembolü bulunamadı";
      end if;
      return A;
   end Sembol;

   function Son_Hata return String is
      H : constant chars_ptr := dlerror;
   begin
      return (if H = Null_Ptr then "" else Value (H));
   end Son_Hata;

end Dinamik;
