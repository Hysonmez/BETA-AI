with Ada.Unchecked_Deallocation;

package body Tampon is

   procedure Bosalt_B is new Ada.Unchecked_Deallocation (Bayt_Dizisi, Bayt_Erisim);
   procedure Bosalt_K is new Ada.Unchecked_Deallocation (Kayan_Dizisi, Kayan_Erisim);

   procedure Serbest (B : in out Bayt_Erisim) is
   begin
      Bosalt_B (B);
   end Serbest;

   procedure Serbest (K : in out Kayan_Erisim) is
   begin
      Bosalt_K (K);
   end Serbest;

   procedure Boyutla (B : in out Bayt_Erisim; N : Positive) is
   begin
      if B = null or else B'Length /= N then
         Bosalt_B (B);
         B := new Bayt_Dizisi (0 .. N - 1);
      end if;
   end Boyutla;

   procedure En_Az (B : in out Bayt_Erisim; N : Positive) is
   begin
      if B = null or else B'Length < N then
         Bosalt_B (B);
         B := new Bayt_Dizisi (0 .. N - 1);
      end if;
   end En_Az;

end Tampon;
