with Ada.Characters.Handling; use Ada.Characters.Handling;
with Ada.Directories;         use Ada.Directories;
with Ada.Text_IO;             use Ada.Text_IO;
with Ada.Containers.Indefinite_Vectors;
with Goruntu;

package body Test_Seti is

   package Sirala is new Yol_Listesi.Generic_Sorting;

   function Uzanti_Uygun (Ad : String) return Boolean is
      U : constant String := To_Lower (Extension (Ad));
   begin
      return U = "jpg" or else U = "jpeg" or else U = "png";
   end Uzanti_Uygun;

   --  Satırı boşluklarla böl, sayıya çevrilebilenleri al (Rust: split_whitespace + filter_map(parse)).
   package Sayilar is new Ada.Containers.Indefinite_Vectors (Positive, Long_Float);

   function Bol (S : String) return Sayilar.Vector is
      V : Sayilar.Vector;
      I : Natural := S'First;
      J : Natural;
   begin
      while I <= S'Last loop
         while I <= S'Last and then (S (I) = ' ' or else S (I) = ASCII.HT or else S (I) = ASCII.CR) loop
            I := I + 1;
         end loop;
         exit when I > S'Last;
         J := I;
         while J <= S'Last and then not (S (J) = ' ' or else S (J) = ASCII.HT or else S (J) = ASCII.CR) loop
            J := J + 1;
         end loop;
         begin
            declare
               Parca : constant String := S (I .. J - 1);
               --  "0" gibi tam sayıları da kabul et (Long_Float'Value "0" kabul eder mi: GNAT kabul ediyor)
            begin
               V.Append (Long_Float'Value (Parca));
            end;
         exception
            when Constraint_Error => null;
         end;
         I := J;
      end loop;
      return V;
   end Bol;

   procedure Oku (Kok : String; Goruntuler : out Yol_Listesi.Vector; Gercek : out Gercek_Listesi.Vector) is
      Klasor : constant String := Compose (Kok, "goruntuler");
      Arama  : Search_Type;
      Oge    : Directory_Entry_Type;
   begin
      if Exists (Compose (Kok, "siniflar.txt")) then
         declare
            F : File_Type;
         begin
            Open (F, In_File, Compose (Kok, "siniflar.txt"));
            while not End_Of_File (F) loop
               declare
                  L : constant String := Get_Line (F);
               begin
                  if L'Length > 0 then
                     if To_Lower (L) /= "drone" then
                        Put_Line (Standard_Error, "UYARI: siniflar.txt ilk sınıf 'drone' değil: " & L);
                     end if;
                     exit;
                  end if;
               end;
            end loop;
            Close (F);
         end;
      end if;
      Start_Search (Arama, Klasor, "", (Ordinary_File => True, others => False));
      while More_Entries (Arama) loop
         Get_Next_Entry (Arama, Oge);
         if Uzanti_Uygun (Simple_Name (Oge)) then
            Goruntuler.Append (Full_Name (Oge));
         end if;
      end loop;
      End_Search (Arama);
      Sirala.Sort (Goruntuler);
      for I in 1 .. Natural (Goruntuler.Length) loop
         declare
            Yol    : constant String := Goruntuler (I);
            Etiket : constant String := Compose (Compose (Kok, "etiketler"), Base_Name (Yol), "txt");
            F      : File_Type;
            En, Boy : Positive;
         begin
            if Exists (Etiket) then
               Goruntu.Boyut_Oku (Yol, En, Boy);
               Open (F, In_File, Etiket);
               while not End_Of_File (F) loop
                  declare
                     P : constant Sayilar.Vector := Bol (Get_Line (F));
                  begin
                     if Natural (P.Length) >= 5 and then Long_Float'Truncation (P (1)) = 0.0 then
                        declare
                           Xc : constant Long_Float := P (2);
                           Yc : constant Long_Float := P (3);
                           W  : constant Long_Float := P (4);
                           H  : constant Long_Float := P (5);
                           E  : constant Long_Float := Long_Float (En);
                           B  : constant Long_Float := Long_Float (Boy);
                        begin
                           Gercek.Append (Drone_Spark.Metrik.Gercek'(Goruntu   => I,
                                           K         => (X => (Xc - W / 2.0) * E, Y => (Yc - H / 2.0) * B,
                                                         W => W * E, H => H * B),
                                           Kalabalik => False));
                        end;
                     end if;
                  end;
               end loop;
               Close (F);
            end if;
         end;
      end loop;
   end Oku;

end Test_Seti;
