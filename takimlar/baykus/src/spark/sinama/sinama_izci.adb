--  Kanıtlanmış SPARK izleyiciyi (Drone_Spark.Izci) ve Kalman'ı (Drone_Spark.Kestirim) Rust
--  çekirdeğinin sonuçlarıyla bit bit karşılaştırır.
--  Girdi: rust/testdata/spark_izci.txt (Rust testi: cargo test -p drone-cekirdek --test spark_izci).
--  Çalıştırma: cd spark/sinama && alr exec -- gprbuild -P sinama_izci.gpr && ./obj/sinama_izci

with Ada.Text_IO;            use Ada.Text_IO;
with Ada.Integer_Text_IO;    use Ada.Integer_Text_IO;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Command_Line;
with Drone_Spark.Geometri;   use Drone_Spark.Geometri;
with Drone_Spark.Izci;       use Drone_Spark.Izci;
with Drone_Spark.Kestirim;   use Drone_Spark.Kestirim;

procedure Sinama_Izci is
   Dosya : File_Type;
   Yol   : constant String :=
     (if Ada.Command_Line.Argument_Count > 0 then Ada.Command_Line.Argument (1)
      else "../../rust/testdata/spark_izci.txt");

   Ufuklar : constant array (1 .. 4) of Long_Float := (0.4, 0.8, 1.0, 1.5);

   Adim_Uyusan, Adim_Farkli     : Natural := 0;
   Kalman_Uyusan, Kalman_Farkli : Natural := 0;
   Deger_Sayisi                 : Natural := 0;
   Gosterilen                   : Natural := 0;

   function Oku return Long_Float is
      V : Long_Float;
   begin
      Get (Dosya, V);
      return V;
   end Oku;

   function Oku_Tam return Integer is
      V : Integer;
   begin
      Get (Dosya, V);
      return V;
   end Oku_Tam;

   procedure Kelime_Atla is
      C   : Character;
      Son : Boolean;
   begin
      loop
         Look_Ahead (Dosya, C, Son);
         if Son then
            Skip_Line (Dosya);
         elsif C = ' ' then
            Get (Dosya, C);
         else
            exit;
         end if;
      end loop;
      loop
         Look_Ahead (Dosya, C, Son);
         exit when Son or else C = ' ';
         Get (Dosya, C);
      end loop;
   end Kelime_Atla;

   --  Beklenen değeri okuyup hesaplananla karşılaştırır (= : -0.0 ile 0.0 eşit sayılır).
   procedure Denetle (Hesap : Long_Float; Ayni : in out Boolean; Ne : String) is
      Beklenen : constant Long_Float := Oku;
   begin
      Deger_Sayisi := Deger_Sayisi + 1;
      if Hesap /= Beklenen then
         if Ayni and then Gosterilen < 15 then
            Put_Line ("  " & Ne & ": SPARK" & Hesap'Image & "  Rust" & Beklenen'Image);
            Gosterilen := Gosterilen + 1;
         end if;
         Ayni := False;
      end if;
   end Denetle;

   procedure Bayrak_Denetle (Hesap : Boolean; Ayni : in out Boolean; Ne : String) is
      Beklenen : constant Boolean := Oku_Tam = 1;
   begin
      Deger_Sayisi := Deger_Sayisi + 1;
      if Hesap /= Beklenen then
         if Ayni and then Gosterilen < 15 then
            Put_Line ("  " & Ne & ": SPARK " & Hesap'Image & "  Rust " & Beklenen'Image);
            Gosterilen := Gosterilen + 1;
         end if;
         Ayni := False;
      end if;
   end Bayrak_Denetle;

   --  "0" ya da "1 x y w h" biçimli seçimli kutu.
   procedure Kutu_Denetle
     (Var : Boolean; X, Y, W, H : Long_Float; Ayni : in out Boolean; Ne : String)
   is
      Beklenen_Var : constant Boolean := Oku_Tam = 1;
   begin
      Deger_Sayisi := Deger_Sayisi + 1;
      if Beklenen_Var /= Var then
         if Ayni and then Gosterilen < 15 then
            Put_Line ("  " & Ne & ": SPARK var=" & Var'Image & "  Rust var=" & Beklenen_Var'Image);
            Gosterilen := Gosterilen + 1;
         end if;
         Ayni := False;
         if Beklenen_Var then
            for I in 1 .. 4 loop
               Deger_Sayisi := Deger_Sayisi + 1;
               declare
                  Atla : constant Long_Float := Oku;
               begin
                  pragma Unreferenced (Atla);
               end;
            end loop;
         end if;
      elsif Var then
         Denetle (X, Ayni, Ne & ".x");
         Denetle (Y, Ayni, Ne & ".y");
         Denetle (W, Ayni, Ne & ".w");
         Denetle (H, Ayni, Ne & ".h");
      end if;
   end Kutu_Denetle;

   function Tespit_Oku return Tespit is
      D : Tespit;
   begin
      D.K.X1 := Oku;
      D.K.Y1 := Oku;
      D.K.X2 := Oku;
      D.K.Y2 := Oku;
      D.S := Oku;
      return D;
   end Tespit_Oku;

   procedure Izci_Sina is
      Senaryo_Sayisi : Integer;
   begin
      Kelime_Atla;  --  IZCI
      Senaryo_Sayisi := Oku_Tam;
      for Sn in 1 .. Senaryo_Sayisi loop
         declare
            Tur          : constant Integer := Oku_Tam;
            Kayip_Siniri : constant Integer := Oku_Tam;
            Adim_Sayisi  : constant Integer := Oku_Tam;
            Iz           : Drone_Spark.Izci.Izci :=
              Yeni (if Tur = 0 then Eski (Kayip_Siniri) else Onerilen);
         begin
            for A in 1 .. Adim_Sayisi loop
               declare
                  T       : constant Long_Float := Oku;
                  N       : constant Integer := Oku_Tam;
                  Kutular : Tespit_Dizisi (1 .. N);
                  Ayni    : Boolean := True;
                  Secilen : Tespit;
                  Var     : Boolean;
                  X, Y, W, H : Long_Float;
                  Ad      : constant String := "senaryo" & Sn'Image & " adım" & A'Image;
               begin
                  for I in Kutular'Range loop
                     Kutular (I) := Tespit_Oku;
                  end loop;
                  Bayrak_Denetle (Eslesen_Var (Iz, T, Kutular), Ayni, Ad & " eslesen_var");
                  Beklenen_Kutu (Iz, T, X, Y, W, H, Var);
                  Kutu_Denetle (Var, X, Y, W, H, Ayni, Ad & " beklenen_kutu");
                  Guncelle (Iz, T, Kutular, Secilen, Var);
                  --  Rust: "0" ya da "1 x1 y1 x2 y2 skor"; seçim farklıysa beş değer atlanır.
                  declare
                     Rust_Var : constant Boolean := Oku_Tam = 1;
                  begin
                     Deger_Sayisi := Deger_Sayisi + 1;
                     if Rust_Var /= Var then
                        if Ayni and then Gosterilen < 15 then
                           Put_Line ("  " & Ad & " seçim: SPARK " & Var'Image
                                     & "  Rust " & Rust_Var'Image);
                           Gosterilen := Gosterilen + 1;
                        end if;
                        Ayni := False;
                        if Rust_Var then
                           Secilen := Tespit_Oku;
                        end if;
                     elsif Var then
                        Denetle (Secilen.K.X1, Ayni, Ad & " seçilen.x1");
                        Denetle (Secilen.K.Y1, Ayni, Ad & " seçilen.y1");
                        Denetle (Secilen.K.X2, Ayni, Ad & " seçilen.x2");
                        Denetle (Secilen.K.Y2, Ayni, Ad & " seçilen.y2");
                        Denetle (Secilen.S, Ayni, Ad & " seçilen.skor");
                     end if;
                  end;
                  Bayrak_Denetle (Izliyor (Iz, T), Ayni, Ad & " izliyor");
                  Denetle (Long_Float (Kayip (Iz)), Ayni, Ad & " kayıp");
                  for U of Ufuklar loop
                     Kisa_Tahmin (Iz, U, X, Y, W, H, Var);
                     Kutu_Denetle (Var, X, Y, W, H, Ayni, Ad & " kisa_tahmin" & U'Image);
                  end loop;
                  if Ayni then
                     Adim_Uyusan := Adim_Uyusan + 1;
                  else
                     Adim_Farkli := Adim_Farkli + 1;
                  end if;
               end;
            end loop;
         end;
      end loop;
   end Izci_Sina;

   procedure Kalman_Sina is
      Vaka_Sayisi : Integer;

      procedure Tahmin_Denetle (K : Kalman; Ayni : in out Boolean; Ad : String) is
         X, Y, Vx, Vy : Long_Float;
      begin
         for U of Ufuklar loop
            Tahmin (K, U, X, Y);
            Denetle (X, Ayni, Ad & " tahmin.x" & U'Image);
            Denetle (Y, Ayni, Ad & " tahmin.y" & U'Image);
         end loop;
         Hiz (K, Vx, Vy);
         Denetle (Vx, Ayni, Ad & " vx");
         Denetle (Vy, Ayni, Ad & " vy");
      end Tahmin_Denetle;
   begin
      Kelime_Atla;  --  KALMAN
      Vaka_Sayisi := Oku_Tam;
      for V in 1 .. Vaka_Sayisi loop
         declare
            Ivme  : constant Long_Float := Oku;
            Olcum : constant Long_Float := Oku;
            N     : constant Integer := Oku_Tam;
            K     : Kalman;
            Ad    : constant String := "kalman vaka" & V'Image;
         begin
            for I in 0 .. N loop
               declare
                  T    : constant Long_Float := Oku;
                  X    : constant Long_Float := Oku;
                  Y    : constant Long_Float := Oku;
                  Ayni : Boolean := True;
               begin
                  if I = 0 then
                     Baslat (K, T, X, Y, Ivme, Olcum);
                  else
                     Guncelle (K, T, X, Y);
                  end if;
                  Tahmin_Denetle (K, Ayni, Ad & " ölçüm" & I'Image);
                  if Ayni then
                     Kalman_Uyusan := Kalman_Uyusan + 1;
                  else
                     Kalman_Farkli := Kalman_Farkli + 1;
                  end if;
               end;
            end loop;
         end;
      end loop;
   end Kalman_Sina;

begin
   Open (Dosya, In_File, Yol);
   Izci_Sina;
   Kalman_Sina;
   Close (Dosya);
   Put_Line ("İzleyici:" & Adim_Uyusan'Image & " adım bit bit aynı," & Adim_Farkli'Image & " farklı");
   Put_Line ("Kalman:  " & Kalman_Uyusan'Image & " ölçüm bit bit aynı," & Kalman_Farkli'Image
             & " farklı");
   Put_Line ("Karşılaştırılan değer:" & Deger_Sayisi'Image);
   if Adim_Farkli + Kalman_Farkli > 0 then
      Ada.Command_Line.Set_Exit_Status (Ada.Command_Line.Failure);
   end if;
end Sinama_Izci;
