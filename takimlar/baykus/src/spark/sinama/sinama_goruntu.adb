--  Kanıtlanmış SPARK ön işleme (On_Isleme), çözme (Cozme) ve ortalama kesinlik (Metrik) işlevlerini Rust
--  çekirdeğinin sonuçlarıyla BİT BİT karşılaştırır.
--  Girdi: rust/testdata/spark_goruntu.txt (Rust testi spark_goruntu_verisi_yaz üretir).
--  Çalıştırma: cd spark/sinama && alr exec -- gprbuild -P sinama_goruntu.gpr && ./obj/goruntu/sinama_goruntu

with Ada.Text_IO;            use Ada.Text_IO;
with Ada.Integer_Text_IO;    use Ada.Integer_Text_IO;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Command_Line;
with Ada.Unchecked_Conversion;
with Ada.Unchecked_Deallocation;
with Interfaces;             use Interfaces;
with Drone_Spark.Geometri;   use Drone_Spark.Geometri;
with Drone_Spark.On_Isleme;  use Drone_Spark.On_Isleme;
with Drone_Spark.Cozme;
with Drone_Spark.Metrik;     use Drone_Spark.Metrik;

procedure Sinama_Goruntu is
   Dosya : File_Type;
   Yol   : constant String :=
     (if Ada.Command_Line.Argument_Count > 0 then Ada.Command_Line.Argument (1)
      else "../../rust/testdata/spark_goruntu.txt");

   type Bayt_Erisim is access Bayt_Dizisi;
   type Kayan_Erisim is access Kayan_Dizisi;
   type Tespit_Erisim is access Tespit_Dizisi;
   procedure Birak is new Ada.Unchecked_Deallocation (Bayt_Dizisi, Bayt_Erisim);
   procedure Birak is new Ada.Unchecked_Deallocation (Kayan_Dizisi, Kayan_Erisim);
   procedure Birak is new Ada.Unchecked_Deallocation (Tespit_Dizisi, Tespit_Erisim);

   function Bit32 is new Ada.Unchecked_Conversion (Float, Unsigned_32);
   function Bit64 is new Ada.Unchecked_Conversion (Long_Float, Unsigned_64);

   function Ayni (A, B : Float) return Boolean is (Bit32 (A) = Bit32 (B));
   function Ayni (A, B : Long_Float) return Boolean is (Bit64 (A) = Bit64 (B));

   function Oku return Long_Float is
      V : Long_Float;
   begin
      Get (Dosya, V);
      return V;
   end Oku;

   --  f32 değeri {:.9e} yazımından: önce f64'e (doğru yuvarlanmış), sonra f32'ye; 9 anlamlı basamak
   --  f32'yi tek anlamlı belirlediği için çift yuvarlama sonucu değiştirmez (bit karşılaştırması da denetler).
   function Oku_F return Float is (Float (Oku));

   function Oku_Tam return Integer is
      V : Integer;
   begin
      Get (Dosya, V);
      return V;
   end Oku_Tam;

   Vaka : Integer;

   --  Özet sayaçları
   On_Ayni, On_Farkli, Parca_Ayni, Parca_Farkli : Natural := 0;
   Coz_Ayni, Coz_Farkli, Coz_Tespit             : Natural := 0;
   Map_Ayni, Map_Farkli, Map_Eksi               : Natural := 0;
begin
   Open (Dosya, In_File, Yol);

   ---------------------------------------------------------------- ön işleme
   Vaka := Oku_Tam;
   for V in 1 .. Vaka loop
      declare
         En      : constant Kenar := Oku_Tam;
         Boy     : constant Kenar := Oku_Tam;
         Boyut   : constant Kenar := Oku_Tam;
         RGB     : constant Boolean := Oku_Tam = 1;
         Kaynak  : Bayt_Erisim := new Bayt_Dizisi (0 .. En * Boy * 3 - 1);
         Uz      : constant Natural := 3 * Boyut * Boyut;
         Beklen  : Kayan_Erisim := new Kayan_Dizisi (0 .. Uz - 1);
         Cikti   : Kayan_Erisim := new Kayan_Dizisi (0 .. Uz - 1);
         Parcali : Kayan_Erisim := new Kayan_Dizisi (0 .. Uz - 1);
         Oran_R, Oran_A : Long_Float;
         Ye, Yb  : Kenar;
         Fark, Fark_P : Natural := 0;
      begin
         for I in Kaynak'Range loop
            Kaynak (I) := Unsigned_8 (Oku_Tam);
         end loop;
         Oran_R := Oku;
         for I in Beklen'Range loop
            Beklen (I) := Float (Oku_Tam);
         end loop;

         Hazirla (Kaynak.all, En, Boy, RGB, Boyut, Cikti.all, Oran_A);

         --  Paralel kullanımın benzeri: üç ayrık satır aralığı (sonuncusu Yeni_Boy'u aşar, kırpılmalı)
         Doldur (Parcali.all);
         Yeni_Boyut (En, Boy, Boyut, Ye, Yb);
         Satirlari_Hazirla (Kaynak.all, En, Boy, RGB, Boyut, 0, Yb / 3, Parcali.all);
         Satirlari_Hazirla (Kaynak.all, En, Boy, RGB, Boyut, Yb / 3 + 1, (2 * Yb) / 3, Parcali.all);
         Satirlari_Hazirla (Kaynak.all, En, Boy, RGB, Boyut, (2 * Yb) / 3 + 1, Boyut + 5, Parcali.all);

         for I in Beklen'Range loop
            if not Ayni (Cikti (I), Beklen (I)) then
               Fark := Fark + 1;
            end if;
            if not Ayni (Parcali (I), Beklen (I)) then
               Fark_P := Fark_P + 1;
            end if;
         end loop;
         if Fark = 0 and then Ayni (Oran_A, Oran_R) then
            On_Ayni := On_Ayni + 1;
         else
            On_Farkli := On_Farkli + 1;
            Put_Line ("Ön işleme farkı: vaka" & V'Image & ", farklı değer" & Fark'Image
                      & ", oran aynı: " & Boolean'Image (Ayni (Oran_A, Oran_R)));
         end if;
         if Fark_P = 0 then
            Parca_Ayni := Parca_Ayni + 1;
         else
            Parca_Farkli := Parca_Farkli + 1;
            Put_Line ("Parçalı ön işleme farkı: vaka" & V'Image & ", farklı değer" & Fark_P'Image);
         end if;
         Put_Line ("  ön işleme vaka" & V'Image & ":" & En'Image & "x" & Boy'Image & " ->" & Boyut'Image
                   & " (yeni" & Ye'Image & "x" & Yb'Image & "), RGB=" & RGB'Image);
         Birak (Kaynak);
         Birak (Beklen);
         Birak (Cikti);
         Birak (Parcali);
      end;
   end loop;

   ---------------------------------------------------------------- çözme
   Vaka := Oku_Tam;
   for V in 1 .. Vaka loop
      declare
         Boyut    : constant Positive := Oku_Tam;
         Esik     : constant Float := Oku_F;
         Nms_Esik : constant Long_Float := Oku;
         Oran     : constant Long_Float := Oku;
         Toplam   : constant Natural := Oku_Tam;
         Cikislar : Kayan_Erisim := new Kayan_Dizisi (0 .. Toplam - 1);
         Sonuc    : Tespit_Erisim := new Tespit_Dizisi (1 .. Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut) / 6);
         Sayi     : Natural;
         Sayi_R   : Natural;
         Uyusuyor : Boolean := True;
      begin
         for I in Cikislar'Range loop
            Cikislar (I) := Oku_F;
         end loop;
         Drone_Spark.Cozme.Coz (Cikislar.all, Boyut, Esik, Nms_Esik, Oran, Sonuc.all, Sayi);
         Sayi_R := Oku_Tam;
         if Sayi /= Sayi_R then
            Uyusuyor := False;
            Put_Line ("Çözme farkı: vaka" & V'Image & ", tespit sayısı Ada" & Sayi'Image & ", Rust" & Sayi_R'Image);
         end if;
         for I in 1 .. Sayi_R loop
            declare
               Skor : constant Float := Oku_F;
               X1   : constant Long_Float := Oku;
               Y1   : constant Long_Float := Oku;
               X2   : constant Long_Float := Oku;
               Y2   : constant Long_Float := Oku;
            begin
               if I <= Sayi then
                  declare
                     T : constant Tespit := Sonuc (I);
                  begin
                     if not (Ayni (Float (T.S), Skor) and then Long_Float (Float (T.S)) = T.S
                             and then Ayni (T.K.X1, X1) and then Ayni (T.K.Y1, Y1)
                             and then Ayni (T.K.X2, X2) and then Ayni (T.K.Y2, Y2))
                     then
                        if Uyusuyor then
                           Put_Line ("Çözme farkı: vaka" & V'Image & ", tespit" & I'Image);
                        end if;
                        Uyusuyor := False;
                     end if;
                  end;
               end if;
            end;
         end loop;
         Coz_Tespit := Coz_Tespit + Sayi_R;
         if Uyusuyor then
            Coz_Ayni := Coz_Ayni + 1;
         else
            Coz_Farkli := Coz_Farkli + 1;
         end if;
         Put_Line ("  çözme vaka" & V'Image & ": boyut" & Boyut'Image & ", tespit" & Sayi'Image);
         Birak (Cikislar);
         Birak (Sonuc);
      end;
   end loop;

   ---------------------------------------------------------------- ortalama kesinlik
   Vaka := Oku_Tam;
   for V in 1 .. Vaka loop
      declare
         Ng  : constant Natural := Oku_Tam;
         Nt  : constant Natural := Oku_Tam;
         Iou : constant Long_Float := Oku;
         G   : Gercek_Dizisi (1 .. Ng);
         T   : Tahmin_Dizisi (1 .. Nt);
         Ap_R, Ap : Long_Float;
      begin
         for I in G'Range loop
            G (I).Goruntu := Oku_Tam;
            G (I).K.X := Oku;
            G (I).K.Y := Oku;
            G (I).K.W := Oku;
            G (I).K.H := Oku;
            G (I).Kalabalik := Oku_Tam = 1;
         end loop;
         for I in T'Range loop
            T (I).Goruntu := Oku_Tam;
            T (I).Skor := Oku;
            T (I).K.X := Oku;
            T (I).K.Y := Oku;
            T (I).K.W := Oku;
            T (I).K.H := Oku;
         end loop;
         Ap_R := Oku;
         Ap := Ortalama_Kesinlik (G, T, Iou);
         if Ap = -1.0 then
            Map_Eksi := Map_Eksi + 1;
         end if;
         if Ayni (Ap, Ap_R) then
            Map_Ayni := Map_Ayni + 1;
         else
            Map_Farkli := Map_Farkli + 1;
            Put ("AP farkı: vaka" & V'Image & " Ada ");
            Put (Ap, Fore => 1, Aft => 17, Exp => 3);
            Put (" Rust ");
            Put (Ap_R, Fore => 1, Aft => 17, Exp => 3);
            New_Line;
         end if;
      end;
   end loop;
   Close (Dosya);

   New_Line;
   Put_Line ("Ön işleme (Hazirla):           " & On_Ayni'Image & " vaka bit bit aynı," & On_Farkli'Image & " farklı");
   Put_Line ("Ön işleme (3 parça satır):     " & Parca_Ayni'Image & " vaka bit bit aynı,"
             & Parca_Farkli'Image & " farklı");
   Put_Line ("Çözme (Coz):                   " & Coz_Ayni'Image & " vaka bit bit aynı," & Coz_Farkli'Image
             & " farklı (toplam" & Coz_Tespit'Image & " tespit)");
   Put_Line ("Ortalama kesinlik:             " & Map_Ayni'Image & " vaka bit bit aynı," & Map_Farkli'Image
             & " farklı (" & Map_Eksi'Image & " vaka -1: gerçek kutu yok)");
end Sinama_Goruntu;
