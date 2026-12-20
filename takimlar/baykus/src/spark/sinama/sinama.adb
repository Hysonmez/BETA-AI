--  Kanıtlanmış SPARK işlevlerini Rust çekirdeğinin sonuçlarıyla karşılaştırır.
--  Girdi: rust/testdata/spark_karsilastirma.txt (Rust testi spark_karsilastirma_verisi_yaz üretir).
--  Çalıştırma: cd spark/sinama && alr exec -- gprbuild -P sinama.gpr && ./obj/sinama

with Ada.Text_IO;            use Ada.Text_IO;
with Ada.Integer_Text_IO;    use Ada.Integer_Text_IO;
with Ada.Long_Float_Text_IO; use Ada.Long_Float_Text_IO;
with Ada.Command_Line;
with Drone_Spark.Geometri;   use Drone_Spark.Geometri;

procedure Sinama is
   Dosya : File_Type;
   Yol   : constant String :=
     (if Ada.Command_Line.Argument_Count > 0 then Ada.Command_Line.Argument (1)
      else "../../rust/testdata/spark_karsilastirma.txt");
   Vaka_Sayisi, Cift_Sayisi : Integer;
   Nms_Uyusan, Nms_Farkli   : Natural := 0;
   Iou_Uyusan, Iou_Farkli   : Natural := 0;
   En_Buyuk_Fark            : Long_Float := 0.0;

   function Oku return Long_Float is
      V : Long_Float;
   begin
      Get (Dosya, V);
      return V;
   end Oku;
begin
   Open (Dosya, In_File, Yol);
   Get (Dosya, Vaka_Sayisi);
   for V in 1 .. Vaka_Sayisi loop
      declare
         N    : Integer;
         Esik : Long_Float;
      begin
         Get (Dosya, N);
         Esik := Oku;
         declare
            D         : Tespit_Dizisi (1 .. N);
            Beklenen  : Bayrak_Dizisi (1 .. N);
            Tut       : Bayrak_Dizisi (1 .. N);
            Sayi      : Natural;
            B         : Integer;
            Uyusuyor  : Boolean := True;
         begin
            for I in D'Range loop
               D (I).K.X1 := Oku;
               D (I).K.Y1 := Oku;
               D (I).K.X2 := Oku;
               D (I).K.Y2 := Oku;
               D (I).S := Oku;
            end loop;
            for I in Beklenen'Range loop
               Get (Dosya, B);
               Beklenen (I) := B = 1;
            end loop;
            NMS (D, Esik, Tut, Sayi);
            for I in D'Range loop
               if Tut (I) /= Beklenen (I) then
                  Uyusuyor := False;
               end if;
            end loop;
            if Uyusuyor then
               Nms_Uyusan := Nms_Uyusan + 1;
            else
               Nms_Farkli := Nms_Farkli + 1;
               Put_Line ("NMS farkı: vaka" & V'Image);
            end if;
         end;
      end;
   end loop;

   Get (Dosya, Cift_Sayisi);
   for C in 1 .. Cift_Sayisi loop
      declare
         A, B     : Kutu;
         Beklenen : Long_Float;
         Sonuc    : Long_Float;
      begin
         A.X1 := Oku; A.Y1 := Oku; A.X2 := Oku; A.Y2 := Oku;
         B.X1 := Oku; B.Y1 := Oku; B.X2 := Oku; B.Y2 := Oku;
         Beklenen := Oku;
         Sonuc := IoU (A, B);
         En_Buyuk_Fark := Long_Float'Max (En_Buyuk_Fark, abs (Sonuc - Beklenen));
         if Sonuc = Beklenen then
            Iou_Uyusan := Iou_Uyusan + 1;
         else
            Iou_Farkli := Iou_Farkli + 1;
         end if;
      end;
   end loop;
   Close (Dosya);

   Put_Line ("NMS: " & Nms_Uyusan'Image & " vaka birebir aynı," & Nms_Farkli'Image & " farklı");
   Put_Line ("IoU: " & Iou_Uyusan'Image & " çift bit bit aynı," & Iou_Farkli'Image & " farklı");
   Put ("IoU en büyük fark: ");
   Put (En_Buyuk_Fark, Fore => 1, Aft => 3, Exp => 3);
   New_Line;
end Sinama;
