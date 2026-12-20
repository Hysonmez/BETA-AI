--  Jürinin nesne tespiti test seti biçimi (rust/calistir/src/main.rs yolo_test_seti_oku ile aynı kurallar):
--  kök/goruntuler/*.jpg|jpeg|png (ada göre sıralı, kimlik 1'den), kök/etiketler/<ad>.txt (YOLO: sınıf xc yc w h,
--  0–1 arası), kök/siniflar.txt. Etiket dosyası yoksa görüntüde nesne yok sayılır; yalnız 0. sınıf (drone).

with Ada.Containers.Indefinite_Vectors;
with Ada.Containers.Vectors;
with Drone_Spark.Metrik;

package Test_Seti is

   package Yol_Listesi is new Ada.Containers.Indefinite_Vectors (Positive, String);
   package Gercek_Listesi is new Ada.Containers.Vectors (Positive, Drone_Spark.Metrik.Gercek, Drone_Spark.Metrik."=");

   --  Goruntuler (I) → kimlik I.
   procedure Oku (Kok : String; Goruntuler : out Yol_Listesi.Vector; Gercek : out Gercek_Listesi.Vector);

end Test_Seti;
