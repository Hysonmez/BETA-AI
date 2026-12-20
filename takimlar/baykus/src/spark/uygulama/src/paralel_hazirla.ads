--  Görüntüyü modele hazırlamanın çok çekirdekli sürümü: rust/cekirdek/src/on_isleme.rs `hazirla` gibi
--  hedef satırları çekirdeklere (en çok 8) böler. Her parça SPARK ile kanıtlanmış
--  Drone_Spark.On_Isleme.Satirlari_Hazirla ile hazırlanır; sonuç tek iş parçacıklı Hazirla ile bit bit aynı.
--  İşçi görevleri ilk çağrıda bir kez kurulur ve süreç boyunca bekler (her karede görev açılmaz).
--  Aynı anda tek çağıran olmalı (canlı kipte kamera görevi).

with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;
with Tampon;

package Paralel_Hazirla is

   --  Kaynak.all: En*Boy*3 bayt (RGB = True ise R,G,B). Cikti.all: 3*Boyut*Boyut (CHW, B,G,R).
   --  Oran_Sonuc: Oran (En, Boy, Boyut) (kutu_ozgun = kutu_model / oran).
   procedure Hazirla
     (Kaynak     : Tampon.Bayt_Erisim;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : Tampon.Kayan_Erisim;
      Oran_Sonuc : out Long_Float);

   --  Aynısı, bayt çıktı (uint8 girişli derleme; 30.11.2026). Cikti.all: 3*Boyut*Boyut bayt.
   procedure Hazirla_U8
     (Kaynak     : Tampon.Bayt_Erisim;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : Tampon.Bayt_Erisim;
      Oran_Sonuc : out Long_Float);

end Paralel_Hazirla;
