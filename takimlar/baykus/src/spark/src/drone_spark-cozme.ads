--  YOLOX ham çıktısını kutulara çevirme: rust/cekirdek/src/cozme.rs `coz` karşılığı (bit bit aynı).
--  Karttaki 16 bit modelin 9 sigmoid'siz çıkışı: her ölçek (adım 8, 16, 32) için kutu [4,n,n],
--  güven [n,n], sınıf [n,n] (güven ve sınıf logit). Skor = σ(güven)·σ(sınıf) (f32), kutu f64,
--  w,h logit'i exp'ten önce [-10, 10] aralığına kırpılır; sınıfsız NMS; sonra kutular / Oran.

with Drone_Spark.Geometri, Drone_Spark.On_Isleme;

package Drone_Spark.Cozme with SPARK_Mode is

   --  Ham çıkış değerleri için kanıtlanan aralık: model logit'leri ve kutu kaymaları bunun çok içinde
   --  (tipik olarak birkaç onluk). Çözülmüş kutuların Geometri.Koord içinde kalmasını sağlar.
   Cikis_Siniri : constant := 1.0E4;

   --  Oran'ın (On_Isleme.Oran) en küçük değeri: 640'lık girişte 64 000 piksellik görüntüye karşılık gelir.
   En_Kucuk_Oran : constant := 0.01;

   --  9 çıkışın toplamı (640 için 8400*6).
   function Cikis_Uzunlugu (Boyut : Positive) return Natural is
     (6 * ((Boyut / 8) * (Boyut / 8) + (Boyut / 16) * (Boyut / 16) + (Boyut / 32) * (Boyut / 32)))
   with Pre => Boyut <= On_Isleme.En_Buyuk_Kenar;

   function Sinirli (C : On_Isleme.Kayan_Dizisi) return Boolean is
     (for all I in C'Range => C (I) in -Cikis_Siniri .. Cikis_Siniri);

   --  Cikislar: 9 çıkış ONNX sırasıyla art arda (kutu8 [4,n,n], guven8 [n,n], sinif8 [n,n], kutu16, ...,
   --  sinif32), n = Boyut/adım.
   --  Sonuc (1 .. Sayi): skor azalan (eşitlikte giriş sırası), NMS uygulanmış, özgün görüntü koordinatında
   --  (kutu / Oran). Sonuc'un kapasitesi en az aday sayısı kadar olmalı (Cikis_Uzunlugu (Boyut) / 6).
   --  Kanıtlanan: çalışma anı hatası yok (taşma, dizi sınırı, aralık), Sayi <= Sonuc'Length.
   procedure Coz
     (Cikislar : On_Isleme.Kayan_Dizisi;
      Boyut    : Positive;
      Esik     : Float;
      Nms_Esik : Geometri.Oran;
      Oran     : Long_Float;
      Sonuc    : out Geometri.Tespit_Dizisi;
      Sayi     : out Natural)
   with Pre  => Boyut <= On_Isleme.En_Buyuk_Kenar
                and then Long_Long_Integer (Cikislar'Length) = Long_Long_Integer (Cikis_Uzunlugu (Boyut))
                and then Long_Long_Integer (Sonuc'Length) >= Long_Long_Integer (Cikis_Uzunlugu (Boyut) / 6)
                and then Sinirli (Cikislar)
                and then Oran >= En_Kucuk_Oran,
        Post => Long_Long_Integer (Sayi) <= Long_Long_Integer (Sonuc'Length);

end Drone_Spark.Cozme;
