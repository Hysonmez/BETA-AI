--  Görüntüyü modele hazırlama: rust/cekirdek/src/on_isleme.rs `hazirla` karşılığı (bit bit aynı).
--  En-boy oranı korunarak Boyut x Boyut kareye küçültülür (OpenCV INTER_LINEAR örnekleme noktaları,
--  11 bit sabit noktalı tam sayılı ağırlıklar), sol üst köşeye yaslanır, kalan yer 114 ile doldurulur.
--  Çıktı CHW, kanal sırası B,G,R, tür f32 (Float), 0–255 (normalizasyon yok).

with Interfaces;

package Drone_Spark.On_Isleme with SPARK_Mode is

   type Bayt_Dizisi  is array (Natural range <>) of Interfaces.Unsigned_8;
   type Kayan_Dizisi is array (Natural range <>) of Float;   --  f32, Rust ile aynı

   En_Buyuk_Kenar : constant := 8192;
   subtype Kenar is Positive range 1 .. En_Buyuk_Kenar;

   --  min(boyut/boy, boyut/en), Rust ile aynı f64 işlemleri.
   function Oran (En, Boy, Boyut : Kenar) return Long_Float;

   --  Küçültülmüş görüntünün boyu: (kenar · oran) kesilir, en az 1. Kanıtlanan: Boyut'u aşmaz.
   procedure Yeni_Boyut (En, Boy, Boyut : Kenar; Yeni_En, Yeni_Boy : out Kenar)
   with Post => Yeni_En <= Boyut and then Yeni_Boy <= Boyut;

   --  Hepsi 114.0 (dolgu rengi).
   procedure Doldur (Cikti : out Kayan_Dizisi);

   --  Kaynak: satır satır piksel başına 3 bayt (RGB=True ise R,G,B; değilse B,G,R), uzunluk En*Boy*3.
   --  Cikti: 3*Boyut*Boyut, CHW, kanal sırası B,G,R. Yalnız hedef satırlar Ilk..Son (0 tabanlı) yazılır;
   --  Yeni_Boy ve sonrası atlanır. Ayrık satır aralıklarıyla paralel çağrılabilir (başka yere yazmaz).
   procedure Satirlari_Hazirla
     (Kaynak : Bayt_Dizisi;
      En     : Kenar;
      Boy    : Kenar;
      RGB    : Boolean;
      Boyut  : Kenar;
      Ilk    : Natural;
      Son    : Natural;
      Cikti  : in out Kayan_Dizisi)
   with Pre => Long_Long_Integer (Kaynak'Length) = Long_Long_Integer (En * Boy * 3)
               and then Long_Long_Integer (Cikti'Length) = Long_Long_Integer (3 * Boyut * Boyut);

   --  Bayt çıktılı ikizler (30.11.2026): uint8 girişli derlemede TIDL'e doğrudan verilir. Float çıktının
   --  (4 kat büyük dizi) yazılıp sonra bayta çevrilmesi kart başına ~3 ms bellek trafiği ekliyordu.
   --  Değerler Satirlari_Hazirla'nın Float çıktısıyla aynıdır (karışım zaten 0–255 tam sayı).
   procedure Doldur_U8 (Cikti : out Bayt_Dizisi);
   procedure Satirlari_Hazirla_U8
     (Kaynak : Bayt_Dizisi;
      En     : Kenar;
      Boy    : Kenar;
      RGB    : Boolean;
      Boyut  : Kenar;
      Ilk    : Natural;
      Son    : Natural;
      Cikti  : in out Bayt_Dizisi)
   with Pre => Long_Long_Integer (Kaynak'Length) = Long_Long_Integer (En * Boy * 3)
               and then Long_Long_Integer (Cikti'Length) = Long_Long_Integer (3 * Boyut * Boyut);
   --  Doldur + tüm satırlar; Oran_Sonuc = Oran (En, Boy, Boyut) (özgün koordinata dönüş: kutu / oran).
   procedure Hazirla
     (Kaynak     : Bayt_Dizisi;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : out Kayan_Dizisi;
      Oran_Sonuc : out Long_Float)
   with Pre => Long_Long_Integer (Kaynak'Length) = Long_Long_Integer (En * Boy * 3)
               and then Long_Long_Integer (Cikti'Length) = Long_Long_Integer (3 * Boyut * Boyut);

end Drone_Spark.On_Isleme;
