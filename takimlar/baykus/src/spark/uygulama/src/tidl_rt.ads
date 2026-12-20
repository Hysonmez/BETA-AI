--  TIDL-RT arka ucu (kartın C7x/MMA hızlandırıcısı): rust/calistir/src/cikarim/tidl.rs'nin Ada karşılığı.
--  libvx_tidl_rt.so çalışma anında açılır; TI'nin ONNX Runtime eklentisindeki çağrı sırası izlenir.
--  Yapılar itidl_rt.h ile aynı yerleşimde elle yazıldı (başlık TI lisanslı, repoya kopyalanmadı); boyut ve
--  alan konumları derleme anında denetlenir (Rust'taki assert'lerle aynı değerler, LP64).

with Drone_Spark.On_Isleme; use Drone_Spark.On_Isleme;

package Tidl_Rt is

   Tidl_Hatasi : exception;

   --  artifacts klasöründen (subgraph_0_tidl_net.bin + subgraph_0_tidl_io_1.bin) modeli hızlandırıcıya yükler.
   procedure Yukle (Artifacts : String; Boyut : Positive);

   --  Giris: 3*Boyut*Boyut CHW (BGR, 0–255). Cikislar: 9 çıkış ONNX sırasıyla art arda (Cozme'nin beklediği
   --  düzen), uzunluk Drone_Spark.Cozme.Cikis_Uzunlugu (Boyut).
   procedure Calistir (Giris : Kayan_Dizisi; Cikislar : out Kayan_Dizisi);
   --  Derleme uint8 girişli mi (artifacts/giris_uint8)? Öyleyse Calistir_U8 bayt girişi doğrudan verir.
   function Giris_Uint8 return Boolean;
   procedure Calistir_U8 (Giris : Bayt_Dizisi; Cikislar : out Kayan_Dizisi)
   with Pre => Giris_Uint8;

   --  TIDLRT_delete: hızlandırıcıyı serbest bırakır (çıkıştan önce mutlaka; sinyal yolunda da çağrılır).
   procedure Kapat;

   function Yuklu return Boolean;

   --  İkinci model (30.11.2026, kuş sınıflandırıcısı): aynı süreçte ikinci TIDL-RT oturumu. Tek girişli uint8
   --  (Kirpma'nın uzunluğu derlemenin girişiyle aynı olmalı), tek çıkış "logit" (Logit'in uzunluğu kadar kayan
   --  sayı). Yukle'den sonra çağrılır (kütüphane ortak); Kapat ikisini de kapatır.
   procedure Ikinci_Yukle (Artifacts : String; Giris_Uzun, Cikis_Uzun : Positive);
   procedure Ikinci_Calistir (Kirpma : Bayt_Dizisi; Logit : out Kayan_Dizisi);
   function Ikinci_Yuklu return Boolean;

end Tidl_Rt;
