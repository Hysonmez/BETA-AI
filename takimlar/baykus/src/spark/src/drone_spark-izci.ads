--  Tek hedef izleyici: rust/cekirdek/src/izci.rs `Izci` karşılığı (çok kollu `rotalar` hariç; canlı
--  kipte kullanılmıyor). Her karede tespitler arasından önceki harekete göre beklenen noktaya en
--  yakın olanı seçer (kapı dışındaysa almaz); uzun kayıpta en güvenli tespitle yeniden başlar.
--  Kısa ufuklu tahmin sabit hız Kalman (Drone_Spark.Kestirim) ile yapılır.
--
--  Kanıtlanan: hiçbir girdi için çalışma anı hatası yok. Kayan nokta işlemleri Rust'takiyle aynı
--  sırada: normal kullanımda sonuçlar Rust'la bit bit aynı (sinama/sinama_izci.adb). Rust'ta olmayan
--  KORUMALAR (normal kullanımda hiç devreye girmez):
--    * T, 0 .. 1e6 sn aralığına kırpılır (Kestirim.Zaman_Kirp);
--    * kayıp sayacı Natural'Last'ta durur (Rust usize);
--    * hız uydurmasında Σ(t - t̄)² < 1e-3 ise hız yok sayılır. Rust bu noktaya yalnız ilk ve son
--      kaydın arası >= 0,15 sn iken gelir; o durumda Σ(t - t̄)² >= 0,15² / 2 > 0,011 olur, yani
--      koruma Rust'ın girdiği hiçbir durumda tetiklenmez (sıfıra bölmeyi kanıtlatmak için);
--    * hız uydurmasının toplamları (Σt, Σy, Σ(t-t̄)(y-ȳ), Σ(t-t̄)²) matematiksel üst sınırlarının
--      üstüne çıkarsa hız yok sayılır: girdi sınırlarından aşılamaz, hiç tetiklenmez (kanıt aracına
--      döngü boyunca aralığı vermek için).
--  Mesafe Rust'taki gibi C kitaplığının hypot işleviyle hesaplanır (aynı sonuç için); dış işlev
--  olduğundan kanıt yalnız onun yan etkisiz olduğunu varsayar.

with Drone_Spark.Geometri;
with Drone_Spark.Kestirim;

package Drone_Spark.Izci with SPARK_Mode is

   --  Izci_Ayar: Eski (n) Python rota.py ile birebir eski davranış (tek eşik dışarıda, kayıp sınırı
   --  kare). Onerilen: kayıp sınırı saniye ve çift eşik (başlatmak için güçlü, iz sürerken zayıf).
   type Izci_Ayar is record
      Kayip_Siniri   : Natural := 12;
      Kayip_Suresi   : Long_Float := -1.0;   --  < 0: yok (Rust Option None)
      Baslatma_Esigi : Long_Float := 0.0;
      Takip_Esigi    : Long_Float := 0.0;
   end record;

   function Eski (Kayip_Siniri : Natural) return Izci_Ayar;

   --  12, 0.6, 0.3, 0.1. Eşikler Rust'ta f32: 0,3 ve 0,1'in f32 değerleri kullanılır (f32 skorlarla
   --  karşılaştırma Rust'takiyle aynı sonucu versin).
   function Onerilen return Izci_Ayar;

   Gecmis_Uzunlugu : constant := 90;

   type Izci is private with Default_Initial_Condition;

   function Yeni (Ayar : Izci_Ayar) return Izci;

   --  Bir karenin tespitlerini işler; seçilen tespiti (Var = False ise yok) döndürür.
   procedure Guncelle
     (Iz      : in out Izci;
      T       : Long_Float;
      Kutular : Geometri.Tespit_Dizisi;
      Secilen : out Geometri.Tespit;
      Var     : out Boolean);

   --  İz var ve henüz yeniden yakalama kipine düşmedi mi?
   function Izliyor (Iz : Izci; T : Long_Float) return Boolean;

   --  Bu tespitlerle iz sürdürülebilir mi (beklenen yerin yakınında kabul edilecek tespit var mı)?
   function Eslesen_Var
     (Iz : Izci; T : Long_Float; Kutular : Geometri.Tespit_Dizisi) return Boolean;

   --  Son güncellemeden Ufuk sn sonrası için tahmin kutusu (merkez x, y, en, boy), sabit hız
   --  Kalman; kutu boyu hedefin son boyu. İz yoksa Var = False.
   procedure Kisa_Tahmin
     (Iz : Izci; Ufuk : Long_Float; X, Y, W, H : out Long_Float; Var : out Boolean);

   --  T anında hedefin beklenen kutusu (merkez x, y, en, boy); iz yoksa Var = False.
   procedure Beklenen_Kutu
     (Iz : Izci; T : Long_Float; X, Y, W, H : out Long_Float; Var : out Boolean);

   function Kayip (Iz : Izci) return Natural;

   --  Ekler (Rust `tahmin` ve `iz`):

   --  T anında beklenen merkez; iz yoksa Var = False.
   procedure Tahmin (Iz : Izci; T : Long_Float; X, Y : out Long_Float; Var : out Boolean);

   type Nokta is record
      X, Y : Long_Float := 0.0;
   end record;
   type Nokta_Dizisi is array (1 .. Gecmis_Uzunlugu) of Nokta;

   --  Son Sn saniyelik iz (merkezler), Noktalar (1 .. Sayi).
   procedure Son_Iz
     (Iz : Izci; Sn : Long_Float; Noktalar : out Nokta_Dizisi; Sayi : out Natural)
   with Post => Sayi <= Gecmis_Uzunlugu;

private

   --  Tespit merkezi ve boyu için sınırlar (Geometri.Sinir <= 1e8 varsayımıyla kanıtlanır).
   subtype Merkez is Long_Float range -1.0E8 .. 1.0E8;
   subtype Boyut  is Long_Float range -2.0E8 .. 2.0E8;

   type Kayit is record
      T      : Kestirim.Zaman := 0.0;
      Cx, Cy : Merkez := 0.0;
      W, H   : Boyut := 0.0;
   end record;

   type Kayit_Dizisi is array (1 .. Gecmis_Uzunlugu) of Kayit;
   subtype Gecmis_Sayisi is Natural range 0 .. Gecmis_Uzunlugu;

   --  Geçmiş: Gecmis (1 .. N), en eski başta (Rust VecDeque, en çok 90 kayıt).
   type Izci is record
      Gecmis     : Kayit_Dizisi;
      N          : Gecmis_Sayisi := 0;
      Kayip      : Natural := 0;
      Ayar       : Izci_Ayar;
      Kalman_Var : Boolean := False;
      Kalman     : Kestirim.Kalman;
   end record;

   function Kayip (Iz : Izci) return Natural is (Iz.Kayip);

end Drone_Spark.Izci;
