pragma Ada_2022;  --  yinelemeli bileşenli toplamlar ((for J in ... => ...)) için

with Ada.Numerics.Elementary_Functions;
with Ada.Numerics.Long_Elementary_Functions;
with Drone_Spark.Siralama;

package body Drone_Spark.Cozme with SPARK_Mode is

   use Geometri;

   --  expf'nin sonlu kaldığı en büyük f32 (0x42B17217). Bunun üstünde expf = +sonsuz ve Rust'ta
   --  1/(1+sonsuz) = 0; SPARK'ta sonsuz olmadığı için bu durum ayrı dalda aynı sonucu verir.
   Tasma_Esigi : constant := 88.72283172607421875;

   --  C kütüphanesi (libm) sınırı: expf ve exp, Rust'ın da çağırdığı aynı işlevler (bit bit aynılık
   --  bunlara dayanır). GNATprove exp'in değeri hakkında hiçbir şey bilmediği için bu iki ince sarmalayıcının
   --  gövdesi SPARK dışıdır ve sözleşmeleri KANITLANMAZ, varsayılır (güven noktası): exp pozitif ve
   --  artandır; expf(88,7228317) ≈ 3,402798e38 < 3,4028e38, exp(10) ≈ 22026,47.
   function Exp_F (X : Float) return Float
   with Pre  => X <= Tasma_Esigi,
        Post => Exp_F'Result in 0.0 .. 3.4028E38;

   function Exp_F (X : Float) return Float with SPARK_Mode => Off is
   begin
      return Ada.Numerics.Elementary_Functions.Exp (X);
   end Exp_F;

   En_Buyuk_Exp : constant := 22027.0;

   function Exp_D (X : Long_Float) return Long_Float
   with Pre  => X in -10.0 .. 10.0,
        Post => Exp_D'Result in 0.0 .. En_Buyuk_Exp;

   function Exp_D (X : Long_Float) return Long_Float with SPARK_Mode => Off is
   begin
      return Ada.Numerics.Long_Elementary_Functions.Exp (X);
   end Exp_D;

   --  σ(t) = 1/(1 + e^−t), f32 (Rust sigmoid ile aynı işlemler).
   function Sigmoid (T : Float) return Float
   with Post => Sigmoid'Result in 0.0 .. 1.0;

   function Sigmoid (T : Float) return Float is
   begin
      if -T > Tasma_Esigi then
         return 0.0;
      end if;
      return 1.0 / (1.0 + Exp_F (-T));
   end Sigmoid;

   --  w veya h: exp(logit [-10, 10]'a kırpılmış) · adım (Rust: clamp f32'de, exp f64'te).
   function Genislik (C : Float; S : Long_Float) return Long_Float
   with Pre  => S in 8.0 .. 32.0,
        Post => Genislik'Result in 0.0 .. En_Buyuk_Exp * 32.0
   is
      Kc : constant Float := Float'Min (Float'Max (C, -10.0), 10.0);
   begin
      return Exp_D (Long_Float (Kc)) * S;
   end Genislik;

   --  Model koordinatındaki aday kutular için kanıtlanan sınır: |kayma| <= 1e4, ızgara < 1024, adım <= 32
   --  ve w/2 <= 22027·16 ile |x| <= (1e4 + 1023)·32 + 352 432 < 8e5. Oran >= 0,01 ile bölününce < 8e7.
   Aday_Siniri : constant := 8.0E5;
   subtype Aday_Koord is Long_Float range -Aday_Siniri .. Aday_Siniri;

   subtype Adim_Degeri    is Long_Float range 8.0 .. 32.0;
   subtype Izgara         is Natural range 0 .. 1023;
   subtype Kayma          is Long_Float range -Cikis_Siniri .. Cikis_Siniri;
   subtype Izgara_Toplami is Long_Float range -Cikis_Siniri .. Cikis_Siniri + 1023.0;
   subtype Merkez         is Long_Float range -32.0 * Cikis_Siniri .. 32.0 * (Cikis_Siniri + 1023.0);
   subtype Yarim          is Long_Float range 0.0 .. En_Buyuk_Exp * 16.0;

   --  merkez = t · adım. GCC -O3 aarch64'te bu çarpımı sonraki ± w/2 ile tek FMA komutuna kaynaştırıyor
   --  (aralık denetimi engellemiyor), Rust kaynaştırmıyor. Adım 2'nin kuvveti olduğundan çarpım zaten
   --  kesin ve sonuç değişmez; yine de satır içine alınmayan ayrı işlev: hem güvence hem de aralık
   --  kanıtı tek yerde.
   function Carp (T : Izgara_Toplami; S : Adim_Degeri) return Merkez
   with Post => Carp'Result = T * S;
   pragma No_Inline (Carp);

   function Carp (T : Izgara_Toplami; S : Adim_Degeri) return Merkez is (T * S);

   function Aday_Uygun (K : Kutu) return Boolean is
     (Duzgun (K)
      and then K.X1 in Aday_Koord and then K.Y1 in Aday_Koord
      and then K.X2 in Aday_Koord and then K.Y2 in Aday_Koord);

   --  Özgün görüntü koordinatına dönüş: x / oran (Rust ile aynı bölme). |x| <= 8e5 ve oran >= 0,01
   --  olduğundan |x / oran| <= 8e7 < Koord sınırı (1e8); iki uç dal yalnız koruma (kanıt aracı kayan
   --  noktalı bölmenin paydaya göre tekdüzeliğini --level=2'de çıkaramıyor), hiçbir geçerli girdide girilmez.
   function Ozgune (X : Aday_Koord; O : Long_Float) return Koord
   with Pre => O >= En_Kucuk_Oran
   is
      V : constant Long_Float := X / O;
   begin
      if V > Sinir then
         return Sinir;
      elsif V < -Sinir then
         return -Sinir;
      end if;
      return V;
   end Ozgune;

   ---------
   -- Coz --
   ---------

   procedure Coz
     (Cikislar : On_Isleme.Kayan_Dizisi;
      Boyut    : Positive;
      Esik     : Float;
      Nms_Esik : Geometri.Oran;
      Oran     : Long_Float;
      Sonuc    : out Geometri.Tespit_Dizisi;
      Sayi     : out Natural)
   is
      --  σ(güven) >= eşik gerekli olduğundan önce güven logit'ine ln(e/(1−e)) eşiği konur (Rust ile aynı).
      Filtre   : constant Boolean := Esik > 0.0 and then Esik < 1.0;
      Logit    : Float := 0.0;
      Uzunluk  : constant Natural := Cikis_Uzunlugu (Boyut);
      Kapasite : constant Natural := Uzunluk / 6;
      N8       : constant Natural := (Boyut / 8) * (Boyut / 8);
      N16      : constant Natural := (Boyut / 16) * (Boyut / 16);
      N        : Natural := 0;  --  aday sayısı (Sonuc'un başında biriktirilir)

      function Adaylar_Uygun return Boolean is
        (N <= Kapasite
         and then (for all J in Sonuc'Range => (if J - Sonuc'First < N then Aday_Uygun (Sonuc (J).K))));

      --  Bir ölçeğin adaylarını Sonuc'un sonuna ekler (Rust coz_olcekler döngüsü).
      procedure Olcek_Tara (Adim : Positive; Ofset : Natural; Onceki : Natural)
      with Pre  => (Adim = 8 or else Adim = 16 or else Adim = 32)
                   and then Boyut <= On_Isleme.En_Buyuk_Kenar
                   and then Onceki <= Kapasite
                   and then (Boyut / Adim) * (Boyut / Adim) <= Kapasite - Onceki
                   and then Ofset <= Uzunluk
                   and then 6 * ((Boyut / Adim) * (Boyut / Adim)) <= Uzunluk - Ofset
                   and then Long_Long_Integer (Cikislar'Length) = Long_Long_Integer (Uzunluk)
                   and then Long_Long_Integer (Sonuc'Length) >= Long_Long_Integer (Kapasite)
                   and then Sinirli (Cikislar)
                   and then N <= Onceki
                   and then Adaylar_Uygun,
           Post => N <= Onceki + (Boyut / Adim) * (Boyut / Adim) and then Adaylar_Uygun
      is
         Nk   : constant Natural := Boyut / Adim;  --  ızgara kenarı (<= 1024)
         Alan : constant Natural := Nk * Nk;
         S    : constant Adim_Degeri := Long_Float (Adim);
      begin
         if Alan = 0 then
            return;
         end if;
         pragma Assert (Nk <= 1024);
         declare
            Taban : constant Natural := Cikislar'First + Ofset;
         begin
            for I in 0 .. Alan - 1 loop
               pragma Loop_Invariant (N <= Onceki + I and then Adaylar_Uygun);
               declare
                  G    : constant Float := Cikislar (Taban + 4 * Alan + I);
                  Skor : Float;
               begin
                  if not (Filtre and then G < Logit) then
                     Skor := Sigmoid (G) * Sigmoid (Cikislar (Taban + 5 * Alan + I));
                     if not (Skor < Esik) then
                        declare
                           Gx : constant Izgara := I mod Nk;
                           Gy : constant Izgara := I / Nk;
                        begin
                           pragma Assert (Gy < Nk);
                           declare
                              --  Ara değerler sınırlı alt türlerle (Geometri'deki yöntem): Rust ile aynı
                              --  işlemler, her atamanın aralığı ayrıca kanıtlanır.
                              Kx : constant Kayma := Long_Float (Cikislar (Taban + I));
                              Ky : constant Kayma := Long_Float (Cikislar (Taban + Alan + I));
                              Tx : constant Izgara_Toplami := Kx + Long_Float (Gx);
                              Ty : constant Izgara_Toplami := Ky + Long_Float (Gy);
                              Cx : constant Merkez := Carp (Tx, S);
                              Cy : constant Merkez := Carp (Ty, S);
                              Yw : constant Yarim := Genislik (Cikislar (Taban + 2 * Alan + I), S) / 2.0;
                              Yh : constant Yarim := Genislik (Cikislar (Taban + 3 * Alan + I), S) / 2.0;
                              K  : constant Kutu := (X1 => Cx - Yw, Y1 => Cy - Yh, X2 => Cx + Yw, Y2 => Cy + Yh);
                           begin
                              pragma Assert (Cx - Yw <= Cx and then Cx <= Cx + Yw);
                              pragma Assert (Cy - Yh <= Cy and then Cy <= Cy + Yh);
                              pragma Assert (Aday_Uygun (K));
                              pragma Assert (N < Kapasite);
                              N := N + 1;
                              Sonuc (Sonuc'First + (N - 1)) := (K => K, S => Long_Float (Skor));
                              pragma Assert (Aday_Uygun (Sonuc (Sonuc'First + (N - 1)).K));
                              pragma Assert (Adaylar_Uygun);
                           end;
                        end;
                     end if;
                  end if;
               end;
            end loop;
         end;
      end Olcek_Tara;

   begin
      Sonuc := [others => (K => (others => 0.0), S => 0.0)];
      if Filtre then
         declare
            Oran_E : constant Float := Esik / (1.0 - Esik);
         begin
            if Oran_E > 0.0 then
               Logit := Ada.Numerics.Elementary_Functions.Log (Oran_E);
            else
               --  koruma (0 < e < 1 iken bölüm pozitif); Rust'taki −sonsuz gibi hiçbir adayı elemez
               Logit := Float'First;
            end if;
         end;
      end if;

      Olcek_Tara (8, 0, 0);
      Olcek_Tara (16, 6 * N8, N8);
      Olcek_Tara (32, 6 * (N8 + N16), N8 + N16);

      --  Skora göre azalan, kararlı (Rust sort_by); sonra NMS ve özgün koordinata dönüş.
      declare
         Na   : constant Natural := N;
         Sira : Siralama.Oge_Dizisi (1 .. Na) :=
           [for J in 1 .. Na => (Anahtar => -Sonuc (Sonuc'First + (J - 1)).S, Indis => J)];
      begin
         Siralama.Sirala (Sira, 1, Na);
         declare
            D     : constant Tespit_Dizisi (1 .. Na) :=
              [for J in 1 .. Na => Sonuc (Sonuc'First + (Sira (J).Indis - 1))];
            Tut   : Bayrak_Dizisi (1 .. Na);
            Kalan : Natural;
            Yaz   : Natural := 0;
         begin
            pragma Assert (for all J in 1 .. Na => Aday_Uygun (D (J).K));
            NMS (D, Nms_Esik, Tut, Kalan);
            pragma Assert (Kalan <= Na);
            for J in 1 .. Na loop
               pragma Loop_Invariant (Yaz < J);
               if Tut (J) then
                  Yaz := Yaz + 1;
                  Sonuc (Sonuc'First + (Yaz - 1)) :=
                    (K => (X1 => Ozgune (D (J).K.X1, Oran), Y1 => Ozgune (D (J).K.Y1, Oran),
                           X2 => Ozgune (D (J).K.X2, Oran), Y2 => Ozgune (D (J).K.Y2, Oran)),
                     S => D (J).S);
               end if;
            end loop;
            Sayi := Yaz;
         end;
      end;
   end Coz;

end Drone_Spark.Cozme;
