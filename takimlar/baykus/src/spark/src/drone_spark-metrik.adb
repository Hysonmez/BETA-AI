pragma Ada_2022;  --  yinelemeli bileşenli toplamlar ((for I in ... => ...)) için

with Drone_Spark.Siralama;

package body Drone_Spark.Metrik with SPARK_Mode is

   use Drone_Spark.Siralama;

   subtype Uc      is Long_Float range -Deger_Siniri .. 2.0 * Deger_Siniri;
   subtype Uzunluk is Long_Float range 0.0 .. 3.0 * Deger_Siniri;
   subtype Alan_T  is Long_Float range 0.0 .. 9.0 * Deger_Siniri * Deger_Siniri;
   subtype Birim   is Long_Float range 0.0 .. 1.0;

   type Kayan_Dizi  is array (Positive range <>) of Long_Float;
   type Birim_Dizi  is array (Positive range <>) of Birim;
   type Bayrak_Dizi is array (Positive range <>) of Boolean;
   type Indis_Dizi  is array (Positive range <>) of Natural;

   --  pycocotools: iou eşiği en çok 1 − 1e-10 (Rust: iou_esik.min(1.0 - 1e-10); f64'te aynı değer).
   Ust_Iou : constant := 1.0 - 1.0E-10;
   --  f64::EPSILON = 2^-52 (kesin)
   Eps : constant := 2.0 ** (-52);

   --  Çarpım ayrı bir (satır içine alınmayan) işlevde: GCC -O3 aarch64'te a*b+c'yi tek FMA komutuna
   --  kaynaştırıyor (tek yuvarlama), Rust kaynaştırmıyor; bit bit aynılık için çarpım ayrı yuvarlanmalı.
   function Carp (A, B : Uzunluk) return Alan_T
   with Post => Carp'Result = A * B;
   pragma No_Inline (Carp);

   function Carp (A, B : Uzunluk) return Alan_T is (A * B);

   --  Sayaç bölmeleri ayrı ve küçük bağlamda (kanıt hızlı ve kararlı). Pay, payda tam sayı değerli.
   subtype Sayac is Long_Float range 0.0 .. 2.0 * Long_Float (En_Cok_Kutu) + 1.0;

   function Bol (Pay, Payda : Sayac) return Long_Float
   with Pre  => Payda >= 1.0,
        Post => Bol'Result = Pay / Payda;

   function Bol (Pay, Payda : Sayac) return Long_Float is (Pay / Payda);

   --  tp / (fp + tp + eps): tp <= fp + tp + eps olduğundan <= 1; üst dal yalnız koruma (kanıt aracı
   --  kayan noktalı bölmenin bu ilişkisel sınırını --level=2'de çıkaramıyor), hiçbir zaman girilmez.
   function Kesinlik (Tp, Fp : Natural) return Birim
   with Pre => Tp <= En_Cok_Kutu and then Fp <= En_Cok_Kutu
   is
      Payda : constant Sayac := Long_Float (Fp) + Long_Float (Tp) + Eps;
      Q     : constant Long_Float := Long_Float (Tp) / Payda;
   begin
      return (if Q > 1.0 then 1.0 elsif Q < 0.0 then 0.0 else Q);
   end Kesinlik;

   --------------
   -- Iou_Xywh --
   --------------

   --  Birleşim bundan küçükse k / birleşim taşabilir (alanlar ~1e-280 piksel², gerçekte hiç olmaz).
   Kucuk_Birlesim : constant := 1.0E-280;

   function Iou_Xywh (D, G : Xywh; Kalabalik : Boolean) return Long_Float
   with Pre  => Gecerli (D) and then Gecerli (G),
        Post => Iou_Xywh'Result >= 0.0
   is
      Dx2 : constant Uc := D.X + D.W;
      Dy2 : constant Uc := D.Y + D.H;
      Gx2 : constant Uc := G.X + G.W;
      Gy2 : constant Uc := G.Y + G.H;
      W   : constant Uzunluk := Long_Float'Max (Long_Float'Min (Dx2, Gx2) - Long_Float'Max (D.X, G.X), 0.0);
      H   : constant Uzunluk := Long_Float'Max (Long_Float'Min (Dy2, Gy2) - Long_Float'Max (D.Y, G.Y), 0.0);
      K   : constant Alan_T := Carp (W, H);
      Da  : constant Alan_T := Carp (D.W, D.H);
      --  Kalabalık gerçek kutuda birleşim yerine tespit alanı (pycocotools iscrowd kuralı).
      B   : constant Long_Float := (if Kalabalik then Da else Da + Carp (G.W, G.H) - K);
   begin
      if B <= 0.0 then
         return 0.0;
      elsif B >= Kucuk_Birlesim then
         return K / B;
      elsif K <= B then
         return K / B;
      else
         --  Koruma: Rust'ta k / b burada +sonsuz olabilir; en büyük sonlu sayı, sonraki tüm
         --  karşılaştırmalarda (v < iou) sonsuzla aynı davranır.
         return Long_Float'Last;
      end if;
   end Iou_Xywh;

   -----------------------
   -- Ortalama_Kesinlik --
   -----------------------

   function Ortalama_Kesinlik (G : Gercek_Dizisi; T : Tahmin_Dizisi; Iou_Esik : Long_Float) return Long_Float is
      Ng : constant Natural := G'Length;
      Nt : constant Natural := T'Length;

      --  Görüntülere ayırma (Rust BTreeMap): gerçekler görüntüye göre kararlı sıralanır; tahminler önce
      --  skora göre azalan, sonra görüntüye göre kararlı sıralanır, böylece her görüntünün tahminleri
      --  skor azalan (eşitlikte giriş sırası) olur (Rust: görüntü başına sort_by).
      Gs : Oge_Dizisi (1 .. Ng) :=
        [for I in 1 .. Ng => (Anahtar => Long_Float (G (G'First + (I - 1)).Goruntu), Indis => G'First + (I - 1))];
      Ts : Oge_Dizisi (1 .. Nt) :=
        [for I in 1 .. Nt => (Anahtar => -T (T'First + (I - 1)).Skor, Indis => T'First + (I - 1))];

      --  Görüntü sırasıyla birikim: her tespit için skor, eşleşti mi, yoksayıldı mı (kalabalığa eşleşme)
      Skorlar : Kayan_Dizi (1 .. Nt) := [others => 0.0];
      Eslesti : Bayrak_Dizi (1 .. Nt) := [others => False];
      Yoksay  : Bayrak_Dizi (1 .. Nt) := [others => False];
      M       : Natural := 0;   --  biriken tespit sayısı
      Npig    : Natural := 0;   --  yoksayılmayan (kalabalık olmayan) gerçek kutu sayısı
      Pg      : Positive := 1;  --  Gs'de sıradaki
      Pt      : Positive := 1;  --  Ts'de sıradaki
      Ilk_Iou : constant Long_Float := Long_Float'Min (Iou_Esik, Ust_Iou);
   begin
      Sirala (Gs, G'First, G'Last);
      Sirala (Ts, T'First, T'Last);
      for I in Ts'Range loop
         Ts (I).Anahtar := Long_Float (T (Ts (I).Indis).Goruntu);
         pragma Loop_Invariant (Indisler_Icinde (Ts, T'First, T'Last));
      end loop;
      Sirala (Ts, T'First, T'Last);

      --  Görüntü kimliği sırasıyla gez (Rust: kimlikler sıralı, tekrarsız)
      while Pg <= Ng or else Pt <= Nt loop
         pragma Loop_Invariant (Pg <= Ng + 1 and then Pt <= Nt + 1);
         pragma Loop_Invariant (M <= Pt - 1 and then Npig <= Pg - 1);
         pragma Loop_Variant (Increases => Pg + Pt);
         declare
            G_Bas : constant Positive := Pg;
            T_Bas : constant Positive := Pt;
            Id    : Natural;
         begin
            if Pg <= Ng and then Pt <= Nt then
               Id := Natural'Min (G (Gs (Pg).Indis).Goruntu, T (Ts (Pt).Indis).Goruntu);
            elsif Pg <= Ng then
               Id := G (Gs (Pg).Indis).Goruntu;
            else
               Id := T (Ts (Pt).Indis).Goruntu;
            end if;
            while Pg <= Ng and then G (Gs (Pg).Indis).Goruntu = Id loop
               pragma Loop_Invariant (Pg in G_Bas .. Ng);
               pragma Loop_Variant (Increases => Pg);
               Pg := Pg + 1;
            end loop;
            while Pt <= Nt and then T (Ts (Pt).Indis).Goruntu = Id loop
               pragma Loop_Invariant (Pt in T_Bas .. Nt);
               pragma Loop_Variant (Increases => Pt);
               Pt := Pt + 1;
            end loop;

            declare
               Gn    : constant Natural := Pg - G_Bas;
               Tn    : constant Natural := Natural'Min (Pt - T_Bas, 100);  --  görüntü başına en çok 100
               Bos   : constant Positive := (if Ng > 0 then G'First else 1);
               --  Gerçekler: kalabalık olmayanlar önce, kalabalıklar sona (giriş sırası korunarak)
               Yerel : Indis_Dizi (1 .. Gn) := [others => Bos];
               Kalab : Indis_Dizi (1 .. Gn) := [others => Bos];
               Gt_Es : Bayrak_Dizi (1 .. Gn) := [others => False];
               F, C  : Natural := 0;
            begin
               for P in G_Bas .. Pg - 1 loop
                  pragma Loop_Invariant (F + C = P - G_Bas);
                  pragma Loop_Invariant (for all Q in Yerel'Range => Yerel (Q) in G'Range);
                  pragma Loop_Invariant (for all Q in Kalab'Range => Kalab (Q) in G'Range);
                  if not G (Gs (P).Indis).Kalabalik then
                     F := F + 1;
                     Yerel (F) := Gs (P).Indis;
                  else
                     C := C + 1;
                     Kalab (C) := Gs (P).Indis;
                  end if;
               end loop;
               pragma Assert (F + C = Gn);
               for Q in 1 .. C loop
                  pragma Loop_Invariant (for all R in Yerel'Range => Yerel (R) in G'Range);
                  Yerel (F + Q) := Kalab (Q);
               end loop;
               Npig := Npig + F;

               --  Tespitler skor azalan sırada; her biri en iyi (eşik üstü) gerçek kutuya eşleşir
               for Dk in 0 .. Tn - 1 loop
                  pragma Loop_Invariant (M <= T_Bas - 1 + Dk);
                  declare
                     Di  : constant Positive := Ts (T_Bas + Dk).Indis;
                     Iou : Long_Float := Ilk_Iou;
                     Mm  : Natural := 0;   --  eşleşen gerçek (Yerel'de), 0: yok
                  begin
                     for Gi in 1 .. Gn loop
                        pragma Loop_Invariant (Mm < Gi);
                        declare
                           Gg : constant Gercek := G (Yerel (Gi));
                        begin
                           if Gt_Es (Gi) and then not Gg.Kalabalik then
                              null;  --  zaten eşleşmiş
                           elsif Mm > 0 and then not G (Yerel (Mm)).Kalabalik and then Gg.Kalabalik then
                              exit;  --  gerçek bir eşleşme var, kalabalıklara geçme
                           else
                              declare
                                 V : constant Long_Float := Iou_Xywh (T (Di).K, Gg.K, Gg.Kalabalik);
                              begin
                                 if not (V < Iou) then
                                    Iou := V;
                                    Mm := Gi;
                                 end if;
                              end;
                           end if;
                        end;
                     end loop;
                     M := M + 1;
                     Skorlar (M) := T (Di).Skor;
                     if Mm > 0 then
                        Eslesti (M) := True;
                        Yoksay (M) := G (Yerel (Mm)).Kalabalik;
                        Gt_Es (Mm) := True;
                     else
                        Eslesti (M) := False;
                        Yoksay (M) := False;
                     end if;
                  end;
               end loop;
            end;
         end;
      end loop;

      if Npig = 0 then
         return -1.0;
      end if;

      --  Birikim: tüm tespitler skora göre azalan, kararlı; kesinlik/duyarlılık eğrisi
      declare
         Mc     : constant Natural := M;
         Sira   : Oge_Dizisi (1 .. Mc) := [for I in 1 .. Mc => (Anahtar => -Skorlar (I), Indis => I)];
         Rc     : Kayan_Dizi (1 .. Mc) := [others => 0.0];
         Pr     : Birim_Dizi (1 .. Mc) := [others => 0.0];
         L      : Natural := 0;
         Tp, Fp : Natural := 0;
         Toplam : Long_Float := 0.0;
         Idx    : Positive := 1;
      begin
         Sirala (Sira, 1, Mc);
         for I in 1 .. Mc loop
            pragma Loop_Invariant (L < I and then Tp + Fp = L);
            declare
               K : constant Positive := Sira (I).Indis;
            begin
               if not Yoksay (K) then
                  if Eslesti (K) then
                     Tp := Tp + 1;
                  else
                     Fp := Fp + 1;
                  end if;
                  L := L + 1;
                  Rc (L) := Bol (Long_Float (Tp), Long_Float (Npig));
                  Pr (L) := Kesinlik (Tp, Fp);
               end if;
            end;
         end loop;
         --  Kesinlik zarfı: sağdan sola birikimli en büyük
         for I in reverse 2 .. L loop
            if Pr (I) > Pr (I - 1) then
               Pr (I - 1) := Pr (I);
            end if;
         end loop;
         --  101 noktalı ortalama: np.searchsorted(rc, k/100, side="left"). rc azalmayan olduğundan
         --  her eşikte arama bir öncekinin kaldığı yerden sürer (ikili aramayla aynı sonuç).
         for K in 0 .. 100 loop
            pragma Loop_Invariant (Idx <= L + 1);
            pragma Loop_Invariant (Toplam in 0.0 .. 101.0);
            declare
               Esik : constant Long_Float := Long_Float (K) / 100.0;
            begin
               while Idx <= L and then Rc (Idx) < Esik loop
                  pragma Loop_Invariant (Idx <= L);
                  pragma Loop_Variant (Increases => Idx);
                  Idx := Idx + 1;
               end loop;
               --  Toplam <= K <= 100 (her terim <= 1); "Toplam <= 100" koşulu yalnız koruma: kanıt aracı
               --  kayan noktalı toplamın sayaçla ilişkisel sınırını --level=2'de çıkaramıyor, hep doğrudur.
               if Idx <= L and then Toplam <= 100.0 then
                  Toplam := Toplam + Pr (Idx);
               end if;
            end;
         end loop;
         return Toplam / 101.0;
      end;
   end Ortalama_Kesinlik;

end Drone_Spark.Metrik;
