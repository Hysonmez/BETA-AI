with Ada.Exceptions;
with System.Multiprocessors;

package body Paralel_Hazirla is

   use type Ada.Exceptions.Exception_Occurrence_Access;
   use type Tampon.Bayt_Erisim;

   En_Fazla_Isci : constant := 8;

   --  Bekleyen parça sayısı; işçilerde hata olursa ilki saklanır ve çağırana yeniden fırlatılır.
   protected Bitis is
      procedure Kur (N : Natural);
      procedure Bitti (Hata : Ada.Exceptions.Exception_Occurrence_Access);
      entry Bekle (Hata : out Ada.Exceptions.Exception_Occurrence_Access);
   private
      Kalan : Natural := 0;
      Ilk_Hata : Ada.Exceptions.Exception_Occurrence_Access;
   end Bitis;

   protected body Bitis is
      procedure Kur (N : Natural) is
      begin
         Kalan := N;
         Ilk_Hata := null;
      end Kur;

      procedure Bitti (Hata : Ada.Exceptions.Exception_Occurrence_Access) is
      begin
         if Hata /= null and then Ilk_Hata = null then
            Ilk_Hata := Hata;
         end if;
         Kalan := Kalan - 1;
      end Bitti;

      entry Bekle (Hata : out Ada.Exceptions.Exception_Occurrence_Access) when Kalan = 0 is
      begin
         Hata := Ilk_Hata;
      end Bekle;
   end Bitis;

   type Is_Tanimi is record
      Kaynak    : Tampon.Bayt_Erisim;
      En, Boy   : Kenar := 1;
      RGB       : Boolean := True;
      Boyut     : Kenar := 1;
      Cikti     : Tampon.Kayan_Erisim;
      Cikti_U8  : Tampon.Bayt_Erisim;   --  doluysa bayt çıktılı ikiz kullanılır
      Ilk, Son  : Natural := 0;
   end record;

   task type Isci is
      entry Ver (I : Is_Tanimi);
   end Isci;

   task body Isci is
      Gorev : Is_Tanimi;
      Hata : Ada.Exceptions.Exception_Occurrence_Access;
   begin
      loop
         select
            accept Ver (I : Is_Tanimi) do
               Gorev := I;
            end Ver;
         or
            terminate;
         end select;
         Hata := null;
         begin
            --  Cikti.all bütün işçilere aynı dizi olarak verilir; GNAT sınırsız (unconstrained) dizileri
            --  başvuruyla geçirir (kopyalamaz), her işçi yalnız kendi satırlarına yazar.
            if Gorev.Cikti_U8 /= null then
               Satirlari_Hazirla_U8 (Gorev.Kaynak.all, Gorev.En, Gorev.Boy, Gorev.RGB, Gorev.Boyut,
                                     Gorev.Ilk, Gorev.Son, Gorev.Cikti_U8.all);
            else
               Satirlari_Hazirla (Gorev.Kaynak.all, Gorev.En, Gorev.Boy, Gorev.RGB, Gorev.Boyut,
                                  Gorev.Ilk, Gorev.Son, Gorev.Cikti.all);
            end if;
         exception
            when E : others =>
               Hata := Ada.Exceptions.Save_Occurrence (E);
         end;
         Bitis.Bitti (Hata);
      end loop;
   end Isci;

   type Isci_Erisim is access Isci;
   Isciler   : array (1 .. En_Fazla_Isci) of Isci_Erisim;
   Is_Sayisi : Natural := 0;

   procedure Kur is
   begin
      if Is_Sayisi = 0 then
         Is_Sayisi := Natural'Max (1, Natural'Min (En_Fazla_Isci,
                                                   Natural (System.Multiprocessors.Number_Of_CPUs)));
         for I in 1 .. Is_Sayisi loop
            Isciler (I) := new Isci;
         end loop;
      end if;
   end Kur;

   procedure Dagit
     (Kaynak     : Tampon.Bayt_Erisim;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : Tampon.Kayan_Erisim;
      Cikti_U8   : Tampon.Bayt_Erisim;
      Oran_Sonuc : out Long_Float)
   is
      Yeni_En, Yeni_Boy : Kenar;
      Parca, Verilen    : Natural;
      Hata              : Ada.Exceptions.Exception_Occurrence_Access;
   begin
      Kur;
      Oran_Sonuc := Oran (En, Boy, Boyut);
      Yeni_Boyut (En, Boy, Boyut, Yeni_En, Yeni_Boy);
      if Cikti_U8 /= null then
         Doldur_U8 (Cikti_U8.all);
      else
         Doldur (Cikti.all);
      end if;
      Parca := (Yeni_Boy + Is_Sayisi - 1) / Is_Sayisi;   --  div_ceil
      Verilen := 0;
      for I in 0 .. Is_Sayisi - 1 loop
         exit when I * Parca >= Yeni_Boy;
         Verilen := Verilen + 1;
      end loop;
      Bitis.Kur (Verilen);
      for I in 0 .. Verilen - 1 loop
         Isciler (I + 1).Ver
           ((Kaynak => Kaynak, En => En, Boy => Boy, RGB => RGB, Boyut => Boyut, Cikti => Cikti,
             Cikti_U8 => Cikti_U8,
             Ilk => I * Parca, Son => Natural'Min (I * Parca + Parca, Yeni_Boy) - 1));
      end loop;
      Bitis.Bekle (Hata);
      if Hata /= null then
         Ada.Exceptions.Reraise_Occurrence (Hata.all);
      end if;
   end Dagit;

   procedure Hazirla
     (Kaynak     : Tampon.Bayt_Erisim;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : Tampon.Kayan_Erisim;
      Oran_Sonuc : out Long_Float) is
   begin
      Dagit (Kaynak, En, Boy, RGB, Boyut, Cikti, null, Oran_Sonuc);
   end Hazirla;

   procedure Hazirla_U8
     (Kaynak     : Tampon.Bayt_Erisim;
      En         : Kenar;
      Boy        : Kenar;
      RGB        : Boolean;
      Boyut      : Kenar;
      Cikti      : Tampon.Bayt_Erisim;
      Oran_Sonuc : out Long_Float) is
   begin
      Dagit (Kaynak, En, Boy, RGB, Boyut, null, Cikti, Oran_Sonuc);
   end Hazirla_U8;

end Paralel_Hazirla;
