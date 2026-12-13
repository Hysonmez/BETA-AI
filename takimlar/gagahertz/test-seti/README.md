# Test seti

Bu dosya `training/veri/test_seti_yap.py yaz` ile üretilir; elle düzenlemeyin.

## Biçim

- `girdi/*.wav`: 32 kHz, mono, 16-bit PCM, tam 5 saniyelik klipler. Kartta Python'un `wave`
  modülüyle okunur, ek paket gerekmez. Her klip bir değerlendirme örneğidir. Dosya adı
  `<kaynak><kayıt no>-<başlangıç, 0,1 sn>.wav`.
- `etiketler.csv`: UTF-8, başlık `dosya,sinif`. `sinif`, `siniflar.txt`'teki bir satırla birebir aynıdır.
- `siniflar.txt`: satır başına bir sınıf: 50 bilimsel tür adı + `kus_yok`.
- `kaynaklar.csv`: her klibin kaydı, başlangıç saniyesi, doldurulan süre, kaydedeni, lisansı, adresi.

## İçerik

**427 klip**, 51 sınıf, 347 kayıt, 142 kaydeden/gözlemci.
Kaynak: iNaturalist Türkiye (araştırma düzeyi gözlemler) 427 klip.
Hiçbir kayıt eğitimde ya da doğrulamada yok; gözlemcilerinin Xeno-canto ve komşu ülke iNaturalist
kayıtları da eğitimden çıkarıldı (ad eşleşmesiyle).

**Lisans dağılımı (klip):** CC-BY 89, CC-BY-NC 327, CC-BY-NC-SA 1, CC0 10.
Klipler kendi kayıtlarının Creative Commons lisansıyla dağıtılır; ND alınmaz (klip kesmek
türetmedir). NC lisanslı klipler yalnız ticari olmayan amaçla kullanılabilir; bu yarışma ticari
değildir. Atıflar: [kaynaklar.csv](kaynaklar.csv) ve [docs/veri-atiflari.csv](../docs/veri-atiflari.csv).

## Nasıl seçildi

1. **Aday pencereler:** her kayıttan en çok 3 örtüşmeyen 5 sn pencere, bant enerjisi en yüksek
   olanlar (kuş: 1–10 kHz; `kus_yok`: 0,2–14 kHz). 5 sn'den kısa kayıtlar tek pencere olur ve
   `src/onisleme.py`'deki `sabit_uzunluk` ile sonuna sıfır eklenerek 5 sn'ye tamamlanır (eğitimde de
   aynı fonksiyon). Doldurulan klip: 40.
2. **İnsan konuşması elemesi (Perch v2 öğretmen skorları):** en iyi insan sesi sınıfı (Speech,
   Conversation, Human_voice, ... 20 sınıf) tüm 14 795 sınıf içinde ilk 5 içindeyse elendi;
   ilk 30 içindeyse **sınırda** sayıldı ve elle dinlenip
   `training/veri/konusma_kontrol.csv`'de `temiz` işaretlenmedikçe alınmadı. Logit değil sıra
   kullanıldı: Perch'ün `Human_voice` logiti kuşlu pencerelerde de yüksek (medyan ~2,2).
   Sınırda kalan (dinlenmeyi bekleyen) pencere: 25. Perch'ün insan sesi tespiti
   doğrulanmadı; konuşma içeren klip kalmış olabilir.
3. **`kus_yok` arka plan kuş elemesi:** herhangi bir kuş sınıfının logiti ≥ 10.0 ise ya da en
   iyi kuş bizim 50 türümüzden biri, ilk 3 içinde ve logiti ≥ 8.0 ise elendi.
   Yalnız sıraya bakılmadı: Perch tanımadığı seslerde (böcek, kurbağa) çoğunlukla egzotik bir
   kuşu ilk sıraya koyuyor; bu kural kus_yok'un çoğunu atardı.
4. **Hedef türün Perch skoru seçimde kullanılmadı:** öğretmenin "kolay" bulduğu kliplere kayma
   olmasın. Bu yüzden enerjinin en yüksek olduğu pencerede hedef tür değil başka bir ses olabilir
   (etiket gürültüsü); etiket kaydın iNaturalist tür adıdır.
5. **Denge:** kayıt başına en çok 2 klip, sınıf başına en çok 10 klip; gözlemciler arasında sırayla
   (önce her gözlemcinin bir kaydının ilk klibi). Deterministik.

Elenen pencereler: konuşma (Perch) 5, konuşma sınırda (dinlenmedi) 25, kus_yok: arka planda kuş 16.

Gözlem yılı (klip): 2007 2, 2012 17, 2015 2, 2019 17, 2020 4, 2021 17, 2022 50, 2023 53, 2024 67, 2025 62, 2026 136. Perch v2'nin
sınıf listesi `inat2024_fsd50k` başlıklı: öğretmen iNaturalist 2024 verisiyle eğitildi ve 2024 ve
öncesi kayıtları görmüş olabilir.

`kus_yok` taksonları (iNat Türkiye): *Cicadatra atra* 2, *Cicada mordoganensis* 2, *Felis catus* 1, *Canis aureus* 1, *Lyristes gemellus* 1, *Gryllus bimaculatus* 1, *Cicada lodosi* 1, *Cicada orni* 1.

## Sınırlar

- Az kaydı olan türlerde (3–4 kayıt) en çok 6–8 klip var; bu türlerin metrikleri gürültülüdür.
- iNaturalist kayıtları çoğunlukla telefonla alınmış kısa kayıtlardır; eğitim verisinin çoğu
  Xeno-canto (yönlü mikrofon, Avrupa). Test bu alan kaymasını bilerek içerir.
- Perch v2'nin eğitim verisi iNaturalist'i de içerir: öğretmenin bu test setindeki skoru iyimser
  olabilir (öğrenci için sızıntı değildir; öğrenci bu kayıtları görmedi).

## Tür bazında klip sayısı

| Sınıf | Klip | Kayıt | Gözlemci | Lisans |
| --- | ---: | ---: | ---: | --- |
| *Acrocephalus arundinaceus* (Great Reed Warbler) | 6 | 4 | 4 | CC-BY-NC 6 |
| *Acrocephalus scirpaceus* (Eurasian Reed Warbler) | 8 | 4 | 3 | CC-BY 2, CC-BY-NC 6 |
| *Aegithalos caudatus* (Long-tailed Tit) | 10 | 7 | 7 | CC-BY-NC 10 |
| *Anas platyrhynchos* (Mallard) | 4 | 3 | 3 | CC-BY-NC 4 |
| *Athene noctua* (Little Owl) | 10 | 7 | 7 | CC-BY 2, CC-BY-NC 5, CC0 3 |
| *Carduelis carduelis* (European Goldfinch) | 10 | 10 | 9 | CC-BY 2, CC-BY-NC 8 |
| *Cettia cetti* (Cetti's Warbler) | 4 | 3 | 2 | CC-BY-NC 4 |
| *Chloris chloris* (European Greenfinch) | 10 | 9 | 9 | CC-BY 3, CC-BY-NC 7 |
| *Chroicocephalus ridibundus* (Black-headed Gull) | 2 | 2 | 2 | CC-BY-NC 2 |
| *Coloeus monedula* (Western Jackdaw) | 10 | 8 | 3 | CC-BY-NC 10 |
| *Corvus cornix* (Hooded Crow) | 10 | 10 | 8 | CC-BY 1, CC-BY-NC 9 |
| *Curruca communis* (Common Whitethroat) | 6 | 4 | 2 | CC-BY-NC 6 |
| *Curruca curruca* (Lesser Whitethroat) | 6 | 4 | 3 | CC-BY 1, CC-BY-NC 5 |
| *Curruca melanocephala* (Sardinian Warbler) | 9 | 5 | 3 | CC-BY 5, CC-BY-NC 4 |
| *Cyanistes caeruleus* (Eurasian Blue Tit) | 8 | 4 | 4 | CC-BY-NC 8 |
| *Delichon urbicum* (Common House Martin) | 4 | 3 | 3 | CC-BY 1, CC-BY-NC 3 |
| *Emberiza calandra* (Corn Bunting) | 10 | 8 | 4 | CC-BY 4, CC-BY-NC 6 |
| *Emberiza cirlus* (Cirl Bunting) | 5 | 3 | 3 | CC-BY 3, CC-BY-NC 2 |
| *Erithacus rubecula* (European Robin) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Fringilla coelebs* (Common Chaffinch) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Galerida cristata* (Crested Lark) | 9 | 5 | 5 | CC-BY 2, CC-BY-NC 7 |
| *Garrulus glandarius* (Eurasian Jay) | 10 | 10 | 8 | CC-BY 6, CC-BY-NC 3, CC0 1 |
| *Iduna pallida* (Eastern Olivaceous Warbler) | 10 | 10 | 10 | CC-BY 3, CC-BY-NC 6, CC-BY-NC-SA 1 |
| *Lullula arborea* (Woodlark) | 6 | 3 | 3 | CC-BY 2, CC-BY-NC 4 |
| *Luscinia megarhynchos* (Common Nightingale) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Merops apiaster* (European Bee-eater) | 10 | 10 | 8 | CC-BY 1, CC-BY-NC 7, CC0 2 |
| *Motacilla alba* (White Wagtail) | 4 | 3 | 3 | CC-BY 2, CC-BY-NC 1, CC0 1 |
| *Parus major* (Great Tit) | 10 | 10 | 10 | CC-BY 3, CC-BY-NC 7 |
| *Passer domesticus* (House Sparrow) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Passer montanus* (Eurasian Tree Sparrow) | 7 | 4 | 4 | CC-BY 2, CC-BY-NC 5 |
| *Periparus ater* (Coal Tit) | 10 | 8 | 7 | CC-BY-NC 10 |
| *Phoenicurus ochruros* (Black Redstart) | 10 | 5 | 5 | CC-BY 2, CC-BY-NC 8 |
| *Phylloscopus collybita* (Common Chiffchaff) | 10 | 10 | 9 | CC-BY 3, CC-BY-NC 6, CC0 1 |
| *Pica pica* (Eurasian Magpie) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Psittacula krameri* (Rose-ringed Parakeet) | 10 | 10 | 10 | CC-BY 3, CC-BY-NC 7 |
| *Pycnonotus xanthopygos* (White-spectacled Bulbul) | 10 | 7 | 5 | CC-BY 2, CC-BY-NC 8 |
| *Serinus serinus* (European Serin) | 9 | 5 | 3 | CC-BY 2, CC-BY-NC 7 |
| *Sitta neumayer* (Western Rock Nuthatch) | 10 | 7 | 6 | CC-BY 2, CC-BY-NC 8 |
| *Spilopelia senegalensis* (Laughing Dove) | 10 | 10 | 7 | CC-BY 4, CC-BY-NC 6 |
| *Streptopelia decaocto* (Eurasian Collared Dove) | 10 | 10 | 10 | CC-BY-NC 10 |
| *Sturnus vulgaris* (Common Starling) | 10 | 10 | 9 | CC-BY 2, CC-BY-NC 8 |
| *Sylvia atricapilla* (Eurasian Blackcap) | 10 | 6 | 6 | CC-BY 2, CC-BY-NC 8 |
| *Tachymarptis melba* (Alpine Swift) | 10 | 8 | 8 | CC-BY 3, CC-BY-NC 7 |
| *Tadorna ferruginea* (Ruddy Shelduck) | 6 | 3 | 3 | CC-BY 2, CC-BY-NC 4 |
| *Troglodytes troglodytes* (Eurasian Wren) | 10 | 10 | 10 | CC-BY 1, CC-BY-NC 9 |
| *Turdus merula* (Common Blackbird) | 10 | 10 | 10 | CC-BY 3, CC-BY-NC 7 |
| *Turdus philomelos* (Song Thrush) | 10 | 6 | 5 | CC-BY 5, CC-BY-NC 5 |
| *Turdus viscivorus* (Mistle Thrush) | 5 | 3 | 3 | CC-BY-NC 5 |
| *Upupa epops* (Eurasian Hoopoe) | 5 | 3 | 2 | CC-BY 3, CC-BY-NC 2 |
| *Vanellus spinosus* (Spur-winged Lapwing) | 4 | 3 | 2 | CC-BY-NC 4 |
| `kus_yok` (kuş yok) | 10 | 10 | 10 | CC-BY-NC 8, CC0 2 |
