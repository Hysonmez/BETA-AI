# Hata analizi

`training/analiz/hata_analizi.py` üretir; elle düzenlemeyin. Teslimdeki öğrenci, ONNX float, PC CPU.
Test sonuçları yalnız raporlanır, ayar seçiminde kullanılmadı.

## Özet

- 403 klip, 51 sınıf: makro AUC 0,968, top-1 0,638, top-3 0,789, makro F1 0,636.
- Yanlış 146 klibin 61'inde doğru tür ilk 3'te; 10'inde tahmin aynı cinsten.
- `kus_yok` denen kuş klibi: 9; kuş denen `kus_yok` klibi: 6 / 10.
- 5 sn'den kısa (sıfırla doldurulmuş) 42 klipte top-1 0,714, diğerlerinde 0,629.
- TIDL 8-bit (PC emülasyonu) ile float tahmini 22 klipte farklı: 10 klip bozuldu, 0 klip düzeldi.

## Güven eşiği

Canlı kullanımda düşük olasılıklı tahminler elenebilir:

| En az olasılık | Kalan klip | Kalanlarda top-1 |
| ---: | ---: | ---: |
| 0,0 | 403 (%100) | 0,638 |
| 0,3 | 305 (%76) | 0,757 |
| 0,5 | 240 (%60) | 0,838 |
| 0,7 | 165 (%41) | 0,933 |
| 0,9 | 102 (%25) | 0,980 |

## En sık karışan çiftler

| Gerçek | Tahmin | Klip |
| --- | --- | ---: |
| Spilopelia senegalensis | Upupa epops | 4 |
| Pycnonotus xanthopygos | Turdus merula | 3 |
| Spilopelia senegalensis | Streptopelia decaocto | 3 |
| Acrocephalus scirpaceus | Acrocephalus arundinaceus | 2 |
| Athene noctua | kus_yok | 2 |
| Chloris chloris | Turdus merula | 2 |
| Curruca melanocephala | Corvus cornix | 2 |
| Cyanistes caeruleus | Luscinia megarhynchos | 2 |
| Iduna pallida | Turdus merula | 2 |
| Lullula arborea | kus_yok | 2 |
| Passer montanus | Parus major | 2 |
| Passer montanus | Passer domesticus | 2 |
| Periparus ater | Parus major | 2 |
| Phoenicurus ochruros | Chloris chloris | 2 |
| Phoenicurus ochruros | Passer domesticus | 2 |
| Phoenicurus ochruros | Psittacula krameri | 2 |
| Phylloscopus collybita | Parus major | 2 |
| Pica pica | Passer domesticus | 2 |
| Sitta neumayer | Chloris chloris | 2 |
| Streptopelia decaocto | Passer domesticus | 2 |
| Sturnus vulgaris | Passer domesticus | 2 |
| Sturnus vulgaris | Turdus merula | 2 |
| Sylvia atricapilla | Parus major | 2 |
| Sylvia atricapilla | Troglodytes troglodytes | 2 |
| Troglodytes troglodytes | Parus major | 2 |

## Sınıf bazında

Duyarlılığa göre artan sırada. 5'ten az klipli sınıflarda sayılar gürültülüdür.

| Sınıf | Klip | Duyarlılık | Kesinlik | AUC | En sık yanlış tahmin |
| --- | ---: | ---: | ---: | ---: | --- |
| Motacilla alba | 1 | 0,00 | — | 0,998 | Garrulus glandarius (1) |
| Pycnonotus xanthopygos | 10 | 0,00 | — | 0,913 | Turdus merula (3) |
| Spilopelia senegalensis | 10 | 0,00 | — | 0,983 | Upupa epops (4) |
| Cettia cetti | 4 | 0,25 | 0,50 | 0,806 | Luscinia megarhynchos (1) |
| Sylvia atricapilla | 8 | 0,25 | 0,67 | 0,812 | Parus major (2) |
| Passer montanus | 7 | 0,29 | 0,67 | 0,954 | Passer domesticus (2) |
| Phoenicurus ochruros | 10 | 0,30 | 1,00 | 0,912 | Chloris chloris (2) |
| Garrulus glandarius | 10 | 0,40 | 0,57 | 0,939 | Athene noctua (1) |
| Sitta neumayer | 10 | 0,40 | 1,00 | 0,991 | Chloris chloris (2) |
| kus_yok | 10 | 0,40 | 0,31 | 0,937 | Athene noctua (1) |
| Anas platyrhynchos | 2 | 0,50 | 1,00 | 0,993 | Garrulus glandarius (1) |
| Chroicocephalus ridibundus | 2 | 0,50 | 1,00 | 1,000 | Acrocephalus scirpaceus (1) |
| Cyanistes caeruleus | 6 | 0,50 | 1,00 | 0,951 | Luscinia megarhynchos (2) |
| Iduna pallida | 10 | 0,50 | 1,00 | 0,952 | Turdus merula (2) |
| Lullula arborea | 6 | 0,50 | 1,00 | 0,998 | kus_yok (2) |
| Periparus ater | 10 | 0,50 | 0,71 | 0,948 | Parus major (2) |
| Pica pica | 10 | 0,50 | 0,62 | 0,937 | Passer domesticus (2) |
| Streptopelia decaocto | 10 | 0,50 | 0,56 | 0,976 | Passer domesticus (2) |
| Sturnus vulgaris | 10 | 0,50 | 0,42 | 0,976 | Turdus merula (2) |
| Athene noctua | 10 | 0,60 | 0,60 | 0,985 | kus_yok (2) |
| Upupa epops | 5 | 0,60 | 0,38 | 0,963 | Parus major (1) |
| Acrocephalus arundinaceus | 6 | 0,67 | 0,50 | 0,931 | Parus major (1) |
| Curruca communis | 6 | 0,67 | 0,57 | 0,993 | Curruca melanocephala (1) |
| Curruca curruca | 6 | 0,67 | 1,00 | 1,000 | Curruca melanocephala (1) |
| Curruca melanocephala | 9 | 0,67 | 0,67 | 0,986 | Corvus cornix (2) |
| Chloris chloris | 10 | 0,70 | 0,64 | 0,908 | Turdus merula (2) |
| Coloeus monedula | 10 | 0,70 | 0,88 | 0,995 | Corvus cornix (1) |
| Luscinia megarhynchos | 10 | 0,70 | 0,70 | 0,985 | Troglodytes troglodytes (1) |
| Merops apiaster | 10 | 0,70 | 1,00 | 0,981 | Passer domesticus (1) |
| Phylloscopus collybita | 10 | 0,70 | 0,78 | 0,999 | Parus major (2) |
| Acrocephalus scirpaceus | 8 | 0,75 | 0,67 | 0,960 | Acrocephalus arundinaceus (2) |
| Delichon urbicum | 4 | 0,75 | 0,75 | 0,999 | Passer domesticus (1) |
| Tadorna ferruginea | 4 | 0,75 | 1,00 | 0,928 | Turdus merula (1) |
| Aegithalos caudatus | 10 | 0,80 | 1,00 | 0,995 | Turdus merula (1) |
| Corvus cornix | 10 | 0,80 | 0,62 | 0,993 | Erithacus rubecula (1) |
| Erithacus rubecula | 10 | 0,80 | 0,50 | 0,993 | Garrulus glandarius (1) |
| Fringilla coelebs | 10 | 0,80 | 0,67 | 0,978 | Erithacus rubecula (1) |
| Psittacula krameri | 10 | 0,80 | 0,62 | 0,981 | Parus major (1) |
| Troglodytes troglodytes | 10 | 0,80 | 0,67 | 0,993 | Parus major (2) |
| Serinus serinus | 7 | 0,86 | 1,00 | 0,999 | Parus major (1) |
| Turdus philomelos | 8 | 0,88 | 0,88 | 0,999 | Erithacus rubecula (1) |
| Carduelis carduelis | 10 | 0,90 | 0,90 | 0,997 | Parus major (1) |
| Parus major | 10 | 0,90 | 0,29 | 0,977 | Phylloscopus collybita (1) |
| Passer domesticus | 10 | 0,90 | 0,41 | 0,983 | Passer montanus (1) |
| Tachymarptis melba | 10 | 0,90 | 1,00 | 0,935 | Parus major (1) |
| Turdus merula | 10 | 0,90 | 0,38 | 0,944 | Parus major (1) |
| Emberiza calandra | 7 | 1,00 | 0,88 | 1,000 | — |
| Emberiza cirlus | 5 | 1,00 | 1,00 | 1,000 | — |
| Galerida cristata | 7 | 1,00 | 0,70 | 0,998 | — |
| Turdus viscivorus | 3 | 1,00 | 1,00 | 1,000 | — |
| Vanellus spinosus | 2 | 1,00 | 1,00 | 1,000 | — |
