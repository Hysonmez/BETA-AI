# Sınıf eşleme tablosu (v3, 8 sınıf)

[Eşleme betiği](../../training/veri_hazirlama/siniflar.py) her kaynağın etiketlerini aşağıdaki sınıflara dönüştürür. `255` değerini belirsiz pikseller için kullanırız.

| No | Sınıf | Tür |
|---|---|---|
| 0 | yaya_zemini | güvenli |
| 1 | arac_yolu | tehlikeli (araç trafiği) |
| 2 | dogal_zemin | dikkat |
| 3 | su_camur | tehlikeli |
| 4 | kaldirim_kenari_basamak | tehlikeli |
| 5 | cukur | tehlikeli |
| 6 | engel | tehlikeli |
| 7 | gokyuzu_diger | – |
| 255 | belirsiz | kayıpta ve metrikte yok sayılır |

Yerden yükselen nesneler uzaklıklarına bakılmaksızın `engel` sınıfına girer. Uzaklık bilgisi için modelin derinlik çıktısını kullanırız.

## SANPO

[31 kaynak sınıfın kimlikleri](sanpo_labelmap.json)

| Hedef | Kaynak sınıflar |
|---|---|
| 0 yaya_zemini | sidewalk, paved trail, other walkable surface |
| 1 arac_yolu | road, crosswalk |
| 2 dogal_zemin | terrain |
| 3 su_camur | water body |
| 4 kaldirim_kenari_basamak | curb, stairs |
| 6 engel | building, wall/fence, guard rail/road barrier, hand rail, opening-door, opening-gate, pedestrian, rider, animal, railway track, obstacle, vehicle, traffic sign, traffic light, pole, bus stop, bike rack, tree, vegetation, inaccessible surface |
| 7 gokyuzu_diger | sky |
| 255 | unlabeled |

## GOOSE

[64 kaynak sınıfın `label_key` değerleri](goose_label_mapping.csv)

| Hedef | Kaynak sınıflar |
|---|---|
| 0 yaya_zemini | sidewalk, bikeway, cobble |
| 1 arac_yolu | asphalt, pedestrian_crossing, road_marking |
| 2 dogal_zemin | soil, gravel, low_grass, high_grass, moss, leaves |
| 3 su_camur | water |
| 4 kaldirim_kenari_basamak | curb |
| 6 engel | traffic_cone, obstacle, street_light, road_block, car, bicycle, person, bus, motorcycle, boom_barrier, rail_track, debris, rider, animal, truck, on_rails, caravan, trailer, building, wall, rock, fence, guard_rail, bridge, tunnel, pole, traffic_sign, misc_sign, barrier_tape, kick_scooter, traffic_light, wire, heavy_machinery, container, barrel, pipe, military_vehicle, bush, hedge, tree_trunk, tree_root, tree_crown, forest, scenery_vegetation, crops |
| 7 gokyuzu_diger | sky |
| 255 | undefined, snow, ego_vehicle, outlier |

## RTK

Kaynak etiketler `codes.txt` dosyasındaki 13 sınıfın sırasını izler.

| Hedef | Kaynak sınıflar |
|---|---|
| 0 yaya_zemini | roadPaved |
| 1 arac_yolu | roadAsphalt, roadMarking, speedBump, catsEye, manholeCover, patchs, craks |
| 2 dogal_zemin | roadUnpaved |
| 3 su_camur | waterPuddle |
| 5 cukur | pothole |
| 255 | background (yol dışı etiketlenmemiş), stormDrain |

## DNIT – Cracks and Potholes

Kaynak maskede LANE, CRACK ve POTHOLE için sırasıyla 1, 2 ve 4 bit değerleri kullanılır.

| Hedef | Kaynak |
|---|---|
| 1 arac_yolu | LANE (içindeki CRACK dahil) |
| 5 cukur | POTHOLE |
| 255 | şerit dışı her şey |

## Kaynaklar arasındaki eşleme kararları

| Konu | Karar |
|---|---|
| Ağaç ve bitki örtüsü | GOOSE `forest`, `tree_crown`, `scenery_vegetation` ve `crops` etiketleri engel sınıfına girer. |
| SANPO `inaccessible surface` | Tabela köprüsü ve tavan gibi yapılar engel sınıfına girer. |
| Çakıl, toprak, çim | RTK toprak yolları dahil bu yüzeyler doğal zemin sınıfına girer. |
| GOOSE `cobble` ve RTK `roadPaved` | Taş ve parke döşeli yüzeyleri yaya zemini, asfaltı araç yolu olarak eşledik. |
| Bisiklet yolu | GOOSE `bikeway` ve SANPO bisiklet şeritlerini yaya zemini olarak eşledik. |
| Kar | GOOSE `snow` için `255` kullandık. SANPO’da çim üzerindeki kar `terrain`, kar yığını `obstacle` etiketini korur. |
| Rögar kapağı | RTK `manholeCover` araç yolu sınıfına girer. |
| RTK ve DNIT yol dışı | Etiketsiz pikseller `255` değerini alır. |
