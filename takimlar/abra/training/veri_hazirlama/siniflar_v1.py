# ESKİ SÜRÜM (Engelsiz Rota veri seti, v1): GOOSE cobble ve RTK roadPaved = araç yolu. Güncel eşleme siniflar.py içinde.
"""Sekiz sınıflı şema için ilk eşleme tabloları.

  0 yaya_zemini  1 arac_yolu  2 dogal_zemin  3 su_camur  4 kaldirim_kenari_basamak
  5 cukur  6 engel  7 gokyuzu_diger  255 belirsiz

Yerden yükselen nesneler engel sınıfına girer. Gökyüzü için gokyuzu_diger kullanılır.
"""
import numpy as np

SINIFLAR = [
    "yaya_zemini", "arac_yolu", "dogal_zemin", "su_camur", "kaldirim_kenari_basamak",
    "cukur", "engel", "gokyuzu_diger",
]
N = len(SINIFLAR)
BELIRSIZ = 255
RENKLER = [  # görselleştirme (RGB)
    (190, 190, 190), (80, 60, 120), (60, 180, 75), (0, 130, 200), (255, 225, 25),
    (230, 25, 75), (245, 130, 48), (135, 206, 235),
]

# ---------------- SANPO (labelmap.json, 31 sınıf) ----------------
SANPO_ID = {
    "unlabeled": 0, "road": 1, "curb": 2, "sidewalk": 3,
    "guard rail/road barrier": 4, "crosswalk": 5, "paved trail": 6,
    "building": 7, "wall/fence": 8, "hand rail": 9, "opening-door": 10,
    "opening-gate": 11, "pedestrian": 12, "rider": 13, "animal": 14,
    "stairs": 15, "water body": 16, "other walkable surface": 17,
    "inaccessible surface": 18, "railway track": 19, "obstacle": 20,
    "vehicle": 21, "traffic sign": 22, "traffic light": 23, "pole": 24,
    "bus stop": 25, "bike rack": 26, "sky": 27, "tree": 28,
    "vegetation": 29, "terrain": 30,
}
SANPO = {
    "unlabeled": 255,
    "sidewalk": 0, "paved trail": 0, "other walkable surface": 0,
    "road": 1, "crosswalk": 1,
    "terrain": 2,
    "water body": 3,
    "curb": 4, "stairs": 4,
    "building": 6, "wall/fence": 6, "guard rail/road barrier": 6, "hand rail": 6,
    "opening-door": 6, "opening-gate": 6, "pedestrian": 6, "rider": 6, "animal": 6,
    "railway track": 6, "obstacle": 6, "vehicle": 6, "traffic sign": 6,
    "traffic light": 6, "pole": 6, "bus stop": 6, "bike rack": 6, "tree": 6,
    "vegetation": 6,
    "inaccessible surface": 6,  # T2: gözle bakıldı, tabela köprüsü/tavan gibi yapılar
    "sky": 7,
}

# ---------------- GOOSE (64 sınıf, goose_label_mapping.csv) ----------------
GOOSE = {
    # 0 yaya zemini
    "sidewalk": 0, "bikeway": 0,
    # 1 araç yolu (v1 eşlemesinde cobble dahil)
    "asphalt": 1, "cobble": 1, "pedestrian_crossing": 1, "road_marking": 1,
    # 2 doğal zemin (T3: çakıl dahil)
    "soil": 2, "gravel": 2, "low_grass": 2, "high_grass": 2, "moss": 2, "leaves": 2,
    # 3 su
    "water": 3,
    # 4 kaldırım kenarı
    "curb": 4,
    # 6 engel: nesne, araç, yapı ve dikey bitki örtüsü (T1)
    "traffic_cone": 6, "obstacle": 6, "street_light": 6, "road_block": 6, "car": 6,
    "bicycle": 6, "person": 6, "bus": 6, "motorcycle": 6, "boom_barrier": 6,
    "rail_track": 6, "debris": 6, "rider": 6, "animal": 6, "truck": 6, "on_rails": 6,
    "caravan": 6, "trailer": 6, "building": 6, "wall": 6, "rock": 6, "fence": 6,
    "guard_rail": 6, "bridge": 6, "tunnel": 6, "pole": 6, "traffic_sign": 6,
    "misc_sign": 6, "barrier_tape": 6, "kick_scooter": 6, "traffic_light": 6,
    "wire": 6, "heavy_machinery": 6, "container": 6, "barrel": 6, "pipe": 6,
    "military_vehicle": 6, "bush": 6, "hedge": 6, "tree_trunk": 6, "tree_root": 6,
    "tree_crown": 6, "forest": 6, "scenery_vegetation": 6, "crops": 6,
    # 7 gökyüzü
    "sky": 7,
    # 255 belirsiz (T5: kar)
    "undefined": 255, "snow": 255, "ego_vehicle": 255, "outlier": 255,
}
GOOSE_CAKIL_ADI = "gravel"  # seçimde çakıl payı ayrıca izlenir

# ---------------- RTK (codes.txt, 13 sınıf) ----------------
RTK_ADLAR = ["background", "roadAsphalt", "roadPaved", "roadUnpaved", "roadMarking",
             "speedBump", "catsEye", "stormDrain", "manholeCover", "patchs",
             "waterPuddle", "pothole", "craks"]
RTK = {
    "background": 255,  # T4: yol dışı etiketlenmemiş
    "roadAsphalt": 1, "roadPaved": 1, "roadMarking": 1, "speedBump": 1, "catsEye": 1,
    "manholeCover": 1, "patchs": 1, "craks": 1,
    "roadUnpaved": 2,  # Toprak yollar doğal zemin sınıfına girer.
    "waterPuddle": 3,
    "pothole": 5,
    "stormDrain": 255,  # T6: tanımı belirsiz
}

# ---------------- DNIT (Cracks and Potholes, ikili maskeler) ----------------
# Kaynak maskesi bit olarak saklanır: 1 = LANE, 2 = CRACK, 4 = POTHOLE
DNIT_BIT = {"LANE": 1, "CRACK": 2, "POTHOLE": 4}


def dnit_lut():
    lut = np.full(256, BELIRSIZ, np.uint8)
    for v in range(8):
        if v & 4:
            lut[v] = 5  # çukur
        elif v & 1:
            lut[v] = 1  # şerit = araç yolu (çatlak dahil)
    return lut


def lut_from_ids(id_to_target, size=256):
    """{kaynak_id: hedef} sözlüğünden numpy arama tablosu yapar."""
    lut = np.full(size, BELIRSIZ, dtype=np.uint8)
    for k, v in id_to_target.items():
        lut[int(k)] = v
    return lut


def _kontrol(adlar, esleme, kaynak):
    eksik = set(adlar) - set(esleme)
    fazla = set(esleme) - set(adlar)
    if eksik or fazla:
        raise SystemExit(f"{kaynak} eşlemesi eksik/fazla: eksik={eksik} fazla={fazla}")
    gecersiz = {k: v for k, v in esleme.items() if v not in list(range(N)) + [BELIRSIZ]}
    if gecersiz:
        raise SystemExit(f"{kaynak} geçersiz hedef: {gecersiz}")


_kontrol(SANPO_ID, SANPO, "SANPO")
_kontrol(RTK_ADLAR, RTK, "RTK")
SANPO_LUT = lut_from_ids({SANPO_ID[n]: t for n, t in SANPO.items()})
RTK_LUT = lut_from_ids({i: RTK[n] for i, n in enumerate(RTK_ADLAR)})
DNIT_LUT = dnit_lut()


def goose_lut(csv_satirlari):
    """goose_label_mapping.csv satırlarından (başlıksız) LUT; eksik/fazla sınıfta durur."""
    ids = {}
    for line in csv_satirlari:
        if not line.strip():
            continue
        name, key = line.split(",")[:2]
        ids[name] = int(key)
    _kontrol(ids, GOOSE, "GOOSE")
    return lut_from_ids({k: GOOSE[n] for n, k in ids.items()}), ids


def histogram(mask):
    """Hedef maskede 0..N-1 ve 255 piksel sayıları (N+1 eleman)."""
    h = np.bincount(mask.ravel(), minlength=256)
    return [int(x) for x in h[:N]] + [int(h[255])]
