"""Builds the 640x640 tile dataset from HERIDAL (VOC) and SARD (YOLO) sources.

Usage: python veri_hazirla.py --heridal <voc_dir> --sard <sard_dir>
          --out <dataset_dir> --preview <check_dir>
Source directories are read-only.
"""
import argparse
import collections
import csv
import glob
import itertools
import os
import re
import sys
import xml.etree.ElementTree as ET
import zlib

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # training/

from imgproc.degrade import add_haze, add_low_light  # noqa: E402
from imgproc.enhance import fast_dcp, lab_clahe  # noqa: E402

SEED = 42
TILE = 640
MIN_VISIBLE = 0.6          # minimum fraction of a box that must stay inside the tile
NEG_MARGIN = 16            # minimum distance (pixels) between an empty tile and any box
HERIDAL_SCALE = 0.75       # 4000x3000 -> 3000x2250
SARD_VAL_FRAMES = (892, 1336)  # consecutive scene blocks used for validation (parking lot, road, slope)
# Condition codes (data labels): clean, haze + DCP, dark + CLAHE, raw haze, raw dark
CONDITIONS = ("temiz", "sis_iyi", "karanlik_iyi", "sis_ham", "karanlik_ham")
PLAN = {  # (source, split): tile count per condition, in CONDITIONS order
    ("sard", "train"): (660, 300, 300, 120, 120),
    ("sard", "val"): (132, 60, 60, 24, 24),
    ("her", "train"): (550, 250, 250, 100, 100),
    ("her", "val"): (110, 50, 50, 20, 20),
}
POSITIVE_RATIO = 0.9
SOURCE_NAMES = {"sard": "sard", "her": "heridal"}  # name used in output file names
MAX_SIMILARITY = 0.95      # upper bound for similarity between train and val source images


def rng_for(*parts):
    """Deterministic random generator for a given key (same key -> same output)."""
    key = "|".join(map(str, (SEED,) + parts))
    return np.random.default_rng(zlib.crc32(key.encode()))


def read_image(path):
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError("Could not read: " + path)
    return img


def write_image(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError("Could not write: " + path)
    buf.tofile(path)


# ---------------------------------------------------------------- sources
def load_heridal(root):
    """Only train_ records that have at least one box and an existing image.

    test_ records are skipped: 65 of the 101 test_ images are exact copies of
    train_ images (e.g. test_GRO = train_GOR), which would leak across splits.
    """
    items = []
    for xml in sorted(glob.glob(os.path.join(root, "Annotations", "train_*.xml"))):
        name = os.path.splitext(os.path.basename(xml))[0]
        jpg = os.path.join(root, "JPEGImages", name + ".jpg")
        boxes = []
        for obj in ET.parse(xml).getroot().findall("object"):
            boxes.append([float(obj.findtext("bndbox/" + k)) * HERIDAL_SCALE
                          for k in ("xmin", "ymin", "xmax", "ymax")])
        if boxes and os.path.exists(jpg):
            items.append({"name": name, "path": jpg, "boxes": boxes,
                          "group": name.split("_")[1],
                          "size": (3000, 2250), "scale": HERIDAL_SCALE})
    return items


def load_sard(root):
    items = []
    for path in sorted(glob.glob(os.path.join(root, "*", "images", "*"))):
        base = os.path.basename(path)
        frame = int(re.match(r"gss(\d+)", base).group(1))
        label = os.path.join(os.path.dirname(os.path.dirname(path)), "labels",
                             os.path.splitext(base)[0] + ".txt")
        boxes = []
        with open(label) as f:
            for line in f:
                if line.strip():
                    _, x, y, w, h = map(float, line.split())  # every class is "human"
                    boxes.append([(x - w / 2) * 1920, (y - h / 2) * 1080,
                                  (x + w / 2) * 1920, (y + h / 2) * 1080])
        lo, hi = SARD_VAL_FRAMES
        items.append({"name": "gss%04d" % frame, "path": path, "boxes": boxes,
                      "group": "val_blok" if lo <= frame <= hi else "train_blok",
                      "size": (1920, 1080), "scale": 1.0})
    return items


# ---------------------------------------------------------------- tiling
def visible_fraction(box, x, y):
    w = max(0.0, min(box[2], x + TILE) - max(box[0], x))
    h = max(0.0, min(box[3], y + TILE) - max(box[1], y))
    area = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / area if area > 0 else 0.0


def overlaps(a, b):
    return abs(a[0] - b[0]) < TILE and abs(a[1] - b[1]) < TILE


def positive_tile(item, rng, avoid=None, tries=300):
    """Top-left corner of a tile that fully contains one person and does not cut other boxes badly."""
    w, h = item["size"]
    for _ in range(tries):
        b = item["boxes"][rng.integers(len(item["boxes"]))]
        lo_x, hi_x = max(0, int(np.ceil(b[2])) - TILE), min(w - TILE, int(b[0]))
        lo_y, hi_y = max(0, int(np.ceil(b[3])) - TILE), min(h - TILE, int(b[1]))
        if lo_x > hi_x or lo_y > hi_y:
            continue
        pos = (int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1)))
        if avoid and overlaps(pos, avoid):
            continue
        fr = [visible_fraction(bx, *pos) for bx in item["boxes"]]
        if all(f == 0 or f >= MIN_VISIBLE for f in fr):
            return pos
    return None


def negative_tile(item, rng, avoid=None, tries=300):
    """Top-left corner of a tile with no person (boxes grown by NEG_MARGIN are avoided)."""
    w, h = item["size"]
    m = NEG_MARGIN
    grown = [[b[0] - m, b[1] - m, b[2] + m, b[3] + m] for b in item["boxes"]]
    for _ in range(tries):
        pos = (int(rng.integers(0, w - TILE + 1)), int(rng.integers(0, h - TILE + 1)))
        if avoid and overlaps(pos, avoid):
            continue
        if all(visible_fraction(b, *pos) == 0 for b in grown):
            return pos
    return None


def positive_pair(item, rng):
    """Two non-overlapping positive tiles from the same image."""
    for _ in range(30):
        first = positive_tile(item, rng)
        if first:
            second = positive_tile(item, rng, avoid=first, tries=100)
            if second:
                return first, second
    return None


def split_counts(source, split):
    total = sum(PLAN[(source, split)])
    pos = int(round(total * POSITIVE_RATIO))
    return total, pos, total - pos


def plan_sard(items, split):
    """At most one tile per frame."""
    rng = rng_for("sard", split)
    pool = [it for it in items if it["group"] == split + "_blok"]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    total, n_pos, n_neg = split_counts("sard", split)
    tiles, used = [], set()
    # empty tiles first, since they are the harder ones to place
    for kind, need, fn in (("neg", n_neg, negative_tile), ("pos", n_pos, positive_tile)):
        got = 0
        for it in pool:
            if got == need:
                break
            if it["name"] in used:
                continue
            pos = fn(it, rng_for("sard", kind, it["name"]))
            if pos:
                tiles.append((it, pos, kind))
                used.add(it["name"])
                got += 1
        if got < need:
            raise RuntimeError("SARD %s: not enough %s tiles (%d/%d)" % (split, kind, got, need))
    return tiles


def choose_heridal_val(items):
    """Chooses the validation location codes (never splitting a location) so that the
    image count is closest to the planned validation ratio."""
    count = collections.Counter(it["group"] for it in items)
    codes = sorted(count)
    total_tr = split_counts("her", "train")[0]
    total_va = split_counts("her", "val")[0]
    target = len(items) * total_va / (total_tr + total_va)
    best = None
    for r in range(2, 7):
        for combo in itertools.combinations(codes, r):
            n = sum(count[c] for c in combo)
            # closest count first; on a tie prefer more distinct locations
            score = (abs(n - target) // 3, -len(combo), abs(n - target), combo)
            if best is None or score < best:
                best = score
    return set(best[-1])


def plan_heridal(pool, split):
    """One tile per image; for missing positives, a second non-overlapping positive tile from some images."""
    rng = rng_for("her", split)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    total, n_pos, n_neg = split_counts("her", split)
    if len(pool) > total:
        pool = pool[:total]
    extra_total = total - len(pool)
    extra_pos = max(0, min(extra_total, n_pos - len(pool)))
    extra_neg = extra_total - extra_pos
    first_neg = n_neg - extra_neg      # images whose first tile must be empty
    if first_neg < 0:
        extra_pos += -first_neg
        extra_neg, first_neg = n_neg, 0

    tiles, rest = [], []
    got = 0
    for it in pool:
        pair = positive_pair(it, rng_for("her", "pair", it["name"])) if got < extra_pos else None
        if pair:
            tiles += [(it, pair[0], "pos"), (it, pair[1], "pos")]
            got += 1
        else:
            rest.append(it)
    if got < extra_pos:
        raise RuntimeError("HERIDAL %s: second person tiles %d/%d" % (split, got, extra_pos))

    got_first_neg = got_extra_neg = 0
    for it in rest:
        r = rng_for("her", "single", it["name"])
        if got_first_neg < first_neg:
            pos = negative_tile(it, r)
            if pos:
                tiles.append((it, pos, "neg"))
                got_first_neg += 1
                continue
        first = positive_tile(it, r)
        if not first:
            raise RuntimeError("No person tile found: " + it["name"])
        tiles.append((it, first, "pos"))
        if got_extra_neg < extra_neg:
            second = negative_tile(it, r, avoid=first)
            if second:
                tiles.append((it, second, "neg"))
                got_extra_neg += 1
    if got_first_neg < first_neg or got_extra_neg < extra_neg or len(tiles) != total:
        raise RuntimeError("HERIDAL %s: plan not met (%d/%d tiles)" % (split, len(tiles), total))
    return tiles


# ---------------------------------------------------------------- generation
def apply_condition(img, cond, rng):
    if cond == "temiz":
        return img, {}
    if cond.startswith("sis"):
        img, params = add_haze(img, rng)
        return (fast_dcp(img) if cond == "sis_iyi" else img), params
    img, params = add_low_light(img, rng)
    return (lab_clahe(img) if cond == "karanlik_iyi" else img), params


def yolo_lines(item, pos):
    lines = []
    for b in item["boxes"]:
        if visible_fraction(b, *pos) < MIN_VISIBLE:
            continue
        x0, y0 = max(b[0] - pos[0], 0), max(b[1] - pos[1], 0)
        x1, y1 = min(b[2] - pos[0], TILE), min(b[3] - pos[1], TILE)
        lines.append("0 %.6f %.6f %.6f %.6f" % (
            (x0 + x1) / 2 / TILE, (y0 + y1) / 2 / TILE,
            (x1 - x0) / TILE, (y1 - y0) / TILE))
    return lines


def assign_names(jobs):
    """<source>_<split>_<condition>_<kind>_<index>; the index counts per source and split in original-name order."""
    counter = collections.Counter()
    for job in sorted(jobs, key=lambda j: (j["source"], j["split"], j["key"])):
        group = (job["source"], job["split"])
        counter[group] += 1
        job["stem"] = "%s_%s_%s_%s_%04d" % (
            SOURCE_NAMES[job["source"]], job["split"], job["cond"].replace("_", "-"),
            "insanli" if job["kind"] == "pos" else "insansiz", counter[group])


def check_leakage(jobs):
    """Compares image content: near-identical images cannot appear in both train and val."""
    paths = {(j["source"], j["split"], j["item"]["path"]) for j in jobs}
    for src in SOURCE_NAMES:
        thumbs = {"train": [], "val": []}
        for s, split, path in sorted(paths):
            if s == src:
                img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
                t = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
                thumbs[split].append(((t - t.mean()) / (t.std() + 1e-6)).ravel())
        top = float((np.stack(thumbs["train"]) @ np.stack(thumbs["val"]).T).max()) / (64 * 36)
        print("%s highest train-val similarity: %.3f" % (SOURCE_NAMES[src], top))
        if top > MAX_SIMILARITY:
            raise RuntimeError("Too similar images across splits: " + src)


def build(jobs, out):
    by_image = collections.defaultdict(list)
    for job in jobs:
        by_image[job["item"]["path"]].append(job)
    rows = []
    for n, (path, group) in enumerate(sorted(by_image.items()), 1):
        item = group[0]["item"]
        img = read_image(path)
        if item["scale"] != 1.0:
            img = cv2.resize(img, item["size"], interpolation=cv2.INTER_AREA)
        if (img.shape[1], img.shape[0]) != item["size"]:
            raise RuntimeError("Unexpected size: " + path)
        for job in group:
            x, y = job["pos"]
            tile, params = apply_condition(
                img[y:y + TILE, x:x + TILE].copy(), job["cond"], rng_for("deg", job["key"]))
            lines = yolo_lines(item, job["pos"])
            if bool(lines) != (job["kind"] == "pos"):
                raise RuntimeError("Label/tile type mismatch: " + job["stem"])
            write_image(os.path.join(out, "images", job["split"], job["stem"] + ".jpg"), tile)
            with open(os.path.join(out, "labels", job["split"], job["stem"] + ".txt"), "w") as f:
                f.write("".join(l + "\n" for l in lines))
            row = {"dosya": job["stem"], "bolme": job["split"], "kaynak": job["source"],
                   "orijinal": os.path.basename(path), "grup": item["group"],
                   "x": x, "y": y, "kosul": job["cond"], "kutu": len(lines)}
            row.update(params)
            rows.append(row)
        if n % 250 == 0:
            print("  %d/%d source images" % (n, len(by_image)), flush=True)
    return sorted(rows, key=lambda r: (r["bolme"], r["dosya"]))


def write_metadata(rows, out):
    fields = ["dosya", "bolme", "kaynak", "orijinal", "grup", "x", "y", "kosul",
              "kutu", "t", "A", "gamma", "photons", "sigma"]
    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "ISIMLENDIRME.md"), "w", encoding="utf-8") as f:
        f.write(NAMING_DOC)
    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write("train: images/train\nval: images/val\nnc: 1\nnames: ['human']\n")
    # clean validation mAP is reported per source
    for src in ("sard", "her"):
        with open(os.path.join(out, "val_temiz_%s.txt" % SOURCE_NAMES[src]), "w") as f:
            for r in rows:
                if (r["bolme"], r["kaynak"], r["kosul"]) == ("val", src, "temiz"):
                    f.write("./images/val/%s.jpg\n" % r["dosya"])


NAMING_DOC = """# Dosya adlandirma kurali

    <kaynak>_<bolme>_<kosul>_<tur>_<sira>.jpg / .txt

| Alan  | Degerler | Anlami |
|-------|----------|--------|
| kaynak | sard, heridal | Geldigi veri seti |
| bolme | train, val | Egitim / dogrulama |
| kosul | temiz | Ham, bozulmasiz |
|       | sis-iyi | Sentetik sis + Fast DCP |
|       | karanlik-iyi | Sentetik karanlik + LAB-CLAHE |
|       | sis-ham | Sentetik sis, iyilestirilmemis |
|       | karanlik-ham | Sentetik karanlik, iyilestirilmemis |
| tur   | insanli, insansiz | insansiz karonun etiket dosyasi bostur |
| sira  | 0001... | Her kaynak+bolme icinde benzersiz numara |

Ornek: heridal_val_sis-iyi_insanli_0042

Orijinal dosya adi, karo konumu (x, y) ve bozulma parametreleri manifest.csv
dosyasindadir (sutunlar: dosya -> orijinal). dataset_kontrol altindaki kopyalar
ayni adi tasir.
"""


def verify(rows, out):
    for split in ("train", "val"):
        imgs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "images", split))}
        lbls = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(out, "labels", split))}
        names = {r["dosya"] for r in rows if r["bolme"] == split}
        assert imgs == lbls == names, "image/label mismatch: " + split
        for s in names:
            with open(os.path.join(out, "labels", split, s + ".txt")) as f:
                for line in f:
                    c, x, y, w, h = line.split()
                    x, y, w, h = map(float, (x, y, w, h))
                    assert c == "0" and w > 0 and h > 0, s
                    assert min(x - w / 2, y - h / 2) >= -1e-5, s
                    assert max(x + w / 2, y + h / 2) <= 1 + 1e-5, s
    for key in ("orijinal", "grup"):
        tr = {(r["kaynak"], r[key]) for r in rows if r["bolme"] == "train"}
        va = {(r["kaynak"], r[key]) for r in rows if r["bolme"] == "val"}
        assert not tr & va, "leakage between splits: " + key
    for (src, split), counts in PLAN.items():
        sub = [r for r in rows if r["kaynak"] == src and r["bolme"] == split]
        got = collections.Counter(r["kosul"] for r in sub)
        assert tuple(got[c] for c in CONDITIONS) == counts, (src, split, got)
        pos = sum(r["kutu"] > 0 for r in sub)
        assert pos == split_counts(src, split)[1], (src, split, pos)
        per = collections.Counter(r["orijinal"] for r in sub)
        assert max(per.values()) <= (1 if src == "sard" else 2), (src, split)
        print("%-4s %-5s tiles=%d person=%d empty=%d source_images=%d pairs=%d boxes=%d %s" % (
            src, split, len(sub), pos, len(sub) - pos, len(per),
            sum(v == 2 for v in per.values()), sum(r["kutu"] for r in sub), dict(got)))
    print("VERIFICATION PASSED")


def previews(rows, out, folder):
    """Writes one 8-tile sheet per source and condition, with boxes drawn."""
    os.makedirs(folder, exist_ok=True)
    rng = rng_for("preview")
    for src, cond in itertools.product(("sard", "her"), CONDITIONS):
        sub = [r for r in rows if r["kaynak"] == src and r["kosul"] == cond and r["kutu"]]
        sheet = []
        for i in rng.choice(len(sub), 8, replace=False):
            r = sub[i]
            img = read_image(os.path.join(out, "images", r["bolme"], r["dosya"] + ".jpg"))
            with open(os.path.join(out, "labels", r["bolme"], r["dosya"] + ".txt")) as f:
                for line in f:
                    _, x, y, w, h = map(float, line.split())
                    cv2.rectangle(img,
                                  (int((x - w / 2) * TILE) - 2, int((y - h / 2) * TILE) - 2),
                                  (int((x + w / 2) * TILE) + 2, int((y + h / 2) * TILE) + 2),
                                  (0, 0, 255), 2)
            cv2.putText(img, r["dosya"], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            sheet.append(img)
        grid = np.vstack([np.hstack(sheet[:4]), np.hstack(sheet[4:])])
        write_image(os.path.join(folder, "ornek_%s_%s.jpg" % (SOURCE_NAMES[src], cond.replace("_", "-"))), grid)


def main():
    ap = argparse.ArgumentParser()
    for arg in ("--heridal", "--sard", "--out", "--preview"):
        ap.add_argument(arg, required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit("Output directory already exists, not overwriting: " + args.out)

    heridal, sard = load_heridal(args.heridal), load_sard(args.sard)
    val_codes = choose_heridal_val(heridal)
    print("labelled HERIDAL images:", len(heridal), " SARD:", len(sard))
    print("HERIDAL validation location codes:", sorted(val_codes))

    plans = {}
    for split in ("train", "val"):
        plans[("sard", split)] = plan_sard(sard, split)
        pool = [it for it in heridal if (it["group"] in val_codes) == (split == "val")]
        print("HERIDAL %s pool: %d images" % (split, len(pool)))
        plans[("her", split)] = plan_heridal(pool, split)

    jobs = []
    for (src, split), tiles in plans.items():
        conds = [c for c, n in zip(CONDITIONS, PLAN[(src, split)]) for _ in range(n)]
        order = rng_for("cond", src, split).permutation(len(conds))
        seen = collections.Counter()
        for (item, pos, kind), k in zip(tiles, order):
            idx = seen[item["name"]]
            seen[item["name"]] += 1
            key = "%s_%s_k%d" % (src, item["name"], idx)  # randomness key
            jobs.append({"item": item, "pos": pos, "kind": kind, "source": src,
                         "split": split, "cond": conds[k], "key": key})
    assign_names(jobs)
    check_leakage(jobs)

    for sub, split in itertools.product(("images", "labels"), ("train", "val")):
        os.makedirs(os.path.join(args.out, sub, split))
    rows = build(jobs, args.out)
    write_metadata(rows, args.out)
    verify(rows, args.out)
    previews(rows, args.out, args.preview)


if __name__ == "__main__":
    main()
