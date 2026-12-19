import numpy as np

from plakaoku.plates import levenshtein

widthBuckets = (("60_alti", 0, 60), ("60_100", 60, 100), ("100_180", 100, 180), ("180_ustu", 180, 1e9))


def iou(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def matchBoxes(preds, truths, thresh=0.5):
    pairs, taken = {}, set()
    for p in sorted(range(len(preds)), key=lambda i: -preds[i][4]):
        scores = [(iou(preds[p], t), j) for j, t in enumerate(truths) if j not in taken]
        best = max(scores, default=(0.0, -1))
        if best[0] >= thresh:
            pairs[p] = best[1]
            taken.add(best[1])
    return pairs


def precisionRecallF1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def averagePrecision(scored, total):
    if not scored or not total: return 0.0
    hits = np.array([hit for _, hit in sorted(scored, key=lambda s: -s[0])], dtype=np.float64)
    tp, fp = np.cumsum(hits), np.cumsum(1.0 - hits)
    recall = np.concatenate([[0.0], tp / total, [1.0]])
    precision = np.concatenate([[1.0], tp / (tp + fp), [0.0]])
    for i in range(len(precision) - 2, -1, -1): precision[i] = max(precision[i], precision[i + 1])
    steps = np.flatnonzero(recall[1:] != recall[:-1])
    return float(((recall[steps + 1] - recall[steps]) * precision[steps + 1]).sum())


def charAccuracy(pairs):
    total = sum(len(truth) for truth, _ in pairs)
    return max(0.0, 1.0 - sum(levenshtein(truth, got) for truth, got in pairs) / total) if total else 0.0


def bucketOf(width):
    return next(name for name, low, high in widthBuckets if low <= width < high)


def evaluate(samples, predictions, thresh=0.5):
    scored, ious, records = [], [], []
    det = {"tp": 0, "fp": 0, "fn": 0}
    e2e = {"tp": 0, "fp": 0}
    buckets = {name: {"n": 0, "tp": 0, "found": 0} for name, _, _ in widthBuckets}
    plateCount = 0
    for sample, plates in zip(samples, predictions):
        preds = [p.box + [p.score] for p in plates]
        pairs = matchBoxes(preds, sample["boxes"], thresh)
        matchedTruth = {j: i for i, j in pairs.items()}
        plateCount += len(sample["boxes"])
        det["tp"] += len(pairs)
        det["fp"] += len(preds) - len(pairs)
        det["fn"] += len(sample["boxes"]) - len(pairs)
        scored += [(p[4], 1.0 if i in pairs else 0.0) for i, p in enumerate(preds)]
        ious += [iou(preds[i], sample["boxes"][j]) for i, j in pairs.items()]
        for i, plate in enumerate(plates):
            if not plate.plate: continue
            if i in pairs and plate.plate == sample["texts"][pairs[i]]: e2e["tp"] += 1
            else:
                e2e["fp"] += 1
                if i not in pairs: records.append({"goruntu": sample["name"], "tur": "yanlis_alarm", "okunan": plate.plate, "kutu": [round(v, 1) for v in plate.box]})
        for j, (box, text) in enumerate(zip(sample["boxes"], sample["texts"])):
            bucket = buckets[bucketOf(box[2] - box[0])]
            got = plates[matchedTruth[j]] if j in matchedTruth else None
            bucket["n"] += 1
            bucket["found"] += got is not None
            bucket["tp"] += got is not None and got.plate == text
            if got is None or got.plate != text:
                kind = "kacan" if got is None else "okunmadi" if not got.read else "reddedildi" if not got.plate else "yanlis_okuma"
                records.append({"goruntu": sample["name"], "tur": kind, "beklenen": text, "okunan": got.plate if got else "", "ham": got.raw if got else "",
                                "genislik_px": round(box[2] - box[0], 1)})
    precision, recall, f1 = precisionRecallF1(e2e["tp"], e2e["fp"], plateCount - e2e["tp"])
    detPrecision, detRecall, detF1 = precisionRecallF1(det["tp"], det["fp"], det["fn"])
    report = {"uctan_uca_f1": f1, "uctan_uca_kesinlik": precision, "uctan_uca_geri_cagirma": recall,
              "tespit_ap50": averagePrecision(scored, plateCount), "tespit_kesinlik": detPrecision, "tespit_geri_cagirma": detRecall, "tespit_f1": detF1,
              "tespit_ortalama_iou": float(np.mean(ious)) if ious else 0.0, "plaka_sayisi": plateCount, "dogru_okunan_plaka": e2e["tp"], "yanlis_bildirilen_plaka": e2e["fp"]}
    for name, b in buckets.items():
        if b["n"]: report.update({f"geri_cagirma_genislik_{name}": b["tp"] / b["n"], f"plaka_sayisi_genislik_{name}": b["n"]})
    return report, records


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else 0.0
