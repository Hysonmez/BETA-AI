"""SAGLAMLIK.md için tablolar (markdown) — cikti/pcbN.csv'den.
Sütunlar: asama, ad, kaynak, etiket, dahil(test-seti), kosul, skor."""
import csv, json, os
from pathlib import Path
import numpy as np

C = Path(os.environ.get("CIKTI", "docs/kanit/saglamlik"))  # pcbN.csv klasörü
ES = json.loads(Path(os.environ.get("ESIKLER", "model/esikler.json")).read_text())["tidl16"]
PCB = ["pcb1", "pcb2", "pcb3", "pcb4"]
KOSUL = ["temiz", "parlak+20", "parlak-20", "parlak+40", "parlak-40", "kontrast0.7", "kontrast1.3",
         "bulanik1", "bulanik2", "gurultu10", "jpeg50", "jpeg30", "don+2", "don-2", "otele+8", "otele-8"]


def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return float("nan")
    return float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def f(x, d=3):
    return "–" if x != x else f"{x:.{d}f}".replace(".", ",")


def karar(s, y, e):
    tp = int(((s >= e) & (y == 1)).sum()); fn = int(((s < e) & (y == 1)).sum())
    fp = int(((s >= e) & (y == 0)).sum()); tn = int(((s < e) & (y == 0)).sum())
    duy = tp / max(tp + fn, 1); yao = fp / max(fp + tn, 1); kes = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return tp, fn, fp, tn, duy, yao, kes, f1


R = {p: list(csv.reader((C / f"{p}.csv").open())) for p in PCB}
kart = {a: float(b) for a, b in csv.reader((C / "kart_canli_skor_k2112.csv").open())}

# ---------- 1) eşik ve karar
print("### Eşik ve karar (test-seti, 30 normal + 30 kusurlu / PCB)\n")
print("| PCB | Eşik (esikler.json, kartta kullanılan) | Pi'de yeniden ort+3σ | TP | FN | FP | TN | Duyarlılık | Yanlış alarm | Kesinlik | F1 | Doğr. normallerde yanlış alarm |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
top = np.zeros(4, int); ozet = {}
for p in PCB:
    rows = R[p]
    v = np.array([float(r[6]) for r in rows if r[0] == "dogrulama"])
    t = [(int(r[3]), float(r[6]), r[1]) for r in rows if r[0] == "testseti_temiz"]
    y = np.array([a for a, _, _ in t]); s = np.array([b for _, b, _ in t])
    e_pi = v.mean() + 3 * v.std(); e = ES[p]["esik"]
    tp, fn, fp, tn, duy, yao, kes, f1 = karar(s, y, e)
    top += [tp, fn, fp, tn]
    ozet[p] = dict(v=v, s=s, y=y, e=e, ad=[c for _, _, c in t])
    print(f"| {p.upper()} | {f(e,4)} | {f(e_pi,4)} | {tp} | {fn} | {fp} | {tn} | {f(duy,2)} | {f(yao,2)} | {f(kes,2)} | {f(f1,2)} | {int((v>=e).sum())}/{len(v)} |")
tp, fn, fp, tn = top
print(f"| **Toplam** | | | {tp} | {fn} | {fp} | {tn} | {f(tp/(tp+fn),2)} | {f(fp/(fp+tn),2)} | {f(tp/(tp+fp),2)} | {f(2*tp/(2*tp+fp+fn),2)} | |")

print("\n### Kaçan kusur 0 için eşik ve bedeli\n")
print("| PCB | Görüntü AUROC (CPU) | Kaçan 0 eşiği (test kusurlu en küçük skor) | Test yanlış alarm | Doğr. normallerde yanlış alarm | Eşik/teslim eşiği |")
print("|---|---|---|---|---|---|")
for p in PCB:
    o = ozet[p]; s, y, v = o["s"], o["y"], o["v"]
    e0 = s[y == 1].min()
    print(f"| {p.upper()} | {f(auroc(s,y),4)} | {f(e0,4)} | {int((s[y==0]>=e0).sum())}/{int((y==0).sum())} | {int((v>=e0).sum())}/{len(v)} | {f(e0/o['e'],2)} |")

print("\n### Kaçan kusurların skorları (teslim eşiğinde FN)\n")
for p in PCB:
    o = ozet[p]
    fnl = [(a, round(float(b), 3)) for a, b, yy in zip(o["ad"], o["s"], o["y"]) if yy == 1 and b < o["e"]]
    fpl = [(a, round(float(b), 3)) for a, b, yy in zip(o["ad"], o["s"], o["y"]) if yy == 0 and b >= o["e"]]
    print(f"- {p}: FN {fnl} | FP {fpl}")

print("\n### Kart (tidl16, o1-xx canlı mod) ile CPU grafı tutarlılığı\n")
ort = []
for p in PCB:
    o = ozet[p]; d = dict(zip(o["ad"], o["s"]))
    ort += [(kart[a], d[a], ES[p]["esik"]) for a in kart if a in d and a.startswith(p)]
k = np.array(ort)
if len(k):
    uy = int(((k[:, 0] >= k[:, 2]) != (k[:, 1] >= k[:, 2])).sum())
    print(f"n={len(k)}, korelasyon {np.corrcoef(k[:,0],k[:,1])[0,1]:.5f}, en büyük |fark| {np.abs(k[:,0]-k[:,1]).max():.4f}, "
          f"ortanca |fark| {np.median(np.abs(k[:,0]-k[:,1])):.4f}, en büyük göreli fark "
          f"{(np.abs(k[:,0]-k[:,1])/k[:,0]).max():.4f}, karar uyuşmazlığı {uy}/{len(k)}")

# ---------- 2) sağlamlık
tam = {p: {} for p in PCB}
for p in PCB:
    for r in R[p]:
        if r[0] == "bozulma":
            tam[p][r[1]] = tam[p].get(r[1], 0) + 1
tz = {p: {r[1]: float(r[6]) for r in R[p] if r[0] == 'bozulma' and r[5] == 'temiz'} for p in PCB}
for grup, baslik in ((1, "test-seti/ dahil"), (0, "test-seti/ hariç"), (None, "hepsi")):
    nn = []
    for p in PCB:
        ims = [r for r in R[p] if r[0] == "bozulma" and r[5] == "temiz" and tam[p][r[1]] == len(KOSUL)
               and (grup is None or int(r[4]) == grup)]
        nn.append(f"{sum(int(r[3])==0 for r in ims)}N+{sum(int(r[3])==1 for r in ims)}K")
    print(f"\n### Bozulma görüntü AUROC — {baslik} (n: {', '.join(f'{p} {x}' for p, x in zip(PCB, nn))})\n")
    print("| Koşul | PCB1 | PCB2 | PCB3 | PCB4 | Ort. | Δ temiz | Teslim eşiğinde duyarlılık / yanlış alarm (4 PCB) | Normal skor ortancası / temiz |")
    print("|---|---|---|---|---|---|---|---|---|")
    temiz = None
    for kk in KOSUL:
        a = []; TP = FN = FP = TN = 0; oran = []
        for p in PCB:
            b = [r for r in R[p] if r[0] == "bozulma" and r[5] == kk and tam[p][r[1]] == len(KOSUL)
                 and (grup is None or int(r[4]) == grup)]
            s = np.array([float(r[6]) for r in b]); y = np.array([int(r[3]) for r in b])
            a.append(auroc(s, y))
            nm = {r[1]: float(r[6]) for r in b if int(r[3]) == 0}
            oran += [nm[x] / tz[p][x] for x in nm]
            if len(s):
                tp, fn, fp, tn, *_ = karar(s, y, ozet[p]["e"]); TP += tp; FN += fn; FP += fp; TN += tn
        m = float(np.nanmean(a))
        temiz = m if kk == "temiz" else temiz
        print(f"| {kk} | " + " | ".join(f(x) for x in a) + f" | **{f(m)}** | {'' if kk=='temiz' else f(m-temiz)} | "
              f"{f(TP/max(TP+FN,1),2)} / {f(FP/max(FP+TN,1),2)} | {f(float(np.median(oran)),2) if oran else '–'} |")
