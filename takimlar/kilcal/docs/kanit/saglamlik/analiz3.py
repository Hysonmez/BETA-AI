"""Ek: bozulma AUROC için tabakalı bootstrap %95 GA (PCB içinde görüntü yeniden örnekleme, 4 PCB ortalaması)
ve yalnız doğrulama normallerinden seçilen alternatif eşiklerin test-setindeki bedeli."""
import csv, json, os
from pathlib import Path
import numpy as np
C = Path(os.environ.get("CIKTI", "docs/kanit/saglamlik"))  # pcbN.csv klasörü
ES = json.loads(Path(os.environ.get("ESIKLER", "model/esikler.json")).read_text())["tidl16"]
PCB = ["pcb1", "pcb2", "pcb3", "pcb4"]
KOSUL = ["temiz", "parlak+20", "parlak-20", "parlak+40", "parlak-40", "kontrast0.7", "kontrast1.3",
         "bulanik1", "bulanik2", "gurultu10", "jpeg50", "jpeg30", "don+2", "don-2", "otele+8", "otele-8"]
R = {p: list(csv.reader((C / f"{p}.csv").open())) for p in PCB}
def auroc(s, y):
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n): return np.nan
    return ((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))
f = lambda x, d=3: "–" if x != x else f"{x:.{d}f}".replace(".", ",")
# görüntü x koşul matrisi (yalnız 16 koşulu tamamlananlar)
M = {}
for p in PCB:
    d = {}
    for r in R[p]:
        if r[0] == "bozulma": d.setdefault(r[1], {"y": int(r[3]), "g": int(r[4])})[r[5]] = float(r[6])
    ims = [k for k, v in d.items() if all(c in v for c in KOSUL)]
    M[p] = (np.array([[d[i][c] for c in KOSUL] for i in ims]), np.array([d[i]["y"] for i in ims]))
rng = np.random.default_rng(0); B = 1000
boot = np.zeros((B, len(KOSUL)))
for b in range(B):
    acc = []
    for p in PCB:
        S, y = M[p]; i1 = np.flatnonzero(y == 1); i0 = np.flatnonzero(y == 0)
        ix = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        acc.append([auroc(S[ix, k], y[ix]) for k in range(len(KOSUL))])
    boot[b] = np.nanmean(acc, 0)
nok = np.nanmean([[auroc(M[p][0][:, k], M[p][1]) for k in range(len(KOSUL))] for p in PCB], 0)
print("### Bozulma AUROC, 4 PCB ortalaması, %95 bootstrap GA (n: " + ", ".join(f"{p} {int((M[p][1]==0).sum())}N+{int((M[p][1]==1).sum())}K" for p in PCB) + ")\n")
print("| Koşul | Ort. AUROC | %95 GA | Δ temiz | Δ'nın %95 GA'sı (eşli) |\n|---|---|---|---|---|")
for k, c in enumerate(KOSUL):
    lo, hi = np.percentile(boot[:, k], [2.5, 97.5]); dd = boot[:, k] - boot[:, 0]; dl, dh = np.percentile(dd, [2.5, 97.5])
    print(f"| {c} | {f(nok[k])} | {f(lo)}–{f(hi)} | {'' if k==0 else f(nok[k]-nok[0])} | {'' if k==0 else f(dl)+' – '+f(dh)} |")
# alternatif eşikler (yalnız doğrulama)
print("\n### Yalnız doğrulama normallerinden seçilen eşikler: test-setindeki bedel (4 PCB toplamı, 120N+120K)\n")
print("| Eşik kuralı | Kaçan kusur (FN) | Duyarlılık | Yanlış alarm (FP) | YAO | F1 |\n|---|---|---|---|---|---|")
kur = {"ort+3σ (teslim)": lambda v: v.mean() + 3 * v.std(), "ort+2σ": lambda v: v.mean() + 2 * v.std(),
       "doğr. p95": lambda v: np.percentile(v, 95), "doğr. en büyük": lambda v: v.max(), "doğr. p90": lambda v: np.percentile(v, 90)}
for ad, fn_ in kur.items():
    TP = FN = FP = TN = 0
    for p in PCB:
        v = np.array([float(r[6]) for r in R[p] if r[0] == "dogrulama"])
        t = [(int(r[3]), float(r[6])) for r in R[p] if r[0] == "testseti_temiz"]
        y = np.array([a for a, _ in t]); s = np.array([b for _, b in t])
        e = ES[p]["esik"] if "teslim" in ad else fn_(v)
        TP += int(((s >= e) & (y == 1)).sum()); FN += int(((s < e) & (y == 1)).sum())
        FP += int(((s >= e) & (y == 0)).sum()); TN += int(((s < e) & (y == 0)).sum())
    print(f"| {ad} | {FN} | {f(TP/(TP+FN),2)} | {FP} | {f(FP/(FP+TN),2)} | {f(2*TP/(2*TP+FP+FN),2)} |")
