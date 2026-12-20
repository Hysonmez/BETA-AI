"""Jüri test setindeki mAP@0,5 için güven aralığı (görüntü düzeyinde bootstrap) ve alt küme sonuçları.

Girdi: kartta Rust programının `DRONE_TAHMIN_DOKUM=<dosya>` ile yazdığı döküm (görüntü başına tahmin ve gerçek kutular,
hızlandırıcı çıktısı). Eşleştirme rust/cekirdek/src/metrik.rs ile aynıdır (pycocotools kuralı: görüntü başına en çok
100 tespit, IoU >= 0,5, 101 noktalı ortalama). Önce tüm set için AP yeniden hesaplanır ve dökümdeki değerle
karşılaştırılır (aynı değilse durur).

Bootstrap: 483 görüntü yerine koyarak yeniden örneklenir (varsayılan 10 000 kez); her örnekte AP hesaplanır,
%2,5 ve %97,5'lik dilimler %95 güven aralığıdır. Kaynak (neo / dut / antiuav) bazında aynı işlem ayrıca yapılır.
Alt küme: --cikar <sizinti_denetimi.json> verilirse "kopya" işaretli test görüntüleri çıkarılarak AP yeniden hesaplanır.

Kullanım: .venv/bin/python araclar/guven_araligi.py <dokum.json> [--cikar egitim/cikti/sizinti_denetimi.json]
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def iou(d, g, kalabalik):
    w = max(0.0, min(d[0] + d[2], g[0] + g[2]) - max(d[0], g[0]))
    h = max(0.0, min(d[1] + d[3], g[1] + g[3]) - max(d[1], g[1]))
    k = w * h
    b = d[2] * d[3] if kalabalik else d[2] * d[3] + g[2] * g[3] - k
    return k / b if b > 0 else 0.0


def goruntu_eslestir(gs, ds, esik=0.5):
    """Bir görüntü: (skorlar, eşleşti, yoksay, kalabalık olmayan gerçek sayısı)."""
    gs = [g for g in gs if not g[1]] + [g for g in gs if g[1]]
    g_yok = [g[1] for g in gs]
    ds = sorted(ds, key=lambda d: -d[0])[:100]  # Python sort kararlı (Rust sort_by da kararlı)
    gt_es = [False] * len(gs)
    sk, es, yk = [], [], []
    for d in ds:
        en, m = min(esik, 1 - 1e-10), -1
        for gi, g in enumerate(gs):
            if gt_es[gi] and not g[1]:
                continue
            if m > -1 and not g_yok[m] and g_yok[gi]:
                break
            v = iou(d[1], g[0], g[1])
            if v < en:
                continue
            en, m = v, gi
        sk.append(d[0])
        if m > -1:
            es.append(True); yk.append(g_yok[m]); gt_es[m] = True
        else:
            es.append(False); yk.append(False)
    return np.array(sk, float), np.array(es, bool), np.array(yk, bool), sum(1 for y in g_yok if not y)


def ap(parcalar):
    sk = np.concatenate([p[0] for p in parcalar]) if parcalar else np.zeros(0)
    es = np.concatenate([p[1] for p in parcalar]) if parcalar else np.zeros(0, bool)
    yk = np.concatenate([p[2] for p in parcalar]) if parcalar else np.zeros(0, bool)
    npig = sum(p[3] for p in parcalar)
    if npig == 0:
        return float("nan")
    sira = np.argsort(-sk, kind="mergesort")
    es, yk = es[sira], yk[sira]
    es = es[~yk]
    tp = np.cumsum(es); fp = np.cumsum(~es)
    rc = tp / npig
    pr = tp / (fp + tp + np.finfo(float).eps)
    pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
    q = np.zeros(101)
    idx = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
    for i, j in enumerate(idx):
        if j < len(pr):
            q[i] = pr[j]
    return float(q.mean())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dokum")
    a.add_argument("--n", type=int, default=10000)
    a.add_argument("--cikar")
    a.add_argument("--cikti")
    k = a.parse_args()
    d = json.load(open(k.dokum))
    adlar = dict(zip(d["idler"], d["adlar"]))
    g_by, d_by = {}, {}
    for gid, kutu, kal in d["gercek"]:
        g_by.setdefault(gid, []).append((kutu, kal))
    for gid, skor, kutu in d["tahmin"]:
        d_by.setdefault(gid, []).append((skor, kutu))
    idler = sorted(d["idler"])
    parca = {i: goruntu_eslestir(g_by.get(i, []), d_by.get(i, [])) for i in idler}
    tum = ap([parca[i] for i in idler])
    print(f"tüm set AP yeniden hesap {tum:.4f}, programın değeri {d['ap50']:.4f}")
    if abs(tum - d["ap50"]) > 1e-6:
        raise SystemExit("HATA: yeniden hesap programla aynı değil")
    rng = np.random.default_rng(20261220)
    sonuc = {"ap50": round(tum, 4), "n_bootstrap": k.n, "kaynaklar": {}}

    def boot(kume):
        dizi = [parca[i] for i in kume]
        orn = [ap([dizi[j] for j in rng.integers(0, len(dizi), len(dizi))]) for _ in range(k.n)]
        return [round(float(np.percentile(orn, 2.5)), 4), round(float(np.percentile(orn, 97.5)), 4)]

    sonuc["guven_araligi_95"] = boot(idler)
    print("tüm set %95 GA", sonuc["guven_araligi_95"])
    for kay in ("neo", "dut", "antiuav"):
        kume = [i for i in idler if adlar[i].startswith(kay + "_")]
        v = ap([parca[i] for i in kume])
        sonuc["kaynaklar"][kay] = {"goruntu": len(kume), "ap50": round(v, 4), "guven_araligi_95": boot(kume)}
        print(kay, sonuc["kaynaklar"][kay])
    if k.cikar:
        kopya = {s["test"] for s in json.load(open(k.cikar))["kopyalar"]}
        kalan = [i for i in idler if adlar[i] not in kopya]
        sonuc["kopyasiz"] = {"cikarilan": len(idler) - len(kalan), "ap50": round(ap([parca[i] for i in kalan]), 4)}
        for kay in ("dut", "antiuav"):
            kume = [i for i in kalan if adlar[i].startswith(kay + "_")]
            sonuc["kopyasiz"][kay] = round(ap([parca[i] for i in kume]), 4)
        print("kopyalar çıkarılınca", sonuc["kopyasiz"])
    if k.cikti:
        json.dump(sonuc, open(k.cikti, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
