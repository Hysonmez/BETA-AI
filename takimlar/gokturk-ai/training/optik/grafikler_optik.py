"""ablasyon_optik.py çıktılarından README grafikleri (yalnız ölçülmüş LOSO sonuçları).

Kullanım: python3 grafikler_optik.py --sonuc ../../docs/ablasyon
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

YUZEY, METIN, IKINCIL, IZGARA = "#ffffff", "#191919", "#666666", "#e6e6e6"
MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#b5b5b5"
ONERILEN = "RF: 8 özellik (teslim modeli)"
ESIK = "Eşik: standart sapma (std)"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": IZGARA,
                     "axes.labelcolor": IKINCIL, "xtick.color": IKINCIL, "ytick.color": METIN,
                     "figure.facecolor": YUZEY, "axes.facecolor": YUZEY})


def yatay(ax, df, baslik, nokta=False):
    df = df.iloc[::-1]
    renk = [MAVI if y == ONERILEN else GRI for y in df.yontem]
    if nokta:   # sıfırdan başlamayan eksende çubuk değil nokta
        ax.scatter(df.macro_f1, df.yontem, s=70, color=renk, edgecolor=YUZEY, linewidth=2, zorder=3)
        ax.set_xlim(0.75, 0.90)
        ofs = 0.003
    else:
        ax.barh(df.yontem, df.macro_f1, color=renk, height=0.62, edgecolor=YUZEY, linewidth=2)
        ax.set_xlim(0, 1.0)
        ofs = 0.008
    for i, v in enumerate(df.macro_f1):
        ax.text(v + ofs, i, f"{v:.3f}".replace(".", ","), va="center", fontsize=9, color=METIN)
    ax.set_xlabel("Pooled OOF macro-F1 (LOSO, 10 oturum)")
    ax.set_title(baslik, loc="left", fontsize=11, color=METIN, fontweight="bold")
    ax.grid(axis="x", color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sonuc", type=Path, required=True)
    a = ap.parse_args()
    oz = pd.read_csv(a.sonuc / "yontem_ozeti.csv")

    # 1) baseline karşılaştırması
    b = oz[oz.grup.isin(["baseline", "onerilen"]) | (oz.yontem == "RF: 5 ham özellik")]
    sira = ["Çoğunluk sınıfı", "Eşik: genlik (amplitude)", "Lojistik regresyon (8 özellik)",
            "Karar ağacı (8 özellik)", "RF: 5 ham özellik", "Karar ağacı: genlik + std (2 özellik)",
            ESIK, ONERILEN]
    b = b.set_index("yontem").loc[sira].reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=150)
    yatay(ax, b, "Optik kanal sağlığı: baseline karşılaştırması")
    fig.tight_layout()
    fig.savefig(a.sonuc / "baseline_macro_f1.png")
    plt.close(fig)

    # 2) özellik mühendisliği katkısı
    sira = ["RF: 5 ham özellik", "RF: 5 ham + saturation_flag", "RF: 5 ham + coefficient_of_variation",
            "RF: 5 ham + shape_ratio", "RF: 8 özellik, ambient_lux hariç (7)", ONERILEN]
    f = oz.set_index("yontem").loc[sira].reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 3.2), dpi=150)
    yatay(ax, f, "Türetilmiş özelliklerin katkısı (aynı RF hiperparametreleri)", nokta=True)
    ax.grid(axis="y", color=IZGARA, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(a.sonuc / "ozellik_katkisi.png")
    plt.close(fig)

    # 3) oturum bazında: en iyi basit yöntem ile teslim modeli
    fo = pd.read_csv(a.sonuc / "fold_sonuclari.csv")
    p = fo[fo.yontem.isin([ESIK, ONERILEN])].pivot(index=["fold", "aile", "test_oturumu"], columns="yontem",
                                                    values="macro_f1_mevcut_siniflar").reset_index()
    eksik = fo[fo.yontem == ONERILEN].set_index("fold").testte_olmayan_siniflar.fillna("")
    etiket = [f"{r.aile} {r.test_oturumu[9:11]}:{r.test_oturumu[11:13]}" + (" *" if eksik[r.fold] else "")
              for r in p.itertuples()]
    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=150)
    x = range(len(p))
    for i in x:
        ax.plot([i, i], [p[ESIK][i], p[ONERILEN][i]], color=IZGARA, linewidth=2, zorder=1)
    ax.scatter(x, p[ESIK], s=46, color=TURUNCU, edgecolor=YUZEY, linewidth=2, zorder=2, label="Eşik: std")
    ax.scatter(x, p[ONERILEN], s=46, color=MAVI, edgecolor=YUZEY, linewidth=2, zorder=3, label="RF, 8 özellik")
    ax.set_xticks(list(x), etiket, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("macro-F1 (test oturumu)")
    ax.set_title("Oturum bazında sonuç (her oturum bir kez test)", loc="left", fontsize=11, color=METIN,
                 fontweight="bold")
    ax.grid(axis="y", color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    fig.text(0.01, 0.01, "* Bu oturumda FAILED sınıfı yok; macro-F1 mevcut sınıflar üzerinden.", fontsize=8,
             color=IKINCIL)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.sonuc / "oturum_bazinda.png")
    plt.close(fig)
    print("grafikler yazıldı:", a.sonuc)


if __name__ == "__main__":
    main()
