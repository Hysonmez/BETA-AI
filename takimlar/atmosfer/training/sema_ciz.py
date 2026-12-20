"""docs/duzenek.png: sistemin akış şeması (README için)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CIKIS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "duzenek.png"

A53, C7X, KARAR, METIN = "#dbe9f6", "#fde2c8", "#e6f4e1", "#1f2933"
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=150)
ax.set_xlim(0, 12)
ax.set_ylim(0, 6.2)
ax.axis("off")


def kutu(x, y, w, h, metin, renk, kalin=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=renk, ec="#52606d", lw=1.6 if kalin else 1.0))
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=9.5, color=METIN, wrap=True)


def ok(x0, y0, x1, y1, metin=None, dx=0.0, dy=0.12):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13,
                                 color="#52606d", lw=1.2))
    if metin:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, metin, ha="center", va="bottom", fontsize=8.5,
                color="#3e4c59")


kutu(0.2, 4.6, 2.0, 1.0, "Kamera / video\n(USB, ağ akışı,\ntest-seti/)", "#f0f0f0")
kutu(3.0, 4.6, 2.6, 1.0, "VitTrack takipçi\nher kare\n(A53, onnxruntime)", A53, True)
kutu(6.5, 4.6, 2.4, 1.0, "Takip kutusu\n(sistemin çıktısı)", "#f0f0f0")
kutu(3.0, 2.6, 2.6, 1.2, "YOLOX-s-lite dedektör\n10 karede bir, tüm kare:\n320×320 parçalar → 640 giriş\n(C7x/MMA, TIDL)", C7X, True)
kutu(6.3, 2.6, 2.8, 1.2, "Doğrulama: takipçi kutusunu\ngüvenli (≥0,5) bir tespit\nörtüyor mu?", KARAR)
kutu(9.6, 3.6, 2.2, 0.9, "Evet: hedefin son\ngörünüşü güncellenir", KARAR)
kutu(9.6, 1.9, 2.2, 1.2, "Hayır: her aday 18 ölçüyle\npuanlanır, seçici en\nolası adayı seçer (A53)", A53)
kutu(6.3, 0.3, 2.8, 1.2, "Seçilen tespit güvenli ise\ntakipçi o kutuyla\nyeniden başlatılır\n(geri besleme)", KARAR, True)

ok(2.2, 5.1, 3.0, 5.1)
ok(5.6, 5.1, 6.5, 5.1)
ok(1.2, 4.6, 3.0, 3.2, "kare", dx=-0.4)
ok(5.6, 3.2, 6.3, 3.2)
ok(9.1, 3.5, 9.6, 4.0)
ok(9.1, 2.9, 9.6, 2.5)
ok(10.7, 1.9, 9.1, 0.9)
# geri besleme: YOLOX kutusunun sağından yukarı, takipçiye
ax.plot([6.3, 5.95, 5.95, 5.3], [0.9, 0.9, 4.42, 4.42], color="#52606d", lw=1.2)
ok(5.3, 4.42, 5.3, 4.6)
ax.text(5.82, 1.6, "yeni kutu", rotation=90, ha="center", va="bottom", fontsize=8.5, color="#3e4c59")

ax.text(0.2, 0.35, "Mavi: A53 işlemci   Turuncu: C7x/MMA hızlandırıcı   Yeşil: karar", fontsize=8.5,
        color="#3e4c59")
CIKIS.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(CIKIS, bbox_inches="tight", facecolor="white")
print("kaydedildi:", CIKIS)
