"""Sınıf maskesinden iniş noktası seçer: kenardan ve tehlikeden en uzak güvenli piksel.
Adaylar, çevrelerindeki engelsiz dairenin büyüklüğüne göre sıralanır; bu bir olasılık değildir."""
import cv2
import numpy as np
from ortak import EKRAN_RENK, GUVENLI


class InisSecici:
    def __init__(self, en_az_yaricap=25, baglilik=0.8):
        self.en_az, self.baglilik, self.onceki = en_az_yaricap, baglilik, []

    def adaylar(self, maske, en_cok=3):
        """En iyiden başlayarak [(x, y, yarıçap), ...]; güvenli yer yoksa boş. Birim: maske pikseli."""
        g = np.isin(maske, GUVENLI).astype(np.uint8)
        g[[0, -1]] = 0; g[:, [0, -1]] = 0  # görüntü kenarı da engel sayılır
        eski, secilen = list(self.onceki), []
        while len(secilen) < en_cok:
            u = cv2.distanceTransform(g, cv2.DIST_L2, 5)
            _, r, _, (x, y) = cv2.minMaxLoc(u)
            if r < self.en_az:
                break
            # Eski nokta (çevresindeki en iyi yere kaydırılmış hâli) neredeyse en iyisi kadar iyiyse kal; işaret titremez
            for e in eski:
                y0, x0 = max(0, e[1] - 12), max(0, e[0] - 12)
                _, er, _, (ex, ey) = cv2.minMaxLoc(u[y0:e[1] + 13, x0:e[0] + 13])
                if er >= max(self.en_az, self.baglilik * r):
                    x, y, r = x0 + ex, y0 + ey, er
                    eski.remove(e)
                    break
            secilen.append((int(x), int(y), float(r)))
            cv2.circle(g, (int(x), int(y)), int(r * 1.2), 0, -1)  # sonraki aday bununla çakışmasın
        self.onceki = [(x, y) for x, y, _ in secilen]
        return secilen

    def sec(self, maske):
        """En iyi aday (x, y, yarıçap) ya da None."""
        return next(iter(self.adaylar(maske, 1)), None)


def ciz(kare, maske, adaylar):
    h, w = kare.shape[:2]
    renk = cv2.resize(EKRAN_RENK[maske], (w, h), interpolation=cv2.INTER_NEAREST)
    s = cv2.addWeighted(kare, 0.6, renk, 0.4, 0)
    ol = w / maske.shape[1], h / maske.shape[0]
    for i, (x, y, r) in reversed(list(enumerate(adaylar))):
        p, c = (int(x * ol[0]), int(y * ol[1])), (255, 255, 255) if i == 0 else (255, 200, 80)
        cv2.circle(s, p, int(r * min(ol)), c, 4 if i == 0 else 2, cv2.LINE_AA)
        cv2.drawMarker(s, p, c, cv2.MARKER_CROSS, 40 if i == 0 else 22, 3 if i == 0 else 2)
        cv2.putText(s, str(i + 1), (p[0] + 12, p[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 1, c, 2, cv2.LINE_AA)
    return s
