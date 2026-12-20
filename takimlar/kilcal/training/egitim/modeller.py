"""EfficientAD-S ağları, TIDL'e uygun biçimde.

Kaynak: Batzner ve ark., "EfficientAD" (WACV 2024, arXiv:2303.14535). Yapı nelson1425/EfficientAD
(Apache-2.0) uygulamasını izler; TIDL için değişenler aşağıda "TIDL" notuyla işaretli.

Kullanılan katmanlar: yalnız Conv2d, ReLU, AvgPool2d, Resize (x2, bilinear) ve sabitli Mul/Add/Sub.
BatchNorm yok. Giriş statik 1x3x256x256, batch=1 ile dışa aktarılır.
"""
from __future__ import annotations

import torch
from torch import nn

GIRIS = 256          # giriş en/boy
KANAL = 384          # öğretmen çıkış kanalı
IMAGENET_ORT = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pdn_kucuk(cikis: int = KANAL, dolgu: bool = True) -> nn.Sequential:
    """EfficientAD-S "patch description network". Alıcı alan 33x33.

    TIDL: dolgu=True ile 256 girişte çıkış 64x64 olur (özgün kod dolgusuz 56x56). 64, 2'nin kuvveti olduğu için
    otokodlayıcı çözücüsü yalnız x2 büyütmelerle kurulabilir ve harita 256'ya x4 ile döner. Dolgu her zaman
    çekirdekten küçük (3 < 4, 1 < 2), adım 3 yok.
    """
    d = 1 if dolgu else 0
    return nn.Sequential(
        nn.Conv2d(3, 128, 4, padding=3 * d), nn.ReLU(inplace=True),
        nn.AvgPool2d(2, 2, padding=1 * d),
        nn.Conv2d(128, 256, 4, padding=3 * d), nn.ReLU(inplace=True),
        nn.AvgPool2d(2, 2, padding=1 * d),
        nn.Conv2d(256, 256, 3, padding=1 * d), nn.ReLU(inplace=True),
        nn.Conv2d(256, cikis, 4),
    )


class Otokodlayici(nn.Module):
    """EfficientAD otokodlayıcısı: 256 -> 1x1 darboğaz -> özellik haritası.

    TIDL: özgün çözücü 1->3->8->15->32->63->127->56 boyutlarına bilinear büyütür (2'nin kuvveti değil, TIDL'de
    CPU'ya düşer). Burada 1->2->4->...->64, yani altı kez x2 bilinear Resize + Conv3x3 kullanılır.
    dolgu=False (56x56 hedef) için sonda dolgusuz dört Conv3x3 ile 64->56'ya inilir.
    """

    def __init__(self, cikis: int = KANAL, dolgu: bool = True, dropout: float = 0.2):
        super().__init__()
        self.kodlayici = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),    # 128
            nn.Conv2d(32, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),   # 64
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),   # 32
            nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),   # 16
            nn.Conv2d(64, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),   # 8
            nn.Conv2d(64, 64, 8),                                               # 1x1 darboğaz
        )
        katmanlar: list[nn.Module] = []
        for _ in range(6):  # 1 -> 64
            katmanlar += [
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Dropout(dropout),
            ]
        if dolgu:
            katmanlar += [nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True)]
        else:
            for _ in range(4):  # 64 -> 56
                katmanlar += [nn.Conv2d(64, 64, 3), nn.ReLU(inplace=True)]
        katmanlar += [nn.Conv2d(64, cikis, 3, padding=1)]
        self.cozucu = nn.Sequential(*katmanlar)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cozucu(self.kodlayici(x))


class Birlesik(nn.Module):
    """Kartta çalışacak tek ağ: girdi RGB 0..255 (1x3x256x256), çıktı anomali haritaları (1x1x64x64).

    Tüm son işlem TIDL'in hızlandırdığı işlemlerle yazılır:
      - ImageNet normalizasyonu: sabitli Mul+Add (ya da TIDL input_mean/input_scale ile dışarı alınır).
      - öğretmen normalizasyonu ve quantile normalizasyonu: sabitli Mul+Add.
      - kare: Mul(x, x); kanal ortalaması: ağırlıkları 1/C olan sabit 1x1 Conv (ReduceMean yerine).
    cikis="haritalar": [harita_birlesik, harita_st, harita_ae] döner.
    cikis="ozellikler": [ogretmen_n, ogrenci, ae] döner (geri dönüş: fark/kare CPU'da).
    """

    def __init__(self, ogretmen, ogrenci, ae, ogr_ort, ogr_std, nicel: dict, cikis: str = "haritalar",
                 normalize_icerde: bool = True):
        super().__init__()
        self.ogretmen, self.ogrenci, self.ae = ogretmen, ogrenci, ae
        self.cikis = cikis
        self.normalize_icerde = normalize_icerde
        ort = torch.tensor(IMAGENET_ORT).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("g_carp", 1.0 / (255.0 * std))
        self.register_buffer("g_ekle", -ort / std)
        self.register_buffer("o_carp", 1.0 / ogr_std.view(1, -1, 1, 1))
        self.register_buffer("o_ekle", -ogr_ort.view(1, -1, 1, 1) / ogr_std.view(1, -1, 1, 1))
        ortalama = nn.Conv2d(KANAL, 1, 1, bias=False)
        ortalama.weight.data.fill_(1.0 / KANAL)
        ortalama.weight.requires_grad_(False)
        self.kanal_ort = ortalama
        # harita_n = 0.1 * (harita - q_bas) / (q_son - q_bas)  ->  harita * a + b
        for ad in ("st", "ae"):
            bas, son = float(nicel[f"q_{ad}_bas"]), float(nicel[f"q_{ad}_son"])
            a = 0.1 / max(son - bas, 1e-12)
            self.register_buffer(f"{ad}_a", torch.tensor(a))
            self.register_buffer(f"{ad}_b", torch.tensor(-bas * a))

    def forward(self, x: torch.Tensor):
        if self.normalize_icerde:
            x = x * self.g_carp + self.g_ekle
        t = self.ogretmen(x) * self.o_carp + self.o_ekle
        s = self.ogrenci(x)
        a = self.ae(x)
        s_st, s_ae = s[:, :KANAL], s[:, KANAL:]
        if self.cikis == "ozellikler":
            return t, s, a
        d_st = t - s_st
        d_ae = a - s_ae
        h_st = self.kanal_ort(d_st * d_st) * self.st_a + self.st_b
        h_ae = self.kanal_ort(d_ae * d_ae) * self.ae_a + self.ae_b
        return 0.5 * h_st + 0.5 * h_ae, h_st, h_ae


def parametre_say(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    x = torch.zeros(1, 3, GIRIS, GIRIS)
    for dolgu in (True, False):
        t, ae = pdn_kucuk(dolgu=dolgu), Otokodlayici(dolgu=dolgu)
        print(f"dolgu={dolgu}: PDN {tuple(t(x).shape)} ({parametre_say(t)/1e6:.2f} M), "
              f"AE {tuple(ae(x).shape)} ({parametre_say(ae)/1e6:.2f} M)")
