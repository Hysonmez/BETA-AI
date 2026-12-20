"""GeceGör ağları ve COCO ağırlık aktarımı."""
import hashlib
import urllib.request

import torch
from torch import nn

KAYNAK = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
# Ad: (kanal çarpanı, ayrık evrişim, COCO ağırlığının özeti)
BOYUTLAR = {
    "nano": (64, True, "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"),
    "tiny": (96, False, "9de513de589ac98bb92d3bca53b5af7b9acfa9b0bacb831f7999d0f7afaee8f0"),
}


class Evrisim(nn.Module):
    def __init__(self, a, b, k=1, s=1, grup=1):
        super().__init__()
        self.conv = nn.Conv2d(a, b, k, s, k // 2, groups=grup, bias=False)
        self.bn = nn.BatchNorm2d(b, eps=.001, momentum=.03)
        self.etkin = nn.ReLU6()

    def forward(self, x):
        return self.etkin(self.bn(self.conv(x)))


class Ayrik(nn.Module):
    def __init__(self, a, b, s=1):
        super().__init__()
        self.dconv = Evrisim(a, a, 3, s, a)
        self.pconv = Evrisim(a, b)

    def forward(self, x):
        return self.pconv(self.dconv(x))


def uc(a, b, s=1, ayrik=True):
    return Ayrik(a, b, s) if ayrik else Evrisim(a, b, 3, s)


class Kazanc(nn.Sequential):
    def __init__(self):
        son = nn.Conv2d(24, 3, 1)
        nn.init.normal_(son.weight, std=.01)
        nn.init.constant_(son.bias, 1.4)
        super().__init__(Evrisim(3, 24, 3), Ayrik(24, 24), Ayrik(24, 24),
                         Ayrik(24, 24), son, nn.ReLU6(),
                         nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False))


class Blok(nn.Module):
    def __init__(self, c, ekle, ayrik):
        super().__init__()
        self.conv1 = Evrisim(c, c)
        self.conv2 = uc(c, c, 1, ayrik)
        self.ekle = ekle

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return x + y if self.ekle else y


class CSP(nn.Module):
    def __init__(self, a, b, n=1, ekle=False, ayrik=True):
        super().__init__()
        c = b // 2
        self.conv1 = Evrisim(a, c)
        self.conv2 = Evrisim(a, c)
        self.conv3 = Evrisim(b, b)
        self.m = nn.Sequential(*(Blok(c, ekle, ayrik) for _ in range(n)))

    def forward(self, x):
        return self.conv3(torch.cat((self.m(self.conv1(x)), self.conv2(x)), 1))


class Havuz(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = Evrisim(c, c//2)
        # TIDL 5x5 ve üstü havuzu CPU'ya bırakır. Art arda 3x3 havuz 5, 9, 13 ile eşdeğerdir.
        self.m = nn.MaxPool2d(3, 1, 1)
        self.conv2 = Evrisim(2*c, c)

    def forward(self, x):
        x = self.conv1(x)
        xs = [x]
        for _ in range(3):
            xs.append(self.m(self.m(xs[-1])))
        return self.conv2(torch.cat(xs, 1))


class Omurga(nn.Module):
    def __init__(self, c, ayrik):
        super().__init__()
        def asama(a, b, n):
            return nn.Sequential(uc(a, b, 2, ayrik), CSP(b, b, n, True, ayrik))

        self.stem = Evrisim(3, c//4, 3, 2)
        self.dark2 = asama(c//4, c//2, 1)
        self.dark3 = asama(c//2, c, 3)
        self.dark4 = asama(c, 2*c, 3)
        self.dark5 = nn.Sequential(uc(2*c, 4*c, 2, ayrik), Havuz(4*c), CSP(4*c, 4*c, ayrik=ayrik))

    def forward(self, x):
        a = self.dark3(self.dark2(self.stem(x)))
        b = self.dark4(a)
        return a, b, self.dark5(b)


class Piramit(nn.Module):
    def __init__(self, c, ayrik):
        super().__init__()
        self.backbone = Omurga(c, ayrik)
        self.lateral_conv0 = Evrisim(4*c, 2*c)
        self.C3_p4 = CSP(4*c, 2*c, ayrik=ayrik)
        self.reduce_conv1 = Evrisim(2*c, c)
        self.C3_p3 = CSP(2*c, c, ayrik=ayrik)
        self.bu_conv2 = uc(c, c, 2, ayrik)
        self.C3_n3 = CSP(2*c, 2*c, ayrik=ayrik)
        self.bu_conv1 = uc(2*c, 2*c, 2, ayrik)
        self.C3_n4 = CSP(4*c, 4*c, ayrik=ayrik)
        self.buyut = nn.Upsample(scale_factor=2)

    def forward(self, x):
        a, b, c = self.backbone(x)
        u = self.lateral_conv0(c)
        v = self.reduce_conv1(self.C3_p4(torch.cat((self.buyut(u), b), 1)))
        p = self.C3_p3(torch.cat((self.buyut(v), a), 1))
        q = self.C3_n3(torch.cat((self.bu_conv2(p), v), 1))
        return p, q, self.C3_n4(torch.cat((self.bu_conv1(q), u), 1))


class Baslik(nn.Module):
    def __init__(self, k, ayrik):
        super().__init__()
        def dal():
            return nn.ModuleList(nn.Sequential(uc(k, k, 1, ayrik), uc(k, k, 1, ayrik)) for _ in range(3))

        def cikis(n):
            return nn.ModuleList(nn.Conv2d(k, n, 1) for _ in range(3))

        self.stems = nn.ModuleList(Evrisim(c, k) for c in (k, 2*k, 4*k))
        self.cls_convs, self.reg_convs = dal(), dal()
        self.cls_preds, self.reg_preds, self.obj_preds = cikis(2), cikis(4), cikis(1)
        for m in [*self.cls_preds, *self.obj_preds]:
            nn.init.constant_(m.bias, -4.595)

    def forward(self, xs):
        sonuc = []
        for i, x in enumerate(xs):
            x = self.stems[i](x)
            r = self.reg_convs[i](x)
            c = self.cls_convs[i](x)
            sonuc.append(torch.cat((self.reg_preds[i](r), self.obj_preds[i](r),
                                    self.cls_preds[i](c)), 1))
        return tuple(sonuc)


class Algilayici(nn.Module):
    boyut = "nano"

    def __init__(self):
        super().__init__()
        c, ayrik, _ = BOYUTLAR[self.boyut]
        self.backbone = Piramit(c, ayrik)
        self.head = Baslik(c, ayrik)

    def forward(self, x):
        return self.head(self.backbone(x))


def aktar(model, yol):
    ozet = BOYUTLAR[model.boyut][2]
    if not yol.exists():
        veri = urllib.request.urlopen(f"{KAYNAK}yolox_{model.boyut}.pth", timeout=90).read()
        if hashlib.sha256(veri).hexdigest() != ozet:
            raise ValueError("COCO indirmesi doğrulanamadı")
        yol.write_bytes(veri)
    if hashlib.sha256(yol.read_bytes()).hexdigest() != ozet:
        raise ValueError("COCO özeti yanlış")
    kaynak = torch.load(yol, map_location="cpu", weights_only=True)["model"]
    hedef = model.state_dict()
    uygun = {k: v for k, v in kaynak.items() if k in hedef and hedef[k].shape == v.shape}
    model.load_state_dict(uygun, strict=False)
    sayilar = {k: p.numel() for k, p in model.named_parameters()}
    oran = sum(n for k, n in sayilar.items() if k in uygun) / sum(sayilar.values())
    print(f"COCO aktarımı {len(uygun)}/{len(hedef)} tensör, parametrelerin %{100*oran:.3f}")
    return oran


def gmac(model, boy):
    sayilar = []
    def say(katman, girdi, cikti):
        sayilar.append(cikti.numel() * katman.weight[0].numel())
    kancalar = [m.register_forward_hook(say) for m in model.modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 3, boy, boy))
    for k in kancalar:
        k.remove()
    return sum(sayilar) / 1e9
