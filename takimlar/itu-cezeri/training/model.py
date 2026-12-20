import torch #PyTorch'un tensör (çok boyutlu matris) hesaplama motoru
import torch.nn as nn   #sinir ağı katmanlarını içeren modül


class DepthwiseSeparableConv(nn.Module):
    """
    Zero-DCE++ (Li et al., TPAMI 2021) makalesindeki derinlemesine ayrılabilir
    evrişim bloğu: 3x3 Depthwise Conv + 1x1 Pointwise Conv.
    Parametre sayısını ve işlem yükünü (FLOPs) büyük ölçüde azaltır;
    TIDL/NPU hızlandırıcısında tam desteklenen standart evrişim operatörlerini kullanır.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(      #uzamsal tarama(3x3lük komşularına bakar)
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=in_channels,
            bias=True,
        )
        self.pointwise = nn.Conv2d(        #kanal harmanlama (ağırlıklı toplayarak)
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor: #tensor:gpuda yapayzeka işlem yapsın diye  oluşturulan matris(list,array gibi)
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class ZeroDCEPlusPlus(nn.Module):
    """
    T3 Gemstone 01 (TIDL) uyumlu sıfırdan Zero-DCE++ mimarisi.

    Giriş:
        x: [N, 3, H, W] boyutunda, [0.0, 1.0] aralığında RGB float32 tensör.
           (H ve W değerleri scale_factor'e tam bölünebilir olmalıdır. Ör: 512x512 veya 640x480)

    Çıkış:
        return_curve=False (ONNX / Çıkarım): enhanced [N, 3, H, W]
        return_curve=True  (Eğitim):         (enhanced, curve_map)
    """

    def __init__(
        self,
        num_channels: int = 32,
        scale_factor: int = 2,
        num_iterations: int = 8,
        return_curve: bool = False,
    ):
        super().__init__()
        self.scale_factor = scale_factor
        self.num_iterations = num_iterations
        self.return_curve = return_curve

        self.relu = nn.ReLU(inplace=True)  #ara katmanlarda ağa nonlinear öğrenme kabiliyeti kazandırır.
        self.tanh = nn.Tanh() #son çıktı olan sayıyı (-1,1) aralığına getirir. -1 karanlıklaştırır 1 aydınlıklaştırır (bir fotoğrafın bulunabileceği aralık).

        # Girişi küçültme ve eğri haritasını geri büyütme katmanları 
        if self.scale_factor > 1:
            self.downsample = nn.AvgPool2d(
                kernel_size=self.scale_factor, stride=self.scale_factor
            )
            self.upsample = nn.Upsample(
                scale_factor=self.scale_factor, mode="bilinear", align_corners=False
            )
        else:
            self.downsample = nn.Identity()
            self.upsample = nn.Identity()

        # 7 katmanlı simetrik kodlayıcı-çözücü (skip-connection) yapısı
        self.conv1 = DepthwiseSeparableConv(3, num_channels)
        self.conv2 = DepthwiseSeparableConv(num_channels, num_channels)
        self.conv3 = DepthwiseSeparableConv(num_channels, num_channels)
        self.conv4 = DepthwiseSeparableConv(num_channels, num_channels)

        self.conv5 = DepthwiseSeparableConv(num_channels * 2, num_channels)
        self.conv6 = DepthwiseSeparableConv(num_channels * 2, num_channels)
        # Zero-DCE++: 8 iterasyonun tamamı için paylaşılan 3 kanallı tek eğri haritası (A)
        self.conv7 = DepthwiseSeparableConv(num_channels * 2, 3)

    def _apply_curve(self, img: torch.Tensor, curve_map: torch.Tensor) -> torch.Tensor:
        """
        I_n = I_{n-1} + A * (I_{n-1}^2 - I_{n-1}) formülünü statik döngüyle uygular.
        I in [0, 1] ve A in [-1, 1] olduğu sürece çıktı matematiksel olarak [0, 1] aralığında kalır.
        """
        enhanced = img
        for _ in range(self.num_iterations):
            enhanced = enhanced + curve_map * (enhanced * enhanced - enhanced)  #I_n = I_{n-1} + A * (I_{n-1}^2 - I_{n-1})
        return enhanced

    def forward(self, x: torch.Tensor):
        # 1. İsteğe bağlı çözünürlük düşürme
        x_down = self.downsample(x)

        # 2. Özellik çıkarımı ve simetrik birleştirmeler
        f1 = self.relu(self.conv1(x_down))
        f2 = self.relu(self.conv2(f1))
        f3 = self.relu(self.conv3(f2))
        f4 = self.relu(self.conv4(f3))

        f5 = self.relu(self.conv5(torch.cat([f3, f4], dim=1)))
        f6 = self.relu(self.conv6(torch.cat([f2, f5], dim=1)))
        curve_down = self.tanh(self.conv7(torch.cat([f1, f6], dim=1)))

        # 3. Eğri haritasını orijinal görüntü boyutuna çıkarma
        curve_map = self.upsample(curve_down)

        # 4. Orijinal çözünürlükte 8 adımlı eğri iyileştirmesi
        enhanced = self._apply_curve(x, curve_map)

        if self.return_curve:
            return enhanced, curve_map
        return enhanced


def init_weights(module: nn.Module) -> None:
    """Eğitimin kararlı başlaması için makaledeki gibi küçük standart sapmalı başlatma."""
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)


if __name__ == "__main__":
    # Hızlı kendi kendine doğrulama testi
    model = ZeroDCEPlusPlus(num_channels=32, scale_factor=2, return_curve=True)
    model.apply(init_weights)

    toplam_parametre = sum(p.numel() for p in model.parameters())
    sahte_giris = torch.rand(1, 3, 512, 512)
    cikti, egri = model(sahte_giris)

    print(f"Toplam parametre sayısı : {toplam_parametre:,}")
    print(f"Giriş boyutu            : {tuple(sahte_giris.shape)}")
    print(f"İyileştirilmiş boyut    : {tuple(cikti.shape)}")
    print(f"Eğri haritası (A) boyut : {tuple(egri.shape)}")
    print(f"Çıktı min / max         : {cikti.min().item():.4f} / {cikti.max().item():.4f}")