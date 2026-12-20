import torch.nn as nn

def blok(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

class TapCNN(nn.Module):
    """4 evrişim bloğu 16-32-64-64 -> GAP -> FC(3). Yalnızca TIDL dostu katmanlar."""
    def __init__(self, n_sinif=3):
        super().__init__()
        self.govde = nn.Sequential(blok(1, 16), blok(16, 32), blok(32, 64), blok(64, 64),
                                   nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(64, n_sinif)
    def forward(self, x):
        return self.fc(self.govde(x))
