"""3 seviyeli (P3-P5) ağırlığı 4 seviyeli P2 modeline taşır.
Başlık seviyeleri bir kaydırılır (eski 0->yeni 1 ...); P2 başlığı, şekli uyan yerlerde
P3 başlığından kopyalanır (iyi bir başlangıç). P2 dalının geri kalanı sıfırdan öğrenilir.
Kullanım: python p2_baslat.py <girdi.pth> <cikti.pth>
"""
import re
import sys

import torch

g = torch.load(sys.argv[1], map_location='cpu', weights_only=False)  # kendi eğitim çıktımız
sd = g['model'] if 'model' in g else g
yeni = {}
for k, v in sd.items():
    m = re.match(r'^(head\.\w+)\.(\d+)\.(.*)$', k)
    if m:
        yeni[f'{m.group(1)}.{int(m.group(2)) + 1}.{m.group(3)}'] = v
        if m.group(2) == '0' and not m.group(1).endswith('stems'):
            yeni[f'{m.group(1)}.0.{m.group(3)}'] = v.clone()
    else:
        yeni[k] = v
torch.save({'model': yeni}, sys.argv[2])
print(len(sd), '->', len(yeni), 'anahtar')
