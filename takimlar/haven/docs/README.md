# docs/

Sistem akışı:

kamera karesi -> [CPU] JPEG okuma, 192x192 -> [TIDL] MobileNetV2 regresyon -> güç kaybı (%) -> [CPU] eşik %10: temizlik önerisi
