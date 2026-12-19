# O1 üzerinde ölçüm

| Girdi | Okuma | Birim |
|---|---|---|
| Üç SoC bölgesi | main0, main1, main2 termal kanalları | °C |
| HDC2010 | IIO ham değer, ofset ve ölçek | °C ve %RH |
| Fan | pwmfan veya pwm-fan içindeki fan1_input | dev/dk |
| CPU | /proc/stat farkı, sadece gösterim | % |

```text
O1 sysfs → saniyede 1 örnek → 11 ölçümlük geçmiş → CPU tahmini
                                                     ↓
Gerçek SoC maksimumu → zamanı gelen çıktıyla karşılaştırma → ekran
```

Doğrulanmayan bir okuma eksik kalır. Eksik değerlerin yerine sıfır konmaz. Uygulama fanı kontrol etmez.
