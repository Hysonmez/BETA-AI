# Donanım kurulumu

Bu belge kartta yapılacak işi ayırır. Kurulum bu makinede uygulanmadı. Donanım başarısı yazılmaz.

## Referans

Jüri ölçümü T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve `t3-gem-o1-edgeai` 11.0 ile yapılır. Kart AM67A tabanlıdır. Çıkarım, kurulumdan sonra internetsiz ve yalnız O1 üzerinde olmalıdır.

Kart üzerinde, erişim olduğunda:

1. Minimal imaj eMMC'ye yazılır.
2. `sudo apt install t3-gem-o1-edgeai git`
3. `/boot/uEnv.txt` içindeki `overlays=` satırına `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` eklenir ve kart yeniden başlar.
4. `source /opt/t3-edgeai-env` sonrası sağlayıcı listesinde `TIDLExecutionProvider` aranır.

Sağlayıcı adının listede görünmesi hızlandırma ölçümü değildir. FPS, gecikme ve RAM bu kurulumda üretilmez.

## Kamera

Tek kamera hedeflenir. Arabirim USB UVC veya MIPI olarak durur; ikisi de bağlanmadı. GStreamer komutunun geliştirme makinesinde bulunması akışın açıldığı anlamına gelmez. Cihaz düğümü ve boru hattı metni, resmî kurulum belgesi bu depoya belirli bir metin koymadığı için üretilmez.

## Kalibrasyon

Piksel–milimetre katsayısı, matris ve bozulma katsayıları ölçülmedi. `configs/edge_config.json` bu alanları boş bırakır. Dosyaya yazılmış bir sayı, kart ölçümü sayılmaz ve denetim sonucu bu sayıyı taşımaz.

## Model

V1.3 ONNX dosyası yoktur. `model/agirliklar.json` önceki şekil denemesine aittir. Model yokken çıkarım başlatılmaz.
