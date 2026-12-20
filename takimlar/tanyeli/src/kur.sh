#!/bin/bash
# Uçuş uygulamasını karta kurar (isteğe bağlı; değerlendirme için gerekmez).
# Takım klasöründen: sudo bash src/kur.sh
# Kamera kaydı + İHA tespiti /opt/ucus altına kurulur ve ucus.service olarak tanımlanır.
# Açılışta otomatik başlatmayı AÇMAZ; açmak için: sudo systemctl enable ucus
set -e
[ "$(id -u)" = 0 ] || { echo "sudo ile calistirin"; exit 1; }
cd "$(dirname "$0")/.."
mkdir -p /opt/ucus/model
cp src/ucus.py src/tespit.py src/model_calistir.py src/olc.py src/odak_bul.py src/canli.py /opt/ucus/
cp -r model/model.onnx model/artifacts /opt/ucus/model/
[ -f /opt/ucus/ayar.json ] || echo '{}' > /opt/ucus/ayar.json
cp src/ucus.service /etc/systemd/system/ucus.service
systemctl daemon-reload
. /opt/t3-edgeai-env
for m in cv2 numpy onnxruntime; do
  python3 -c "import $m; print('$m', $m.__version__)" || echo "EKSIK: $m"
done
echo "Kuruldu. Deneme: sudo systemctl start ucus ; journalctl -fu ucus"
echo "Canli goruntu: http://192.168.7.2:8081 (30 fps, kutular tarayicida cizilir)"
