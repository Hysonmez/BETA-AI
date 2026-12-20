#!/usr/bin/env bash
# İSTEĞE BAĞLI (yarışma değerlendirmesi için gerekmez): uygulamayı kartta açılışta otomatik başlayan servis olarak kurar.
# Kartta, takım klasöründe, internetle:  sudo bash kurulum-servis.sh
set -euo pipefail
HEDEF=/opt/gelidonya-sera
KAYNAK="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HEDEF"
cp -r "$KAYNAK"/. "$HEDEF"/
cd "$HEDEF"
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
bash kurulum.sh
cp src/gelidonya-sera.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now gelidonya-sera
sleep 3; systemctl --no-pager status gelidonya-sera | head -5 || true
echo "Tamam. Panel: http://$(hostname -I | awk '{print $1}'):8080"
