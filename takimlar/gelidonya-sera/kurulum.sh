#!/usr/bin/env bash
# Ek kurulum (olcum/calistir.py, requirements.txt'den sonra, internet AÇIKKEN çalıştırır).
# Hazır modeller model/ altındadır. Kartın Python/scikit-learn sürümüyle yüklenemezlerse
# modeller kartta yeniden eğitilir (~1-3 dk, internet gerekmez).
set -euo pipefail
cd "${TAKIM_DIZINI:-$(cd "$(dirname "$0")" && pwd)}"

if python3 -c "import sys; sys.path.insert(0,'src'); import karar; assert karar.Tahminci().hazir()" 2>/dev/null; then
  echo "Hazır modeller yüklendi: model/"
else
  echo "Hazır modeller yüklenemedi; kartta yeniden eğitiliyor (training/egit.py)"
  python3 training/egit.py
  python3 -c "import sys; sys.path.insert(0,'src'); import karar; assert karar.Tahminci().hazir(); print('model hazır')"
fi
