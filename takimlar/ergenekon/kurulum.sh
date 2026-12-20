#!/usr/bin/env bash
# Ek kurulum adımı (olcum/calistir.py kurulum aşamasında, takım klasörünün kopyasında çalıştırır).
#
# ONNX modeli (~80 MB) GitHub'ın dosya sınırına takılmasın diye repoda 50 MB'tan küçük parçalar
# halinde durur. Bu betik parçaları birleştirir ve SHA256 özetini doğrular. TIDL için derlenmiş
# dosyalar (model/artifacts/) repodadır; kartta yeniden derleme gerekmez.
set -euo pipefail

cd "$(dirname "$0")/model"
MODEL=arac_tipi_yolo26m_640_tidl.onnx
cat parcalar/${MODEL}.parca* > "${MODEL}"
sha256sum -c "${MODEL}.sha256"
echo "model hazır: model/${MODEL}"
