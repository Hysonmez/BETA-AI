#!/bin/sh
# Ek kurulum: canlı demo bağımlılıkları (değerlendirme için gerekmez)
set -e
pip3 install -r "$(dirname "$0")/requirements.txt"
