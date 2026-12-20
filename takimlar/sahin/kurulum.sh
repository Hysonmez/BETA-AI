#!/usr/bin/env bash
# Sahin kurulum betigi: C++ / ARM NEON hizlandirma cekirdegini (src/_hizli.so) bu makine icin derler.
# olcum/calistir.py kurulum asamasinda otomatik calistirir. g++ yoksa uygulama hata vermez, numpy yedegiyle calisir.
set -euo pipefail
DIZIN="$(cd "$(dirname "$0")" && pwd)"
KAYNAK="$DIZIN/src/_hizli.cpp"
CIKTI="$DIZIN/src/_hizli.so"

if ! command -v g++ >/dev/null 2>&1; then
    echo "UYARI: g++ bulunamadi; src/_hizli.so derlenemedi (numpy yedegi kullanilacak)" >&2
    exit 0
fi

MIMARI="$(uname -m)"
BAYRAK="-O3 -std=c++17 -shared -fPIC"
if [ "$MIMARI" = "aarch64" ]; then
    BAYRAK="$BAYRAK -march=armv8-a"
fi

echo "Derleniyor ($MIMARI): $KAYNAK -> $CIKTI"
rm -f "$CIKTI"      # baska mimaride derlenmis eski kopya kalmasin
if g++ $BAYRAK "$KAYNAK" -o "$CIKTI.yeni"; then
    mv "$CIKTI.yeni" "$CIKTI"
    ls -lh "$CIKTI"
else
    rm -f "$CIKTI.yeni"
    echo "UYARI: src/_hizli.so derlenemedi (numpy yedegi kullanilacak, sonuc ayni duzeyde ama yavas)" >&2
fi
