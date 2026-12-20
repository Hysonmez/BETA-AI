#!/usr/bin/env bash
# Değerlendirme betiği: olcum/calistir.py bu dosyayı takım klasöründe, root olarak, /opt/t3-edgeai-env
# yüklü ve internetsiz çalıştırır (olcum/README.md).
#
# QR tespit modelini (YOLOX-tiny-lite, TIDL ile C7x/MMA'da) test-seti/ üzerinde çalıştırır ve
# $CIKTI_DIZINI/sonuc.json dosyasını yazar: mAP@0.5 (ana metrik), mAP@0.5:0.95, precision, recall,
# FPS, ortalama ve p95 gecikme. Ayrıntı: src/degerlendir.py
set -euo pipefail

DENEME_SURESI=120     # tek görüntülük deneme çıkarımı; normalde birkaç saniye
OLCUM_SURESI=1500     # tüm test seti; calistir.py'nin kendi sınırı 1800 sn

cd "$TAKIM_DIZINI"
# Önce C7x yanıt veriyor mu: uzak çekirdek yazılımı açılışta hazır olmazsa TIDL sonsuza kadar bekler;
# süre sınırı bunu erken ve açık bir hataya çevirir.
rc=0
timeout -k 10 "$DENEME_SURESI" python3 src/tidl_deneme.py --test-seti "$TEST_SETI" || rc=$?
if [ "$rc" -ne 0 ]; then
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
        echo "HATA: deneme çıkarımı ${DENEME_SURESI} sn'de bitmedi: C7x yanıt vermiyor; kartı yeniden başlatıp" \
             "2 dk bekledikten sonra tekrar çalıştırın" >&2
    fi
    exit 1
fi
timeout -k 10 "$OLCUM_SURESI" python3 src/degerlendir.py --test-seti "$TEST_SETI" --sonuc "$CIKTI_DIZINI/sonuc.json"
