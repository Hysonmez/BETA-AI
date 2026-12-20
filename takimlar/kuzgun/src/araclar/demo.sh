#!/bin/bash
# Demo videosu çekimi için: kartta, kartın kendi IMU'suyla canlı çalışma (~70 s).
#
#   bash src/araclar/demo.sh
#
# Önce IMU ve C7x sınanır (kayda girmez). Sonra ekran temizlenir ve Enter beklenir: ekran kaydını
# başlatın, sonra Enter'a basın. Akış:
#   - kart, sensör ve model bilgisi;
#   - kuzgun_sismo.canli: 30 s pencere dolar; 40. saniyede [2] numaralı kopyaya kayıtlı bir STEAD depremi
#     (YAPAY VERİ) eklenir; [1] numaralı canlı şerit hiç değiştirilmez;
#   - bu kartta yapılmış son resmî ölçümün (olcum/calistir.py) özeti, varsa.
# Referans ortamda /opt/t3-edgeai-env kullanılır. O dosya yoksa (bkz. edgeai_kullanici_alani.sh)
# EAI klasöründeki kullanıcı alanı kopyası kullanılır.
set -euo pipefail

TAKIM=$(cd "$(dirname "$0")/../.." && pwd)
REPO=$(cd "$TAKIM/../.." && pwd)
EAI=${EAI:-$HOME/kuzgun/eai}
KAYNAK=${KAYNAK:-imu}          # geliştirme için bir .npz kaydı verilebilir
SURE=${SURE:-56}
ENJEKSIYON=${ENJEKSIYON:-40}
PGA=${PGA:-60}
cd "$TAKIM"

# Adım günlüğü: canli.py her çalıştırmada /tmp altında yeni adlı bir CSV açar (sudo'suz prova + sudo'lu çekim çakışmaz)
CANLI=(python3 -m kuzgun_sismo.canli --kaynak "$KAYNAK" --sure "$SURE" --enjeksiyon "$ENJEKSIYON" --pga "$PGA")
if [ "$KAYNAK" != imu ]; then
    CANLI+=(--saglayici cpu --hiz "${HIZ:-1}")
    CALISTIR=(env PYTHONPATH=src)
elif [ -f /opt/t3-edgeai-env ]; then
    CALISTIR=(sudo bash -c 'source /opt/t3-edgeai-env >/dev/null 2>&1; export PYTHONPATH=src; exec "$@"' _)
else
    CALISTIR=(sudo env LD_LIBRARY_PATH="$EAI/usr/lib" PYTHONPATH="src:$EAI/py")
fi

printf '\033]0;KUZGUN-SİSMO demo\007'
C7X=0
IMU_BILGI="kullanılmadı; kayıt dosyası oynatılıyor ($(basename "$KAYNAK"))"
if [ "$KAYNAK" = imu ]; then
    # Ön denetim: çekimden önce sensör ve hızlandırıcı hazır mı? TIDL ayrı süreçte denenir (çökse de betik sürer).
    echo "Ön denetim: IMU ve C7x sınanıyor (en çok ~1 dk)..."
    onden=$("${CALISTIR[@]}" python3 - 2>&1 <<'PY' | grep -E '^(IMU|C7x|SONUÇ)' || true
from kuzgun_sismo import ayarlar
from kuzgun_sismo.calistirici import altgraf_sayisi, tidl_deneme_sureci, tidl_var_mi
from kuzgun_sismo.imu.icm20948 import ICM20948
sorun = 0
try:
    imu = ICM20948(ayarlar.IMU_SPI)
    kimlik = imu.kimlik(); imu.spi.kapat()  # yalnız okuma; sensör ayarına dokunulmaz
    print(f"IMU : {ayarlar.IMU_SPI}, WHO_AM_I 0x{kimlik:02X}", "tamam" if kimlik == 0xEA else "BEKLENMEYEN (0xEA olmalı)")
    sorun += kimlik != 0xEA
except Exception as hata:
    print(f"IMU : AÇILAMADI ({hata})"); sorun += 1
if not tidl_var_mi():
    print("C7x : TIDLExecutionProvider yok"); sorun += 1
else:
    hata = tidl_deneme_sureci(ayarlar.MODEL_YOLU, ayarlar.ARTIFACT_DIZINI, zaman_asimi=60)
    print(f"C7x : {altgraf_sayisi(ayarlar.ARTIFACT_DIZINI)} alt graf,", "TIDL oturumu açıldı, tamam" if hata is None else hata)
    sorun += hata is not None
print("SONUÇ: hazır" if not sorun else "SONUÇ: SORUN VAR; demo CPU ile ya da hiç çalışmayabilir")
raise SystemExit(1 if sorun else 0)
PY
)
    echo "$onden"
    if grep -q '^C7x .*tamam' <<<"$onden"; then C7X=1; fi
    IMU_BILGI=$(grep '^IMU' <<<"$onden" | sed 's/^IMU : //; s/ tamam$//' || true)
    if ! grep -q '^SONUÇ: hazır' <<<"$onden"; then
        echo "Uyarı: ön denetim başarısız. Yine de sürdürmek için Enter, vazgeçmek için Ctrl+C."
        read -r _
    fi
    sleep 2
fi
if [ "${CALISTIR[0]}" = sudo ] && ! sudo -n true 2>/dev/null; then
    # Parola gerekiyorsa şimdi sorulsun (kayıttan önce); sonra sudo zaman aşımı çekimin ortasında dolmasın.
    # Parolasız sudo varsa bu adım atlanır: NOPASSWD kuralı parolalı kurallarla birlikte tanımlıysa (uzaktan
    # erişim kartları) `sudo -v` komutlar parolasız çalıştığı hâlde parola ister.
    sudo -v
    ( while sleep 60; do sudo -n -v 2>/dev/null || exit 0; done ) &
    SUDO_CANLI=$!
    trap 'kill "$SUDO_CANLI" 2>/dev/null || true' EXIT
fi
if [ "$KAYNAK" != imu ]; then
    HIZLANDIRICI="A53 CPU'da (dosyadan oynatma provası)"
elif [ "$C7X" = 1 ]; then
    HIZLANDIRICI="TIDL ile C7x/MMA'da"
else
    HIZLANDIRICI="A53 CPU'da (C7x ön denetimi başarısız)"
fi
printf '\033[H\033[2J'
echo "KUZGUN-SİSMO canlı demo hazır. Ekran kaydını başlatıp Enter'a basın."
read -r _
printf '\033[H\033[2J'
model=$( { tr -d '\0' < /proc/device-tree/model; } 2>/dev/null || echo "bilinmiyor")
kart=$(hostname)
# Modelin eğitim gürültüsü yalnız o1-01'in 17.12.2026 oturum A kaydı (training/README.md)
if [ "$kart" = o1-01 ]; then
    bu_kart="bu kartın eğitimde kullanılan kaydı 17.12.2026 tarihli; şu anki akış yeni"
else
    bu_kart="bu kartın ($kart) hiçbir verisi eğitimde kullanılmadı"
fi
cat <<BILGI
KUZGUN-SİSMO  ·  depremde P ve S dalgalarını kart üstünde yakalama

  Kart     : $model, uzaktan erişim kartı $(hostname)
  Zaman    : $(date '+%d.%m.%Y %H:%M:%S')
  Sensör   : kartın kendi ICM-20948 ivmeölçeri; kartın durduğu ortamın gerçek titreşimi
             $IMU_BILGI
  Model    : SismoNet-Lite (198 bin parametre), $HIZLANDIRICI

  Veri ayrımı: test verisi eğitimde kullanılmadı, demo verisini model hiç görmedi
    Eğitim   : STEAD eğitim bölümü + o1-01 kartının gürültü kaydı (oturum A, 17.12.2026)
    Test seti: STEAD test olayları (deprem kimliğine göre ayrık) + ayrı gürültü kaydı (oturum B)
    Bu demo  : kartın şu anki canlı akışı; $bu_kart
               + kopyaya eklenen STEAD test olayı #939210 (test setinde de yok)

Program başlıyor...
BILGI
sleep "${GIRIS_SN:-8}"

# TIDL kitaplığının açılış ve kapanış günlükleri ekranı kaydırmasın (alt graf satırı kalır)
# (referans ortamda zaman damgalı satırlar boşlukla başlar: " 58919.27 s: MEM: Init ...")
"${CALISTIR[@]}" "${CANLI[@]}" | grep --line-buffered -v -E '^(APP:|REMOTE_SERVICE:| *[0-9]+\.[0-9]+ s: |libtidl_onnxrt_EP)' || true

ozet=$(ls -d "$REPO"/sonuclar/*/kuzgun/cikti/sonuc.json 2>/dev/null | tail -1 || true)
if [ -n "$ozet" ]; then
    python3 - "$ozet" <<'PY' || echo "(son ölçümün özeti okunamadı: $ozet)"
import json, sys
from pathlib import Path
yol = Path(sys.argv[1]); s = json.loads(yol.read_text()); e = s["ek_metrikler"]
zaman = yol.parents[2].name
print(f"\nSon resmî ölçüm (olcum/calistir.py, {zaman[6:8]}.{zaman[4:6]}.{zaman[:4]} {zaman[9:11]}:{zaman[11:13]}, "
      f"{s['ornek_sayisi']} test örneği):")
ga = f" [%95 GA {e['p_f1_ga95_alt']:.2f}-{e['p_f1_ga95_ust']:.2f}]" if "p_f1_ga95_alt" in e else ""
cpu = f" (aynı model CPU'da {e['cpu_p_f1']:.3f})" if "cpu_p_f1" in e else ""
print(f"  P dalgası F1 {s['metrik_degeri']:.3f}{ga}{cpu}   S dalgası F1 {e.get('s_f1', float('nan')):.3f}   "
      f"(STA/LTA P F1 {e.get('sta_lta_p_f1', float('nan')):.3f})")
if e.get("tidl_aktif") and "cpu_gecikme_ort_ms" in e:
    print(f"  Model gecikmesi: C7x {s['gecikme_ort_ms']:.2f} ms, CPU {e['cpu_gecikme_ort_ms']:.2f} ms "
          f"({e['hizlanma_kat']:.1f} kat hızlı)   TIDL etkin: evet")
else:
    print(f"  Model gecikmesi: {s['gecikme_ort_ms']:.2f} ms   TIDL etkin: {'evet' if e.get('tidl_aktif') else 'HAYIR (CPU)'}")
if "surekli_kayit_dk" in e:
    print(f"  Test oturumunun {e['surekli_kayit_dk']:.1f} dakikalık sürekli kaydında yanlış alarm (sabit 0.5 s adımlı tarama): "
          f"{int(e['surekli_yanlis_alarm_sayisi'])}")
if "uyari_suresi_medyan_s" in e:
    print(f"  Uyarı süresi: doğru seçilen P'den S dalgasına medyan {e['uyari_suresi_medyan_s']:.1f} s "
          f"({int(e['uyari_suresi_ornek'])} test depremi)")
PY
fi
echo
echo "Demo bitti."
read -r _
