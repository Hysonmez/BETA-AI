#!/usr/bin/env bash
# GemVision: kartı açtıktan sonra tek komutla canlı demoyu başlatır.
#
# Kullanım (kartta, takım klasöründe; gemstone kullanıcısıyla da çalıştırılabilir, şifre sorar):
#   sudo bash kur_ve_calistir.sh                  # kontroller + canlı demo (tarayıcı, port 8080)
#   sudo bash kur_ve_calistir.sh --olcum          # resmi ölçüm (olcum/calistir.py --takim gemvision)
#   sudo bash kur_ve_calistir.sh --kontrol        # yalnızca kontroller, demo başlamaz
#   sudo bash kur_ve_calistir.sh --kaynak /dev/video4   # kamerayı elle seç (ya da video dosyası)
#   sudo bash kur_ve_calistir.sh --port 8081      # başka port
#   sudo bash kur_ve_calistir.sh --guncelleme-yok # git pull yapma (internet yoksa zaten atlanır)
#   sudo bash kur_ve_calistir.sh --zorla          # hızlandırıcı kontrolü uyarsa da devam et
#   sudo bash kur_ve_calistir.sh -- --goster      # "--" sonrası canli.py'ye aynen geçer
#
# Referans: T3-GEM-O1, Gemstone OS Minimal, çekirdek 6.12.24-ti, SDK 11_00_00, Logitech C270.
# Büyük indirme yapmaz: t3-gem-o1-edgeai paketini YENİDEN KURMAZ (370 MB).

TAKIM_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_KOKU="$(cd "$TAKIM_DIZINI/../.." && pwd)"
TAKIM_ADI="$(basename "$TAKIM_DIZINI")"
EDGEAI_ORTAM="/opt/t3-edgeai-env"

PORT=8080
KAYNAK=""
OLCUM=0
SADECE_KONTROL=0
GUNCELLE=1
ZORLA=0
EKSTRA=()
ORIJINAL_ARGUMANLAR=("$@")

# ---------- yazdırma yardımcıları ----------
if [ -t 1 ]; then
  K=$'\e[31m'; Y=$'\e[32m'; S=$'\e[33m'; M=$'\e[36m'; B=$'\e[1m'; N=$'\e[0m'
else
  K=""; Y=""; S=""; M=""; B=""; N=""
fi
ADIM=0
TOPLAM_ADIM=7
adim()  { ADIM=$((ADIM + 1)); echo; echo "${B}${M}[$ADIM/$TOPLAM_ADIM] $*${N}"; }
tamam() { echo "  ${Y}TAMAM:${N} $*"; }
uyari() { echo "  ${S}UYARI:${N} $*"; }
bilgi() { echo "  $*"; }
dur()   { echo; echo "  ${K}${B}DURDU:${N} $*"; echo; exit 1; }

yeniden_baslat_mesaji() {
  echo
  echo "  ${K}${B}Kartı yeniden başlatmanız gerekiyor.${N}"
  echo "  Hızlandırıcı (C7x) ile haberleşme hazır değil. Edge AI paketi/firmware kurulduktan"
  echo "  sonra kart yeniden başlatılmazsa model açılırken şu hata gelir:"
  echo "    IPC: ERROR: Unable to create TX channels for CPU [c7x_1]"
  echo "  Yapılacak:  sudo reboot   (açılınca bu betiği tekrar çalıştırın)"
  echo
}

# ---------- seçenekler ----------
while [ $# -gt 0 ]; do
  case "$1" in
    --olcum) OLCUM=1 ;;
    --kontrol) SADECE_KONTROL=1 ;;
    --guncelleme-yok) GUNCELLE=0 ;;
    --zorla) ZORLA=1 ;;
    --kaynak) shift; KAYNAK="${1:-}" ;;
    --kaynak=*) KAYNAK="${1#*=}" ;;
    --port) shift; PORT="${1:-8080}" ;;
    --port=*) PORT="${1#*=}" ;;
    -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    --) shift; EKSTRA=("$@"); break ;;
    *) echo "Bilinmeyen seçenek: $1  (yardım için: bash $0 --help)"; exit 2 ;;
  esac
  shift
done

echo "${B}GemVision kurulum ve canlı demo betiği${N}"
echo "Takım klasörü: $TAKIM_DIZINI"

# ===================================================================
adim "Yetki ve Edge AI ortamı"
# ===================================================================
if [ "$(id -u)" -ne 0 ]; then
  bilgi "Root değilsiniz; sudo ile yeniden başlatılıyor (gemstone şifresini sorabilir)..."
  exec sudo bash "${BASH_SOURCE[0]}" ${ORIJINAL_ARGUMANLAR[@]+"${ORIJINAL_ARGUMANLAR[@]}"}
fi
tamam "root olarak çalışıyor"

if [ ! -f "$EDGEAI_ORTAM" ]; then
  dur "$EDGEAI_ORTAM bulunamadı. Edge AI paketi (t3-gem-o1-edgeai) kurulu değil gibi görünüyor."
fi
# Ortam bu betiğin kendi kabuğunda yüklenir; ayrıca "source" etmenize gerek yok.
# shellcheck disable=SC1090
source "$EDGEAI_ORTAM"
tamam "$EDGEAI_ORTAM yüklendi (bu betiğin içinde; elle 'source' gerekmez)"

SAGLAYICILAR="$(python3 -c 'import onnxruntime as o; print(" ".join(o.get_available_providers()))' 2>/dev/null)"
if echo "$SAGLAYICILAR" | grep -q TIDLExecutionProvider; then
  tamam "onnxruntime TIDL hızlandırıcısını görüyor"
else
  uyari "onnxruntime'da TIDLExecutionProvider yok (görülen: ${SAGLAYICILAR:-onnxruntime açılamadı})."
  uyari "pip ile onnxruntime kurulduysa TIDL desteği bozulur; 'pip3 uninstall onnxruntime' gerekebilir."
fi

# ===================================================================
adim "Hızlandırıcı (C7x) hazır mı"
# ===================================================================
IPC_SORUNU=0
ACILIS="$(uptime -s 2>/dev/null)"
if [ -n "$ACILIS" ]; then
  # Açılıştan SONRA değişmiş firmware ya da edgeai paket kaydı varsa yeniden başlatma gerekir.
  YENI_FW="$(find -L /lib/firmware -maxdepth 3 -type f -newerct "$ACILIS" 2>/dev/null | head -n 3)"
  YENI_PKT="$(find /var/lib/dpkg/info -maxdepth 1 -name '*edgeai*' -newerct "$ACILIS" 2>/dev/null | head -n 3)"
  if [ -n "$YENI_FW$YENI_PKT" ]; then
    uyari "Kart açıldıktan sonra Edge AI firmware/paketi kurulmuş ya da değişmiş:"
    echo "$YENI_FW$YENI_PKT" | sed '/^$/d; s/^/      /'
    IPC_SORUNU=1
  fi
fi

RPMSG_SAYI=0
if [ -d /sys/bus/rpmsg/devices ]; then
  RPMSG_SAYI="$(cat /sys/bus/rpmsg/devices/*/name 2>/dev/null | grep -c rpmsg_chrdev)"
fi
if [ "$RPMSG_SAYI" -gt 0 ]; then
  tamam "çekirdekler arası haberleşme kanalları var ($RPMSG_SAYI rpmsg_chrdev)"
else
  uyari "rpmsg_chrdev kanalı bulunamadı (cat /sys/bus/rpmsg/devices/*/name boş)."
  IPC_SORUNU=1
fi

for r in /sys/class/remoteproc/remoteproc*; do
  [ -e "$r/name" ] || continue
  AD="$(cat "$r/name" 2>/dev/null)"; DURUM="$(cat "$r/state" 2>/dev/null)"
  case "$AD" in
    *c7*|*C7*|*dsp*)
      case "$DURUM" in
        running|attached) tamam "$AD: $DURUM" ;;
        offline|crashed|suspended) uyari "$AD: $DURUM (running olmalı)"; IPC_SORUNU=1 ;;
        *) uyari "$AD: ${DURUM:-bilinmiyor}" ;;
      esac ;;
  esac
done

if [ "$IPC_SORUNU" = 1 ]; then
  yeniden_baslat_mesaji
  if [ "$ZORLA" = 1 ]; then
    uyari "--zorla verildi; yine de devam ediliyor."
  else
    dur "Önce kartı yeniden başlatın. (Emin değilseniz yine de denemek için: --zorla)"
  fi
else
  tamam "hızlandırıcı hazır görünüyor"
fi

# ===================================================================
adim "İnternet ve DNS (yalnızca güncelleme ve sürücü kurulumu için)"
# ===================================================================
INTERNET=0
if getent hosts github.com >/dev/null 2>&1; then
  INTERNET=1; tamam "github.com çözülüyor"
elif timeout 5 ping -c 1 -W 3 8.8.8.8 >/dev/null 2>&1; then
  uyari "İnternet var ama DNS çalışmıyor (Could not resolve host). 8.8.8.8 DNS'i ekleniyor."
  cp -L /etc/resolv.conf /etc/resolv.conf.gemvision-yedek 2>/dev/null
  echo "nameserver 8.8.8.8" > /etc/resolv.conf
  if getent hosts github.com >/dev/null 2>&1; then
    INTERNET=1; tamam "DNS düzeldi (eski dosya: /etc/resolv.conf.gemvision-yedek)"
  else
    uyari "DNS hâlâ çalışmıyor; internetsiz devam ediliyor."
  fi
else
  uyari "İnternet yok; güncelleme atlanacak. Demo internetsiz de çalışır."
fi

# ===================================================================
adim "Repoyu güncelle (git pull)"
# ===================================================================
if [ "$GUNCELLE" = 0 ]; then
  bilgi "--guncelleme-yok verildi; atlandı."
elif [ "$INTERNET" = 0 ]; then
  bilgi "İnternet yok; atlandı. Karttaki mevcut kodla devam ediliyor."
elif [ ! -d "$REPO_KOKU/.git" ]; then
  uyari "$REPO_KOKU bir git deposu değil; atlandı."
else
  SAHIP="$(stat -c %U "$REPO_KOKU")"
  bilgi "git pull (en fazla 90 sn; yavaş internette uzun sürebilir)..."
  if [ "$SAHIP" != root ] && id "$SAHIP" >/dev/null 2>&1; then
    timeout 90 sudo -u "$SAHIP" git -C "$REPO_KOKU" pull --ff-only
  else
    timeout 90 git -c safe.directory='*' -C "$REPO_KOKU" pull --ff-only
  fi
  if [ $? -eq 0 ]; then tamam "repo güncel"
  else uyari "git pull başarısız (yavaş internet ya da kartta yerel değişiklik). Mevcut kodla devam."; fi
fi

# ===================================================================
adim "USB kamera sürücüsü (uvcvideo)"
# ===================================================================
KAMERA_GEREK=1
[ "$OLCUM" = 1 ] && KAMERA_GEREK=0
if [ -n "$KAYNAK" ] && { [ -f "$KAYNAK" ] || [ -d "$KAYNAK" ]; }; then KAMERA_GEREK=0; fi

if [ "$KAMERA_GEREK" = 0 ]; then
  bilgi "Kamera gerekmiyor (ölçüm ya da video dosyası); atlandı."
elif lsmod | grep -q '^uvcvideo'; then
  tamam "uvcvideo zaten yüklü"
else
  if ! modinfo uvcvideo >/dev/null 2>&1; then
    PAKET="kernel-module-uvcvideo-$(uname -r)"
    uyari "Minimal imajda USB kamera sürücüsü yok. $PAKET kuruluyor (küçük paket)..."
    if [ "$INTERNET" = 0 ]; then
      dur "Sürücüyü kurmak için internet gerekiyor. Wi-Fi'ye bağlanıp betiği tekrar çalıştırın."
    fi
    export DEBIAN_FRONTEND=noninteractive
    if ! apt-get install -y --no-install-recommends "$PAKET"; then
      uyari "Paket bulunamadı; paket listesi yenileniyor (apt-get update, yavaş internette birkaç dakika)..."
      apt-get update && apt-get install -y --no-install-recommends "$PAKET" \
        || dur "$PAKET kurulamadı. Elle deneyin: apt-get install $PAKET"
    fi
  fi
  modprobe uvcvideo || dur "modprobe uvcvideo başarısız oldu."
  sleep 2   # kameranın /dev/video* olarak görünmesi için
  tamam "uvcvideo yüklendi"
fi

# ===================================================================
adim "Kamerayı bul"
# ===================================================================
# /dev/video0 ve video1 kartın video kodlayıcısına (wave5) aittir; USB kamera genelde video2 olur
# ama numara değişebilir. Bu yüzden uvcvideo sürücüsüne bağlı ilk görüntü düğümü aranır.
kamera_bul() {
  local d ad surucu indeks yedek=""
  for d in /sys/class/video4linux/video*; do
    [ -e "$d" ] || continue
    surucu="$(basename "$(readlink -f "$d/device/driver" 2>/dev/null)")"
    [ "$surucu" = uvcvideo ] || continue
    indeks="$(cat "$d/index" 2>/dev/null || echo 0)"
    [ "$indeks" = 0 ] || continue          # 1 = meta veri düğümü, görüntü vermez
    ad="$(cat "$d/name" 2>/dev/null)"
    if echo "$ad" | grep -qi 'c270'; then echo "/dev/$(basename "$d")"; return 0; fi
    [ -z "$yedek" ] && yedek="/dev/$(basename "$d")"
  done
  [ -n "$yedek" ] && { echo "$yedek"; return 0; }
  return 1
}

if [ "$OLCUM" = 1 ]; then
  bilgi "Ölçüm modunda kamera gerekmez; atlandı."
elif [ -n "$KAYNAK" ]; then
  [ -e "$KAYNAK" ] || dur "Verilen kaynak yok: $KAYNAK"
  tamam "elle verilen kaynak: $KAYNAK"
else
  KAYNAK="$(kamera_bul)"
  if [ -z "$KAYNAK" ]; then
    command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices 2>/dev/null | sed 's/^/      /'
    dur "USB kamera bulunamadı. Kamerayı çıkarıp başka USB girişine takın, 5 sn bekleyip betiği
         tekrar çalıştırın. Kamerasız denemek için: --kaynak <video dosyası>"
  fi
  tamam "kamera: $KAYNAK ($(cat "/sys/class/video4linux/$(basename "$KAYNAK")/name" 2>/dev/null))"
fi

# ===================================================================
adim "Başlat"
# ===================================================================
if [ "$SADECE_KONTROL" = 1 ]; then
  tamam "Bütün kontroller geçti (--kontrol verildiği için demo başlatılmadı)."
  exit 0
fi

if [ "$OLCUM" = 1 ]; then
  bilgi "Resmi ölçüm: python3 olcum/calistir.py --takim $TAKIM_ADI  (birkaç dakika sürer)"
  cd "$REPO_KOKU" || dur "$REPO_KOKU açılamadı"
  python3 olcum/calistir.py --takim "$TAKIM_ADI"
  RC=$?
  echo
  if [ $RC -eq 0 ]; then
    tamam "Ölçüm bitti. Sonuçlar: $REPO_KOKU/sonuclar/ altındaki en yeni klasör (sonuc.json)."
  else
    uyari "Ölçüm hata ile bitti (kod $RC). Ayrıntı: $REPO_KOKU/sonuclar/ altındaki loglar."
  fi
  exit $RC
fi

# Eski bir canli.py çalışıyorsa port dolu olur; düzgün kapat (kill -9 değil, model işi bitsin).
if pgrep -f 'src/canli.py' >/dev/null 2>&1; then
  uyari "Önceden çalışan canli.py var; düzgünce kapatılıyor..."
  pkill -INT -f 'src/canli.py'
  for _ in $(seq 1 15); do pgrep -f 'src/canli.py' >/dev/null || break; sleep 1; done
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
LOG="/tmp/gemvision_canli.log"
echo
echo "  ${Y}${B}==============================================================${N}"
echo "  ${B}Dizüstü bilgisayarda Chrome'u açın ve şu adrese gidin:${N}"
echo
echo "        ${B}${Y}http://${IP:-<kartın-ip-adresi>}:$PORT${N}"
echo
echo "  Bilgisayar kartla AYNI Wi-Fi'ye bağlı olmalı."
echo "  Model ısınırken birkaç saniye siyah ekran normaldir."
echo "  Durdurmak için bu pencerede Ctrl+C (bir kez basın, kapanmasını bekleyin)."
echo "  ${Y}${B}==============================================================${N}"
echo

cd "$TAKIM_DIZINI" || dur "$TAKIM_DIZINI açılamadı"
# Ctrl+C python'a gider; betik de kapanmayıp sonucu yorumlayabilsin diye boş bir işleyici kurulur
# (boş işleyici, alt sürece "yok say" olarak geçmez).
trap ':' INT
python3 src/canli.py --kaynak "$KAYNAK" --web "$PORT" ${EKSTRA[@]+"${EKSTRA[@]}"} 2>&1 | tee -i "$LOG"
RC=${PIPESTATUS[0]}
trap - INT

echo
if grep -qE 'Unable to create TX channels|TIVX_CMD_NODE_CREATE|IPC: ERROR' "$LOG"; then
  yeniden_baslat_mesaji
elif grep -q 'Address already in use' "$LOG"; then
  uyari "Port $PORT dolu. Başka port deneyin: sudo bash $0 --port 8081"
elif grep -q 'kaynak açılamadı\|kaynak bulunamadı' "$LOG"; then
  uyari "Kamera açılamadı. Kamerayı çıkarıp takın ve betiği tekrar çalıştırın."
elif [ "$RC" -eq 0 ] || [ "$RC" -eq 130 ]; then
  tamam "Demo kapandı. Kayıt ve özet: $TAKIM_DIZINI/canli_cikti/ (canli.mp4, ozet.json)"
else
  uyari "canli.py hata ile bitti (kod $RC). Tam çıktı: $LOG"
fi
exit "$RC"
