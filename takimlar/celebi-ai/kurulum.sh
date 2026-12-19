#!/usr/bin/env bash
# Kurulum adımları (requirements.txt ve apt.txt dışındakiler). olcum/calistir.py bu dosyayı takım klasöründe, root
# olarak, degerlendir.sh'tan önce çalıştırır; elle de çalıştırılabilir: sudo bash takimlar/celebi-ai/kurulum.sh
#
# A) Model denetimi (başarısızsa kurulum durur)
#    Model kartta derlenmez: TI edgeai-tidl-tools 11_00_06_00'da TIDL derlemesi yalnızca x86 bilgisayarda yapılır
#    (destek tablosu: "Model Compilation: X86_PC ✔, TI SOC ✘"). Derlenmiş INT8 dosyaları model/artifacts/ altında
#    hazır gelir; AM67A ve SDK 11.0'a özeldir. Burada denetlenir:
#      1. model dosyaları bozulmamış mı (SHA256)
#      2. kart referans ortamda mı (AM67A + t3-gem-o1-edgeai 11.0, /opt/t3-edgeai-env)
#      3. model C7x'te yükleniyor ve test görüntüsünde QR buluyor mu (tek çıkarım, src/tidl_deneme.py;
#         C7x yanıt vermezse süre sınırıyla açık hata verir)
#    Başka bir SDK sürümünde dosyalar PC'de training/tidl_derle.py ile yeniden derlenir (training/README.md).
#
# B) Kamera kurulumu: Raspberry Pi HQ Camera (IMX477), CSI0 (yalnız canlı uygulama src/qr_cam.py için)
#    Referans imajda IMX477 sürücüsü ve ISP ayarları yoktur; kart bu kamerayı tanımaz. Kartımızda çalışan dosyaların
#    aynısı src/kamera/ altındadır ve buradan kurulur (4-7 internet gerektirmez):
#      4. IMX477 çekirdek sürücüsü -> /lib/modules/6.12.24-ti/updates/ + depmod
#      5. camera-isp-sdk paketi: camera-isp-sdk aracı, IMX477 sensör tanımı, ISP ayarları (/opt/imaging/imx477),
#         CSI0/CSI1 overlay'leri
#      6. IMX477 sensör tanımını okuyabilen tiovxisp GStreamer eklentisi (özgün eklenti yedeklenir). camera-isp-sdk
#         eklentiyi kartta t3-edgeai-dev ile derler; referans ortamda t3-edgeai-dev yoktur ve kurulamaz
#         (t3-gem-o1-edgeai 11.0-3 onunla çakışır, onun yerini alır). Bu yüzden kartımızda derlenmiş hali kurulur;
#         bağlandığı kütüphanelerin hepsi t3-gem-o1-edgeai'nin bağımlılıklarındandır.
#      7. /boot/uEnv.txt'e edgeai-apps ve csi0-imx477 overlay'leri (önce yedek alınır)
#      8. QR okuyucu zbar, sabit sürümle apt-get ile (internet gerekir; calistir.py kurulumu internet açıkken yapar).
#         apt.txt'de değildir: calistir.py `--apt-kur` olmadan apt.txt'deki eksik paketi kurmaz, kurulumu durdurur.
#    Her adım yapılmışsa atlanır. Kart yeniden BAŞLATILMAZ; overlay yeni eklendiyse kamera bir sonraki açılışta
#    görünür. Değerlendirme (degerlendir.sh) kamera kullanmaz: bu bölümdeki bir hata yalnızca UYARI verir,
#    kurulumu durdurmaz.
set -euo pipefail
cd "$(dirname "$0")"

hata() { echo "HATA: $*" >&2; exit 1; }

# Deneme çıkarımının süre sınırı. Normalde birkaç saniyede biter; C7x'lerden birinin yazılımı açılışta hazır
# olmazsa ("IPC: ERROR: Unable to create TX channels for CPU [c7x_2]") TIDL sonsuza kadar bekler.
DENEME_SURESI=120
ZBAR_PAKETLERI="python3-pyzbar=0.1.8-3.1 libzbar0=0.23.92-4build2"

c7x_yanit_yok() {
    local eksik="" c
    for c in /sys/bus/rpmsg/devices/virtio*.rpmsg_ctrl.*; do
        [ -e "$c" ] || continue
        c=$(basename "$c"); c=${c%%.*}
        ls -d /sys/bus/rpmsg/devices/"$c".rpmsg_chrdev.* >/dev/null 2>&1 || eksik="$eksik $c"
    done
    [ -n "$eksik" ] && echo "  rpmsg uç noktası açılmamış uzak çekirdek:$eksik" >&2
    hata "deneme çıkarımı ${DENEME_SURESI} sn'de bitmedi: C7x yanıt vermiyor (uzak çekirdek yazılımı açılışta" \
         "hazır olmamış olabilir). Kartı yeniden başlatın, 2 dk bekleyip tekrar deneyin."
}

echo "[1/8] model dosyaları (SHA256)"
sha256sum -c --quiet <<'EOF' || hata "model/ dosyaları değişmiş ya da eksik"
5520584832bb5a6ed180225b7a5edfa28ddf41a941d79bf4bfdab76ec3e29cb7  model/model.onnx
cdf39806d5e92f6e03aebe60f0c028d28c85df3ffaadf643bc30badb79a6f9ca  model/model.prototxt
04aae0c226064aba93e248300802c1c3d8548d577fbaf8e33941886c9748b016  model/artifacts/allowedNode.txt
9c78bedf49cad21d1191036370b144365161b6939d25a19e7ffd8c8ca19a8745  model/artifacts/onnxrtMetaData.txt
f342b26224bad2576fd3315dde43e388a3fa1b60f7ae355c6a1e85dab7285d70  model/artifacts/subgraph_0_tidl_io_1.bin
2b40b1a409a0feb20b51cb8db8ef141c21a76bd62decfe961bf64e9ec6b229b0  model/artifacts/subgraph_0_tidl_net.bin
EOF

echo "[2/8] referans ortam"
grep -q "am67a" /proc/device-tree/compatible 2>/dev/null \
    || hata "kart AM67A değil; model/artifacts/ AM67A (T3 Gemstone O1) için derlendi"
EDGEAI_SURUM=$(dpkg-query -W -f='${Version}' t3-gem-o1-edgeai 2>/dev/null || true)
case "$EDGEAI_SURUM" in
    11.0*) echo "  t3-gem-o1-edgeai $EDGEAI_SURUM" ;;
    "") hata "t3-gem-o1-edgeai kurulu değil (referans ortam: t3-gem-o1-edgeai 11.0)" ;;
    *) hata "t3-gem-o1-edgeai $EDGEAI_SURUM: model/artifacts/ SDK 11.0 (TIDL 11_00_06_00) için derlendi;" \
            "PC'de training/tidl_derle.py ile bu sürüme göre yeniden derleyin" ;;
esac
[ -f /opt/t3-edgeai-env ] || hata "/opt/t3-edgeai-env yok (t3-gem-o1-edgeai kurulumu eksik)"
# calistir.py ortamı zaten yükler; betik elle çalıştırıldığında da aynı ortam olsun
set +u; source /opt/t3-edgeai-env; set -u

echo "[3/8] C7x'te deneme çıkarımı (en çok ${DENEME_SURESI} sn)"
rc=0
timeout -k 10 "$DENEME_SURESI" python3 src/tidl_deneme.py --test-seti test-seti --qr-bulmali || rc=$?
case $rc in
    0) ;;
    124|137) c7x_yanit_yok ;;
    *) hata "model C7x'te çalışmadı (k3-am67a-t3-gem-o1-edgeai-apps.dtbo overlay'i /boot/uEnv.txt'te mi?" \
            "açılıştan sonra 2 dk geçti mi?)" ;;
esac
echo "model denetimi tamam"

# ------------------------------------------------------------------ B) kamera
KERNEL=6.12.24-ti
KAMERA=src/kamera
GST=/usr/local/lib/aarch64-linux-gnu
UENV=/boot/uEnv.txt
OVERLAYS="k3-am67a-t3-gem-o1-edgeai-apps.dtbo k3-am67a-t3-gem-o1-csi0-imx477.dtbo"
STAMP=$(date +%Y%m%d-%H%M%S)
YENIDEN_BASLAT=0
UYARI=0
uyari() { echo "UYARI: $*" >&2; UYARI=1; }

# root ve dosya bütünlüğü yoksa kamera bölümü hiç başlamaz
kamera_hazirlik() {
    [ "$(id -u)" -eq 0 ] || { uyari "kamera kurulumu root ister: sudo bash $0"; return 1; }
    [ "$(uname -r)" = "$KERNEL" ] || { uyari "çekirdek $(uname -r); $KAMERA/imx477.ko $KERNEL için derlendi"; return 1; }
    sha256sum -c --quiet <<EOS || { uyari "$KAMERA/ dosyaları bozuk"; return 1; }
b7d5ddf1ee269fea82140bfac99767bd90954e7557871bd8ef3c0a499d4d641f  $KAMERA/camera-isp-sdk-0.1.0-t3-gem-o1.tar.gz
9aa5793a43f9d9799efa8b10f1be559bf74d2e2e5be05812936e7cec754687a2  $KAMERA/imx477.ko
baac9209ad86cb856da6a37c0786dedbbc75ca9f0cd366efd3c3a4eb6d330cda  $KAMERA/libgsttiovx.so
a5bfa2172472fb53fa12eefe48fc42afc213715b0bc265b781d112d9cd185836  $KAMERA/libgsttiovx-1.0.so.1.0
89cbc2639fd71ae45cdb964924daa13fe6bec26e80cdd4eb45ea14c832f4fb38  $KAMERA/libgsttiovx.so.camera-isp-sdk-sha256
EOS
}

surucu() {
    echo "[4/8] IMX477 sürücüsü"
    local dest=/lib/modules/$KERNEL/updates/imx477.ko
    if [ -f "$dest" ] && cmp -s "$KAMERA/imx477.ko" "$dest"; then echo "  kurulu"; return; fi
    if [ -f "$dest" ]; then cp -p "$dest" "$dest.yedek-$STAMP"; fi
    mkdir -p "$(dirname "$dest")" && install -m 644 "$KAMERA/imx477.ko" "$dest" && depmod -a "$KERNEL" || return 1
    echo "  kuruldu: $dest"; YENIDEN_BASLAT=1
}

paket() {
    echo "[5/8] camera-isp-sdk paketi"
    local pkg=$KAMERA/camera-isp-sdk-0.1.0-t3-gem-o1.tar.gz farkli f
    farkli=$(tar -tzf "$pkg" | grep -v '/$' | while read -r f; do
        { [ -f "/$f" ] && cmp -s <(tar -xzf "$pkg" -O "$f") "/$f"; } || echo "$f"; done)
    if [ -z "$farkli" ]; then echo "  kurulu"; return; fi
    if [ -d /opt/imaging/imx477 ] && grep -q "^opt/imaging/imx477/" <<<"$farkli"; then
        cp -a /opt/imaging/imx477 "/opt/imaging/imx477.yedek-$STAMP"
        echo "  farklı ISP ayarları yedeklendi: /opt/imaging/imx477.yedek-$STAMP"
    fi
    tar -C / -xzf "$pkg" --no-same-owner || return 1
    echo "  açıldı: $(wc -l <<<"$farkli") dosya"
}

eklenti() {
    echo "[6/8] tiovxisp eklentisi"
    local plugin=$GST/gstreamer-1.0/libgsttiovx.so lib=$GST/libgsttiovx-1.0.so.1.0
    [ -f "$plugin" ] || { uyari "$plugin yok (edgeai-gst-plugins kurulu değil)"; return 1; }
    if cmp -s "$KAMERA/libgsttiovx.so" "$plugin" && cmp -s "$KAMERA/libgsttiovx-1.0.so.1.0" "$lib"; then
        echo "  kurulu"; return
    fi
    # camera-isp-sdk'nın build.sh'ı ile aynı yedek adı: `build.sh --restore` özgün eklentiyi geri koyar
    [ -f "$plugin.camera-isp-sdk-orig" ] || cp -a "$plugin" "$plugin.camera-isp-sdk-orig"
    [ -f "$lib" ] && [ ! -f "$lib.camera-isp-sdk-orig" ] && cp -a "$lib" "$lib.camera-isp-sdk-orig"
    install -m 755 "$KAMERA/libgsttiovx.so" "$plugin" && install -m 755 "$KAMERA/libgsttiovx-1.0.so.1.0" "$lib" \
        && install -m 644 "$KAMERA/libgsttiovx.so.camera-isp-sdk-sha256" "$plugin.camera-isp-sdk-sha256" \
        && ldconfig || return 1
    echo "  kuruldu (özgün eklenti: $plugin.camera-isp-sdk-orig)"
}

overlay() {
    echo "[7/8] $UENV overlay'leri"
    local satir yeni o
    satir=$(grep "^overlays=" "$UENV" 2>/dev/null) || { uyari "$UENV içinde overlays= satırı yok; elle ekleyin: overlays=$OVERLAYS"; return 1; }
    yeni=$satir
    for o in $OVERLAYS; do
        case " ${yeni#overlays=} " in *" $o "*) ;; *) yeni="$yeni $o" ;; esac
    done
    if [ "$yeni" = "$satir" ]; then echo "  tamam"; return; fi
    grep -q "csi1-imx477" <<<"$satir" && uyari "csi1-imx477 overlay'i de açık; kamera CSI0'dayken onu kaldırın"
    cp -p "$UENV" "$UENV.yedek-$STAMP" && sed -i "s|^overlays=.*|$yeni|" "$UENV" || return 1
    echo "  eklendi (yedek: $UENV.yedek-$STAMP)"; YENIDEN_BASLAT=1
}

if kamera_hazirlik; then
    surucu || uyari "sürücü kurulamadı"
    paket || uyari "camera-isp-sdk paketi açılamadı"
    eklenti || uyari "tiovxisp eklentisi kurulamadı"
    overlay || uyari "overlay eklenemedi"
fi
zbar() {
    echo "[8/8] QR okuyucu zbar (canlı uygulama için; değerlendirme kullanmaz)"
    if python3 -c "import pyzbar.pyzbar" 2>/dev/null; then echo "  kurulu"; return; fi
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $ZBAR_PAKETLERI || return 1
    python3 -c "import pyzbar.pyzbar" || return 1
    echo "  kuruldu"
}
zbar || uyari "zbar kurulamadı (internet gerekir: apt-get install $ZBAR_PAKETLERI); QR içeriği okunmaz"

echo
if [ "$UYARI" -eq 1 ]; then
    echo "kurulum tamam; kamera bölümünde uyarı var (değerlendirmeyi etkilemez)"
elif [ "$YENIDEN_BASLAT" -eq 1 ]; then
    echo "kurulum tamam; canlı kamera uygulaması için kartı bir kez yeniden başlatın"
else
    echo "kurulum tamam; kamera hazır: sudo bash takimlar/celebi-ai/src/baslat.sh"
fi
