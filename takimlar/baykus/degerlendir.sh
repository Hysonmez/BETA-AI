#!/usr/bin/env bash
# Değerlendirme betiği (jüri: olcum/calistir.py). İnternetsiz çalışır. Python gerekmez.
#
# Üç kademe, sırayla; ilk geçerli sonuç kazanır:
#   1) Ada/SPARK + TIDL hızlandırıcı   bin/drone_ada --artifacts model/artifacts — asıl yol (YOLOX-s-lite,
#      niceleme farkında eğitim, 8 bit) + model/siniflayici (kuş/arka plan süzgeci), değerlendirmede ~31–32 kare/sn (sınıflandırıcıyla);
#      matematik çekirdeği SPARK ile kanıtlı (taşma, sınır aşımı, sıfıra bölme yok)
#   2) Rust + TIDL hızlandırıcı        bin/drone --artifacts model/artifacts     — Ada programı çalışmazsa
#   3) Rust + ana işlemci (tract)      bin/drone --model model/yedek_cpu.onnx    — hızlandırıcı hiç çalışmazsa.
#      Ana işlemcide s-lite süre sınırına sığmaz; bu kademe küçük yedek modeli (YOLOX-nano-lite, kartta
#      ~0,6 kare/sn: 500 kare ≈ 15 dk) kullanır. Dosya yoksa model/model.onnx.
# Kademe 1 süre aşımıyla ya da bekçiyle (124/137) biterse hızlandırıcı takılı kalmış olabilir: kademe 2
# atlanır, doğrudan işlemci yoluna (3) geçilir. Sıra değiştirilecekse yalnız aşağıdaki kademe çağrıları.
#
# Her kademe süre sınırlı (timeout, sınırda SIGTERM, 10 sn sonra SIGKILL). Başarı çıkış koduna göre değil,
# geçerli bir sonuç dosyası yazılıp yazılmadığına göre ölçülür (denetim: bin/drone sonuc-dogrula, jürinin
# sonucu_dogrula kurallarıyla aynı). Hangi kademenin çalıştığı sonuc.json → ek_metrikler.kademe (1/2/3);
# her kademenin günlüğü CIKTI_DIZINI/gunluk_kademe<N>.txt dosyasındadır.
#
# Video ölçümü jüri değerlendirmesinde KAPALI (06.12.2026): kademe 1 "--video yok" ile çalışır; sonuç yalnız
# test setinin tek kare ölçümüdür. (drone_ada'nın --video seçeneği geliştirme aracı olarak durur.)
#
# Ortam: TAKIM_DIZINI, TEST_SETI, CIKTI_DIZINI (jüri tanımlar). Elle denemek için tanımlanmamışlarsa
# betiğin klasörü, ./test-seti ve ./cikti kullanılır.
# set -e BİLEREK yok: bir kademenin hatası betiği durdurmamalı.

cd "${TAKIM_DIZINI:-$(dirname "$0")}" || exit 1
TEST_SETI="${TEST_SETI:-$PWD/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$PWD/cikti}"
mkdir -p "$CIKTI_DIZINI"
SONUC="$CIKTI_DIZINI/sonuc.json"
rm -f "$SONUC"

# Jürinin sınırı 1800 sn; 60 sn pay bırak. Kademe sınırları (sn), toplam bütçeyi aşmayacak biçimde kısaltılır.
BUTCE="${DRONE_SURE_BUTCESI:-1740}"
SURE_1="${DRONE_SURE_1:-600}"
SURE_2="${DRONE_SURE_2:-600}"
SURE_3="${DRONE_SURE_3:-1740}"
BASLA=$SECONDS

BIN="${DRONE_BIN:-bin/drone}"
ADA="${DRONE_ADA:-bin/drone_ada}"
ONNX="${DRONE_ONNX:-model/yedek_cpu.onnx}"
[[ -f "$ONNX" ]] || ONNX=model/model.onnx
ARTIFACTS="${DRONE_ARTIFACTS:-model/artifacts}"
# İkinci aşama kuş/arka plan sınıflandırıcısı (kademe 1–2, C7x): klasör yoksa ya da DRONE_IKINCI=yok ise kullanılmaz.
IKINCI="${DRONE_IKINCI:-model/siniflayici}"
IKINCI_ARG=()
[[ "$IKINCI" != yok && -d "$IKINCI" ]] && IKINCI_ARG=(--ikinci "$IKINCI")

gunluk() { echo "[degerlendir $(date '+%H:%M:%S')] $*" >&2; }

# kademe <no> <süre sınırı> <komut...>  (komutun sonuna --sonuc <geçici dosya> eklenir)
kademe() {
  local no=$1 sinir=$2; shift 2
  local kalan=$(( BUTCE - (SECONDS - BASLA) ))
  (( sinir > kalan )) && sinir=$kalan
  if (( sinir < 30 )); then
    gunluk "kademe $no atlandı: süre kalmadı"
    return 200
  fi
  local gecici="$CIKTI_DIZINI/sonuc_kademe$no.json"
  rm -f "$gecici"
  gunluk "kademe $no başlıyor (sınır $sinir sn): $*"
  timeout --foreground -k 10 "$sinir" "$@" --sonuc "$gecici" > "$CIKTI_DIZINI/gunluk_kademe$no.txt" 2>&1
  local kod=$?
  gunluk "kademe $no bitti: çıkış kodu $kod, $(( SECONDS - BASLA )) sn geçti"
  if [[ -s "$gecici" ]] && dogrula "$gecici" "$no" >> "$CIKTI_DIZINI/gunluk_kademe$no.txt" 2>&1; then
    mv "$gecici" "$SONUC"
    gunluk "kademe $no geçerli sonuç yazdı → $SONUC"
    return 0
  fi
  tail -n 5 "$CIKTI_DIZINI/gunluk_kademe$no.txt" >&2
  return $kod
}

# Sonuç denetimi: iki program da jürinin kurallarını uygular; Rust varsa o, yoksa Ada.
dogrula() {
  if [[ -x "$BIN" ]]; then "$BIN" sonuc-dogrula --dosya "$1" --kademe "$2"
  elif [[ -x "$ADA" ]]; then "$ADA" sonuc-dogrula --dosya "$1" --kademe "$2"
  else return 1; fi
}

if [[ ! -x "$BIN" && ! -x "$ADA" ]]; then
  gunluk "HATA: ne $ADA ne $BIN çalıştırılabilir"
  exit 1
fi

KOD1=0
if [[ -x "$ADA" && -d "$ARTIFACTS" ]]; then
  kademe 1 "$SURE_1" "$ADA" degerlendir --test-seti "$TEST_SETI" --artifacts "$ARTIFACTS" "${IKINCI_ARG[@]}" --video yok --bekci-sn 120 \
    && exit 0
  KOD1=$?
else
  gunluk "kademe 1 atlandı: $ADA ya da $ARTIFACTS yok"
fi

if [[ ! -x "$BIN" ]]; then
  gunluk "HATA: $BIN yok, Rust kademeleri (2, 3) çalışamaz"
  exit 1
fi

# Kademe 1 süre aşımı/bekçiyle bittiyse hızlandırıcı takılı olabilir: TIDL'e tekrar gitme.
if [[ $KOD1 == 124 || $KOD1 == 137 ]]; then
  gunluk "kademe 2 atlandı: kademe 1 takıldı (kod $KOD1), hızlandırıcıya tekrar gidilmiyor"
elif [[ -d "$ARTIFACTS" ]]; then
  kademe 2 "$SURE_2" "$BIN" degerlendir --test-seti "$TEST_SETI" --artifacts "$ARTIFACTS" "${IKINCI_ARG[@]}" --bekci-sn 120 \
    && exit 0
else
  gunluk "kademe 2 atlandı: $ARTIFACTS yok"
fi

# Kademe 3 hızlandırıcıya dokunmaz (yalnız ana işlemci).
if [[ -f "$ONNX" ]]; then
  kademe 3 "$SURE_3" "$BIN" degerlendir --test-seti "$TEST_SETI" --model "$ONNX" --bekci-sn 120 \
    && exit 0
else
  gunluk "kademe 3 atlandı: $ONNX yok"
fi

gunluk "HİÇBİR KADEME geçerli sonuç üretemedi; günlükler: $CIKTI_DIZINI/gunluk_kademe*.txt"
exit 1
