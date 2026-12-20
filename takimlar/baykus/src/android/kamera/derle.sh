#!/bin/bash
# Gemstone Kamera uygulamasını Gradle'sız derler (bağımlılık yok, saf Java).
# Kullanım: bash android/kamera/derle.sh [kur]
set -euo pipefail
cd "$(dirname "$0")"

SDK="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
BT="$SDK/build-tools/36.0.0"
PLAT="$SDK/platforms/android-36/android.jar"
ANAHTAR="${ANAHTAR:-$HOME/.android/debug.keystore}"

rm -rf build
mkdir -p build/siniflar build/dex

"$BT/aapt2" link -o build/ham.apk -I "$PLAT" --manifest AndroidManifest.xml \
    --min-sdk-version 26 --target-sdk-version 34 --version-code 1 --version-name 0.1

javac -nowarn -source 17 -target 17 -cp "$PLAT" -d build/siniflar $(find src -name '*.java')

"$BT/d8" --lib "$PLAT" --min-api 26 --output build/dex $(find build/siniflar -name '*.class')

(cd build/dex && zip -q -j ../ham.apk classes.dex)
"$BT/zipalign" -f 4 build/ham.apk build/hizali.apk
# Android'in herkesçe bilinen deneme anahtarı; yalnız kendi telefonumuza kurmak için.
"$BT/apksigner" sign --ks "$ANAHTAR" --ks-pass pass:android --out build/gemstone-kamera.apk build/hizali.apk

ls -l build/gemstone-kamera.apk
if [ "${1:-}" = "kur" ]; then
    adb install -r build/gemstone-kamera.apk
    adb shell pm grant tr.gemstone.kamera android.permission.CAMERA
fi
