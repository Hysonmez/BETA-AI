#!/bin/bash
# Kart (aarch64, Ubuntu 22.04 / glibc 2.35) için drone programını derler ve kart-icin/rust/drone'a koyar.
# Derleyicinin programa gömdüğü dosya yolları (hata iletileri için) kişisel klasör adını içerir;
# --remap-path-prefix bunları nötr yollara çevirir. Sonda programda "/Users/" ya da "/home/" kalmadığı denetlenir.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.rustup/toolchains/stable-aarch64-apple-darwin/bin:$HOME/.cargo/bin:$PATH"
KAYNAK="$(pwd -P)"
# Proje yolunda boşluk var ("T3 Gemstone O1"): RUSTFLAGS boşlukta böler, bu yüzden ayraçlı biçim (0x1f).
A=$'\x1f'
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME/.cargo/registry/src=/cargo${A}--remap-path-prefix=$HOME/.cargo=/cargo${A}--remap-path-prefix=$HOME/.rustup=/rustup${A}--remap-path-prefix=$KAYNAK=/src"
unset RUSTFLAGS
cargo zigbuild --release -p drone-calistir --no-default-features --features tidl,canli,tract \
  --target aarch64-unknown-linux-gnu.2.35
CIKTI=target/aarch64-unknown-linux-gnu/release/drone
if strings "$CIKTI" | grep -q -E "/Users/|/home/"; then
  echo "HATA: programda kişisel yol kaldı:" >&2
  strings "$CIKTI" | grep -E "/Users/|/home/" | head -5 >&2
  exit 1
fi
mkdir -p ../kart-icin/rust
cp "$CIKTI" ../kart-icin/rust/drone
ls -l ../kart-icin/rust/drone
echo "tamam: kişisel yol yok"
