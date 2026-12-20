#!/bin/bash
# Ada/SPARK sürümünü (drone_ada) kartta derler ve kart-icin/ada/drone_ada'ya geri getirir.
# Mac'te aarch64 Linux'a çapraz Ada derleyicisi yok; bu yüzden derleme kartın kendisinde yapılır.
# Derleyici (GNAT 16.1 + gprbuild 26, alire-project/GNAT-FSF-builds) ilk seferde Mac'teki önbellekten
# karta kopyalanır (~490 MB, kartın internete çıkması gerekmez). Önbellek: ~/.cache/gemstone-kart/
set -euo pipefail
cd "$(dirname "$0")"
KART="${KART:-gemstone@192.168.7.2}"
ONBELLEK="$HOME/.cache/gemstone-kart"
GNAT_ARSIV="gnat-aarch64-linux-16.1.0-1.tar.gz"
GPR_ARSIV="gprbuild-aarch64-linux-26.0.0-1.tar.gz"
GID_KAYNAK="$(ls -d "$HOME"/.local/share/alire/releases/gid_14.0.0_* | head -1)"

echo "== 1/4 derleyici kartta var mı"
if ! ssh "$KART" 'test -x ~/ada-arac/gnat/bin/gcc && test -x ~/ada-arac/gprbuild/bin/gprbuild'; then
  for a in "$GNAT_ARSIV" "$GPR_ARSIV"; do
    test -s "$ONBELLEK/$a" || { echo "HATA: $ONBELLEK/$a yok (önce indirilmeli)" >&2; exit 1; }
  done
  echo "   yok: arşivler karta kopyalanıyor ve açılıyor (bir kez, birkaç dakika)"
  ssh "$KART" 'mkdir -p ~/ada-arac'
  scp -q "$ONBELLEK/$GNAT_ARSIV" "$ONBELLEK/$GPR_ARSIV" "$KART":ada-arac/
  ssh "$KART" "cd ~/ada-arac && rm -rf gnat gprbuild && mkdir gnat gprbuild \
    && tar xzf $GNAT_ARSIV -C gnat --strip-components=1 && tar xzf $GPR_ARSIV -C gprbuild --strip-components=1 \
    && rm -f $GNAT_ARSIV $GPR_ARSIV && gnat/bin/gcc --version | head -1"
fi

echo "== 2/4 kaynaklar karta"
ssh "$KART" 'rm -rf ~/ada-derle && mkdir -p ~/ada-derle/uygulama ~/ada-derle/cekirdek ~/ada-derle/gid'
scp -q uygulama/src/*.ad[sb] "$KART":ada-derle/uygulama/
scp -q src/*.ad[sb] "$KART":ada-derle/cekirdek/
scp -q "$GID_KAYNAK"/gid*.ad[sb] "$KART":ada-derle/gid/
scp -q uygulama/kart.gpr "$KART":ada-derle/

echo "== 3/4 kartta derleme"
ssh "$KART" 'cd ~/ada-derle && PATH=~/ada-arac/gnat/bin:~/ada-arac/gprbuild/bin:$PATH gprbuild -P kart.gpr -j4 -q -p'

echo "== 4/4 program geri"
mkdir -p ../kart-icin/ada
scp -q "$KART":ada-derle/drone_ada ../kart-icin/ada/drone_ada
if strings ../kart-icin/ada/drone_ada | grep -q -E "/Users/|/home/gemstone/ada-derle"; then
  echo "UYARI: programda derleme yolu kaldı:" >&2
  strings ../kart-icin/ada/drone_ada | grep -E "/Users/|/home/gemstone/ada-derle" | head -5 >&2
fi
ssh "$KART" 'ldd ~/ada-derle/drone_ada' | sed 's/^/   /'
ls -l ../kart-icin/ada/drone_ada
echo "tamam"
