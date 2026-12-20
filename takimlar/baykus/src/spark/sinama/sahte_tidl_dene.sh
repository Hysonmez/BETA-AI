#!/bin/bash
# Mac'te kartsız uçtan uca deneme: sahte libvx_tidl_rt (sahte_tidl.c) gerçek TIDL yerine Rust'ın kayıtlı
# model çıkışlarını (rust/testdata/cikis_*.bin) döndürür ve her çağrıda yapı alanlarını denetler.
# Rust `drone` ve Ada `drone_ada` aynı küçük test setinde koşar; mAP aynı olmalı, sahte TIDL 0 hata demeli.
# Ön koşul: cd rust && cargo build --release -p drone-calistir --features tidl ; cd spark/uygulama && alr build
set -euo pipefail
cd "$(dirname "$0")/../.."
K="$(pwd -P)"
G=$(mktemp -d)
trap 'rm -rf "$G"' EXIT
clang -O2 -dynamiclib -o "$G/libvx_tidl_rt.dylib" spark/sinama/sahte_tidl.c
mkdir -p "$G/kume/goruntuler" "$G/kume/etiketler"
cp rust/testdata/goruntu_*.jpg "$G/kume/goruntuler/"
echo drone > "$G/kume/siniflar.txt"
python3 - "$G" <<'PY'
import json, sys
g = sys.argv[1]
for d in json.load(open('rust/testdata/cozme.json')):
    ad, E, B = d['goruntu'][:-4], d['en'], d['boy']
    with open(f'{g}/kume/etiketler/{ad}.txt', 'w') as f:
        for k in (d['esik_0_3'] or d['esik_0_001_ilk50'][:1]):
            x1, y1, x2, y2 = k['kutu']; x1 += 3; y2 -= 2
            f.write('0 %.6f %.6f %.6f %.6f\n' % ((x1 + x2) / 2 / E, (y1 + y2) / 2 / B, (x2 - x1) / E, (y2 - y1) / B))
        f.write('0 0.1 0.1 0.05 0.05\n')
PY
A=kart-icin/dut_halmstad_neo_antiuav_v1_640_16bit/artifacts
export DRONE_TIDL_LIB="$G/libvx_tidl_rt.dylib" SAHTE_CIKIS="$K/rust/testdata" SAHTE_AG="$K/$A/subgraph_0_tidl_net.bin"
rust/target/release/drone degerlendir --test-seti "$G/kume" --artifacts $A --sonuc "$G/rust.json" >/dev/null 2>"$G/rust.log"
spark/uygulama/bin/drone_ada degerlendir --test-seti "$G/kume" --artifacts $A --sonuc "$G/ada.json" >/dev/null 2>"$G/ada.log"
grep -h "SAHTE" "$G/rust.log" "$G/ada.log"
R=$(python3 -c "import json;print(json.load(open('$G/rust.json'))['metrik_degeri'])")
D=$(python3 -c "import json;print(json.load(open('$G/ada.json'))['metrik_degeri'])")
echo "mAP Rust $R / Ada $D"
if grep -q "SAHTE HATA" "$G/rust.log" "$G/ada.log" || [ "$R" != "$D" ]; then echo "BAŞARISIZ"; exit 1; fi
echo "tamam: aynı mAP, sahte TIDL yapı denetimlerinde hata yok"
