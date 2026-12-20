#!/bin/sh
# Execute once in the provisioned x86 TI 11.0 compiler environment.
set -eu
cd "$(dirname "$0")"
: "${TIDL_TOOLS_PATH:?TIDL x86 SDK missing}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
run_one(){
    family=$1
    shift
    (
        cd "$family"
        for stage in "$@"; do
            bits="16 8"
            level=1
            if [ "$family" = order ]; then bits=16; fi
            case "$stage" in orig9|extra9|peak9|rev9|mix9|loghalf|quarter|wide|tile|conv) level=9 ;; esac
            python3 -B probe16.py "$stage" cpu cpu
            for b in $bits; do
                timeout -k 5 240 python3 -B compile_ti16.py "$stage" "$b" --accuracy "$level" > "$stage/compile$b.log" 2>&1
                timeout -k 5 240 python3 -B probe16.py "$stage" "tidl$b" emu --host > "$stage/test$b.log" 2>&1
            done
        done
    )
}
run_one identity s1 s2 s3 s4 s5
run_one fix stride4 pack2
run_one range orig9 extra9 extra1
run_one order peak9 mix9 rev9
run_one heads loghalf quarter
run_one width wide tile conv
(
    cd width
    for s in wide tile; do
        mkdir -p "$s/verify"
        for e in cpu tidl16 tidl8; do
            python3 -B verify_ti16.py "$e" "$s" "$s/verify/emu" --host > "$s/verify/$e.log" 2>&1
        done
    done
)
mkdir verify/extra9
cp range/extra9/model.onnx verify/extra9
for e in tidl16 tidl8; do
    mkdir "verify/extra9/$e"
    cp "range/extra9/$e/"*.bin "range/extra9/$e/"*.txt "verify/extra9/$e"
done
cd verify
for e in cpu tidl16 tidl8; do
    python3 -B verify_ti16.py "$e" extra9 emu --host > "$e.log" 2>&1
done
