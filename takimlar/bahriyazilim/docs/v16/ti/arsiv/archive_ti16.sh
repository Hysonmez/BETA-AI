#!/bin/sh
# Use only inside the private, dedicated diagnostic tree. No changes outside it.
set -eu
if [ "$#" -lt 1 ]; then
    echo "usage: sh archive_ti16.sh validate|sequence|bench-a|bench-b [team_directory]"
    exit 2
fi
mode=$1
case "$mode" in
    validate|bench-a|bench-b) ;;
    sequence)
        test "$#" -eq 2
        project=$(cd "$2" && pwd -P)
        test -f "$project/training/eval14.py"
        export PYTHONPATH="$project"
        ;;
    *) exit 2 ;;
esac
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${PYTHON:=python3}"
sha256sum -c sha256.txt >/dev/null
out="result-$mode"
mkdir "$out"
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$out/start"
failed=0
run_archive(){
    key=$1
    shift
    log="$out/$key.log"
    if "$PYTHON" -B archive_ti16.py --out "$out/$key" "$@" > "$log" 2>&1; then
        grep -E 'ARCHIVE_OK|Offloaded Nodes' "$log" || :
    else
        echo "FAILED $key"
        tail -10 "$log"
        failed=1
    fi
}
run_steps(){
    key=$1
    shift
    log="$out/$key.log"
    if "$PYTHON" -B sequential_ti16.py --out "$out/$key" "$@" > "$log" 2>&1; then
        grep -E 'REPLAY_OK|Offloaded Nodes' "$log" || :
    else
        echo "FAILED $key"
        tail -10 "$log"
        failed=1
    fi
}
case "$mode" in
    validate)
        for b in 1 16 32 96; do
            run_archive cpu$b --engine cpu --b "$b"
            run_archive x2b$b --engine tidl16 --b "$b"
        done
        run_archive x4b1 --work range4 --engine tidl16 --b 1
        ;;
    sequence)
        run_steps cpu --engine cpu
        run_steps x2 --engine tidl16
        run_steps x4 --engine tidl16 --work range4
        if [ "$failed" = 0 ]; then
            if "$PYTHON" -B sequential_ti16.py --summary --project "$project" --out "$out" > "$out/summary.log" 2>&1; then
                head -1 "$out/summary.log"
            else
                tail -8 "$out/summary.log"
                failed=1
            fi
        fi
        ;;
    bench-a|bench-b)
        if [ "$mode" = bench-a ]; then seq="1 16 32 96"; else seq="96 32 16 1"; fi
        for b in $seq; do
            if [ "$mode" = bench-a ]; then
                run_archive cpu$b --engine cpu --b "$b" --runs 3
                run_archive x2b$b --engine tidl16 --b "$b" --runs 3
            else
                run_archive x2b$b --engine tidl16 --b "$b" --runs 3
                run_archive cpu$b --engine cpu --b "$b" --runs 3
            fi
            if [ "$b" != 1 ]; then
                run_archive threads$b --engine cpu --b "$b" --runs 3 --threads 4
            fi
        done
        ;;
esac
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$out/end"
tar -czf "$out.tgz" "$out"
echo "RESULT $out.tgz"
exit "$failed"
