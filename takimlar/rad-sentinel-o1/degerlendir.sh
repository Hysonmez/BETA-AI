#!/usr/bin/env bash
set -euo pipefail

# Yollar göreliyse çağıranın dizinine göre tamamla. Boşlukları koru.
for ad in TAKIM_DIZINI TEST_SETI CIKTI_DIZINI; do
    if [[ -z ${!ad:-} || ${!ad} =~ ^[[:space:]]+$ ]]; then
        printf 'RAD-SENTINEL O1: %s gerekli.\n' "$ad" >&2
        exit 2
    fi
    case "${!ad}" in
        /*|[A-Za-z]:[\\/]*) ;;
        *) printf -v "$ad" '%s/%s' "$PWD" "${!ad}" ;;
    esac
done

if [[ ! -d "$TAKIM_DIZINI" || ! -d "$TEST_SETI" || ! -r "$TEST_SETI" ||
      ( -e "$CIKTI_DIZINI" && ! -d "$CIKTI_DIZINI" ) ]]; then
    printf 'RAD-SENTINEL O1: Çalışma, test veya çıktı yolu geçersiz.\n' >&2
    exit 2
fi
if [[ ! "$TAKIM_DIZINI/degerlendir.sh" -ef "${BASH_SOURCE[0]}" ]]; then
    printf 'RAD-SENTINEL O1: Betik ve TAKIM_DIZINI aynı çalışma kopyasına ait olmalı.\n' >&2
    exit 1
fi

cd -- "$TAKIM_DIZINI"
export TAKIM_DIZINI="$PWD"
# Resmî çalıştırıcı takım sanal ortamını hazırlar. Git Bash için Scripts yolu da desteklenir.
if [[ -n ${VIRTUAL_ENV:-} ]]; then
    python_bin="$VIRTUAL_ENV/bin/python"
    if [[ ! -x "$python_bin" && -x "$VIRTUAL_ENV/Scripts/python.exe" ]]; then
        python_bin="$VIRTUAL_ENV/Scripts/python.exe"
    fi
elif command -v python3 >/dev/null 2>&1; then
    python_bin=python3
else
    python_bin=python
fi
exec "$python_bin" -B -m evaluation "$TEST_SETI" "$CIKTI_DIZINI"
