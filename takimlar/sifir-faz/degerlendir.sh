#!/bin/sh
# test-seti/ -> sonuc.json
set -e
cd "$(dirname "$0")"
python3 degerlendir.py "$@"
