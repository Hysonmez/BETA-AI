#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cc -std=gnu11 -O2 -I surucu src/oku.c surucu/icm20948.c -lm -o oku
