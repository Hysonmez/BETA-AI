#!/usr/bin/env bash
# Salt okunur durum kaydi. IPC mesaji gondermez, remoteproc durumunu degistirmez, sureci sonlandirmaz.
# root: bash 00_pasif_durum.sh <cikti_klasoru>
# O1_RPROC ve O1_DMESG yalniz kart disi testte degistirilir.
set -u
O=${1:?cikti klasoru}
# Cekirdek is parcaciklari ([kworker] gibi) ve disk G/C'si anlik D durumuna girebilir.
# Yalniz 2 s arayla iki ornekte de D olan kullanici surecleri sayilir.
d_pid() { ps -eo pid=,stat=,args= | awk '$2 ~ /^D/ && $3 !~ /^\[/ {print $1}' | sort; }
D1=$(d_pid)
sleep 2
D2=$(d_pid)
D_KALICI=$(comm -12 <(echo "$D1") <(echo "$D2") | grep -c .)
RP=${O1_RPROC:-/sys/class/remoteproc}
DM=${O1_DMESG:-dmesg}
mkdir -p "$O"
$DM > "$O/dmesg.txt" 2>&1
{
  echo "tarih=$(date -Iseconds)"
  echo "host=$(hostname)"
  echo "kernel=$(uname -r)"
  echo "uptime_s=$(cut -d' ' -f1 /proc/uptime)"
  echo "boot_id=$(cat /proc/sys/kernel/random/boot_id)"
  for r in "$RP"/remoteproc*; do
    [ -d "$r" ] || continue
    echo "rproc $(basename "$r") $(cat "$r/name") $(cat "$r/firmware") $(cat "$r/state")"
  done
  echo "mailbox_hata=$(grep -c 'failed to send mailbox message' "$O/dmesg.txt")"
  echo "rpmsg_timeout=$(grep -c 'timeout waiting for a tx buffer' "$O/dmesg.txt")"
  echo "rproc_stop_hata=$(grep -c "can't stop rproc" "$O/dmesg.txt")"
  echo "d_durumu=$D_KALICI"
  echo "d_ornek_1=$(echo $D1) d_ornek_2=$(echo $D2)"
  echo "--- D durumundaki surecler"
  ps -eo pid,stat,etimes,wchan:32,args | awk 'NR==1 || $2 ~ /^D/'
  echo "--- paketler"
  dpkg-query -W arm-tidl-j722s t3-edgeai-firmware t3-gem-o1-edgeai t3-onnxruntime 2>&1
  echo "--- firmware sha256"
  for f in /lib/firmware/j722s-c71_0-fw /lib/firmware/j722s-c71_1-fw /lib/firmware/j722s-main-r5f0_0-fw; do
    [ -e "$f" ] && sha256sum "$(readlink -f "$f")"
  done
  echo "--- tidl kutuphaneleri"
  ldconfig -p | grep -E 'libvx_tidl_rt|libtidl_onnxrt_EP|libtidl_tfl|libonnxruntime' | awk '{print $NF}' | sort -u | xargs -r sha256sum
  echo "--- bellek"
  grep -E 'MemTotal|MemAvailable|CmaTotal|CmaFree' /proc/meminfo
} > "$O/durum.txt" 2>&1
for r in /sys/kernel/debug/remoteproc/remoteproc*; do
  [ -r "$r/trace0" ] && cat "$r/trace0" > "$O/trace_$(basename "$r").txt" 2>&1
done
grep -E '^(uptime_s|boot_id|mailbox_hata|rpmsg_timeout|rproc_stop_hata|d_durumu|rproc )' "$O/durum.txt"
