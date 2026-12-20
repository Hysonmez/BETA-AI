#!/bin/bash
# 18.12 15:35 PCB3-4 tam parça (ogretmen/ogrenci/ae _tam) kurulum + 16 bit TIDL derleme (11_00_06_00, 16 kalib, Relu deny_list).
# Kopya: ${TIDL_KOK}/kart18/tam_kuyruk2.sh. Çalıştırma (root): systemd-run --unit=tamkuyruk2 bash ${TIDL_KOK}/kart18/tam_kuyruk2.sh
# Modeller tam_aktar.py ile PCB1 tam parça yapısına PCB'nin kendi ağırlıkları konarak kurulur (PCB2'de birebir doğrulandı).
# Derleme: ${TIDL_KOK}/kart18/derle_relu.sh N <ttf|stf|atf> 16 0 -> ${TIDL_KOK}/kart18/pcbN_<ek>_16_06; en çok 2 paralel, her biri MemoryMax=8G.
K=${TIDL_KOK}/kart18; M=${TIDL_KOK}/model; P=${TIDL_KOK}/venv/bin/python
S=${DEPO}/proje-efficientad/donusum/tam_aktar.py
cd $K
for N in ${PCBLER:-3 4}; do
  for t in ttf:tcrf:tcr stf:scrf:scr atf:ac:ac; do IFS=: read T Q Q2 <<< "$t"
    PR=$M/temel_pcb${N}_$Q.onnx; [ -f $PR ] || PR=$M/temel_pcb${N}_$Q2.onnx
    $P $S $M/temel_pcb1_$T.onnx $M/temel_pcb1_oz.onnx $PR $M/temel_pcb${N}_oz.onnx $M/temel_pcb${N}_$T.onnx > $K/aktar_pcb${N}_$T.log || { echo "AKTAR HATA $N $T"; exit 1; }
    $P - $M/temel_pcb${N}_oz.json $M/temel_pcb${N}_$T.json <<'PY'
import json,sys; j=json.load(open(sys.argv[1])); j["kenar_bant"]=6; json.dump(j,open(sys.argv[2],"w"))
PY
  done
done
echo "modeller hazir $(date +%T)"
# /dev/shm: çöken derleme artığı varsa temizle (bu noktada çalışan derleme yok)
pgrep -f tidl_derle.py >/dev/null || find /dev/shm -maxdepth 1 -name 'vashm*' -delete 2>/dev/null
is() { systemd-run --scope -q -p MemoryMax=8G bash $K/derle_relu.sh $1 $2 16 0 > $K/kos_pcb$1_$2.txt 2>&1; echo "bitti pcb$1_$2 $(grep 'cikis kodu' $K/kos_pcb$1_$2.txt) $(date +%T)"; }
A=""; B=""
for N in ${PCBLER:-3 4}; do A="$A $N:atf $N:ttf"; B="$B $N:stf"; done
( for j in $A; do is ${j%:*} ${j#*:}; done ) &
( for j in $B; do is ${j%:*} ${j#*:}; done ) &
wait
echo "KUYRUK BITTI $(date +%T)"
