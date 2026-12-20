# bash derle.sh <N> <model_eki ozpf2> <kalib> <kiyas_sayi> -> ${TIDL_KOK}/kart18/pcbN_<ek>_16_06
N=$1; EK=$2; KS=$3; KN=$4; YA=${5:-}
source ${TIDL_KOK}/ortam2.sh
TP=${TIDL_KOK}/tools_11_00_06_00
export TIDL_TOOLS_PATH=$TP/AM67A/tidl_tools LD_LIBRARY_PATH=$TP/AM67A/tidl_tools OMP_NUM_THREADS=8
ulimit -s unlimited
M=${TIDL_KOK}/model/temel_pcb${N}_${EK}.onnx; A=pcb${N}_${EK}_16_06; O=${TIDL_KOK}/kart18/$A
K=${TIDL_KOK}/veri_pcb$N/kalib; T=${TIDL_KOK}/veri_pcb$N/test
[ $N = 1 ] && K=${TIDL_KOK}/veri2/kalib && T=${TIDL_KOK}/veri2/test
echo "== $A"; date
/usr/bin/time -v $P $D --onnx $M --kalibrasyon $K --cikti $O --bit 16 --dogruluk 0 --kalib-sayi $KS --hata-ayiklama 0 --yasak-tur Relu > ${TIDL_KOK}/kart18/$A.derle.log 2>&1
echo "derleme cikis kodu $?"; date
grep -a "ERROR\|Elapsed\|Maximum resident\|subgraphs" ${TIDL_KOK}/kart18/$A.derle.log | cut -c1-160 | sort | uniq -c
for f in $O/*tidl_net.bin; do python3 -c "import sys;print(\"SURUM\",sys.argv[1],hex(int.from_bytes(open(sys.argv[1],\"rb\").read(4),\"little\")))" $f; done
if [ -f $O/subgraph_0_tidl_net.bin ] && [ "$KN" -gt 0 ]; then
  $P $D --onnx $M --cikti $O --karsilastir $T --karsilastir-sayi $KN --dengeli --rapor-adi karsilastirma$KN.json > ${TIDL_KOK}/kart18/$A.kiyas$KN.log 2>&1
  python3 -c "import json,sys;r=json.load(open(sys.argv[1]));h=r[\"haritalar\"][\"harita\"];print(\"SONUC\",sys.argv[2],\"kor\",round(h[\"harita_korelasyon_ort\"],4),\"min\",round(h[\"harita_korelasyon_min\"],4),\"skor_kor\",round(h[\"goruntu_skoru_kor\"],4),\"auroc\",h[\"auroc_fp32\"],\"->\",h[\"auroc_tidl\"],\"ms\",r[\"emulasyon_ms_ort\"])" $O/karsilastirma$KN.json $A
fi
date; echo "== $A BITTI"
