# 18.12 #219: PCB3 ogrenci yeniden derleme, quantization_scale_type 4 (kanal basina asimetrik); ilk derleme kartta/emulatorde kor 0,10
source ${TIDL_KOK}/ortam2.sh
TP=${TIDL_KOK}/tools_11_00_06_00
export TIDL_TOOLS_PATH=$TP/AM67A/tidl_tools LD_LIBRARY_PATH=$TP/AM67A/tidl_tools OMP_NUM_THREADS=16
ulimit -s unlimited
O=${TIDL_KOK}/kart18/pcb3_stf_16_06_q4; rm -rf $O
pgrep -f tidl_derle.py >/dev/null || find /dev/shm -maxdepth 1 -name "vashm*" -delete 2>/dev/null
/usr/bin/time -v $P $D --onnx ${TIDL_KOK}/model/temel_pcb3_stf.onnx --kalibrasyon ${TIDL_KOK}/veri_pcb3/kalib --cikti $O --bit 16 --dogruluk 0 --kalib-sayi 16 --hata-ayiklama 0 --yasak-tur Relu --olcek-turu 4 > $O.derle.log 2>&1
echo "cikis $? $(date +%T)" >> $O.derle.log
