#!/bin/bash
# TIDL 16 bit "tam parça" kart paketi (18.12; PCB1 kartta 0,9867 / 872 ms veren düzen):
#   efficientad_s.onnx + tidl/          öğretmen tam parça (C7x_1)      <- kart18/pcbN_ttf_16_06{_girdi.onnx,/}
#   ogrenci.onnx + tidl_ogrenci/        öğrenci tam parça (C7x_2)       <- kart18/pcbN_stf_16_06{_girdi.onnx,/}
#   ae.onnx                             AE tam parça, ARM FP32 (tidl_ae yok -> CPU) <- model/temel_pcbN_atf.onnx
#   efficientad_s_arm.onnx              birim (Identity) ARM modeli: (ogretmen, ogrenci, ae) -> sıralı çıkış
#   efficientad_s_parcalar.json         [[onnx, tidl, çekirdek], ...] (cikarim.py oturum_ac)
#   efficientad_s.json                  yan (st/ae nicemleri, kenar_bant 6) <- model/temel_pcbN_ttf.json
# Kullanım (root, WSL): bash tidl_paketle.sh "1 2" [hedef_kok=${DEPO}/agirliklar/tidl]
# Derleme eki seçimi: TE=ttf SE=stf (varsayılan); ör. SE=stfma (18.12: öğrenci Mul/Add ARM'da, PCB3 düzeltmesi)
set -e
K=${TIDL_KOK}/kart18; M=${TIDL_KOK}/model; P=${TIDL_KOK}/venv/bin/python
H=${2:-${DEPO}/agirliklar/tidl}; TE=${TE:-ttf}; SE=${SE:-stf}
for N in ${1:-1 2 3 4}; do
  for t in $TE $SE; do [ -f $K/pcb${N}_${t}_16_06/subgraph_0_tidl_net.bin ] && grep -q '"derleme_sn"' $K/pcb${N}_${t}_16_06/derleme_ozet.json || { echo "eksik derleme pcb${N}_$t"; exit 1; }; done
  D=$H/tam_pcb$N; rm -rf $D; mkdir -p $D/tidl $D/tidl_ogrenci
  cp $K/pcb${N}_${TE}_16_06_girdi.onnx $D/efficientad_s.onnx
  cp $K/pcb${N}_${SE}_16_06_girdi.onnx $D/ogrenci.onnx
  (cd $K/pcb${N}_${TE}_16_06 && cp allowedNode.txt onnxrtMetaData.txt subgraph_* derleme_ozet.json $D/tidl/)
  (cd $K/pcb${N}_${SE}_16_06 && cp allowedNode.txt onnxrtMetaData.txt subgraph_* derleme_ozet.json $D/tidl_ogrenci/)
  cp $M/temel_pcb${N}_atf.onnx $D/ae.onnx
  cp $M/temel_pcb${N}_ttf.json $D/efficientad_s.json
  echo '[["ogrenci.onnx", "tidl_ogrenci", 2], ["ae.onnx", "tidl_ae", 1]]' > $D/efficientad_s_parcalar.json
  $P - $D/efficientad_s_arm.onnx <<'PY'
import sys, onnx
from onnx import helper, TensorProto
ad = (("ogretmen", 384), ("ogrenci", 768), ("ae", 384))
gir = [helper.make_tensor_value_info(c, TensorProto.FLOAT, [1, k, 64, 64]) for c, k in ad]
cik = [helper.make_tensor_value_info(c + "_b", TensorProto.FLOAT, [1, k, 64, 64]) for c, k in ad]
dug = [helper.make_node("Identity", [c], [c + "_b"], name=c + "_birim") for c, _ in ad]
m = helper.make_model(helper.make_graph(dug, "birim", gir, cik), opset_imports=[helper.make_opsetid("", 11)])
m.ir_version = 8; onnx.checker.check_model(m); onnx.save(m, sys.argv[1])
PY
  chown -R 1000:1000 $D
  echo "tam_pcb$N hazir: $(du -sh $D | cut -f1)"; (cd $D && md5sum efficientad_s.onnx ogrenci.onnx ae.onnx tidl/subgraph_0_tidl_net.bin)
done
