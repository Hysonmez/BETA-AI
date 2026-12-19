#!/bin/bash
# Kullanım: tidl_tek.sh <onnx_yolu> <ad> — k07 ile AYNI 24 kare kalibrasyon, karma 167/181/194, eşik 0,01 → 8 bit: ortak2, halmstad_dog, aot_dog. TEST SETİ YOK.
K=/content/tidl; cd $K; source py310/bin/activate; export TIDL_TOOLS_PATH=$K/araclar/tidl_tools LD_LIBRARY_PATH=$K/araclar/tidl_tools
o=$1; a=$2; rm -rf m_$a s_$a; mkdir -p m_$a/model s_$a; cp k/model/model.prototxt k/model/model_bilgisi.json m_$a/model/; cp $o m_$a/model/model.onnx
sed -i 's/confidence_threshold: .*/confidence_threshold: 0.01/' m_$a/model/model.prototxt
ON16=167,181,194 python derle.py m_$a/model/model.onnx m_$a/model/model.prototxt k/setler/kal m_$a/model/artifacts src 24 > s_$a/derle.out 2>&1 || { echo "DERLEME_HATA $a"; exit 1; }
rm -rf m_$a/model/artifacts/tempDir; tar -C m_$a -czf s_$a/model_$a.tgz model; echo "DERLENDI $a"; N=$(nproc)
for s in ortak2 halmstad_dog aot_dog; do
  for i in $(seq 0 $((N-1))); do python olc_parca.py calistir m_$a/model k/setler/$s $i $N tidl s_$a/${s}_t$i.pkl > /dev/null 2>&1 & done; wait
  python olc_parca.py birlestir s_$a/${s}_tidl.json s_$a/${s}_t*.pkl > /dev/null; echo "OLCULDU $a $s $(cut -c1-40 s_$a/${s}_tidl.json)"
done; tar czf s_$a.tgz s_$a; echo "TEK_BITTI $a"
