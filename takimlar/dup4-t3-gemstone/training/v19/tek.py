from aday import *
from vision.runtime import _single
import csv
cv.setNumThreads(1)
for m in sys.argv[1:]:
 net=session('v'+m+'.onnx')
 data={}
 for f in sorted([*Path('veri/images/test').glob('*'),*Path('veri/images/val').glob('*'),*Path('ek/images').glob('*.png'),*Path('veri/images/train').glob('rotor_*'),*Path('veri/images/train').glob('son_*')]):
  data[f.as_posix()]=_single(net,cv.imread(str(f)),.5)
 Path('tek'+m+'.json').write_text(json.dumps(data))
