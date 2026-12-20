from aday import *
import time
cv.setNumThreads(1)

files=[*Path('veri/images/test').glob('*'),*Path('veri/images/val').glob('*'),*Path('kare119').glob('*.jpg'),*Path('ek/images').glob('*.png')]
for pat in ['rotor_*','son_*','s59*','pince11*','mont12*','extra10*']:files.extend(Path('veri/images/train').glob(pat))
for m in sys.argv[1:]:
 p=Pilot(m)
 data={}
 for f in sorted(files):
  im=cv.imread(str(f));d=p.run(im)
  if 'rotor_' in f.name or 'son_' in f.name or 'ek/images' in f.as_posix():d['single']=base(p.b,im)
  data[f.as_posix()]=d
 Path('sonuc'+m+'.json').write_text(json.dumps(data))
