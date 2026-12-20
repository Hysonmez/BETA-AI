"""Tek ağırlık dosyasını yeniden kullanarak ek açıları ve geometriyi denetler."""
from aday import Pilot,session,cv,sys,json,Path
class TekAg(Pilot):
 def __init__(self,version='19'):
  self.a=self.b=session(str(Path(__file__).with_name('v'+version+'.onnx')))
  self.retry=False
  self.edge=True
  self.new=True
if __name__=='__main__':
 cv.setNumThreads(1)
 net=TekAg()
 for f in sys.argv[1:]:
  im=cv.imread(f)
  if im is None:raise ValueError(f)
  print(json.dumps({f:net.run(im)},ensure_ascii=False))
