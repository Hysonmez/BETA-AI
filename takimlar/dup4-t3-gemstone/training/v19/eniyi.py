import os,shutil
os.environ['YOLO_OFFLINE']='true'
from ultralytics import YOLO
shutil.copy('runs19/pilot/weights/best.pt','v19_best.pt')
YOLO('v19_best.pt').export(format='onnx',imgsz=320,opset=13,dynamic=False,simplify=False,nms=False)
