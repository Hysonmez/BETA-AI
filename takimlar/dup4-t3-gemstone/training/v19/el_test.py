from yolo import *
cv.setNumThreads(1)
for m in sys.argv[1:]:
 model=session('v'+m+'.onnx')
 data={p.name:predict(model,cv.imread(str(p))) for p in sorted(Path('kare119').glob('*.jpg'))}
 assert len(data)==119
 Path('el'+m+'.json').write_text(json.dumps(data))
