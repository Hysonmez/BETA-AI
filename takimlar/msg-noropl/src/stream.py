import sys,time,threading,cv2,numpy as np,json,struct,signal
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from native import quick
clock=time.monotonic
def thumb(f):return cv2.cvtColor(cv2.resize(f,(80,60)),cv2.COLOR_BGR2GRAY)
def packet(sample,metrics):
 f,z,lab,meta=sample
 ok,jpeg=cv2.imencode('.jpg',f,[cv2.IMWRITE_JPEG_QUALITY,80])
 if not ok:raise RuntimeError('jpeg')
 depth=np.clip(z*1000,0,65535).astype('<u2')
 header=json.dumps(dict(meta,**metrics,jpeg=int(jpeg.size),ageView=round(1000*(clock()-meta['timestamp'])))).encode()
 return b''.join([struct.pack('<I',len(header)),header,depth.tobytes(),b'' if lab is None else lab.tobytes(),jpeg.tobytes()])
def server(folder,port,token,state):
 page=(folder/'index.html').read_bytes()
 class Handler(BaseHTTPRequestHandler):
  protocol_version='HTTP/1.1'
  def log_message(self,*args):pass
  def do_GET(self):
   try:
    path=self.path.split('?')[0]
    prefix='/'+token+'/'
    if path==prefix:body=page;mime='text/html; charset=utf-8'
    elif path in (prefix+'latest',prefix+'masked'):
     key=path.split('/')[-1]
     sample=state.get(key)
     if not sample or clock()-sample[3]['timestamp']>2:
      body=b'';mime='application/octet-stream'
     else:
      body=packet(sample,state.get('metrics',{}));mime='application/octet-stream'
    else:self.send_error(404);return
    self.send_response(200 if body else 204)
    for k,v in [('Content-Type',mime),('Content-Length',str(len(body))),('Cache-Control','no-store'),('Referrer-Policy','no-referrer'),('X-Frame-Options','DENY')]:self.send_header(k,v)
    self.end_headers();self.wfile.write(body)
   except (BrokenPipeError,ConnectionResetError):pass
 http=ThreadingHTTPServer(('127.0.0.1',port),Handler)
 threading.Thread(target=http.serve_forever,daemon=True).start()
 return http
def pipeline(cam,depth,mask,state,stop,stats,save):
 def segment(f,t):return t,thumb(f),mask(cv2.cvtColor(f,cv2.COLOR_BGR2RGB))
 hist=deque();job=last=None
 start=now=lastread=clock();seq=0;totals=dict(wait=0,stale=0,motion=0,empty=0,used=0)
 with ThreadPoolExecutor(1) as pool:
  while not stop.is_set():
   ok,f=cam.read()
   if not ok:
    if clock()-lastread>5:raise RuntimeError('Kamera zaman aşımı')
    continue
   t=lastread=clock();seq+=1;done=0
   if f.shape!=(480,640,3):raise ValueError(f.shape)
   f=f.copy()
   if job is not None and job.done():
    last=job.result();job=None;done=1
   if mask is not None and job is None:job=pool.submit(segment,f,t)
   z=depth(f)
   lab=None;age=None
   if last is None:reason='wait' if mask is not None else 'global'
   else:
    age=round(1000*(t-last[0]))
    if t-last[0]>.2:reason='stale'
    elif not last[2].any():reason='empty'
    elif (cv2.absdiff(thumb(f),last[1])>22).mean()>.08:reason='motion'
    else:
     reason='used';lab=last[2];z=quick(z,lab)
   if not np.isfinite(z).all():raise ValueError('Derinlik')
   totals[reason]+=1
   end=clock();hist.append((end,done,lab is not None))
   while len(hist)>2 and hist[1][0]<end-2:hist.popleft()
   if len(hist)>1:
    span=end-hist[0][0]
    state['metrics']=dict(fps=(len(hist)-1)/span,yolo=(sum(h[1] for h in hist)-hist[0][1])/span,percent=100*sum(h[2] for h in hist)/len(hist))
   item=(f,z,lab,dict(seq=seq,timestamp=t,age=age,reason=reason))
   state['latest']=item
   if lab is not None:state['masked']=item
   if end-now>3:
    now=end;stats.update(state.get('metrics',{}),frames=seq,counts=totals);save()
    print('LIVE',seq,round(stats.get('fps',0),1),'fps | YOLO',round(stats.get('yolo',0),1),'Hz',flush=True)
def start(folder,depth,mask,stats,save):
 import os,secrets
 from camera_frame_gate import FrameGateCamera
 cam=FrameGateCamera(SimpleNamespace(source='usb',device=os.getenv('NOROPL_CAMERA','/dev/video2'),format='yuyv',height=480,width=640,camera_fps=30,limit_fps=0,decoder='software'))
 state={};stop=threading.Event()
 for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,lambda *_:stop.set())
 cfg=dict(port=8765,token=secrets.token_hex(16))
 http=None
 try:
  cam.open()
  for _ in range(12):cam.read()
  http=server(folder,cfg['port'],cfg['token'],state)
  print('http://127.0.0.1:%s/%s/' % (cfg['port'],cfg['token']),flush=True)
  pipeline(cam,depth,mask,state,stop,stats,save)
 finally:
  if http:http.shutdown();http.server_close()
  cam.close();save()
