"""Pilot cikarim ve gozlem dongusu.

Kaynak: origin/feature/ai-vision src/vision/runtime.py
Dal merge edilmedi. 320 giris, bes sinif ve NMS bu dosyada durur.
Yerel FPS veya RAM satiri O1 olcumu degildir.
OpenCV Apache-2.0, NumPy BSD-3-Clause, ONNX Runtime MIT.
Ultralytics agirliklari AGPL-3.0. Pip onnxruntime O1 ortamina kurulmaz.
"""

import cv2 as cv, numpy as np, time, json, argparse, os, hashlib
from pathlib import Path
NAMES=['shaft','bearing','washer','circlip','cover']
_SON={'on_islem_ms':0.0,'yolo_ms':0.0,'son_islem_ms':0.0}
_TESBIT={'on_islem_ms':0.0,'yolo_ms':0.0,'son_islem_ms':0.0}
def son_sure():
    """Son tespit çağrısının aşama süreleri. O1 ölçümü değildir."""
    return dict(_TESBIT)
def prep(img):
    h,w=img.shape[:2];r=min(320/w,320/h)
    a,b=round(w*r),round(h*r);x,y=(320-a)//2,(320-b)//2
    out=np.full((320,320,3),114,np.uint8)
    out[y:y+b,x:x+a]=cv.resize(img,(a,b))
    return cv.dnn.blobFromImage(out,1/255,swapRB=True),(x,y,a/w,b/h)
def session(model,mode='cpu',directory='artifacts',frames=20):
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=2
    providers=['CPUExecutionProvider']
    if mode!='cpu':
        ep={'compile':'TIDLCompilationProvider','tidl':'TIDLExecutionProvider'}[mode]
        if ep not in ort.get_available_providers(): raise RuntimeError('TI ONNX Runtime missing: '+ep)
        path=Path(directory)
        if mode=='compile':path.mkdir(parents=True,exist_ok=False)
        elif (path/'sha256.txt').read_text().strip()!=hashlib.sha256(Path(model).read_bytes()).hexdigest():raise ValueError('artifact mismatch')
        options={'artifacts_folder':str(path.resolve()),'tidl_tools_path':os.getenv('TIDL_TOOLS_PATH',''),'tensor_bits':'8'}
        if mode=='compile':
            options.update({'tidl_tools_path':os.environ['TIDL_TOOLS_PATH'],'advanced_options:calibration_frames':str(frames),'advanced_options:calibration_iterations':'3'})
        providers.insert(0,(ep,options));opts.enable_profiling=True
    s=ort.InferenceSession(str(model),sess_options=opts,providers=providers)
    if mode!='cpu' and ep not in s.get_providers():raise RuntimeError('TIDL provider failed')
    if list(s.get_inputs()[0].shape)!=[1,3,320,320]:raise ValueError('input shape')
    return s
def detect(s,img,threshold=.25):
    t0=time.perf_counter()
    data,(x,y,sx,sy)=prep(img);h,w=img.shape[:2]
    t1=time.perf_counter()
    raw=s.run(None,{s.get_inputs()[0].name:data})[0]
    t2=time.perf_counter()
    if raw.shape!=(1,9,2100):raise ValueError(raw.shape)
    result=[]
    for k,name in enumerate(NAMES):
        rows=raw[0].T
        rows=rows[(rows[:,4:].argmax(1)==k)&(rows[:,k+4]>=threshold)]
        if not len(rows):continue
        boxes=rows[:,:4].copy();boxes[:,:2]-=boxes[:,2:]/2
        for i in np.asarray(cv.dnn.NMSBoxes(boxes.tolist(),rows[:,k+4].tolist(),threshold,.45)).flatten():
            a,b,c,d=boxes[i]
            l,t,r,q=map(round,[(a-x)/sx,(b-y)/sy,(a+c-x)/sx,(b+d-y)/sy])
            l,t,r,q=max(0,l),max(0,t),min(w,r),min(h,q)
            if r<=l or q<=t:continue
            gray=cv.cvtColor(img[t:q,l:r],cv.COLOR_BGR2GRAY)
            edges=cv.Canny(gray,45,130);pts=cv.findNonZero(edges)
            angle=None
            if name=='shaft' and pts is not None and len(pts)>12:
                _,v,e=cv.PCACompute2(pts.reshape(-1,2).astype('float32'),mean=None)
                if e[0,0]>2*e[1,0]:angle=round(float(np.degrees(np.arctan2(v[0,1],v[0,0]))%180),2)
            result.append(dict(name=name,bbox=[l,t,r,q],center=[(l+r)/2,(t+q)/2],axis_deg=angle,confidence=float(rows[i,k+4])))
    t3=time.perf_counter()
    _SON['on_islem_ms']+=(t1-t0)*1000
    _SON['yolo_ms']+=(t2-t1)*1000
    _SON['son_islem_ms']+=(t3-t2)*1000
    return result

def _kutu_iou(a,b):
    kesisim=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    birlesim=max(0,a[2]-a[0])*max(0,a[3]-a[1])+max(0,b[2]-b[0])*max(0,b[3]-b[1])-kesisim
    return kesisim/birlesim if birlesim else 0.

def _ayni_sinif(dets,esik=.4):
    """Aynı sınıfın örtüşen kutularından yüksek güvenli olan kalır. Doğrulama setinde aynı sınıf çifti yoktur."""
    kalan=[]
    for aday in sorted(dets,key=lambda kayit:-kayit['confidence']):
        if any(eski['name']==aday['name'] and _kutu_iou(eski['bbox'],aday['bbox'])>=esik for eski in kalan):
            continue
        kalan.append(aday)
    return kalan

def _geri_kutu(yon,kutu,yukseklik,genislik):
    x,y,u,v=kutu
    return [y,yukseklik-u,v,yukseklik-x] if yon==0 else [genislik-v,x,genislik-y,u]

def _sinirla(kutu,genislik,yukseklik):
    x,y,u,v=[int(round(deger)) for deger in kutu]
    x,y=max(0,x),max(0,y)
    u,v=min(genislik,u),min(yukseklik,v)
    if u<=x or v<=y:return None
    return [x,y,u,v]

def tespit(s,img,threshold=.5):
    """Tek geçiş. Rulman yoksa zayıf kutu, dönüşle doğrulanırsa eklenir.

    Eşik doğrulama setinde 0,50 ile seçildi. Dönüş her karede çalışmaz.
    """
    global _TESBIT
    for anahtar in _SON:
        _SON[anahtar]=0.0
    try:
        return _tespit_govde(s,img,threshold)
    finally:
        _TESBIT=dict(_SON)

def _tespit_govde(s,img,threshold):
    taban=_ayni_sinif(detect(s,img,threshold))
    if any(aday['name']=='bearing' for aday in taban):
        return taban
    zayif=[aday for aday in detect(s,img,.3) if aday['name']=='bearing']
    if not zayif:
        return taban
    yukseklik,genislik=img.shape[:2]
    oylar=[]
    for yon in (0,2):
        for aday in detect(s,cv.rotate(img,yon),threshold):
            if aday['name']!='bearing':
                continue
            kutu=_sinirla(_geri_kutu(yon,aday['bbox'],yukseklik,genislik),genislik,yukseklik)
            if kutu is None:
                continue
            oylar.append((float(aday['confidence']),kutu))
    ek=[]
    for aday in zayif:
        uygun=[oy for oy in oylar if oy[0]>=.75 and _kutu_iou(oy[1],aday['bbox'])>=.5]
        if not uygun:
            continue
        if any(eski['name']=='bearing' and _kutu_iou(eski['bbox'],aday['bbox'])>=.5 for eski in taban+ek):
            continue
        guven,kutu=max(uygun,key=lambda oy:oy[0])
        ek.append(dict(name='bearing',bbox=kutu,center=[(kutu[0]+kutu[2])/2,(kutu[1]+kutu[3])/2],axis_deg=None,confidence=float(min(aday['confidence'],guven)),method='cok_acili'))
    return taban+ek

_OTURUM={}
def oturum_al(model,mode='cpu',directory='artifacts',frames=20):
    """CPU oturumunu bir kez açar. TIDL derlemesi önbelleğe yazılmaz."""
    if mode!='cpu':
        return session(model,mode,directory,frames)
    anahtar=(str(Path(model).resolve()),mode)
    if anahtar not in _OTURUM:
        _OTURUM[anahtar]=session(model,mode,directory,frames)
    return _OTURUM[anahtar]

def gap(frame,cal):
    if not cal or not cal.get('validated') or list(frame.shape[1::-1])!=cal['size']:return None
    x,y,r,b=cal['strip'];scale=cal['mm_per_px']
    if not (0<=x<r<=frame.shape[1] and 0<=y<b<=frame.shape[0] and scale>0):return None
    gray=cv.cvtColor(frame[y:b,x:r],cv.COLOR_BGR2GRAY)
    edges=cv.Canny(cv.GaussianBlur(gray,(3,3),0),40,120)
    ids=np.where((edges>0).mean(axis=1)>.65)[0]
    groups=np.split(ids,np.where(np.diff(ids)>2)[0]+1)
    if len(groups)!=2:return None
    return round(float(np.median(groups[1])-np.median(groups[0]))*scale,4)

def _bolge(slot,cfg,img):
    x,y,r,b=slot['roi']
    hedef=list(img.shape[1::-1])
    if cfg['size']==hedef:
        return x,y,r,b
    sx=hedef[0]/cfg['size'][0]
    sy=hedef[1]/cfg['size'][1]
    return x*sx,y*sy,r*sx,b*sy

def observe(img,dets,cfg,index,ms,event='OBSERVE',visible=None):
    if event not in ['OBSERVE','INSTALL','REMOVE','CHANGE','CLOSE','RECHECK']:raise ValueError(event)
    if not cfg.get('size') or len(cfg['size'])!=2:raise ValueError('Recalibrate ROI resolution')
    out=[];sid=cfg['session_id']
    for pid,slot in cfg['slots'].items():
        x,y,r,b=_bolge(slot,cfg,img)
        candidates=[d for d in dets if d['name']==slot['name'] and x<=d['center'][0]<r and y<=d['center'][1]<b]
        d=candidates[0] if len(candidates)==1 else None
        if visible and pid in visible:
            vis=visible[pid]
        else:
            vis='VISIBLE' if d and d['confidence']>=cfg['min_conf'] else 'UNKNOWN'
        if vis not in ['VISIBLE','OCCLUDED','UNKNOWN']:raise ValueError(vis)
        if len(candidates)!=1 or (d and d['confidence']<cfg['min_conf']):vis='UNKNOWN'
        g=gap(img,cfg.get('calibration')) if d and slot['name']=='bearing' and vis=='VISIBLE' else None
        out.append(dict(session_id=sid,frame_id=index,timestamp_ms=ms,part_id=pid,bbox=d['bbox'] if d and vis=='VISIBLE' else None,
            confidence=d['confidence'] if d and vis=='VISIBLE' else 0.,visibility=vis,gap_mm=g,evidence_id=f'{sid}-{index}-{pid}',event_type=event))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',help='image, video, camera index or calibration folder')
    p.add_argument('--model',default='model/v19_best.onnx')
    p.add_argument('--mode',choices=['compile','tidl','cpu'],default='cpu')
    p.add_argument('--artifacts',default='artifacts')
    p.add_argument('--config',default='configs/vision.json')
    p.add_argument('--limit',type=int,default=120)
    p.add_argument('--out',default='observations.jsonl')
    p.add_argument('--events',help='Operator JSONL indexed by video frame')
    p.add_argument('--session-id')
    p.add_argument('--gst',action='store_true')
    a=p.parse_args()
    import sys
    kok=Path(__file__).resolve().parents[2]
    src=str(kok/'src')
    if src not in sys.path:sys.path.insert(0,src)
    from edge.init import ErisimHatasi, guvenli_yol
    from vision.yerel_olcum import yerel_ozet
    try:
        a.model=str(guvenli_yol(a.model))
        a.config=str(guvenli_yol(a.config))
    except ErisimHatasi as exc:
        raise ValueError(exc.kod) from exc
    if a.mode=='compile':
        imgs=sorted(f for f in Path(a.source).rglob('*') if f.suffix.lower() in ('.png','.jpg','.jpeg'))[:50]
        if len(imgs)<20: raise ValueError('Provide >=20 representative train images')
        s=session(a.model,a.mode,a.artifacts,len(imgs))
        for f in imgs:tespit(s,cv.imread(str(f)))
        if not any(Path(a.artifacts).iterdir()):raise RuntimeError('no TIDL artifacts')
        (Path(a.artifacts)/'sha256.txt').write_text(hashlib.sha256(Path(a.model).read_bytes()).hexdigest())
        print(s.end_profiling());return
    cfg=json.loads(Path(a.config).read_text())
    from .events import read_events
    import uuid
    cfg['session_id']=a.session_id or uuid.uuid4().hex
    events=read_events(a.events,cfg['slots'])
    s=oturum_al(a.model,a.mode,a.artifacts)
    still=Path(a.source).suffix.lower() in ['.png','.jpg','.jpeg']
    live=a.source.isdigit() or a.gst
    if live and a.events:raise ValueError('Use operator annotations on recorded frames only')
    cap=None
    if not still:
        cap=cv.VideoCapture(int(a.source) if a.source.isdigit() else a.source,cv.CAP_GSTREAMER if a.gst else cv.CAP_ANY)
        if not cap.isOpened():raise RuntimeError('camera/video unavailable')
        if live:
            cap.set(cv.CAP_PROP_FRAME_WIDTH,cfg['size'][0]);cap.set(cv.CAP_PROP_FRAME_HEIGHT,cfg['size'][1])
    start=time.perf_counter();times=[]
    with open(a.out,'x') as handle:
        for i in range(1 if still else a.limit):
            tick=time.perf_counter()
            ok,img=cap.read() if cap else (True,cv.imread(a.source))
            if not ok or img is None:break
            ms=round((time.perf_counter()-start)*1000 if live else cap.get(cv.CAP_PROP_POS_MSEC) if cap else 0)
            dets=tespit(s,img,cfg.get('min_conf',.5))
            event,vis=events.pop(i,('OBSERVE',{}))
            obs=observe(img,dets,cfg,i,ms,event,vis)
            handle.write(json.dumps(dict(observations=obs,detections=dets))+'\n')
            times.append(1000*(time.perf_counter()-tick))
    if cap:cap.release()
    if not times:raise RuntimeError('no frames')
    if events:raise ValueError('Unprocessed events: '+str(sorted(events)))
    import resource,sys
    elapsed=time.perf_counter()-start
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(yerel_ozet(dict(mode=a.mode,session_id=cfg['session_id'],frames=len(times),
        seconds=elapsed,elapsed_fps=len(times)/elapsed,p95_ms=float(np.percentile(times,95)),
        peak_process_mib=rss/(1048576 if sys.platform=='darwin' else 1024),o1_olcumu=False,olcum_yeri='yerel'))))
    if a.mode=='tidl':print(s.end_profiling())
if __name__=='__main__':main()
