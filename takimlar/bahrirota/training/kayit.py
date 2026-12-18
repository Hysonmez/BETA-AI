"""Local offline labeling pipeline. Enter keyframes manually, never from model output."""
import argparse
from pathlib import Path
import hashlib
import json
import re
import warnings
import subprocess
import numpy as np


def mapping(quad,w,h,dx=.5,dy=.5):
    points=np.array(quad,dtype=float)
    if points.shape!=(4,2) or not np.all((points>=0)&(points<=1)):
        raise ValueError('Dört normalleştirilmiş köşe gerekli')
    a=np.roll(points,-1,axis=0)-points
    b=np.roll(a,-1,axis=0)
    if min(a[:,0]*b[:,1]-a[:,1]*b[:,0])<.005:
        raise ValueError('Sıra sol üst, sağ üst, sağ alt, sol alt olmalı')
    rows=[]
    for (x,y),(u,v) in zip(((0,0),(1,0),(1,1),(0,1)),points):
        rows.extend(([x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]))
    m=np.r_[np.linalg.solve(rows,points.ravel()),1].reshape(3,3)
    y,x=np.mgrid[:192,:160]
    u,v,z=m@np.array([(x.ravel()+dx)/160,(y.ravel()+dy)/192,np.ones(x.size)])
    return (v/z*h).astype(int).reshape(y.shape).clip(0,h-1),(u/z*w).astype(int).reshape(y.shape).clip(0,w-1)


def labels(keys,t,span,with_dry=False):
    dry=np.zeros(len(t),dtype=bool)
    out=np.full(len(t),np.nan)
    if len(keys)<2 or keys[0][0]>t[0] or keys[-1][0]+.001<t[-1]:
        raise ValueError('Başlangıç ve bitiş referanslarını girin')
    for (a,u),(b,v) in zip(keys,keys[1:]):
        if not 0<=a<b or not all(x is None or x=='su_yok' or (type(x) in (int,float) and 0<=x<=span) for x in (u,v)):
            raise ValueError('Zamanlar artmalı, seviyeler ölçek içinde olmalı')
        segment=(t>=a)&(t<b)
        if u=='su_yok':
            dry[segment]=True
        elif u is not None:
            out[segment]=u if v in (None,'su_yok') else np.interp(t[segment],[a,b],[u,v])
    if abs(t[-1]-keys[-1][0])<.001:
        value=keys[-1][1]
        dry[-1]=value=='su_yok'
        out[-1]=np.nan if value in (None,'su_yok') else value
    return (out,dry) if with_dry else out


def timing(video):
    fields='stream=start_time,avg_frame_rate,r_frame_rate,time_base,duration'
    result=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries',fields,'-of','json',str(video)])
    stream=json.loads(result)['streams'][0]
    start=float(stream.get('start_time',0))
    if abs(start)>.001:
        warnings.warn(f'Video başlangıcı {start:.3f} sn. İlk görüntü sıfıra alındı. Senkron işaretini kontrol edin.')
    if stream.get('avg_frame_rate')!=stream.get('r_frame_rate'):
        warnings.warn('Kare hızı değişken olabilir. Senkron işaretini kontrol edin.')
    return stream


def convert(video,metadata,dest):
    meta=json.loads(metadata.read_text())
    session=meta.get('oturum','')
    if not isinstance(session,str) or not re.fullmatch('[a-z0-9_-]{1,64}',session):
        raise ValueError('Geçerli oturum kimliği gerekli')
    part=meta['bolum']
    if part not in ('egitim','gelistirme','test') or not re.fullmatch('[a-z0-9_-]+',meta['klip']):
        raise ValueError('Bölüm veya klip adı geçersiz')
    span,limit=meta['ust_cm'],meta['esik_cm']
    if not 0<limit<span<=200:raise ValueError('Geçersiz ölçek')
    sha=hashlib.sha256()
    with video.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):sha.update(block)
    digest=sha.hexdigest()
    for other in dest.glob('*/*.npz'):
        with np.load(other,allow_pickle=False) as d:
            if 'oturum' not in d:
                raise ValueError('Eski kayıt için önce oturum kimliği ekleyin')
            if str(d['oturum'])==session and (other.parent.name!=part or str(d['bolum'])!=part):
                raise ValueError('Aynı oturum farklı bölümlere ayrılamaz')
            if 'video_sha256' in d and str(d['video_sha256'])==digest:
                raise ValueError('Aynı kaynak video daha önce ayrılmış')
    output=dest/part/(meta['klip']+'.npz')
    output.parent.mkdir(exist_ok=True,parents=True)
    # PPM headers give the actual decoded size, including display rotation.
    info=timing(video)
    frames=[]
    size=None
    with subprocess.Popen(['ffmpeg','-nostdin','-v','error','-i',str(video),'-an',
                 '-vf','setpts=PTS-STARTPTS,fps=5:start_time=0:round=up','-pix_fmt','rgb24','-c:v','ppm','-f','image2pipe','-'],
                 stdout=subprocess.PIPE) as proc:
        while True:
            header=proc.stdout.readline()
            if not header:break
            if header.strip()!=b'P6':raise ValueError('PPM biçimi geçersiz')
            w,h=map(int,proc.stdout.readline().split())
            if proc.stdout.readline().strip()!=b'255' or not 0<w*h<=40000000:
                raise ValueError('Geçersiz kare')
            if size is None:
                size=w,h
                offsets=(1/6,1/2,5/6)
                grids=[mapping(meta['koseler'],w,h,x,y) for x in offsets for y in offsets]
            if size!=(w,h):raise ValueError('Video çözünürlüğü değişti')
            if len(frames)>=750:raise ValueError('Tek klip 150 sn sınırını aşıyor')
            raw=proc.stdout.read(w*h*3)
            img=np.frombuffer(raw,np.uint8).reshape(h,w,3)
            total=np.zeros((192,160,3),np.uint16)
            for iy,ix in grids:total+=img[iy,ix]
            frames.append(((total+4)//9).astype(np.uint8))
    if proc.returncode or len(frames)<2:raise ValueError('Video çözülemedi')
    t=np.arange(len(frames))/5
    # Exclude a rounded-up final sample beyond the source duration.
    if info.get('duration') not in (None,'N/A'):
        t=t[t<float(info['duration'])]
        frames=frames[:len(t)]
        if len(frames)<2:raise ValueError('Çok kısa video')
    ref,dry=labels(meta['etiket'],t,span,with_dry=True)
    with output.open('xb') as f:
        np.savez_compressed(f,rgb=np.stack(frames),t=t,span=span,limit=limit,ref_cm=ref,su_yok=dry,
                            video_zaman_json=json.dumps(info),fps=5,baslangic_sn=float(info.get('start_time',0)),
                            video_sha256=digest,bolum=part,oturum=session,kaynak_boyut=size,
                            koseler=meta['koseler'],etiket_json=json.dumps(meta['etiket']))
    print(output.name,part,len(t))
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('video','json','dizin'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    convert(a.video,a.json,a.dizin)
