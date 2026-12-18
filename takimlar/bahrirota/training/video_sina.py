"""Offline native-resolution MP4 conversion check. Synthetic frames only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from algila import CNN
from kayit import convert

def check():
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        video=d/'deney.mp4'
        metadata=d/'deney.json'
        with subprocess.Popen(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24',
                               '-s','640x360','-r','5','-i','-','-c:v','libx264','-crf','16',
                               '-pix_fmt','yuv420p',str(video)],stdin=subprocess.PIPE) as p:
            for row in range(150,210):
                a=np.full((360,640,3),220,np.uint8)
                a[36+row:]-=6
                a[35+row:37+row]-=35
                p.stdin.write(a.tobytes())
        if p.returncode:raise RuntimeError('FFmpeg kodlama hatası')
        metadata.write_text(json.dumps(dict(klip='deney',oturum='yapay-01',bolum='gelistirme',
          ust_cm=16,esik_cm=12,koseler=[[.25,.1],[.75,.1],[.75,.9],[.25,.9]],
          etiket=[[0,(288-150)/18],[11.8,(288-209)/18]])))
        model=CNN('cpu')
        errors=[]
        with np.load(convert(video,metadata,d)) as data:
            assert tuple(data['kaynak_boyut'])==(640,360) and len(data['rgb'])==60
            for image,ref in zip(data['rgb'],data['ref_cm']):
                cm=model.measure(image,16)[0]
                if cm is not None:errors.append(abs(cm-ref))
        print('Okunan',len(errors),'/ 60 • MAE (cm)',float(np.mean(errors)) if errors else None)
        if len(errors)<58 or np.mean(errors)>.15:raise SystemExit(1)

if __name__=='__main__':check()
