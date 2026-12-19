"""Replay sensor predictions and the CPU experiment, audit stored O1 reports."""
from pathlib import Path
import sys
if __name__=='__main__':
    # Replay with the exact archived logic bound by the V7.3/7.4 manifests.
    from hashlib import sha256
    root = Path(__file__).resolve().parents[1]
    frozen = root/'docs/v74/kaynak'
    digest = sha256((frozen/'ida.py').read_bytes()).hexdigest()
    if digest+'  src/ida.py' not in (root/'docs/v74/girdi.sha256').read_text().splitlines():
        raise ValueError('Arşiv özeti değişmiş')
    sys.path[:0] = [str(frozen),str(root/'src')]
    import ida
    if Path(ida.__file__).resolve() != frozen/'ida.py':
        raise ValueError('Arşiv yüklenemedi')
import json
from kanit72 import verify
from sensor72 import check
from oturum72 import read
from istatistik73 import read as stats
from lab73 import run
from debi73 import compare

D=Path(__file__).resolve().parents[1]/'docs/v73'


def load(name):
    return json.loads((D/(name+'.json')).read_text())


def require(ok,name):
    if not ok:
        raise ValueError('Kayıt uyuşmuyor · '+name)


def verify_trials(name,engine,repeat):
    result=load(name+'-'+engine)
    require(result['engine']==engine and result['seconds']==40,name)
    rows=result['trials']
    require(len(rows)==len(repeat['trials']),name)
    for r,ref in zip(rows,repeat['trials']):
        for key in ('case','closed','capacity','frames'):
            require(r[key]==ref[key],key)
        require(r['invalid_as_normal']==r['blind_pump_frames']==0,r['case'])
        if engine=='cpu':
            for key in ('read','alarm_s','cross_s','conditional_s','loss_s',
                        'missing_air_s','pump_s','capped','peak_cm'):
                require(r[key]==ref[key],r['case']+' '+key)
            require(abs(r['mae_cm']-ref['mae_cm'])<.001,r['case'])
    if name=='lab':
        require(rows[2]['conditional_s']==rows[3]['conditional_s']==12 and
                rows[2]['alarm_s']>=20 and rows[3]['alarm_s'] is None and
                rows[3]['pump_s']==0 and rows[4]['missing_air_s']==15,'kesintiler')
    else:
        require(rows[0]['capped'] and rows[1]['capped'] and
                not rows[2]['capped'] and not rows[3]['capped'],'debi')
    return sum(r['frames'] for r in rows)


def audit():
    old=verify()
    raw=D/'sensor.jsonl'
    now=check(raw)
    require(now['kart']==load('sensor')['kart'],'HDC2010')
    analysis=stats(raw)
    require(analysis==load('stats')[raw.name],'istatistik')
    trial=load('a3k')
    target=trial['turlar'][0]
    live=read(D/'a3k.jsonl')
    require(trial['su_motor']=='tidl8' and trial['gercek_zaman'] and
            live['kaynak']=='hdc' and live['gecerli']==trial['ortam_ozet']['gecerli'] and
            target['kare']==target['cagri']==old['su']['kare'] and
            target['okuma']==old['su']['okuma'] and
            target['isabet_05cm']==old['su']['isabet'] and
            abs(target['mae_cm']-old['su']['mae_cm'])<.001,'A3K')
    official=load('sonuc')
    metrics=official['ek_metrikler']
    require(load('durum')['durum']=='basarili' and load('ortam')['motor']=='tidl8'
            and metrics['tidl_dogrulanan_cagri']==official['ornek_sayisi']==500
            and metrics['tidl_yedek_cpu']==0 and metrics['isabet']==metrics['gorunur']==430,'resmî betik')
    frames={}
    for name,repeat in [('lab',run('cpu',40)),('debi',compare('cpu'))]:
        frames[name]={e:verify_trials(name,e,repeat) for e in ('cpu','tidl8')}
    return dict(kart_kareleri=frames,yerel_motor='cpu',su=old['su'],hdc=live['gecerli'],
                tekrar_farki=now['maks_fark'],istatistik=analysis)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
