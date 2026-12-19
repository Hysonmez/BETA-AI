"""Kart gerektirmeyen doğrulama. Yeni O1 sensör kaydını ve gerçek su testini yeniden çalıştır."""
import json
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
from hashlib import sha256
from sensor72 import check
from oturum72 import read
from cift_kiyas import PairNet, predict, load, metrics, summary

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'docs/v72'


def verify():
    # Yalnız deneyi etkileyen kaynaklar ve model girdileri.
    for line in (D.parent/'v73/girdi.sha256').read_text().splitlines():
        expected, rel = line.split('  ',1)
        src = D.parent/'v74/kaynak/ida.py' if rel=='src/ida.py' else ROOT/rel
        if sha256(src.read_bytes()).hexdigest() != expected:
            raise ValueError('Deney girdisi değişmiş: '+rel)
    data = ROOT/'test-seti/gercek'
    clip = load(data/'a3k.npz')
    net = PairNet('cpu')
    rows = predict(clip, net, 'hizli')
    labels = json.loads((data/'cetvel.json').read_text())
    m = metrics(rows, labels, clip[2])
    trace = summary(rows)
    session = check(D/'sensor.jsonl')
    sessions = {}
    for tag in ('cpu','tidl','tidl2'):
        ref = json.loads((D/(tag+'.json')).read_text())
        r = read(D/(tag+'.jsonl'))
        if r['gecerli'] != ref['ortam_ozet']['gecerli'] or r['kaynak']!='hdc':
            raise ValueError('Sensör kaydı uyuşmuyor')
        sessions[tag] = r
        for trial in ref['turlar']:
            if trial['cagri'] != net.calls or trial['kare'] != len(rows):
                raise ValueError('Kare veya çağrı sayısı farklı')
            if tag=='cpu' and (trial['okuma'] != trace['okuma'] or
                               abs(trial['mae_cm']-m['mae_cm'])>.001 or
                               trial['isabet_05cm'] != m['isabet_05cm']):
                raise ValueError('Su sonucu kart CPU referansından farklı')
    return dict(su=dict(kare=len(rows),okuma=trace['okuma'],mae_cm=m['mae_cm'],
                        isabet=m['isabet_05cm'],etiket=len(labels['cm']),
                        ilk_on_uyari=trace['ilk_on_uyari_sn'],ilk_esik=trace['ilk_esik_sn']),
                ortam=session,eszamanli=sessions)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2,allow_nan=False))
