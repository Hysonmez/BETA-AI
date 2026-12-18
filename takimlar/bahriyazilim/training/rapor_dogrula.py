"""Check the published O1-03 result tables without the private recordings."""
from pathlib import Path
import hashlib
import json
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
DOC = PROJECT / 'docs/o1-03'


def check(ok, name):
    if not ok:
        raise ValueError('Ölçüm tutarsız: ' + name)


def read(name):
    return json.loads((DOC / (name+'.json')).read_text(encoding='utf8'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def historical_source(rel):
    if rel in ('src/server.py','web/app.js','tests/test_olay_karsi.py'):
        return PROJECT/'docs/o1-03-v55/kaynak-v55'/(Path(rel).name+'.txt')
    return PROJECT/rel


def verify52():
    base = PROJECT / 'docs/o1-03-v52'
    def obj(name):
        return json.loads((base/name).read_text(encoding='utf-8'))
    release = obj('ortam.json')
    report = obj('sonuc.json')
    cpu = obj('cpu.json')
    status = obj('durum.json')
    manifest = (base/'aday.sha256').read_bytes()
    check(digest(manifest)==release['dosya_listesi_sha256'], 'V5.2 aday özeti')
    for row in manifest.decode().splitlines():
        h,rel = row.split('  ',1)
        if rel.startswith(('src/', 'model/', 'test-seti/yapay/', 'test-seti/ek/', 'tests/')) or rel in (
            'training/optik_kiyas.py','training/holdout.py','degerlendir.sh'):
            source=historical_source(rel)
            if rel in ('src/aqua.py','src/prova.py','src/optik.py'):
                source=base/'kaynak-v52'/(Path(rel).name+'.txt')
            check(digest(source.read_bytes())==h,rel)
    check(release['motor']=='tidl8' and not release['tidl_hatasi'], 'V5.2 motoru')
    check(status['durum']=='basarili' and all(report[k]==v for k,v in status['sonuc'].items()),'V5.2 resmî koşu')
    check(release['sha256']==read('resmi-ortam')['sha256'], 'V5.1 ve V5.2 kaynak eşitliği')
    for result,n in ((report,500),(cpu,0)):
        e=result['ek_metrikler']
        check(result['ornek_sayisi']==500 and e['tidl_dogrulanan_cagri']==n and not e['tidl_yedek_cpu'],'motor sayacı')
        check(e['gorunur']==e['isabet']==430 and e['susuz_kare']==60 and e['kapali']==10,'V5.2 isabet')
        check(not any(e[x] for x in ('yanlis','susuz_sahte_olcum','susuz_takip_olcum','kapaliyken_olcum')), 'V5.2 sahte ölçüm')
    previous=read('kiyas')
    for key,folder in (('v5','kuru'),('v51','kismi')):
        records=obj('mac-'+folder+'.json')['kayitlar']
        for name,case in records.items():
            check(case['girdi_sha256']==previous['girdi'][name],name+' girdi')
            check(case[key]['iz_sha256']==previous['turlar']['cpu'][0]['kayitlar'][name]['iz_sha256'],name+' V5.2 karar izi')
    a,b=obj('optik-cpu.json'),obj('optik-tidl8.json')
    check(len(a)==len(b)==3, 'ek deney sayısı')
    for x,y,n in zip(a,b,(500,384,256)):
        check(x['sha256']==y['sha256'] and x['set']==y['set'], 'aynı stres girdisi')
        for sample in (x,y):
            for key in ('v51','v52'):
                groups = sample[key]['groups'].values()
                check(n==sample[key]['calls']==sum(i['frames'] for i in groups),'stres ölçümleri')
                for g in groups:
                    check(0<=g['hits']<=g['visible']<=g['frames'] and
                          0<=g['false_read']<=g['frames']-g['visible'],'grup sınırı')
    print('V5.2 · O1-03 · 500 çevrimdışı kare ve 1.140 ek görüntü doğrulandı')


def verify53():
    base = PROJECT / 'docs/o1-03-v53'
    def obj(name):
        return json.loads((base/(name+'.json')).read_text(encoding='utf-8'))
    manifest = (base/'aday.sha256').read_bytes()
    release = obj('ortam')
    result = obj('sonuc')
    status = obj('durum')
    check(status['durum']=='basarili' and all(result[k]==v for k,v in status['sonuc'].items()),'V5.3 resmî koşu')
    for row in manifest.decode().splitlines():
        h,rel = row.split('  ',1)
        if rel.startswith(('src/','web/','tests/','model/','test-seti/','training/')) or rel=='degerlendir.sh':
            if rel != 'training/rapor_dogrula.py':
                source=historical_source(rel)
                if rel in ('src/aqua.py','src/prova.py','web/index.html'):
                    source=base/'kaynak-v53'/(Path(rel).name+'.txt')
                check(digest(source.read_bytes())==h, 'V5.3 '+rel)
    for motor,env,r,n in [('tidl8',release,result,500),('cpu',obj('cpu-ortam'),obj('cpu'),0)]:
        check(env['dosya_listesi_sha256']==digest(manifest), 'V5.3 aday özeti')
        check(env['motor']==motor and not env['tidl_hatasi'] and env['surum']=='AQUA-V5.3',motor)
        check(env['sha256']==read('resmi-ortam')['sha256'], 'V5.3 ağ ve girdi özeti')
        e=r['ek_metrikler']
        check(r['ornek_sayisi']==500 and e['tidl_dogrulanan_cagri']==n and not e['tidl_yedek_cpu'],'çağrı')
        check(e['gorunur']==e['isabet']==430 and e['susuz_kare']==60 and e['kapali']==10,'V5.3 isabet')
        check(e['erken_uyari']==e['gecis']==2 and not any(e[x] for x in
              ('yanlis','susuz_sahte_olcum','susuz_takip_olcum','kapaliyken_olcum')), 'V5.3 olaylar')
        old=json.loads((PROJECT/'docs/o1-03-v52'/('optik-'+motor+'.json')).read_text())
        runs=obj('renk-'+motor)
        check(len(runs)==4,'V5.3 grup sayısı')
        for i,(a,b,n) in enumerate(zip(runs,obj('renk-cpu'),(384,256,256,192))):
            check(a['sha256']==b['sha256'] and a['engine']==motor and a['tol_cm']==.5,'V5.3 girdi')
            if i<2:
                check(a['sha256']==old[i+1]['sha256'] and a['v52']==old[i+1]['v52'],'V5.2 tekrarı')
            check(a['v52']['groups'].keys()==a['v53']['groups'].keys(), 'V5.3 eş gruplar')
            for version in ('v52','v53'):
                groups = a[version]['groups']
                check(n==a[version]['calls']==sum(g['frames'] for g in groups.values()),'örnek sayısı')
                for k,g in groups.items():
                    check(g['frames']==a['v52']['groups'][k]['frames'] and
                          0<=g['hits']<=g['visible']<=g['frames'] and
                          0<=g['false_read']<=g['frames']-g['visible'] and
                          g['hits']+g['false_read']<=g['read']<=a['v52']['groups'][k]['read'],k)
        counts=[sum(r[v]['groups']['renkli_golge']['false_read'] for r in runs[:2]) for v in ('v52','v53')]
        check(counts[1]<counts[0], 'renkli gölge')
        print(motor,'· 128 renkli gölgede hatalı okuma',counts)
    prior=read('kiyas')
    total=0
    for key,folder in (('v5','kuru'),('v51','kismi')):
        for name,case in obj('mac-'+folder)['kayitlar'].items():
            check(case['girdi_sha256']==prior['girdi'][name],name+' girdi')
            check(case[key]['iz_sha256']==prior['turlar']['cpu'][0]['kayitlar'][name]['iz_sha256'],name+' V5.3 karar izi')
            total+=case[key]['olcum_kare']
    check(total==1695,'V5.3 referanslı örnekler')
    print('V5.3 · O1-03 · 500 yapay kare ve 1.088 ek görüntü doğrulandı')


def verify54():
    base=PROJECT/'docs/o1-03-v54'
    def obj(name):
        return json.loads((base/(name+'.json')).read_text(encoding='utf-8'))
    manifest=(base/'aday.sha256').read_bytes()
    for line in manifest.decode().splitlines():
        h,rel=line.split('  ',1)
        if rel.startswith(('src/','web/','tests/','model/','test-seti/','training/')) or rel=='degerlendir.sh':
            if rel!='training/rapor_dogrula.py':
                source=historical_source(rel)
                if rel in ('src/aqua.py','src/prova.py','web/index.html'):
                    source=base/'kaynak-v54'/(Path(rel).name+'.txt')
                check(digest(source.read_bytes())==h,'V5.4 '+rel)
    status=obj('durum')
    check(status['durum']=='basarili' and all(obj('sonuc')[k]==v for k,v in status['sonuc'].items()),'V5.4 betik')
    for motor,env,r,n in [('tidl8',obj('ortam'),obj('sonuc'),500),('cpu',obj('cpu-ortam'),obj('cpu'),0)]:
        check(env['dosya_listesi_sha256']==digest(manifest) and env['surum']=='AQUA-V5.4','V5.4 aday')
        check(env['motor']==motor and not env['tidl_hatasi'] and env['sha256']==read('resmi-ortam')['sha256'],motor)
        e=r['ek_metrikler']
        check(r['ornek_sayisi']==500 and e['tidl_dogrulanan_cagri']==n and not e['tidl_yedek_cpu'],'V5.4 motor')
        check(e['gorunur']==e['isabet']==430 and e['susuz_kare']==60 and e['kapali']==10,'V5.4 isabet')
        check(e['erken_uyari']==e['gecis']==2 and not any(e[x] for x in
              ('yanlis','susuz_sahte_olcum','susuz_takip_olcum','kapaliyken_olcum')),'V5.4 olaylar')
        runs=obj('sinir-'+motor)
        old=json.loads((PROJECT/'docs/o1-03-v53'/('renk-'+motor+'.json')).read_text())
        check(len(runs)==6,'V5.4 set sayısı')
        for i,(a,b,count) in enumerate(zip(runs,obj('sinir-cpu'),[384,256,256,192,288,288])):
            check(a['sha256']==b['sha256'] and a['engine']==motor and a['tol_cm']==.5,'V5.4 girdiler')
            check(a['versions']==['v52','v53','v54'] and a['calls']==count==sum(map(len,a['rows'].values())),'V5.4 çağrı')
            if i<4:
                check(a['sha256']==old[i]['sha256'] and a['set']==old[i]['set'],'aynı geliştirme karesi')
                check(a['rows'].keys()==old[i]['v53']['groups'].keys(),'V5.4 gruplar')
            for name,rows in a['rows'].items():
                arr=np.asarray(rows)
                check(arr.shape==(len(rows),3) and np.isin(arr,[0,1,2,3]).all(),'V5.4 satırlar')
                check(np.all((arr[:,2]==0)|(arr[:,2]==arr[:,0])),'yeni aday eklenmedi')
                if i<4:
                    for j,version in enumerate(('v52','v53')):
                        g=old[i][version]['groups'][name]
                        col=arr[:,j]
                        check(len(col)==g['frames'] and (col!=0).sum()==g['read'] and
                              (col==1).sum()==g['hits'] and (col==2).sum()==g['false_read'],version+' '+name)
        cast=np.array(runs[0]['rows']['renkli_golge']+runs[1]['rows']['renkli_golge'])
        check(cast.shape==(128,3),'renkli gölge sayısı')
        print(motor,'· V5.2/5.3/5.4 renkli gölge hataları',(cast==2).sum(axis=0).tolist())
        for name in ('bulanik_su','parlak_su'):
            arr=np.array(runs[2]['rows'][name])
            check(np.all(arr[arr[:,0]==1,2]==1),'geri kazanım '+name)
    total=0
    prev=read('kiyas')
    for key,folder in (('v5','kuru'),('v51','kismi')):
        for name,case in obj('mac-'+folder)['kayitlar'].items():
            check(case['girdi_sha256']==prev['girdi'][name] and
                  case[key]['iz_sha256']==prev['turlar']['cpu'][0]['kayitlar'][name]['iz_sha256'],name+' iz')
            total+=case[key]['olcum_kare']
    check(total==1695,'V5.4 referanslı kayıt uzunluğu')


def verify55():
    base=PROJECT/'docs/o1-03-v55'
    def obj(name):
        return json.loads((base/(name+'.json')).read_text(encoding='utf-8'))
    manifest=(base/'aday.sha256').read_bytes()
    for line in manifest.decode().splitlines():
        h,rel=line.split('  ',1)
        # A minimal test README was used on the remote device.
        source=base/'kart-README.txt' if rel=='README.md' else PROJECT/rel
        if rel=='LICENSE':
            source=base/'kaynak-v55/LICENSE.txt'
        check(digest(source.read_bytes())==h,'V5.5 '+rel)
    status=obj('durum')
    check(status['durum']=='basarili' and all(obj('sonuc')[k]==v for k,v in status['sonuc'].items()),'V5.5 betik')
    sizes=[384,256,256,192,288,288,288,192,288,288,288]
    names=['varied','postfreeze','new53','paired','extra54','repeat54','new55','alternate','repeat55','final55','reserve55']
    check(sum(sizes)==3008,'V5.5 örnek toplamı')
    standard=obj('mac-standart')
    for name,frames,hits in [('a1',273,5),('a2',511,19),('a3',456,0),('b1',313,14),('b2',198,9)]:
        case=standard[name]
        check(case['v54']==case['v55'] and case['v55']['n']==frames and case['v55']['olcum']==hits,
              'V5.5 gerçek kayıt özeti '+name)
    check(standard['a1']['v55']['alarm_kare']==0,'V5.5 kuru kontrol')
    for motor,env,r,n in [('tidl8',obj('ortam'),obj('sonuc'),500),('cpu',obj('cpu-ortam'),obj('cpu'),0)]:
        check(env['dosya_listesi_sha256']==digest(manifest) and env['surum']=='AQUA-V5.5','V5.5 aday')
        check(env['motor']==motor and not env['tidl_hatasi'] and env['sha256']==read('resmi-ortam')['sha256'],motor)
        e=r['ek_metrikler']
        check(r['ornek_sayisi']==500 and e['tidl_dogrulanan_cagri']==n and not e['tidl_yedek_cpu'],'V5.5 motor')
        check(e['gorunur']==e['isabet']==430 and e['susuz_kare']==60 and e['kapali']==10,'V5.5 isabet')
        check(e['erken_uyari']==e['gecis']==2 and not any(e[x] for x in
              ('yanlis','susuz_sahte_olcum','susuz_takip_olcum','kapaliyken_olcum')),'V5.5 olaylar')
        runs=obj('gecis-'+motor)
        old=json.loads((PROJECT/'docs/o1-03-v54'/('sinir-'+motor+'.json')).read_text())
        check(len(runs)==len(sizes) and len({a['sha256'] for a in runs})==len(runs),'V5.5 gruplar')
        check([a['set'] for a in runs]==names,'V5.5 grup sırası')
        for i,(a,b,count) in enumerate(zip(runs,obj('gecis-cpu'),sizes)):
            check(a['rows'].keys()==b['rows'].keys(),'V5.5 karşılaştırılan sahneler')
            if i>=len(old):
                labels={'golge','su'} if names[i]=='alternate' else {'golge','bulanik','parlak'}
                check(set(a['rows'])==labels and all(len(v)==96 for v in a['rows'].values()),'V5.5 yeni örnekler')
            check(a['sha256']==b['sha256'] and a['set']==b['set'] and a['engine']==motor and a['tol_cm']==.5,'V5.5 girdiler')
            check(a['versions']==['v54','v55'] and a['calls']==count==sum(map(len,a['rows'].values())),'V5.5 çağrı')
            if i<len(old):
                check(a['sha256']==old[i]['sha256'] and a['set']==old[i]['set'],'V5.4 girdi tekrarı')
                check(a['rows'].keys()==old[i]['rows'].keys(),'V5.4 grup tekrarı')
            for name,rows in a['rows'].items():
                arr=np.asarray(rows)
                dry='golge' in name or name=='ince_iz'
                check(arr.shape==(len(rows),2) and np.isin(arr,[0,2] if dry else [0,1,3]).all(),'V5.5 satırlar')
                if i<len(old):
                    reference=np.asarray(old[i]['rows'][name])
                    check(np.array_equal(arr[:,0],reference[:,2]),'V5.4 kararları '+name)
                    check(np.all((arr[:,1]==0)|(arr[:,1]==reference[:,0])),'V5.2 adayı '+name)
        repeat=runs[5]['rows']
        shadow=np.array(repeat['golge'])
        blurred=np.array(repeat['bulanik'])
        check(shadow.shape==blurred.shape==(96,2),'tekrar grubu')
        check((shadow[:,0]==2).sum()==(19 if motor=='cpu' else 20),'V5.4 gölge hataları')
        check(not shadow[:,1].any(),'V5.5 tekrar grubunda gölge')
        check(repeat['bulanik'][21]==([0,1] if motor=='cpu' else [1,1]),'bulanık su 22')
        check((blurred==1).sum(axis=0).tolist()==([60,61] if motor=='cpu' else [59,59]),
              'V5.5 bulanık su isabetleri')
        check((np.array(repeat['parlak'])==1).sum(axis=0).tolist()==[86,86],'V5.5 parlak su')
        for group in ('bulanik','parlak'):
            check(all(now==1 for before,now in repeat[group] if before==1), 'V5.5 korunan kareler')
        print(motor,'· V5.4 → V5.5 gölge hataları',(shadow==2).sum(0).tolist(),
              '· bulanık su isabeti',(blurred==1).sum(0).tolist())
    total=0
    prev=read('kiyas')
    for key,folder in (('v5','kuru'),('v51','kismi')):
        for name,case in obj('mac-'+folder)['kayitlar'].items():
            check(case['girdi_sha256']==prev['girdi'][name] and
                  case[key]['iz_sha256']==prev['turlar']['cpu'][0]['kayitlar'][name]['iz_sha256'],name+' iz')
            total+=case[key]['olcum_kare']
    check(total==1695,'V5.5 referanslı ölçümler')


def verify56():
    base=PROJECT/'docs/o1-03-v56'
    for line in (base/'kaynak.sha256').read_text().splitlines():
        h,rel=line.split('  ',1)
        check(digest((PROJECT/rel).read_bytes())==h,'V5.6 '+rel)
    traces=read('izler')
    for name in ('cpu','tidl8','mac'):
        engine='cpu' if name=='mac' else name
        output=json.loads((base/(name+'.json')).read_text())
        expected={'a1','a2','a3'} if name!='mac' else {'a1','a2','a3','b1','b2'}
        check(set(output)==expected,'V5.6 kayıt listesi')
        for ident,entry in output.items():
            rows=[x[:4] for x in traces[engine][ident]]
            check(entry['motor']==engine and entry['olcum_kare']==len(rows),'V5.6 motor')
            check(digest(json.dumps(rows,separators=(',',':')).encode())==entry['iz_sha256'],'V5.6 ana karar')
            check(sum(x[1] is not None for x in rows)==entry['okunan'],'V5.6 okunan')
            aux=dict(entry['ek'])
            check(len(aux)==len(entry['ek'])==(16 if ident=='a2' else 0),'V5.6 yardımcı')
            check(aux.keys()<={x[0] for x in rows if x[1] is None},'V5.6 yalnız eksik kareler')
            points=[(x[0],x[1]) for x in rows if x[1] is not None]
            for t,v in aux.items():
                check(0<=v<=15 and abs(v-np.interp(t,*zip(*points)))<=.481,'V5.6 komşu kontrolü')
    print('V5.6 · O1-03 CPU ve TIDL8, Mac CPU · 16 yardımcı okuma, ana karar izleri aynı')


def verify():
    verify56()
    verify55()
    verify54()
    verify53()
    verify52()
    official = read('resmi-sonuc')
    context = read('resmi-ortam')
    status = read('resmi-durum')
    check(status['durum']=='basarili', 'çalışma durumu')
    check(all(official[k]==v for k,v in status['sonuc'].items()), 'sonuç dosyaları')
    check(context['motor']=='tidl8' and not context['tidl_hatasi'], 'motor')
    manifest = (DOC / 'aday.sha256').read_bytes()
    check(context['dosya_listesi_sha256']==digest(manifest), 'aday özeti')
    for line in manifest.decode().splitlines():
        h, rel = line.split('  ',1)
        # The old V5.1 manifest references five superseded modules.
        # Their current versions are verified against the V5.2 run above.
        if rel in ('src/aqua.py','src/prova.py','src/algila.py','src/girdi.py','src/server.py'):
            check(digest((DOC/'kaynak-v51'/(Path(rel).name+'.txt')).read_bytes())==h,'V5.1 '+rel)
            continue
        if rel.startswith(('src/', 'model/', 'test-seti/yapay/', 'test-seti/ek/')) or rel in (
                'training/saha_v5.py', 'training/kararlilik51.py', 'degerlendir.sh'):
            check(digest((PROJECT/rel).read_bytes())==h, rel)
    for file,h in context['sha256'].items():
        paths = list((PROJECT / ('model' if file.endswith('onnx') else 'test-seti')).rglob(file))
        check(len(paths)==1 and digest(paths[0].read_bytes())==h, file)
    extra=official['ek_metrikler']
    check(extra['tidl_dogrulanan_cagri']==official['ornek_sayisi']==500 and not extra['tidl_yedek_cpu'], 'TIDL8')
    check(extra['gorunur']+extra['kapali']+extra['susuz_kare']==500, 'paydalar')
    check(official['metrik_degeri']==extra['isabet']/extra['gorunur'], 'metrik')

    runs=read('kiyas')
    rows=read('izler')
    totals=read('toplu')
    for motor,clips in rows.items():
        timings=[]
        expected=totals[motor]['tum_turlar']
        check(set(clips)=={'a1','a2','a3','b1','b2'}, motor)
        for n in range(3):
            run=runs['turlar'][motor][n]
            check(run['tidl_dogrulanan']==(1695 if motor=='tidl8' else 0), 'çağrılar')
            trial=[]
            for name,clip in clips.items():
                summ=run['kayitlar'][name]
                common=[row[:4] for row in clip]
                h=digest(json.dumps(common,separators=(',',':')).encode())
                check(h==summ['iz_sha256'], name+' karar izi')
                check(len(common)==summ['olcum_kare'], name+' kare')
                check(sum(a[1] is not None for a in common)==summ['okunan'], name+' okunan')
                for state,t in summ['ilk'].items():
                    check(next((a[0] for a in common if a[2]==state),None)==t, name+' '+state)
                trial.extend(a[4+n*2:6+n*2] for a in clip)
            check(len(trial)==1695, 'örnek sayısı')
            check(round(float(np.mean(np.array(trial)[:,0])),4)==run['gercek_ms']['ortalama'], 'ortalama')
            timings.extend(trial)
        ms,cnn=np.array(timings).T
        check(len(ms)==expected['n']==5085 and int(sum(ms>200))==expected['gec'], 'süre aşımı')
        values=[ms.mean(),np.percentile(ms,95),ms.max(),cnn.mean()]
        check(np.allclose(values,[expected[k] for k in ('ort_ms','p95_ms','maks_ms','cnn_ort_ms')],atol=1e-6,rtol=0),'gecikme')
    for name,d in runs['karsilastirma'].items():
        a,b=rows['cpu'][name],rows['tidl8'][name]
        check([x[0] for x in a]==[x[0] for x in b],name+' zaman dizisi')
        check(sum(x[2]!=y[2] for x,y in zip(a,b))==d['durum_farki'],name+' karar farkı')
    health=read('kararlilik')
    check(health['sure']>=1800 and health['kare']==9000,'kararlılık süresi')
    samples=read('izleme')['satirlar']
    check(samples[-1][1:3]==[health['kare'],health['cagri']], 'son örnek')
    check(samples[-1][6]==health['gec'], 'aşım sayacı')
    for i,sensor in enumerate(health['sicaklik']):
        check(max(s[8+i] for s in samples)==sensor['maks'], 'sıcaklık')
    print('V5.1 arşivi doğrulandı · 500 yapay kare, 10.170 karşılaştırma ölçümü, 9.000 kararlılık karesi')


if __name__=='__main__':
    verify()
