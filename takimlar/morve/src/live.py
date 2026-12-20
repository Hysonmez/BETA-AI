"""Interactive offline terminal. Optional browser display only binds to loopback."""
from pathlib import Path
import argparse, json, sys, time
from collections import deque
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
from predict import Tracker, load_bundle, load_rows, HORIZONS
from sense import discover, stream

ROOT=Path(__file__).resolve().parents[1]
TR=timezone(timedelta(hours=3))


def packet(row):
    return {k:row.get(k) for k in ('t','ns','max_C','hdc2010_temp','hdc2010_rh','fan1','cpu_pct',
                                    'soc_main0','soc_main1','soc_main2','pred','resolved','mode')}


def clock(ns):
    return datetime.fromtimestamp(ns/1e9,TR).strftime('%H:%M:%S') if ns>10**17 else f'+{ns/1e9:.0f}s'


def terminal(row,tag):
    def val(x,unit='',n=2):
        return '---' if x is None else f'{x:.{n}f}{unit}'
    out=['MORVE   /   ThermoSense     '+tag+'   '+clock(row['ns']),
         'SoC max '+val(row['max_C'],' C')+'     CPU '+val(row.get('cpu_pct'),'%',1)+
         '     RH '+val(row['hdc2010_rh'],'%')+'     Fan '+val(row['fan1'],' rpm',0),
         'Ufuk       Gelecek      Eski tahmin      Gerceklesen    Mutlak hata']
    for h in HORIZONS:
        done=row['resolved'].get(str(h),{})
        v=[row['pred'].get(str(h)),done.get('prediction'),done.get('actual'),done.get('abs_error')]
        out.append(f'+{h:2}s   '+''.join(f'{val(y," C",3):>15}' for y in v))
    return '\n'.join(out)


def page(payload):
    source=(Path(__file__).parent/'dashboard.html').read_text(encoding='utf8')
    return source.replace('/*DATA*/null',json.dumps(payload,ensure_ascii=True,allow_nan=False).replace('<',r'\u003c'))


def serve(get_rows,port):
    class Screen(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ('/','/samples'):
                return self.send_error(404)
            if self.path=='/':
                body=page(None)
                ctype='text/html'
            else:
                body=json.dumps(get_rows(),allow_nan=False)
                ctype='application/json'
            data=body.encode('utf8')
            self.send_response(200)
            self.send_header('Content-Type',ctype+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(data)
        def log_message(self,*args):
            pass
    app=ThreadingHTTPServer(('127.0.0.1',port),Screen)
    print(f'http://127.0.0.1:{app.server_port}/',flush=True)
    return app


def replay(path,model):
    tracker=Tracker(model)
    rows=[]
    for sample in load_rows(path):
        rows.append(packet({**sample,**tracker.step(sample)}))
    return {'replay':True,'rows':rows,'stage':model['stage'],'models':names(model)}


def names(model):
    return {h:m['method']+('_'+m['mode'] if m.get('mode') else '') for h,m in model['models'].items()}


def follow(path):
    """View the mirrored O1 stream unmodified. The browser does not run a predictor."""
    rows,models=[],{}
    ended=False
    if path.is_file():
        with path.open(encoding='utf8') as f:
            for line in f:
                if not line.endswith('\n'):
                    continue
                item=json.loads(line)
                if item['event']=='channels':
                    models={k:v['learned'] for k,v in (item.get('model') or {}).items()}
                elif item['event']=='sample':
                    if 'max_C' not in item:
                        from predict import hottest
                        item['max_C']=hottest(item)
                    rows.append(packet(item))
                elif item['event']=='finish':
                    ended=True
    return {'replay':False,'rows':rows[-160:],'models':models,'ended':ended,
            'stage':'validation_locked' if models else 'capture'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=ROOT/'model'/'forecast.json')
    m=p.add_mutually_exclusive_group()
    m.add_argument('--replay',type=Path)
    m.add_argument('--follow',type=Path)
    p.add_argument('--export',type=Path)
    p.add_argument('--port',type=int)
    p.add_argument('--seconds',type=int)
    args=p.parse_args()
    if args.follow:
        serve(lambda:follow(args.follow),args.port or 8765).serve_forever()
        return
    model=load_bundle(args.model)
    if args.replay:
        res=replay(args.replay,model)
        if args.export:
            args.export.write_text(page(res),encoding='utf8')
        else:
            print(terminal(res['rows'][-1],'REPLAY'))
        return
    if args.export:
        p.error('Use --replay for static export')
    if model['stage']!='validation_locked':
        p.error('A trained validation-locked model is needed for live operation')
    if not sys.platform.startswith('linux'):
        p.error('Live sensors require O1 Linux')
    import os
    if os.geteuid()==0 or os.uname().machine!='aarch64':
        p.error('Use a normal account on the O1')
    tracker=Tracker(model)
    buf=deque(maxlen=160)
    if args.port is not None:
        app=serve(lambda:{'replay':False,'rows':list(buf),'models':names(model),'stage':model['stage']},args.port)
        Thread(target=app.serve_forever,daemon=True).start()
    for row in stream(discover(),args.seconds):
        row.update(tracker.step(row))
        buf.append(packet(row))
        print(('\033[H\033[2J' if sys.stdout.isatty() else '')+terminal(row,'LIVE'),flush=True)

if __name__=='__main__':
    main()
