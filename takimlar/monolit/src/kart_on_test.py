'''RESCUE VLA replay benchmark. No actuators, no sensor capture, no downloads.'''
import argparse, hashlib, json, os, platform, resource, socket, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUTS = 'ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask feature_valid'.split()
OUTPUTS = 'action_logits target_logits action_mask target_mask score_available hidden_out'.split()
FILES = {
    'model': ('rescue_vla_masked_initial_v2.onnx','c504bc1adf775df5c444338e32d61fbc545ffe32f836eeaaf2cad724d7783427'),
    'replay': ('masked_v2_board_replay.npz','5057cbe7866d9793d5c3112e681443eeb32ab708c93e178f51974c6887ea7a01')
}
def check(test, msg):
    if not test:
        raise RuntimeError(msg)

def isolation():
    names = sorted(n for _, n in socket.if_nameindex())
    print('Network interfaces:', names, 'namespace:', os.readlink('/proc/self/ns/net'))
    check(names == ['lo'], 'Isolation required: expected only loopback')
    with open('/proc/net/route') as f:
        routes = f.readlines()[1:]
    check(not any(x.split()[1]=='00000000' for x in routes if x.strip()), 'Default IPv4 route exists')
    print('Only loopback present, no default IPv4 route')

def compare(got, ref):
    check(got.shape == ref.shape and got.dtype == ref.dtype, 'Output shape/type mismatch')
    if got.dtype == np.bool_:
        return np.array_equal(got,ref), 0.
    check(np.isfinite(got).all() and np.isfinite(ref).all(), 'Non-finite model or reference values')
    return np.allclose(got,ref,rtol=1e-4,atol=1e-4), float(np.max(np.abs(got-ref)))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--isolated',action='store_true',help='require loopback-only network')
    args=ap.parse_args()
    print('RESCUE-VLA | Recorded inputs | CPU inference | no motion')
    dt=Path('/proc/device-tree/model')
    print('Device:',dt.read_bytes().rstrip(b'\0').decode(errors='replace') if dt.is_file() else 'unknown',platform.machine())
    if args.isolated:
        isolation()
    else:
        print('Preflight only: network isolation NOT checked')
    report=json.loads((ROOT/'model/EXPORT_REPORT.json').read_text())
    for key,(file,digest) in FILES.items():
        check(hashlib.sha256((ROOT/("model" if key=="model" else "test-seti")/file).read_bytes()).hexdigest()==digest==report[key+'_sha256'], 'SHA256 mismatch: '+file)
        print('SHA256 OK',file)
    cases=report['board_cases']
    check(len(cases)==len(set(cases))==10 and 'v4_current' in cases,'Unexpected case list')
    import onnxruntime as ort
    print('ORT',ort.__version__,'available:',ort.get_available_providers())
    s=ort.InferenceSession(str(ROOT/'model'/FILES['model'][0]),providers=['CPUExecutionProvider'])
    print('Session:',s.get_providers(),'| TIDL not requested')
    check([v.name for v in s.get_inputs()]==INPUTS and [v.name for v in s.get_outputs()]==OUTPUTS,'Model interface mismatch')
    passed=0
    with np.load(ROOT/'test-seti'/FILES['replay'][0],allow_pickle=False) as z:
        print('Replay parity | float atol=rtol=1e-4 | boolean exact')
        for case in cases:
            feed={k:z[case+'__in__'+k] for k in INPUTS}
            start=time.perf_counter()
            got=s.run(OUTPUTS,feed)
            elapsed=(time.perf_counter()-start)*1000
            bad=[]
            maximum=0.
            for k,y in zip(OUTPUTS,got):
                ok,error=compare(y,z[case+'__out__'+k])
                maximum=max(maximum,error)
                if not ok: bad.append(k)
            passed+=int(not bad)
            print('%-18s %8.2f ms  max_abs=%.3g  %s'%(case,elapsed,maximum,'FAIL '+','.join(bad) if bad else 'PASS'),flush=True)
            if case=='v4_current':
                current=feed
                print('Current raw action logits:',np.round(got[0][0],4),'argmax:',int(got[0].argmax()),'export reference:',report['v4_prediction'])
    print('Reference agreement: %d/10 (not task accuracy)'%passed)
    s.run(OUTPUTS,current)
    times=[]
    for _ in range(20):
        start=time.perf_counter()
        s.run(OUTPUTS,current)
        times.append(1000*(time.perf_counter()-start))
    print('v4_current | 20 runs | inference only | median %.2f ms | p95 %.2f ms | %.2f runs/s'%(np.median(times),np.percentile(times,95),1000/np.mean(times)))
    print('Process peak RSS: %.1f MiB'%(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    if args.isolated: isolation()
    check(passed==10,'Reference mismatch')
    print('ISOLATED_CPU_REPLAY_PASS' if args.isolated else 'CPU_PREFLIGHT_PASS')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print('TEST FAILED:',type(exc).__name__,exc,file=sys.stderr)
        sys.exit(1)
