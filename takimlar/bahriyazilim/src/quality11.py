"""Select an actual, timestamped sample *after* a 900 ms acquisition window."""
from dataclasses import dataclass
import numpy as np
from .task import ROOT

CAP = 16
WIDTH = 4
DEADLINE = 0.900
LIMIT = 1.5

@dataclass(frozen=True)
class Choice:
    index: int
    age_s: float
    reason: str


def _times(times):
    t = np.asarray(times, dtype=float)
    if (t.ndim != 1 or not 1 <= len(t) <= CAP or not np.isfinite(t).all()
            or t[0] < 0 or t[-1] > DEADLINE + 1e-8 or np.any(np.diff(t) <= 0)):
        raise ValueError('invalid acquisition times')
    return t


def verified(times, rms, *, available=None):
    """First completed 100 ms measurement inside budget. No future approval."""
    t = _times(times)
    y = np.asarray(rms, float)
    if y.shape != t.shape or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('invalid angular speed')
    mask = np.ones(len(y), bool) if available is None else np.asarray(available)
    if mask.dtype != np.bool_ or mask.shape != t.shape:
        raise ValueError('invalid validity flags')
    good = np.flatnonzero(mask & (y <= LIMIT))
    if not len(good):
        return None
    return Choice(int(good[0]), 0., 'completed_within_budget')


def features(v, gyro):
    """Candidate features from the same completed buffer, including its median.
    v = horizontal/vertical DVL at native timestamps, gyro = last 100 ms RMS.
    No reference values, coordinates, timestamps, voyage labels or target error.
    """
    v, gyro = np.asarray(v, float), np.asarray(gyro, float)
    if (v.ndim != 2 or v.shape[1] != 3 or not 1 <= len(v) <= CAP or
            gyro.shape != (len(v),) or not np.isfinite(v).all() or
            not np.isfinite(gyro).all() or (gyro < 0).any()):
        raise ValueError('invalid sensor buffer')
    xy = v[:, :2]
    med = np.median(xy, axis=0)
    avg = np.mean(xy, axis=0)
    diff = xy - med
    norm = lambda a: np.linalg.norm(a, axis=-1)
    repeat = lambda x: np.broadcast_to(x, xy.shape)
    # All features are in the vessel frame. Auxiliary norms include sign-invariant cues.
    x = np.column_stack([xy, repeat(med), repeat(avg), diff, xy-avg,
                         np.abs(xy), np.abs(diff), norm(xy), norm(diff),
                         norm(xy-avg), (xy*diff).sum(1),
                         np.full(len(v), norm(med)), np.full(len(v), norm(avg)),
                         v[:,2], np.abs(v[:,2]), np.log1p(gyro),
                         np.log1p(gyro) - np.median(np.log1p(gyro))])
    return x.astype('f')


def transform(x, scale):
    z = np.clip(x / scale, -4, 4)
    return np.maximum(np.concatenate((z, -z), axis=-1), 0).astype('f')


def pack(x):
    """One column per distinct candidate. The 1x1 convolutions do not mix cells."""
    if x.ndim != 2 or x.shape[1] != 48 or not 1 <= len(x) <= CAP or not np.isfinite(x).all():
        raise ValueError('invalid feature matrix')
    a = np.zeros((1,48,CAP), dtype='f')
    a[0,:,:len(x)] = x.T * 16.
    return a.reshape(1,48,WIDTH,WIDTH)


class Scorer:
    def __init__(self, engine='cpu', folder=None):
        import onnxruntime as ort
        from pathlib import Path
        self.engine = engine
        if engine not in ('cpu','tidl8','tidl16'):
            raise ValueError('unknown engine')
        self.cfg = dict(np.load(ROOT/'model/quality11.npz', allow_pickle=False))
        opt = ort.SessionOptions()
        opt.inter_op_num_threads = opt.intra_op_num_threads = 1
        providers = ['CPUExecutionProvider']
        args = [{}]
        if engine != 'cpu':
            art = Path(folder or ROOT/'model'/('quality-'+engine)).resolve()
            if ('TIDLExecutionProvider' not in ort.get_available_providers()
                    or not list(art.glob('*_net.bin')) or not list(art.glob('*_io_*.bin'))):
                raise RuntimeError('TI provider or compiled artifacts unavailable')
            providers.insert(0, 'TIDLExecutionProvider')
            args.insert(0, dict(artifacts_folder=str(art),debug_level=0))
        self.net = ort.InferenceSession(str(ROOT/'model/quality11.onnx'), sess_options=opt,
                                        providers=providers, provider_options=args)
        self.net.disable_fallback()
        if self.net.get_providers()[0] != providers[0]:
            raise RuntimeError('provider fallback')

    def infer(self, tensor):
        a = self.net.run(None, {'x':tensor})[0]
        if a.shape != (1,4,4,4) or not np.isfinite(a).all():
            raise RuntimeError('invalid quality network output')
        return a[0,0].ravel()

    def scores(self, x):
        return self.infer(pack(transform(x, self.cfg['scale'])))[:len(x)]

    def choose(self, times, velocity, gyro):
        t = _times(times)
        if len(velocity) != len(t):
            raise ValueError('sample count')
        scores = self.scores(features(velocity, gyro))
        i = int(scores.argmin())
        return Choice(i, max(0.,DEADLINE - float(t[i])), 'archived_velocity')
