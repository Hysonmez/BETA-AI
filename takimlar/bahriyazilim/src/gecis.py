"""Compare long and compact transitions around a possible water line.

This is a model of a single RGB profile, not an assurance of water.
Both profiles include a separate ridge and a smooth background.
"""
import numpy as np
from algila import locate
from optik import masked_logits
from renk import is_cast
from sinir import ProfileCNN, shade_profile
from girdi import H, W

_COLS = np.arange(10)
_RADIUS = np.arange(-12, 13)
_SMOOTH = np.arange(-3, 4)
_Y = np.arange(-23, 24)
_T = _Y.astype(np.float64)
_BASE = np.stack((np.ones(47), _T/23, (_T/23)**2), axis=1)
# Eliminate a quadratic illumination trend once for all fits.
_FLAT = np.eye(47) - _BASE @ np.linalg.pinv(_BASE)
_DAMPING = .01*np.eye(4)
_SAMPLES = _T[None, :] + np.array([[-.85], [0.], [.85]])
_WEIGHTS = np.array([.25, .5, .25])
_LO = np.array([-6., .18, -6., .45])
_HI = np.array([6., 8., 6., 4.])


def _fit(light, hue, initial, broad):
    """Variable projection. Optimize centres and widths, solve amplitudes exactly."""
    state = initial
    best = np.inf
    result = None
    for _ in range(8):
        center, width, offset, spread = state
        if broad:
            # Average a long-tailed edge over neighbouring sample positions.
            v = (_SAMPLES-center)/width
            q = .5 + (_WEIGHTS @ np.arctan(v))/np.pi
            deriv = 1/(np.pi*width*(1+v*v))
            dc = -(_WEIGHTS @ deriv)
            dw = -(_WEIGHTS @ (deriv*v))
        else:
            u = (_T-center)/width
            q = .5 + .5*np.tanh(u)
            dc = -2*q*(1-q)/width
            dw = dc*u
        k = (_T-offset)/spread
        ridge = np.exp(-.5*k*k)
        # Fit brightness and projected colour jointly. The neutral ridge
        # changes brightness only. Remove the colour intercept by centring.
        basis = _FLAT @ np.stack((q, ridge), axis=1)
        inverse = np.linalg.pinv(basis)
        level, amp = inverse @ light
        q0 = q-q.mean()
        hue_scale = (q0 @ hue)/(q0 @ q0)
        dl = light-basis @ np.array([level, amp])
        dh = hue-hue_scale*q0
        cost = dl@dl + dh@dh
        if cost < best:
            best = cost
            result = (cost, center, width, offset, amp, level)
        # Project out the linear terms before a bounded Gauss-Newton step.
        jl = _FLAT @ np.stack((level*dc, level*dw, amp*ridge*k/spread,
                               amp*ridge*k*k/spread), axis=1)
        jl -= basis @ (inverse @ jl)
        jc = np.stack((dc, dw), axis=1)*hue_scale
        jc -= jc.mean(axis=0)
        jc -= np.outer(q0, (q0@jc)/(q0@q0))
        gram = jl.T @ jl + _DAMPING
        gram[:2, :2] += jc.T @ jc
        rhs = jl.T @ dl
        rhs[:2] += jc.T @ dh
        step = np.linalg.solve(gram, rhs)
        state = np.clip(state+np.clip(step, -1, 1), _LO, _HI)
        if step@step < 1e-8:
            break
    return result


def transition(profile):
    """Return -1 for a broad shadow, +1 for a distinct edge, 0 if uncertain."""
    light = profile.mean(axis=1)
    high = profile[:6].mean(axis=0)
    delta = high-profile[-6:].mean(axis=0)
    loss = delta.mean()
    axis = delta-loss
    energy = axis@axis
    if (loss < 4 or energy < 2 or np.ptp(delta)>1.3*loss or
            light.max()-high.mean()>5):
        return 0
    hue = (high-profile)@axis / np.sqrt(energy)
    fraction = hue/np.sqrt(energy)
    # A sharp step with two stable plateaus is not a broad transition.
    # Do not reject a clear interface just because the ridge fits well.
    sharp = (np.diff(fraction[15:32]).max() > .5 and
             np.max(np.abs(fraction[:15])) < .05 and
             np.max(np.abs(fraction[-15:]-1)) < .05)
    f = np.clip(fraction[16:31], 0, 1)
    center = np.clip(7.5-f.sum(), -4, 4)
    middle = light[16:31]-high.mean()+loss*f
    direction = -1 if -middle.min()>middle.max() else 1
    weights = np.maximum(direction*middle-2, 0)
    offset = _T[16:31]@weights/max(1., weights.sum())
    initial = np.array([center, 1., offset, 1.6])
    lum = _FLAT @ light
    chroma = hue-hue.mean()
    broad = _fit(lum, chroma, initial, True)
    tight = _fit(lum, chroma, initial, False)
    err, _, width, _, dip, drop = broad
    other, peak, span, rim, _, _ = tight
    # Require a substantial residual reduction for narrow casts. A wider
    # penumbra is stronger evidence. Leave poorly fitted profiles alone.
    if not sharp and dip < -6 and drop < -5 and (
            (width>.27 and err<8 and err<.85*other) or
            (width>1.1 and err<12 and err<.95*other)):
        return -1
    if other<3 and err>3*other and span<1.6 and abs(peak-rim)>.2:
        return 1
    return 0


def aligned(image, logits, row):
    ys = np.clip(int(row)+_RADIUS, 0, H-1)
    centers = ys[logits[ys].argmax(axis=0)]
    use = (logits[centers,_COLS]>.6) & (centers>=23) & (centers<H-23)
    if use.sum()<5:
        return 0
    values = image.reshape(H, 10, W//10, 3)
    # Quantization may shift individual network peaks by one row.
    # Re-align the optical check on the 1-2-1 smoothed local minimum.
    # Keep the original network position for the level measurement.
    peaks = centers[use]
    cols = _COLS[use,None]
    nearby = values[peaks[:,None]+_SMOOTH,cols].mean(axis=(2,3))
    smooth = nearby[:,:-2]+2*nearby[:,1:-1]+nearby[:,2:]
    shifts = smooth.argmin(1)-2
    # A coherent displacement of the dark band relative to the network
    # edge is an optical offset. Preserve it instead of rounding each
    # strip independently. Only correct isolated peak jitter.
    if np.all(shifts > 0) or np.all(shifts < 0):
        aligned_rows = peaks
    else:
        aligned_rows = np.clip(peaks+shifts,23,H-24)
    window = values[aligned_rows[:,None]+_Y,cols]
    return transition(window.mean(axis=(0,2)))


class TransitionCNN(ProfileCNN):
    def decode(self, z, context):
        rejected, image = context
        logits = masked_logits(z, rejected)
        row, score, note = locate(logits)
        if getattr(self, 'explain_panel', False):
            from panel6 import explain
            self.evidence = explain(z,logits,row)
        if row is None:
            return row, score, note
        prior = is_cast(image, logits, row)
        decision = aligned(image, logits, row)
        if decision<0:
            return None, 0., 'Yayvan gölge geçişi'
        # A compact edge can only restore a V5.3 candidate. Never create
        # a new line, or change its height, based on the optical fit.
        if (prior or decision==0) and shade_profile(image, logits, row, prior):
            return None, 0., 'Gölge ve yüzey ayrıştırılamadı'
        return row, score, note
