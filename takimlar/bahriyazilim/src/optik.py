"""Reference-free V5.2 optical checks. No labels, clip ID or timing inputs."""
import numpy as np
from algila import CNN, locate
from girdi import H, from_strips, strip_means

# Sample two 3-row strips away from the usual narrow meniscus. Saturate
# indices rather than wrapping the top rim to the bottom of the tank.
_Y = np.arange(H)
_ABOVE = np.maximum(_Y-7,0)
_BELOW = np.minimum(_Y+7,H-1)
_PREV = np.maximum(_Y-1,0)
_NEXT = np.minimum(_Y+1,H-1)


def optical_input(rgb):
    s = strip_means(rgb)
    smooth = (s[:,_PREV]+s+s[:,_NEXT])*(1/3)
    a, b = smooth[:,_ABOVE], smooth[:,_BELOW]
    avg = s.mean(axis=0)
    above, below = a.mean(axis=0), b.mean(axis=0)
    # Fold glints above BOTH neighbours into a bounded dark ridge. Use
    # the same correction on all channels to preserve colour differences.
    excess = np.maximum(0,avg-np.maximum(above,below))
    correction = np.where(excess>4,excess+np.minimum(excess,32),0)
    corrected = np.clip(s-correction[None,:,:],0,255)
    # A narrow mark goes back to its original shade on the far side.
    depth = np.minimum(above,below)-avg
    unsupported = ((depth>4) | (excess>4)) & (
        np.abs(above-below)<np.maximum(2.,np.maximum(.12*depth,.07*excess)))
    # A sharp neutral drop can be a shadow with a dark rim. Without colour
    # change or a glint, withhold such strong transitions in a single frame.
    # Tinted illumination usually changes colour over several rows, whereas
    # the interface changes it relatively abruptly. Check the fraction of
    # chromatic change carried by the steepest neighbouring row pair.
    change = np.ptp(a-b,axis=0)
    edge = np.ptp(s-s[:,_PREV],axis=0)
    strongest = edge.copy()
    for j in range(1,4):
        np.maximum(strongest[j:],edge[:-j],out=strongest[j:])
        np.maximum(strongest[:-j],edge[j:],out=strongest[:-j])
    weak = (change<3.) | ((strongest<.5*change) & (change<.55*(above-below)))
    shade = weak & (above-below>.075*np.maximum(above,160)) & (depth>4)
    return from_strips(corrected), unsupported | shade


def masked_logits(z, rejected):
    logits = z.reshape(H,10)
    if not np.isfinite(logits).all():
        raise ValueError('Model çıktısı sonlu değil')
    # Mask both sides of a spurious peak before resolving competing ridges.
    flagged = rejected.copy()
    for j in range(1,5):
        flagged[j:] |= rejected[:-j]
        flagged[:-j] |= rejected[j:]
    return np.where(flagged,-1000.,logits)


def select_line(z, rejected):
    return locate(masked_logits(z, rejected))


class OpticalCNN(CNN):
    def prepare(self,rgb):
        return optical_input(rgb)

    def decode(self,z,context):
        return select_line(z,context)
