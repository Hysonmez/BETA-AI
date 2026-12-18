"""AQUA V5.4. Check the alignment of a dark ridge and a change in tint."""
import numpy as np
from algila import locate
from renk import CastCNN, is_cast
from optik import masked_logits
from girdi import H, W
from golge import shadow_fit

_X = np.arange(10)
_OFFSETS = np.arange(-16,17)
_SEARCH = np.arange(-12,13)
_AXIS = np.arange(-10,11)


def shade_profile(image, logits, row, previous):
    # Use the same geometry as the CNN, but take colour references farther
    # away from the peak so a displaced rim need not contaminate them.
    rows = np.clip(int(row)+_SEARCH,0,H-1)
    z = logits[rows]
    best = z.argmax(0)
    y = rows[best]
    ok = (z[best,_X]>.6) & (y>=16) & (y<H-16)
    if ok.sum()<5:
        return previous
    pixels = image.reshape(H,10,W//10,3)[y[ok,None]+_OFFSETS,_X[ok,None]]
    profile = pixels.mean((0,2),dtype=np.float32)
    high = profile[:4].mean(0)
    delta = high-profile[-4:].mean(0)
    loss = delta.mean()
    colour = np.ptp(delta)
    if loss < 7 or colour < 2.5 or colour > loss:
        return previous

    # Projection along the chromatic change is blind to neutral brightness.
    axis = delta-loss
    axis /= axis@axis
    fraction = (high-profile)@axis
    residual = (profile-high).mean(1)+loss*fraction
    middle = fraction[6:27]
    light = residual[6:27]
    dark = np.maximum(-light-2,0)
    dip = dark.max()
    glint = light.max()
    compact = (fraction[6:]-fraction[:-6]).max()
    sharp = (fraction[2:]-fraction[:-2]).max()
    if glint>9 and glint>dip and colour>5:
        return False
    # High contrast across many rows and little chromatic separation at
    # the peak are consistent with a broad penumbra.
    if compact<.76 and sharp<.36 and glint<6:
        return True
    if dip<6 or glint>max(6.,.35*dip):
        return previous
    centroid = dark@_AXIS/dark.sum()
    edge = 10.5-middle.clip(0,1).sum()
    offset = abs(centroid-edge)
    # A cast attenuates both the light and local contrast. Take
    # horizontal differences within strips so the sloping edge itself
    # does not contribute to the contrast measurement.
    patches = pixels[:,np.r_[0:7,26:33]].astype(np.float32)
    texture = np.diff(patches,axis=2)
    bright_std = texture[:,:7].std()
    dim_std = texture[:,7:].std()
    attenuated = (bright_std>.25 and dim_std<bright_std*.96 and
                  dim_std>bright_std*.5 and
                  abs(dim_std/bright_std-(1-loss/high.mean()))<.14)
    if previous:
        return not (not attenuated and compact>.82 and sharp>.36 and
                    .55<offset<2.5 and colour>.4*loss)
    if attenuated and offset>1.5 and sharp<.5:
        return shadow_fit(pixels.astype(np.float64), y[ok], _X[ok])
    if attenuated and offset<.55 and colour<.66*loss:
        samples = (high-pixels[:,12:21])@axis
        mixed = ((samples>.14)&(samples<.86)).sum()/samples.shape[0]/samples.shape[2]
        if mixed>.35:
            return shadow_fit(pixels.astype(np.float64), y[ok], _X[ok])
    return False


class ProfileCNN(CastCNN):
    def decode(self,z,context):
        mask,image = context
        logits = masked_logits(z,mask)
        row,quality,reason = locate(logits)
        if row is not None:
            previous = is_cast(image,logits,row)
            if shade_profile(image,logits,row,previous):
                return None,0.,'Gölge ve yüzey ayrıştırılamadı'
        return row,quality,reason
