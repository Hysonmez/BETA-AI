"""V5.3 candidate verification for coloured illumination in standard mode."""
import numpy as np
from girdi import grid, H, W
from optik import OpticalCNN, masked_logits
from algila import locate

_COL = np.arange(10)
_WINDOW = np.arange(-11,12)
_SEARCH = np.arange(-12,13)


def is_cast(rgb, logits, row):
    """Veto broad, weakly chromatic transitions without a glint.

    Align the ten strips on individual peaks near the fitted surface. Using
    a single horizontal profile would blur the colour step of a tilted line.
    Only examine image pixels, never the scale, threshold or future frames.
    """
    y0 = int(row)
    if y0<11 or y0>=H-11:
        return False
    ys = np.clip(y0+_SEARCH,0,H-1)
    z = logits[ys]
    indices = z.argmax(axis=0)
    center = ys[indices]
    good = (z[indices,_COL]>.6) & (center>=11) & (center<H-11)
    if good.sum()<5:
        return False
    pixels = rgb.reshape(H,10,W//10,3)
    bands = pixels[center[good,None]+_WINDOW,_COL[good,None]].mean(axis=2,dtype=np.float32)
    top = bands[:,:4].mean(axis=1)
    bottom = bands[:,-4:].mean(axis=1)
    delta = top-bottom
    loss = delta.mean(axis=1)
    chroma = delta-loss[:,None]
    colour_range = np.ptp(delta,axis=1)
    # Project the strongest two-row transition onto the end-to-end colour
    # displacement. Smooth casts spread their energy over more rows.
    diff = bands[:,4:17]-bands[:,6:19]
    projected = (diff*chroma[:,None,:]).sum(axis=2)
    sharpness = projected.max(axis=1)/(1.+(chroma*chroma).sum(axis=1))
    # Preserve a defocused interface when the bulk of the hue change
    # is still confined to a six-pixel band. A cast tends to have long tails.
    wide = bands[:,2:15]-bands[:,8:21]
    compact = (wide*chroma[:,None,:]).sum(axis=2).max(axis=1)/(1.+(chroma*chroma).sum(axis=1))
    light = top.mean(axis=1)
    glint = bands[:,5:-5].mean(axis=2).max(axis=1)-light
    drop = loss>np.maximum(7.,light*.065)
    # Preserve weak grey interfaces and abrupt shifts in hue. Strong
    # dimming with almost no change of hue is ambiguous even at a sharp edge.
    neutral = loss>np.maximum(15.,light*.095)
    gradual = np.where(colour_range<3., neutral,
                       (sharpness<.41) | ((sharpness<.63) & (compact<.89)))
    votes = drop & gradual & (colour_range<.9*loss) & (glint<6)
    return votes.sum()*2>len(votes)


class CastCNN(OpticalCNN):
    def prepare(self,rgb):
        image=grid(rgb)
        x,mask=super().prepare(image)
        return x,(mask,image)

    def decode(self,z,context):
        mask,image=context
        logits=masked_logits(z,mask)
        row,quality,reason=locate(logits)
        if row is not None and is_cast(image,logits,row):
            return None,0.,'Renkli gölge olasılığı yüksek'
        return row,quality,reason
