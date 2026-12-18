"""Optional dry-start refinement where the waterline obscures a bright static band."""
import numpy as np
from yuzey import Surface, strips


def refine_band(reference, current, row):
    """Refine one accepted boundary, never create a new observation.

    A bright horizontal stripe in the empty view can keep the texture vote
    pinned below the rising surface. Look for coherent loss of that stripe.
    Require at least three darkened rows across seven strips and
    a visible local edge. Restrict displacement to one twelfth of the view.
    """
    i = int(round(row))
    radius = len(reference) // 12
    if i < radius+4 or i+4 >= len(reference):
        return row
    lo = i - radius
    ref = reference[lo:i+4]
    now = current[lo:i+4]
    # Local brightness compensation, estimated above the search area.
    offset = np.median(current[lo-4:lo] - reference[lo-4:lo])
    if abs(offset) > 12:
        return row
    bright = ref > np.median(reference[lo-4:lo]) + 20
    changed = (bright & (ref - now + offset > 10)).sum(axis=1) >= 7
    run = changed[:-2] & changed[1:-1] & changed[2:]
    for j in np.flatnonzero(run):
        # A falling intensity edge must agree with the lost reference.
        k = lo + int(j)
        if k >= row or j == 0:
            continue
        drop = current[k-3:k].mean(0) - current[k:k+3].mean(0)
        if (drop > 6).sum() >= 6:
            return float(k)
    return row


class BandSurface(Surface):
    def refine(self, g, row):
        if self.view.dotted and len(self.history) >= 3:
            new = refine_band(self.view.ref_lines, strips(g), row)
            self.info['serit_px'] = round(row-new, 2)
            return new
        return row
