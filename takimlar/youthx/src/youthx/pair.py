"""Two independent decisions on the same frozen frame, with spatial evidence."""
from dataclasses import dataclass, replace
import json
import time

import numpy as np

from youthx.inspection import Region, _mean_along
from youthx.references import Defect


@dataclass(frozen=True)
class Decision:
    frame: object
    scores: tuple = ()
    hits: tuple = ()
    error: str = ""

    @property
    def flags(self):
        return tuple(any(hit.kind == k for hit in self.hits) for k in ("hole","paint"))


def patch_scores(logits):
    top = np.sort(logits.reshape(-1,logits.shape[-1]),axis=0)[-2:].mean(0)
    return 1/(1+np.exp(-np.clip(top,-50,50)))


def ink_region(rgb,heat,roi,fallback):
    """Snap the ink marker to local colour changes on light cloth, never change a decision."""
    x,y,w,h=roi
    rgb=rgb.astype(np.float32)
    def smooth(values,radius):
        return _mean_along(_mean_along(values,radius,1),radius,0)
    # Compare opponent channels against the nearby neutral weave. Penalise
    # hard luminance boundaries at the table or fabric edge.
    colour=rgb-rgb.mean(2,keepdims=True)
    local=smooth(colour,8)
    delta=np.max(np.abs(colour-local),axis=2)
    gray=rgb.mean(2)
    response=np.maximum(0,delta-5)*np.clip((smooth(gray,8)-75)/55,0,1)
    response*=np.clip((smooth(gray,8)-gray+8)/17,0,1)
    energy=smooth(np.minimum(response,28),4)
    prior=heat[np.arange(h)[:,None]*14//h,np.arange(w)*14//w]
    weighted=energy*np.exp(np.clip((prior-heat.max())*.6,-20,0))
    j,i=np.unravel_index(weighted.argmax(),weighted.shape)
    if weighted[j,i]<.65 or energy[j,i]<1.6:
        return fallback
    # Grow a neighbourhood around the strongest stroke, ignoring isolated specks.
    rows,cols=np.nonzero((energy>=max(.75,.18*energy[j,i])) &
                         (weighted>=weighted[j,i]*.12))
    keep=(np.abs(rows-j)<h*.16)&(np.abs(cols-i)<w*.16)
    rows,cols=rows[keep],cols[keep]
    if len(rows)<20:
        return fallback
    return Region(x+max(0,int(cols.min())-3),y+max(0,int(rows.min())-3),
                  x+min(w,int(cols.max())+4),y+min(h,int(rows.max())+4),0.)


def classify(frame,logits,thresholds,roi,*,generic=False):
    if logits.shape == (14,14,2):
        return Decision(frame,*evidence(logits,thresholds,roi))
    if logits.shape != (14,14,4) or not np.isfinite(logits).all():
        raise ValueError("Geçersiz renk modeli çıktısı")
    # Use one consistent paint channel across both patches, not a mixture
    # of two unrelated weak activations. The fourth channel marks occlusion.
    scores=patch_scores(logits)
    if scores[3] >= .55:
        return Decision(frame,error="Nesneyi kaldırıp kumaşı gösterin")
    paint=1 if scores[1]>=scores[2] else 2
    pair=logits[:,:,[0,paint]]
    values,hits=evidence(pair,thresholds,roi)
    if len(hits)==2 and not generic:
        # Two spatially separate defects may coexist. Don't give the same
        # patch two conflicting names when both classes fire.
        peaks=[np.unravel_index(c.argmax(),c.shape) for c in pair.transpose(2,0,1)]
        if np.max(np.abs(np.subtract(*peaks)))<=2:
            if abs(values[0]-values[1])<.12:
                return Decision(frame,error="İz belirsiz · Kumaşı düzleştirin")
            hits=(hits[int(np.argmax(values))],)
    if paint==2 and frame is not None and any(hit.kind=="paint" for hit in hits):
        x,y,w,h=roi
        crop=frame.pixels[y:y+h,x:x+w]
        hits=tuple(replace(hit,region=ink_region(crop,pair[:,:,1],roi,hit.region))
                   if hit.kind=="paint" else hit for hit in hits)
    return Decision(frame,values,hits)


def evidence(logits, thresholds, roi):
    """Top two patch logits decide presence. Show the strongest connected support."""
    if logits.shape != (14,14,2) or not np.isfinite(logits).all():
        raise ValueError("Geçersiz model çıktısı")
    x,y,w,h = roi
    scores = patch_scores(logits)
    hits = []
    for k,kind in enumerate(("hole","paint")):
        if scores[k] < thresholds[k]:
            continue
        heat = logits[:,:,k]
        seed = np.unravel_index(heat.argmax(),heat.shape)
        support = heat >= max(-2.,float(heat[seed])-4.)
        seen = {seed}
        queue = [seed]
        while queue:
            j,i = queue.pop()
            for v in range(max(0,j-1),min(j+2,14)):
                for u in range(max(0,i-1),min(i+2,14)):
                    if support[v,u] and (v,u) not in seen:
                        queue.append((v,u))
                        seen.add((v,u))
        rows,cols = zip(*seen)
        # Pad by half a cell. This is an area of interest, not a cut contour.
        left,top = max(0,int((min(cols)-.5)*w/14)),max(0,int((min(rows)-.5)*h/14))
        right,bottom = min(w,round((max(cols)+1.5)*w/14)),min(h,round((max(rows)+1.5)*h/14))
        region = Region(x+left,y+top,x+right,y+bottom,0.)
        hits.append(Defect(region,kind,matched=True,score=float(scores[k])))
    return tuple(map(float,scores)),tuple(hits)


class PairDetector:
    def __init__(self,root,station,closing,*,generic=False):
        import onnxruntime as ort
        self.station,self.closing = station,closing
        self.generic = generic
        self.thresholds = np.array(json.loads((root/"pair.json").read_text())["thresholds"])
        if self.thresholds.shape!=(2,) or not ((self.thresholds>0)&(self.thresholds<1)).all():
            raise ValueError("Geçersiz eşikler")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.add_session_config_entry("session.intra_op.allow_spinning","0")
        self.net = ort.InferenceSession(str(root/"pair-int8.onnx"),opts,providers=["CPUExecutionProvider"])
        self.result = None

    def predict(self,frame):
        from PIL import Image
        x,y,w,h = self.station.roi
        area = frame.pixels[y:y+h,x:x+w]
        if frame.surface=="foreign" or not 30 < area[::4,::4,1].mean() < 249:
            return Decision(frame,error="Kumaşı kadraja alın")
        im = Image.fromarray(area).resize((196,196),Image.Resampling.BICUBIC)
        rgb = np.asarray(im,np.float32).transpose(2,0,1)[None]
        logits = self.net.run(None,{"rgb":rgb})[0]
        decision = classify(frame,logits,self.thresholds,self.station.roi,generic=self.generic)
        if not self.generic or decision.error or decision.hits or frame.surface != "fabric":
            return decision
        # The colour model covers holes and paint. Include the general detector
        # on verified fabric so oil and other detectable defects still count.
        edge = self.station.edge
        if edge is not None and edge.margin(frame.pixels) >= 0:
            return replace(decision, hits=(Defect(Region(x,y,x+w,y+h,0.), "other"),))
        hits, _ = self.station.references.inspect(area, self.station.sensitivity)
        mapped = tuple(replace(hit, region=replace(hit.region,
            left=hit.region.left+x, right=hit.region.right+x,
            top=hit.region.top+y, bottom=hit.region.bottom+y)) for hit in hits)
        return replace(decision, hits=mapped)

    def run(self):
        last = None
        while not self.closing.wait(.03):
            s=self.station.snapshot()
            frame=s["live"]
            if not s["fresh"] or frame is last:
                continue
            last=frame
            try:
                d=self.predict(frame)
                self.result=d
                if d.error:
                    print(f"Pair #{frame.number} {d.error}",flush=True)
                    self.closing.wait(.2)
                else:
                    print(f"Pair #{frame.number} {time.monotonic()-frame.captured:.2f}s "
                          f"delik={d.scores[0]:.3f} boya={d.scores[1]:.3f} karar={d.flags}",flush=True)
            except Exception as exc:
                self.result=Decision(frame,error="Model hatası")
                print("Model hatası",exc,flush=True)
                self.closing.wait(.5)
