import itertools
import time

from plakaoku.metrics import iou
from plakaoku.voter import PlateVoter


class Track:
    def __init__(self, trackId, box, now):
        self.id, self.box, self.score = trackId, box[:4], box[4]
        self.hits, self.misses, self.born, self.seen = 1, 0, now, now
        self.plate, self.plateConf, self.lastRaw, self.reads, self.lastOcr = "", 0.0, "", 0, -1e9
        self.voter = PlateVoter()

    def update(self, box, now):
        self.box, self.score, self.hits, self.misses, self.seen = box[:4], box[4], self.hits + 1, 0, now

    @property
    def width(self):
        return self.box[2] - self.box[0]

    def addRead(self, raw, plate, conf):
        self.lastRaw, self.reads = raw, self.reads + 1
        if not plate: return
        voted, votedConf = self.voter.vote(plate, conf)
        if voted: self.plate, self.plateConf = voted, votedConf


class IouTracker:
    def __init__(self, iouThresh=0.3, maxMisses=12, minHits=2, now=time.monotonic):
        self.iouThresh, self.maxMisses, self.minHits, self.now = iouThresh, maxMisses, minHits, now
        self.tracks, self.ids = [], itertools.count(1)

    def update(self, boxes):
        now, free = self.now(), list(range(len(boxes)))
        pairs = sorted(((iou(t.box, boxes[j]), i, j) for i, t in enumerate(self.tracks) for j in free), reverse=True)
        usedTracks, usedBoxes = set(), set()
        for score, i, j in pairs:
            if score < self.iouThresh: break
            if i in usedTracks or j in usedBoxes: continue
            self.tracks[i].update(boxes[j], now)
            usedTracks.add(i)
            usedBoxes.add(j)
        for i, track in enumerate(self.tracks):
            if i not in usedTracks: track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.maxMisses] + [Track(next(self.ids), boxes[j], now) for j in free if j not in usedBoxes]
        return self.active()

    def active(self):
        return [t for t in self.tracks if t.misses == 0 and t.hits >= self.minHits]

    def byId(self, trackId):
        return next((t for t in self.tracks if t.id == trackId), None)
