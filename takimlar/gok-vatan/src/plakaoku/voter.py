import collections
import time

from plakaoku.plates import isValidTrPlate, levenshtein


def charMajority(plates):
    if not plates: return None
    lengths = collections.Counter(len(p) for p in plates).most_common(2)
    if len(lengths) > 1 and lengths[0][1] == lengths[1][1]: return None
    same = [p for p in plates if len(p) == lengths[0][0]]
    out = []
    for pos in range(lengths[0][0]):
        top = collections.Counter(p[pos] for p in same).most_common(2)
        if len(top) > 1 and top[0][1] == top[1][1]: return None
        out.append(top[0][0])
    return "".join(out)


class PlateVoter:
    def __init__(self, now=time.monotonic, windowSize=5, minVotes=4, voteTtlSec=4.0, groupDist=1, minAvgConf=0.75):
        self.now, self.window, self.minVotes, self.ttl, self.groupDist, self.minAvg = now, windowSize, minVotes, voteTtlSec, groupDist, minAvgConf
        self.votes = {}

    def groupFor(self, plate):
        best, bestDist = plate, self.groupDist
        for key in self.votes:
            d = levenshtein(key, plate)
            if d <= bestDist: best, bestDist = key, d
        return best

    def vote(self, plate, conf):
        if not isValidTrPlate(plate): return None, 0.0
        now = self.now()
        self.votes = {k: kept for k, v in self.votes.items() if (kept := [x for x in v if now - x[0] <= self.ttl])}
        key = self.groupFor(plate)
        self.votes[key] = (self.votes.get(key, []) + [(now, conf, plate)])[-self.window:]
        candidates = []
        for votes in self.votes.values():
            count = len(votes)
            avg = sum(c for _, c, _ in votes) / count
            if count < self.minVotes or avg < self.minAvg: continue
            weights = collections.defaultdict(float)
            for _, c, read in votes: weights[read] += c
            top = max(sorted(weights), key=lambda k: weights[k])
            if sum(1 for _, _, read in votes if read == top) > count // 2: candidates.append((count, votes[-1][0], avg, top))
            else:
                majority = charMajority([read for _, _, read in votes])
                if majority and isValidTrPlate(majority): candidates.append((count, votes[-1][0], avg, majority))
        if not candidates: return None, 0.0
        _, _, avg, result = max(candidates)
        return result, avg
