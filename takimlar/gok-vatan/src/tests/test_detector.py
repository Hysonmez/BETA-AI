import numpy as np
import pytest

from plakaoku.detector import GeometryGate, decodeHeads, headsValid, letterGeometry, letterbox, nmsKeep, unletter
from plakaoku.tracker import IouTracker


def emptyHeads(height=288, width=512):
    grids = [(height // s, width // s) for s in (8, 16, 32)]
    return [np.full((1, 1, h, w), -12.0, np.float32) for h, w in grids] + [np.zeros((1, 64, h, w), np.float32) for h, w in grids]


def plantBox(outs, level, row, col, left, top, right, bottom, logit=4.0):
    outs[level][0, 0, row, col] = logit
    box = outs[3 + level][0]
    for side, bins in enumerate((left, top, right, bottom)):
        box[side * 16:(side + 1) * 16, row, col] = -20.0
        box[side * 16 + bins, row, col] = 20.0
    return outs


def testLetterGeometryKeepsAspectAndCentres():
    assert letterGeometry(720, 1280, 288, 512) == (0.4, 512, 288, 0, 0)
    ratio, nw, nh, padX, padY = letterGeometry(1080, 1080, 288, 512)
    assert (nw, nh, padX, padY) == (288, 288, 112, 0) and ratio == pytest.approx(288 / 1080)


def testLetterboxPadsWithGreyAndUnletterInvertsIt():
    frame = np.full((200, 200, 3), 255, np.uint8)
    padded, letter = letterbox(frame, 288, 512)
    assert padded.shape == (288, 512, 3) and tuple(padded[0, 0]) == (114, 114, 114) and tuple(padded[144, 256]) == (255, 255, 255)
    x1, y1, x2, y2 = unletter(np.array([112.0]), np.array([0.0]), np.array([400.0]), np.array([288.0]), letter, 200, 200)
    assert (x1[0], y1[0], x2[0], y2[0]) == pytest.approx((0, 0, 200, 200))


def testHeadsValidChecksGridsAndChannels():
    assert headsValid(emptyHeads(), 288, 512)
    assert not headsValid(emptyHeads()[:5], 288, 512)
    assert not headsValid(emptyHeads(320, 320), 288, 512)


def testDecodeHeadsTurnsDistancesIntoFrameCoordinates():
    outs = plantBox(emptyHeads(), 0, 10, 20, 4, 1, 4, 1)
    boxes = decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45)
    assert len(boxes) == 1
    assert boxes[0][:4] == pytest.approx([(20.5 - 4) * 8 / 0.4, (10.5 - 1) * 8 / 0.4, (20.5 + 4) * 8 / 0.4, (10.5 + 1) * 8 / 0.4], abs=0.01)
    assert boxes[0][4] == pytest.approx(1 / (1 + np.exp(-4.0)))


def testDecodeHeadsDropsLowScoresAndMergesDuplicates():
    assert decodeHeads(emptyHeads(), 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45) == []
    outs = plantBox(plantBox(emptyHeads(), 0, 10, 20, 4, 1, 4, 1, 4.0), 0, 10, 21, 5, 1, 3, 1, 2.0)
    assert len(decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45)) == 1
    weak = plantBox(emptyHeads(), 1, 5, 5, 3, 1, 3, 1, -2.0)
    assert decodeHeads(weak, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45) == []


def testFastDecodingOfFewCandidatesMatchesTheVectorisedPath():
    rng = np.random.default_rng(3)
    for _ in range(25):
        outs = emptyHeads()
        for level in range(3): outs[3 + level] = rng.normal(0.0, 2.0, outs[3 + level].shape).astype(np.float32)
        for _ in range(int(rng.integers(1, 14))):
            level = int(rng.integers(0, 3))
            h, w = outs[level].shape[2:]
            outs[level][0, 0, int(rng.integers(0, h)), int(rng.integers(0, w))] = float(rng.uniform(-0.5, 6.0))
        slow = decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45)
        fast = decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45, fast=True)
        assert len(slow) == len(fast) and len(slow) > 0
        assert np.allclose(np.array(sorted(slow)), np.array(sorted(fast)), atol=1e-2)


def testManyCandidatesStayOnTheVectorisedPathEvenWhenFastIsRequested():
    outs = emptyHeads()
    outs[0][0, 0, :, :] = 3.0
    assert decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45, fast=True) == decodeHeads(outs, 288, (0.4, 0, 0), 1280, 720, 0.25, 0.45)


def testNmsKeepsHighestOfOverlappingBoxes():
    x1, y1 = np.array([0.0, 2.0, 100.0]), np.array([0.0, 0.0, 0.0])
    x2, y2 = np.array([50.0, 52.0, 150.0]), np.array([10.0, 10.0, 10.0])
    assert sorted(nmsKeep(x1, y1, x2, y2, np.array([0.5, 0.9, 0.7]), 0.45)) == [1, 2]


def testGeometryGateRejectsNonPlateShapes():
    gate = GeometryGate()
    assert gate.ok([0, 0, 100, 22], 1280)
    assert not gate.ok([0, 0, 20, 40], 1280)
    assert not gate.ok([0, 0, 10, 4], 1280)
    assert not gate.ok([0, 0, 1200, 200], 1280)
    assert not gate.ok([0, 0, 400, 20], 1280)


def testTrackerKeepsIdentityAcrossFramesAndDropsLostTracks():
    now = [0.0]
    tracker = IouTracker(maxMisses=2, now=lambda: now[0])
    assert tracker.update([[100, 100, 200, 122, 0.9]]) == []
    first = tracker.update([[104, 101, 204, 123, 0.9]])
    assert len(first) == 1
    second = tracker.update([[108, 102, 208, 124, 0.9], [600, 300, 700, 322, 0.8]])
    assert [t.id for t in second] == [first[0].id]
    for _ in range(4): tracker.update([])
    assert tracker.tracks == []


def testTrackConfirmsPlateOnlyThroughVoting():
    tracker = IouTracker()
    tracker.update([[100, 100, 200, 122, 0.9]])
    track = tracker.update([[100, 100, 200, 122, 0.9]])[0]
    for _ in range(3): track.addRead("34ABC123", "34ABC123", 0.95)
    assert track.plate == ""
    track.addRead("34ABC123", "34ABC123", 0.95)
    assert track.plate == "34ABC123" and track.reads == 4
