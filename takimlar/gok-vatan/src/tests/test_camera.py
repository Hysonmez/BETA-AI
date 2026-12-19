import collections
import sys
import types

import cv2
import numpy as np
import pytest

from plakaoku import camera
from plakaoku.camera import FolderSource, Frame, GstSource, VideoSource, openSource, uvOrderVote


def nv12Of(bgr):
    flat = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    luma = bgr.shape[0] * bgr.shape[1]
    u, v = flat[luma:luma + luma // 4], flat[luma + luma // 4:]
    return np.concatenate([flat[:luma], np.stack([u, v], 1).reshape(-1)]).astype(np.uint8)


def swapped(nv12, width, height):
    out = nv12.copy()
    uv = out[width * height:].reshape(-1, 2)
    uv[:] = uv[:, ::-1].copy()
    return out


def colourBars(width, height):
    image = np.zeros((height, width, 3), np.uint8)
    for i, colour in enumerate(((30, 30, 220), (220, 60, 30), (40, 200, 40), (200, 200, 30))): image[:, i * width // 4:(i + 1) * width // 4] = colour
    return image


class Sample:
    def __init__(self, data, width, height, kind="NV12", pts=0):
        self.data, self.fields, self.pts = bytes(data), {"width": width, "height": height, "format": kind}, pts

    def get_caps(self):
        return types.SimpleNamespace(get_structure=lambda index: types.SimpleNamespace(get_value=self.fields.__getitem__))

    def get_buffer(self):
        return types.SimpleNamespace(pts=self.pts, map=lambda flags: (True, types.SimpleNamespace(data=self.data)), unmap=lambda info: None)


class Sink:
    def __init__(self, samples):
        self.samples = collections.deque(samples)

    def emit(self, name, timeout):
        return self.samples.popleft() if self.samples else None


class Pipe:
    def __init__(self, sinks, fails=False, error=None):
        self.sinks, self.fails, self.error, self.states = sinks, fails, error, []

    def get_by_name(self, name):
        return self.sinks.get(name)

    def set_state(self, state):
        self.states.append(state)
        return "failure" if self.fails and state == "playing" else "ok"

    def get_bus(self):
        found = types.SimpleNamespace(parse_error=lambda: (types.SimpleNamespace(message=self.error), "")) if self.error else None
        return types.SimpleNamespace(pop_filtered=lambda kind: found)


@pytest.fixture
def gst(monkeypatch):
    holder = {}
    fake = types.SimpleNamespace(init=lambda args: None, parse_launch=lambda text: holder["pipe"], SECOND=10 ** 9, MSECOND=10 ** 6,
                                 State=types.SimpleNamespace(PLAYING="playing", NULL="null"), StateChangeReturn=types.SimpleNamespace(FAILURE="failure"),
                                 MapFlags=types.SimpleNamespace(READ=1), MessageType=types.SimpleNamespace(ERROR="error"))
    monkeypatch.setitem(sys.modules, "gi", types.SimpleNamespace(require_version=lambda name, version: None))
    monkeypatch.setitem(sys.modules, "gi.repository", types.SimpleNamespace(Gst=fake))
    return holder


def testNv12FrameConvertsLazilyAndReportsItsSize():
    bars = colourBars(64, 36)
    frame = Frame(nv12=nv12Of(bars).reshape(54, 64))
    assert frame.size == (64, 36)
    assert np.abs(frame.bgr().astype(int) - bars).mean() < 12
    assert Frame(bgr=bars).size == (64, 36)


def testGstSourcePairsMainAndDetectionFramesByTimestamp(gst):
    bars, small = colourBars(64, 36), colourBars(32, 18)
    main = [Sample(nv12Of(bars), 64, 36, pts=p) for p in (0, 10, 20)]
    det = [Sample(nv12Of(small), 32, 18, pts=p) for p in (10, 20)]
    gst["pipe"] = Pipe({"sink": Sink(main), "det": Sink(det)})
    source = GstSource("ignored")
    first, second = source.read(), source.read()
    assert first.nv12.shape == (54, 64) and first.det.shape == (18, 32, 3)
    assert np.abs(first.det[:, :, ::-1].astype(int) - small).mean() < 12
    assert second.det is not None and source.read() is None
    source.close(0.2)
    assert gst["pipe"].states == ["playing", "null"]


def testRowPaddingInTheBufferDoesNotShearTheFrame(gst):
    bars = colourBars(64, 36)
    padded = np.zeros((54, 80), np.uint8)
    padded[:, :64] = nv12Of(bars).reshape(54, 64)
    gst["pipe"] = Pipe({"sink": Sink([Sample(b"", 64, 36), Sample(padded.reshape(-1), 64, 36)])})
    frame = GstSource("ignored").read()
    assert frame.nv12.shape == (54, 64) and np.abs(frame.bgr().astype(int) - bars).mean() < 12


def testSwappedChromaOrderIsLearnedFromTheDetectionStream(gst):
    bars, small = colourBars(64, 36), colourBars(32, 18)
    assert uvOrderVote(nv12Of(bars).reshape(54, 64), small[:, :, ::-1].copy()) == -1
    assert uvOrderVote(swapped(nv12Of(bars), 64, 36).reshape(54, 64), small[:, :, ::-1].copy()) == 1
    main = [Sample(swapped(nv12Of(bars), 64, 36), 64, 36, pts=p) for p in range(5)]
    det = [Sample(nv12Of(small), 32, 18, pts=p) for p in range(1, 5)]
    gst["pipe"] = Pipe({"sink": Sink(main), "det": Sink(det)})
    source = GstSource("ignored")
    frames = [source.read() for _ in range(4)]
    assert source.swapped is True
    assert np.abs(frames[-1].bgr().astype(int) - bars).mean() < 12


def testPackedRgbStreamIsConvertedToBgr(gst):
    bars = colourBars(64, 36)
    rgb = bars[:, :, ::-1].copy()
    gst["pipe"] = Pipe({"sink": Sink([Sample(rgb, 64, 36, "RGB"), Sample(rgb, 64, 36, "RGB")])})
    assert np.array_equal(GstSource("ignored").read().bgr(), bars)


def testUnsupportedFormatIsRefused(gst):
    gst["pipe"] = Pipe({"sink": Sink([Sample(b"", 64, 36), Sample(bytes(64 * 36 * 2), 64, 36, "YUY2")])})
    with pytest.raises(RuntimeError, match="YUY2"):
        GstSource("ignored").read()


def testCameraThatNeverDeliversReportsTheBusErrorAndReleasesThePipeline(gst):
    gst["pipe"] = Pipe({"sink": Sink([])}, error="algılayıcı yok")
    with pytest.raises(RuntimeError, match="algılayıcı yok"):
        GstSource("ignored")
    assert gst["pipe"].states[-1] == "null"
    gst["pipe"] = Pipe({})
    with pytest.raises(RuntimeError, match="appsink name=sink"):
        GstSource("ignored")


def testFolderOfUnreadableImagesEndsInsteadOfLoopingForever(tmp_path):
    (tmp_path / "bozuk.jpg").write_bytes(b"resim degil")
    assert FolderSource(tmp_path, fps=200.0, loop=True).read() is None


def testSourceSpecificationsAreParsed(tmp_path, gst):
    cv2.imwrite(str(tmp_path / "a.jpg"), colourBars(64, 36))
    folder = openSource(f"klasor:{tmp_path}", fps=200.0, loop=False)
    assert isinstance(folder, FolderSource) and folder.read().size == (64, 36) and folder.read() is None
    gst["pipe"] = Pipe({"sink": Sink([Sample(nv12Of(colourBars(64, 36)), 64, 36)])})
    source = openSource("csi:imx708")
    assert isinstance(source, GstSource) and source.swapped is True and source.learned is False
    assert "width=1280,height=720" in camera.csiPipelines["imx708"].format(width=1280, height=720, detWidth=512, detHeight=288)
    with pytest.raises(ValueError):
        openSource("csi:bilinmeyen")
    with pytest.raises(ValueError):
        openSource("dosya:bir.mp4")
    with pytest.raises(RuntimeError):
        VideoSource(tmp_path / "yok.mp4")
