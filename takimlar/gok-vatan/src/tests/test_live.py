import json
import os
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np

from plakaoku.overlay import draw, hide
from plakaoku.stream import Broadcast, serve
from plakaoku.tracker import IouTracker

root = Path(__file__).resolve().parents[2]


def testLiveApplicationConfirmsBothPlatesOfTheSampleClipAndLocksTheTarget():
    expected = (root / "docs" / "ornek_sahne.txt").read_text(encoding="utf-8").split()
    done = subprocess.run([sys.executable, str(root / "src" / "canli.py"), "--kaynak", f"video:{root / 'docs' / 'ornek_sahne.mp4'}", "--tek-gecis", "--port", "0",
                           "--motor", "cpu", "--hedef", expected[1]], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    state = json.loads(done.stdout[done.stdout.index("{"):])
    assert state["kilit"] == "VAR" and state["tespitFps"] > 5
    assert "HEDEF KİLİTLENDİ" in done.stderr and sorted(p.replace(" ", "") for p in state["plakalar"]) == sorted(expected)


def testUiTestVideoIsTheRecordedSceneAndOnlyItsFictionalPlatesAreConfirmed():
    import canli
    assert Path(canli.testVideo) == root / "docs" / "test_videosu.mp4"
    expected = (root / "docs" / "test_videosu.txt").read_text(encoding="utf-8").split()
    done = subprocess.run([sys.executable, str(root / "src" / "canli.py"), "--kaynak", f"video:{canli.testVideo}", "--tek-gecis", "--port", "0",
                           "--motor", "cpu", "--hedef", expected[1]], capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    state = json.loads(done.stdout[done.stdout.index("{"):])
    assert state["kilit"] == "VAR"
    assert "HEDEF KİLİTLENDİ" in done.stderr and sorted(p.replace(" ", "") for p in state["plakalar"]) == sorted(expected)


def testPrivacyModeHidesEveryPlateExceptTheTarget():
    tracker = IouTracker(minHits=1)
    tracks = tracker.update([[100, 100, 300, 150, 0.9], [600, 300, 800, 350, 0.9]])
    tracks[0].plate, tracks[1].plate = "34ABC123", "06AB1234"
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (480, 960, 3), dtype=np.uint8)
    before = image.copy()
    draw(image, tracks, "34ABC123", True)
    assert np.array_equal(image[110:140, 120:280], before[110:140, 120:280])
    assert len(np.unique(image[305:345, 605:795].reshape(-1, 3), axis=0)) <= 18
    plain = before.copy()
    hide(plain, [0, 0, 1, 1])
    assert np.array_equal(plain, before)


def testPrivacyModeAlsoHidesDetectionsThatAreNotYetConfirmedTracks():
    from canli import hiddenBoxes
    tracker = IouTracker()
    first = [[100, 100, 300, 150, 0.9], [600, 300, 800, 350, 0.8]]
    assert tracker.update(first) == []
    assert hiddenBoxes(first, tracker.tracks, [], "34ABC123") == [[100, 100, 300, 150], [600, 300, 800, 350]] * 2
    tracks = tracker.update(first)
    tracks[0].plate = "34ABC123"
    hidden = hiddenBoxes(first, tracker.tracks, tracks, "34ABC123")
    assert hidden and all(box == [600, 300, 800, 350] for box in hidden)
    tracker.update([])
    assert [600, 300, 800, 350] in hiddenBoxes([], tracker.tracks, [], "34ABC123")


def testSavingRawFramesIsRefusedInPrivacyMode(tmp_path):
    done = subprocess.run([sys.executable, str(root / "src" / "canli.py"), "--kaynak", f"klasor:{root / 'test-seti' / 'goruntuler'}", "--gizli", "--kaydet", str(tmp_path / "kare"),
                           "--port", "0", "--motor", "cpu"], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.returncode == 2 and "--kaydet" in done.stderr and not (tmp_path / "kare").exists()


def testBrowserStreamServesThePageStatusAndFreshFrames():
    broadcast = Broadcast()
    server = serve(broadcast, 0, "127.0.0.1")
    port = server.server_address[1]
    broadcast.state = {"tespitFps": 59.8, "plakalar": ["34 ABC 123"]}
    broadcast.publish(b"\xff\xd8ilk\xff\xd9")
    try:
        assert "akis.mjpg" in urllib.request.urlopen(f"http://127.0.0.1:{port}/?a=1", timeout=5).read().decode("utf-8")
        assert json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/durum.json", timeout=5).read())["plakalar"] == ["34 ABC 123"]
        threading.Timer(0.2, broadcast.publish, [b"\xff\xd8yeni\xff\xd9"]).start()
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/kare.jpg", timeout=5).read() == b"\xff\xd8yeni\xff\xd9"
        assert broadcast.watched
        stream = urllib.request.urlopen(f"http://127.0.0.1:{port}/akis.mjpg", timeout=5)
        threading.Timer(0.2, broadcast.publish, [b"\xff\xd8akis\xff\xd9"]).start()
        assert b"akis" in stream.read(130)
        stream.close()
    finally:
        server.shutdown()


def testSourceButtonEndpointPassesTheChoiceAndRejectsUnknownOnes():
    import urllib.error
    broadcast = Broadcast()
    server = serve(broadcast, 0, "127.0.0.1")
    url = f"http://127.0.0.1:{server.server_address[1]}/kaynak?sec="
    chosen = []
    try:
        try:
            urllib.request.urlopen(urllib.request.Request(url + "test", method="POST"), timeout=5)
            raise AssertionError("seçim kapalıyken 404 beklenirdi")
        except urllib.error.HTTPError as error:
            assert error.code == 404
        broadcast.onSource = lambda name: chosen.append(name) or name in ("ana", "test")
        assert json.loads(urllib.request.urlopen(urllib.request.Request(url + "test", method="POST"), timeout=5).read()) == {"sec": "test"}
        try:
            urllib.request.urlopen(urllib.request.Request(url + "baska", method="POST"), timeout=5)
            raise AssertionError("bilinmeyen seçimde 400 beklenirdi")
        except urllib.error.HTTPError as error:
            assert error.code == 400
        assert chosen == ["test", "baska"]
    finally:
        server.shutdown()


def testLiveApplicationSwitchesToTheTestVideoAndBackWhileRunning():
    import socket
    import time
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = subprocess.Popen([sys.executable, str(root / "src" / "canli.py"), "--kaynak", f"klasor:{root / 'test-seti' / 'goruntuler'}", "--motor", "cpu",
                            "--port", str(port), "--adres", "127.0.0.1", "--sure", "90"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"

    def waitFor(check, seconds=40):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                state = json.loads(urllib.request.urlopen(base + "/durum.json", timeout=2).read())
                if check(state): return state
            except OSError:
                pass
            time.sleep(0.3)
        raise AssertionError("durum beklenen hâle gelmedi")

    try:
        assert waitFor(lambda s: s.get("kaynak") == "klasor")["secilebilir"]
        urllib.request.urlopen(urllib.request.Request(base + "/kaynak?sec=test", method="POST"), timeout=5)
        assert waitFor(lambda s: s.get("kaynak") == "test videosu")["secim"] == "test"
        urllib.request.urlopen(urllib.request.Request(base + "/kaynak?sec=ana", method="POST"), timeout=5)
        assert waitFor(lambda s: s.get("kaynak") == "klasor")["secim"] == "ana"
    finally:
        app.terminate()
        app.wait(30)


def testPrivacyButtonEndpointCanOnlyTurnPrivacyOn():
    import urllib.error
    broadcast = Broadcast()
    server = serve(broadcast, 0, "127.0.0.1")
    base = f"http://127.0.0.1:{server.server_address[1]}"
    calls = []
    try:
        try:
            urllib.request.urlopen(urllib.request.Request(base + "/gizli", method="POST"), timeout=5)
            raise AssertionError("düğme bağlı değilken 404 beklenirdi")
        except urllib.error.HTTPError as error:
            assert error.code == 404
        broadcast.onPrivate = lambda: calls.append("ac") or True
        for path in ("/gizli", "/gizli?kapat=1"):
            assert json.loads(urllib.request.urlopen(urllib.request.Request(base + path, method="POST"), timeout=5).read()) == {"gizli": True}
        assert calls == ["ac", "ac"]
        assert 'id="gizliDugmesi"' in urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
    finally:
        server.shutdown()


def testPrivacyButtonHidesTheOtherPlateStopsRawSavingAndStaysOn(tmp_path):
    import socket
    import time
    from plakaoku.plates import formatPlate
    other, target = (root / "docs" / "test_videosu.txt").read_text(encoding="utf-8").split()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log, saved = tmp_path / "gunluk.txt", tmp_path / "kare"
    with open(log, "w", encoding="utf-8") as sink:
        app = subprocess.Popen([sys.executable, str(root / "src" / "canli.py"), "--kaynak", f"video:{root / 'docs' / 'test_videosu.mp4'}", "--motor", "cpu", "--hedef", target,
                                "--kaydet", str(saved), "--aralik", "1.0", "--port", str(port), "--adres", "127.0.0.1", "--sure", "150"],
                               stdout=subprocess.DEVNULL, stderr=sink, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    base = f"http://127.0.0.1:{port}"
    plates = lambda state: sorted(p.replace(" ", "") for p in state.get("plakalar", []))
    afterSwitch = lambda: log.read_text(encoding="utf-8", errors="replace").partition("gizlilik kipi arayüzden açıldı")[2]

    def waitFor(check, seconds=60):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                state = json.loads(urllib.request.urlopen(base + "/durum.json", timeout=2).read())
                if check(state): return state
            except OSError:
                pass
            time.sleep(0.3)
        raise AssertionError("durum beklenen hâle gelmedi")

    try:
        assert waitFor(lambda s: plates(s) == sorted([other, target]))["gizlilik"] == "KAPALI"
        urllib.request.urlopen(urllib.request.Request(base + "/gizli", method="POST"), timeout=5)
        assert other not in plates(waitFor(lambda s: s.get("gizlilik") == "AÇIK"))
        time.sleep(1.5)
        kept = len(list(saved.glob("*.jpg")))
        assert kept > 0
        deadline = time.monotonic() + 90
        while afterSwitch().count("HEDEF KİLİTLENDİ") < 2 and time.monotonic() < deadline: time.sleep(0.3)
        assert afterSwitch().count("HEDEF KİLİTLENDİ") >= 2 and formatPlate(other) not in afterSwitch()
        urllib.request.urlopen(urllib.request.Request(base + "/gizli?kapat=1", method="POST"), timeout=5)
        assert waitFor(lambda s: plates(s) == [target])["gizlilik"] == "AÇIK"
        assert len(list(saved.glob("*.jpg"))) == kept
    finally:
        app.terminate()
        app.wait(30)
