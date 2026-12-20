import json
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
import re
import sys
import tempfile
import threading
import unittest
from urllib.request import urlopen
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import canli_yol as live


class LiveFpsTest(unittest.TestCase):
    def test_fps_is_inverse_mean_processing_time(self):
        meter = live.ProcessingRate()
        self.assertEqual(meter.add(.01)['processing_fps'], 100.)
        values = meter.add(.03)
        self.assertEqual(values['processing_fps'], 50.)
        self.assertEqual(values['processing_ms'], 30.)

    def test_window_discards_old_samples_and_new_stream_starts_fresh(self):
        meter = live.ProcessingRate(window=2)
        meter.add(1.)
        meter.add(.02)
        self.assertEqual(meter.add(.02)['processing_fps'], 50.)
        self.assertEqual(live.ProcessingRate().add(.04)['processing_fps'], 25.)

    def test_invalid_times_are_rejected(self):
        for value in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                live.ProcessingRate().add(value)

    def test_html_metric_nodes_and_polling_match(self):
        class Nodes(HTMLParser):
            def __init__(self):
                super().__init__()
                self.ids = []

            def handle_starttag(self, tag, attrs):
                self.ids.extend(v for k, v in attrs if k == 'id')

        nodes = Nodes()
        nodes.feed(live.HTML)
        self.assertEqual(len(nodes.ids), len(set(nodes.ids)))
        self.assertTrue({'processingFps', 'sourceFps'}.issubset(nodes.ids))
        references = set(re.findall(r"\$\('([^']+)'\)", live.HTML))
        self.assertTrue(references.issubset(nodes.ids), references - set(nodes.ids))
        self.assertIn('s.processing_fps', live.HTML)
        self.assertIn('s.source_fps', live.HTML)
        self.assertNotIn('Yaklaşık hız', live.HTML)

    def test_http_prioritizes_requested_video_and_reports_separate_rates(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            default = directory / 'z-original-30fps.mp4'
            default.touch()
            (directory / 'a-legacy-3fps.mp4').touch()
            args = SimpleNamespace(video=default, video_dir=directory)
            server = ThreadingHTTPServer(('127.0.0.1', 0), live.Handler)
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            with patch.object(live, 'args', args, create=True):
                worker.start()
                try:
                    address = f'http://127.0.0.1:{server.server_port}'
                    with urlopen(address + '/videolar') as response:
                        videos = json.load(response)
                    self.assertEqual(videos[0]['path'], default.name)
                    with live.state_lock:
                        old = dict(live.state)
                        live.state.update(running=True, source_fps=30.,
                                          processing_fps=46.3, processing_ms=21.6)
                    try:
                        with urlopen(address + '/durum') as response:
                            status = json.load(response)
                        self.assertEqual(status['source_fps'], 30.)
                        self.assertEqual(status['processing_fps'], 46.3)
                    finally:
                        with live.state_lock:
                            live.state.clear()
                            live.state.update(old)
                finally:
                    server.shutdown()
                    server.server_close()
                    worker.join()


if __name__ == '__main__':
    unittest.main()
