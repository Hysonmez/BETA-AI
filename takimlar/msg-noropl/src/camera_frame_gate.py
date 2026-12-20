"""GStreamer capture; USB does not construct or load the RTSP/H264 chain."""
import time
import threading
import numpy as np


def description(source, fmt='yuyv', width=640, height=480, fps=30, decoder='software'):
    queue = 'queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream'
    tail = 'videoconvert ! video/x-raw,format=BGR ! appsink name=sink max-buffers=1 drop=true sync=false'
    if source == 'usb':
        caps = f'width={width},height={height},framerate={fps}/1'
        if fmt == 'mjpeg':
            return f'v4l2src name=source ! image/jpeg,{caps} ! {queue} ! identity name=frame_gate ! jpegdec ! {tail}'
        raw = 'format=YUY2,' if fmt == 'yuyv' else ''
        return f'v4l2src name=source ! video/x-raw,{raw}{caps} ! {queue} ! identity name=frame_gate ! {tail}'
    if source != 'rtsp':
        raise ValueError('Invalid camera source')
    dec = 'v4l2h264dec' if decoder == 'hardware' else 'avdec_h264 max-threads=1'
    return f'rtspsrc name=source protocols=tcp latency=50 drop-on-latency=true ! rtph264depay ! h264parse ! {dec} ! {queue} ! identity name=frame_gate ! {tail}'


def gst_modules():
    import gi
    for name in ('Gst', 'GstApp', 'GstVideo'):
        gi.require_version(name, '1.0')
    from gi.repository import Gst, GstApp, GstVideo
    Gst.init(None)
    return Gst, GstVideo


class FrameGateCamera:
    def __init__(self, args):
        self.Gst, self.GstVideo = gst_modules()
        self.args = args
        self.lock = threading.Lock()
        self.received = self.passed = self.dropped = self.delivered = 0
        self.start = time.monotonic()
        self.interval_ns = int(1e9/args.limit_fps) if args.limit_fps else 0
        self.next_allowed = 0
        self.pipeline = self.Gst.parse_launch(description(args.source, args.format, args.width, args.height, args.camera_fps, args.decoder))
        self.pipeline.get_by_name('source').set_property('device' if args.source == 'usb' else 'location', args.device if args.source == 'usb' else args.url)
        self.sink = self.pipeline.get_by_name('sink')
        self.bus = self.pipeline.get_bus()
        self.pipeline.get_by_name('frame_gate').get_static_pad('sink').add_probe(self.Gst.PadProbeType.BUFFER, self.probe)

    def probe(self, pad, info):
        now = time.monotonic_ns()
        with self.lock:
            self.received += 1
            if self.interval_ns and now < self.next_allowed:
                self.dropped += 1
                return self.Gst.PadProbeReturn.DROP
            if self.interval_ns:
                self.next_allowed = max(self.next_allowed + self.interval_ns, now) if self.next_allowed else now + self.interval_ns
            self.passed += 1
        return self.Gst.PadProbeReturn.OK

    def open(self):
        if self.pipeline.set_state(self.Gst.State.PLAYING) == self.Gst.StateChangeReturn.FAILURE:
            raise RuntimeError('Camera initialization failed')

    def read(self):
        G, V = self.Gst, self.GstVideo
        message = self.bus.pop_filtered(G.MessageType.ERROR | G.MessageType.EOS)
        if message is not None:
            if message.type == G.MessageType.ERROR:
                err, debug = message.parse_error()
                raise RuntimeError(f'{err}: {debug}')
            raise RuntimeError('Camera EOS')
        sample = self.sink.emit('try-pull-sample', 250 * G.MSECOND)
        if sample is None:
            return False, None
        info = V.VideoInfo.new_from_caps(sample.get_caps())
        if info is None:
            raise RuntimeError('Invalid caps')
        buffer = sample.get_buffer()
        ok, mapped = buffer.map(G.MapFlags.READ)
        if not ok:
            raise RuntimeError('Buffer map failed')
        try:
            meta = V.buffer_get_video_meta(buffer)
            stride = int(meta.stride[0] if meta else info.stride[0])
            offset = int(meta.offset[0] if meta else info.offset[0])
            frame = np.ndarray((info.height, info.width, 3), np.uint8, buffer=mapped.data, offset=offset, strides=(stride,3,1)).copy()
        finally:
            buffer.unmap(mapped)
        with self.lock:
            self.delivered += 1
        return True, frame

    def stats(self):
        elapsed = max(time.monotonic()-self.start, 1e-9)
        with self.lock:
            return dict(source=self.args.source, decoder=self.args.decoder if self.args.source=='rtsp' else ('jpeg' if self.args.format=='mjpeg' else 'none'), fps_limit=self.args.limit_fps, received=self.received, passed=self.passed, dropped=self.dropped, delivered=self.delivered, source_fps=round(self.received/elapsed,2), capture_fps=round(self.delivered/elapsed,2))

    def close(self):
        self.pipeline.set_state(self.Gst.State.NULL)
