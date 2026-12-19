"""Frame sources: the board camera, a video file, or a folder of frames.

Keeping this behind one interface means the whole pipeline can be exercised on a
laptop against the recorded footage, without touching the board and without a
webcam.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np

from .config import SceneConfig


class FrameSource(ABC):
    fps: float = 30.0

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """Return a BGR frame, or None when the source is exhausted."""

    def release(self) -> None:
        pass

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class WebcamSource(FrameSource):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        # On Linux/board OpenCV defaults to GStreamer for integer indices, which
        # fails on the C920; force V4L2 and MJPG for smooth 1280x720 over USB 2.
        if hasattr(cv2, "CAP_V4L2"):
            self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"cannot open camera index {index}. On the board check /dev/video*, "
                "on Windows close any app already using the webcam."
            )
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.fps = float(fps)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


class VideoSource(FrameSource):
    def __init__(self, path: str | Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video file {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        self.cap.release()


class DirectorySource(FrameSource):
    """Replays a folder of JPEGs, looping, paced at the capture rate."""

    def __init__(self, folder: str | Path, fps: float = 2.0) -> None:
        self.files = sorted(Path(folder).glob("*.jpg"))
        if not self.files:
            raise RuntimeError(f"no .jpg frames in {folder}")
        self.fps = float(fps)
        self.index = 0

    def read(self) -> np.ndarray | None:
        path = self.files[self.index % len(self.files)]
        self.index += 1
        frame = cv2.imread(str(path))
        if frame is None:
            return None
        return frame


def open_source(spec: str | None, config: SceneConfig) -> FrameSource:
    """spec: None or 'webcam' | folder path | video file path."""
    if spec is None or spec in ("webcam", "camera"):
        return WebcamSource(
            config.camera_index, config.frame_width, config.frame_height, config.fps
        )

    path = Path(spec)
    if path.is_dir():
        return DirectorySource(path)
    if path.is_file():
        return VideoSource(path)
    raise RuntimeError(f"source not found: {spec}")
