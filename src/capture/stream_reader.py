"""
Threaded producer-consumer video/image reader.

Keeps only the latest frame in a single-slot buffer so that inference
always processes the most recent frame without queue lag.
"""
import threading
import time
import logging
from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class StreamReader:
    """Background thread that reads frames and stores the latest one."""

    def __init__(self, source: Union[int, str], is_image: bool = False) -> None:
        self.source = source
        self.is_image = is_image
        self.cap: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.frame_available = threading.Event()
        self.finished = False
        self._open()

    def _open(self) -> None:
        if self.is_image:
            frame = cv2.imread(self.source)
            if frame is None:
                raise ValueError(f"Could not read image: {self.source}")
            with self.lock:
                self.latest_frame = frame
            self.frame_available.set()
            return

        if isinstance(self.source, int):
            self.cap = cv2.VideoCapture(self.source)
        else:
            self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            raise ValueError(f"Could not open video source: {self.source}")

        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                # EOF (file) or dropped connection (RTSP). Signal the consumer
                # instead of leaving it spinning on the last finite frame.
                self.finished = True
                break
            with self.lock:
                self.latest_frame = frame  # overwrite – drop stale frames
            self.frame_available.set()
            time.sleep(0.001)  # yield

    def read(self) -> Optional[np.ndarray]:
        """Return a copy of the latest frame (or None)."""
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def is_finished(self) -> bool:
        """True once the source has hit EOF or dropped."""
        return self.finished and not self.running

    def release(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
