"""Arms and cameras for ALOHA-style teleop. Every device has a mock twin so the whole recorder runs (and is tested)
without hardware.

Arm state is ALOHA's per-arm 7-vector: 6 joints (rad) + the gripper normalised to [0 closed, 1 open].
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod

import numpy as np


# ============================================================================================ arms
class Arm(ABC):
    n_joints = 6

    @abstractmethod
    def read(self) -> np.ndarray: ...

    def write(self, q: np.ndarray) -> None:          # leaders are read-only
        raise NotImplementedError(f"{type(self).__name__} does not take commands")

    def effort(self) -> np.ndarray:
        return np.zeros(self.n_joints + 1)

    def torque(self, on: bool) -> None:
        pass

    def close(self) -> None:
        pass


class MockArm(Arm):
    """A leader replays smooth sinusoids with a periodic gripper squeeze; a follower tracks commands with a lag."""

    def __init__(self, role: str = "leader", seed: int = 0, lag: float = 0.3, **_):
        self.role, self.lag = role, lag
        self.rng = np.random.default_rng(seed)
        self.phase = self.rng.uniform(0, 2 * np.pi, 7)
        self.freq = self.rng.uniform(0.1, 0.4, 7)
        self.q = np.zeros(7)
        self.q[6] = 1.0
        self.t0 = time.perf_counter()

    def read(self) -> np.ndarray:
        if self.role == "leader":
            t = time.perf_counter() - self.t0
            q = 0.4 * np.sin(2 * np.pi * self.freq * t + self.phase)
            q[6] = 0.5 + 0.5 * np.cos(2 * np.pi * 0.25 * t + self.phase[6])
            return q
        return self.q.copy()

    def write(self, q: np.ndarray) -> None:
        self.q = self.q + (1 - self.lag) * (np.asarray(q, float) - self.q)


class DynamixelArm(Arm):
    """Dynamixel X-series arm (ViperX / WidowX as in ALOHA) over a U2D2, via dynamixel_sdk (protocol 2.0).

    ``ids`` lists the 7 primary motor IDs in ALOHA order (waist, shoulder, elbow, forearm_roll, wrist_angle,
    wrist_rotate, gripper); the doubled shoulder / elbow motors follow their primaries as shadow IDs set in the
    motor firmware (Interbotix's default), so they are not addressed here.
    """

    ADDR_TORQUE, ADDR_GOAL, ADDR_POS, ADDR_CUR = 64, 116, 132, 126

    def __init__(self, port: str, ids: list[int], baudrate: int = 1_000_000, signs: list[float] | None = None,
                 offsets: list[float] | None = None, gripper_ticks: list[int] = (1400, 2600), role: str = "follower",
                 **_):
        from dynamixel_sdk import COMM_SUCCESS, GroupSyncRead, GroupSyncWrite, PacketHandler, PortHandler

        self._ok = COMM_SUCCESS
        self.ids, self.role = list(ids), role
        self.signs = np.asarray(signs or [1] * 6, float)
        self.offsets = np.asarray(offsets or [0] * 6, float)
        self.g_lo, self.g_hi = gripper_ticks
        self.port = PortHandler(port)
        if not self.port.openPort() or not self.port.setBaudRate(baudrate):
            raise RuntimeError(f"cannot open {port} at {baudrate}")
        self.ph = PacketHandler(2.0)
        self.reader = GroupSyncRead(self.port, self.ph, self.ADDR_POS, 4)
        self.cur_reader = GroupSyncRead(self.port, self.ph, self.ADDR_CUR, 2)
        self.writer = GroupSyncWrite(self.port, self.ph, self.ADDR_GOAL, 4)
        for i in self.ids:
            self.reader.addParam(i)
            self.cur_reader.addParam(i)
        self.torque(role == "follower")

    def _ticks(self) -> np.ndarray:
        if self.reader.txRxPacket() != self._ok:
            raise RuntimeError("dynamixel sync read failed")
        t = np.array([self.reader.getData(i, self.ADDR_POS, 4) for i in self.ids], np.int64)
        return np.where(t > 2 ** 31, t - 2 ** 32, t).astype(float)

    def read(self) -> np.ndarray:
        t = self._ticks()
        q = np.empty(7)
        q[:6] = self.signs * (t[:6] - 2048) * (2 * np.pi / 4096) + self.offsets
        q[6] = np.clip((t[6] - self.g_lo) / (self.g_hi - self.g_lo), 0, 1)
        return q

    def write(self, q: np.ndarray) -> None:
        q = np.asarray(q, float)
        ticks = np.empty(7, np.int64)
        ticks[:6] = np.round((q[:6] - self.offsets) / self.signs / (2 * np.pi / 4096) + 2048)
        ticks[6] = round(self.g_lo + np.clip(q[6], 0, 1) * (self.g_hi - self.g_lo))
        self.writer.clearParam()
        for i, v in zip(self.ids, ticks):
            v = int(v) & 0xFFFFFFFF
            self.writer.addParam(i, bytes([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF]))
        self.writer.txPacket()

    def effort(self) -> np.ndarray:
        if self.cur_reader.txRxPacket() != self._ok:
            return np.full(7, np.nan)
        c = np.array([self.cur_reader.getData(i, self.ADDR_CUR, 2) for i in self.ids], np.int64)
        return np.where(c > 2 ** 15, c - 2 ** 16, c) * 2.69e-3       # A (X-series: 2.69 mA / unit)

    def torque(self, on: bool) -> None:
        for i in self.ids:
            self.ph.write1ByteTxRx(self.port, i, self.ADDR_TORQUE, int(on))

    def close(self) -> None:
        self.torque(False)
        self.port.closePort()


# ============================================================================================ cameras
class Camera(ABC):
    name = "cam"

    @abstractmethod
    def latest(self) -> tuple[np.ndarray, float]:
        """(RGB frame, capture time perf_counter); never blocks the control loop."""

    def close(self) -> None:
        pass


class MockCamera(Camera):
    def __init__(self, name: str = "cam", width: int = 640, height: int = 480, **_):
        self.name, self.w, self.h, self.n = name, width, height, 0
        yy, xx = np.mgrid[0:height, 0:width]
        self.base = np.stack([xx * 255 // max(width - 1, 1), yy * 255 // max(height - 1, 1),
                              np.full_like(xx, 128)], -1).astype(np.uint8)

    def latest(self) -> tuple[np.ndarray, float]:
        self.n += 1
        f = self.base.copy()
        f[:16, : (self.n * 7) % self.w] = 255                    # a moving bar = frame counter
        return f, time.perf_counter()


class OpenCVCamera(Camera):
    """A USB / V4L2 camera read on its own thread; the control loop takes whatever frame is newest."""

    def __init__(self, name: str, device: int | str = 0, width: int = 640, height: int = 480, fps: int = 30,
                 fourcc: str | None = "MJPG", **_):
        import cv2

        self.name = name
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2 if isinstance(device, int) else cv2.CAP_ANY)
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {name}: cannot open {device}")
        self.frame, self.stamp = np.zeros((height, width, 3), np.uint8), 0.0
        self._lock, self._stop = threading.Lock(), False
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self.frame, self.stamp = f[:, :, ::-1].copy(), time.perf_counter()

    def latest(self) -> tuple[np.ndarray, float]:
        with self._lock:
            return self.frame, self.stamp

    def close(self) -> None:
        self._stop = True
        self._th.join(timeout=1)
        self.cap.release()


ARMS = {"mock": MockArm, "dynamixel": DynamixelArm}
CAMERAS = {"mock": MockCamera, "opencv": OpenCVCamera}


def make_arm(spec: dict, role: str) -> Arm:
    spec = dict(spec)
    return ARMS[spec.pop("type", "mock")](role=role, **spec)


def make_camera(name: str, spec: dict) -> Camera:
    spec = dict(spec)
    return CAMERAS[spec.pop("type", "mock")](name=name, **spec)
