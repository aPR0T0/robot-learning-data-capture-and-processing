"""Video in / out with whatever is installed (OpenCV, then imageio). Arrays are RGB uint8 (T, H, W, 3)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_video(path: str | Path, stride: int = 1, max_frames: int | None = None) -> tuple[np.ndarray, float]:
    """Frames (every ``stride``-th) and the video's fps. A folder of images reads as a video at 30 fps."""
    path = Path(path)
    if path.is_dir():
        from PIL import Image

        files = sorted(p for p in path.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))[::stride]
        files = files[:max_frames] if max_frames else files
        return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files]), 30.0
    cv2 = _cv2()
    if cv2 is not None:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames, i = [], 0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(f[:, :, ::-1])
                if max_frames and len(frames) >= max_frames:
                    break
            i += 1
        cap.release()
        return np.stack(frames), float(fps)
    try:
        import imageio.v3 as iio
    except ImportError as e:
        raise ImportError("reading video needs OpenCV or imageio: pip install 'rlcap[video]'") from e
    meta = iio.immeta(path)
    frames = iio.imread(path)[::stride]
    return (frames[:max_frames] if max_frames else frames), float(meta.get("fps", 30.0))


def write_video(path: str | Path, frames: np.ndarray, fps: float) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2 = _cv2()
    if cv2 is not None:
        h, w = frames.shape[1:3]
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            vw.write(np.ascontiguousarray(f[:, :, ::-1]))
        vw.release()
    else:
        try:
            import imageio.v3 as iio
        except ImportError as e:
            raise ImportError("writing video needs OpenCV or imageio: pip install 'rlcap[video]'") from e
        iio.imwrite(path, frames, fps=fps)
    return path


def _cv2():
    """OpenCV if it imports; None otherwise (not installed, or the full build without the system libGL)."""
    try:
        import cv2

        return cv2
    except ImportError:
        return None


def write_frames(folder: str | Path, frames: np.ndarray, ext: str = "jpg") -> Path:
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(frames):
        Image.fromarray(f).save(folder / f"{i:06d}.{ext}", quality=92)
    return folder


def encode_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def default_K(width: int, height: int, hfov_deg: float = 65.0) -> np.ndarray:
    """A pinhole guess for an unknown camera (phones ~65-75 deg horizontal FOV)."""
    f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
