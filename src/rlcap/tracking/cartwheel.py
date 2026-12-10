"""Cartwheel Comic 4.6: video -> full-body + hands motion, read back as 21-keypoint hand tracks.

Comic is Cartwheel's motion-capture model family; 4.6 is the hand / finger dexterity update. It is served through
Scenario's API (model ``model_cartwheel-video-to-motion``) and Cartwheel's own API. The flow, all stdlib HTTP:

    1. upload the video          POST /uploads -> PUT the part -> POST /uploads/{id}/action {"action": "complete"}
                                 -> poll GET /uploads/{id} until status "imported" (entityId = the asset id)
    2. run the model             POST /generate/custom/{model_id} {video, comicModel, outputFormat: glb, frameRate}
    3. poll the job              GET /jobs/{jobId} until status "success" (metadata.assetIds = the outputs)
    4. download the GLB          GET /assets/{assetId} -> asset.url
    5. read the hand bones       tracking/gltf_motion.py -> (T, H, 21, 3), metres, world frame (z up)

``comic_model`` defaults to ``comic4.6``. Scenario's public parameter list (Dec 2026) still names only ``comic4`` and
``comic3``, so when the API rejects the value the client retries with ``fallback_model`` (``comic4``) and records the
version actually used in ``track.meta["comic_model"]``. Auth: HTTP basic with ``SCENARIO_API_KEY`` /
``SCENARIO_API_SECRET``, project ``SCENARIO_PROJECT_ID``. Already have a GLB / FBX-converted GLB from Cartwheel's web
app? ``rlcap track motion.glb --tracker cartwheel`` reads it directly with no API call.
"""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from rlcap.io_video import write_video
from rlcap.tracking.base import HandTracker, register
from rlcap.tracking.gltf_motion import Y_UP_TO_Z_UP, hand_keypoints, read_glb, sample_skeleton
from rlcap.tracking.schema import HandTrack


class CartwheelError(RuntimeError):
    pass


class ScenarioClient:
    def __init__(self, base_url: str, key: str, secret: str, project_id: str | None, timeout: float = 60.0):
        self.base = base_url.rstrip("/")
        self.auth = "Basic " + base64.b64encode(f"{key}:{secret}".encode()).decode()
        self.project_id, self.timeout = project_id, timeout

    def _url(self, path: str, **q) -> str:
        if self.project_id:
            q.setdefault("projectId", self.project_id)
        q = {k: v for k, v in q.items() if v is not None}
        return f"{self.base}{path}" + (f"?{urllib.parse.urlencode(q)}" if q else "")

    def request(self, method: str, path: str, body: dict | None = None, **q) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self._url(path, **q), data=data, method=method,
                                     headers={"Authorization": self.auth, "Content-Type": "application/json",
                                              "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            raise CartwheelError(f"{method} {path} -> HTTP {e.code}: {e.read()[:500]!r}") from e

    def upload_video(self, path: Path, poll_s: float = 2.0, timeout_s: float = 600.0) -> str:
        size = path.stat().st_size
        up = self.request("POST", "/uploads", {"fileName": path.name, "contentType": "video/mp4", "kind": "video",
                                                "parts": 1, "fileSize": size})["upload"]
        req = urllib.request.Request(up["parts"][0]["url"], data=path.read_bytes(), method="PUT",
                                     headers={"Content-Type": "video/mp4"})
        urllib.request.urlopen(req, timeout=self.timeout).read()
        self.request("POST", f"/uploads/{up['id']}/action", {"action": "complete"})
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            u = self.request("GET", f"/uploads/{up['id']}")["upload"]
            if u.get("status") == "imported" and u.get("entityId"):
                return u["entityId"]
            if u.get("status") == "failed":
                raise CartwheelError(f"upload failed: {u}")
            time.sleep(poll_s)
        raise CartwheelError("upload timed out")

    def run(self, model_id: str, params: dict) -> str:
        return self.request("POST", f"/generate/custom/{model_id}", params)["job"]["jobId"]

    def wait(self, job_id: str, poll_s: float = 5.0, timeout_s: float = 3600.0) -> dict:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            job = self.request("GET", f"/jobs/{job_id}")["job"]
            st = job.get("status")
            if st == "success":
                return job
            if st in ("failure", "canceled"):
                raise CartwheelError(f"job {job_id} {st}: {job.get('metadata', {}).get('error')}")
            time.sleep(poll_s)
        raise CartwheelError(f"job {job_id} timed out")

    def asset_url(self, asset_id: str) -> str:
        a = self.request("GET", f"/assets/{asset_id}")
        a = a.get("asset", a)
        return a["url"]


@register("cartwheel")
class CartwheelTracker(HandTracker):
    def __init__(self, comic_model: str = "comic4.6", fallback_model: str | None = "comic4",
                 model_id: str = "model_cartwheel-video-to-motion", base_url: str = "https://api.cloud.scenario.com/v1",
                 hands: list[str] | None = None, frame_rate: float = 30, num_people: int = 1,
                 extra_params: dict | None = None, name_map: dict | None = None, up_axis: str = "Y",
                 key_env: str = "SCENARIO_API_KEY", secret_env: str = "SCENARIO_API_SECRET",
                 project_env: str = "SCENARIO_PROJECT_ID", cache_dir: str | None = "~/.cache/rlcap/cartwheel",
                 poll_s: float = 5.0, timeout_s: float = 3600.0, client: ScenarioClient | None = None, **cfg):
        super().__init__(**cfg)
        self.comic_model, self.fallback_model, self.model_id = comic_model, fallback_model, model_id
        self.base_url, self.hands, self.frame_rate, self.num_people = base_url, hands or ["left", "right"], \
            frame_rate, num_people
        self.extra_params, self.name_map, self.up_axis = extra_params or {}, name_map or {}, up_axis
        self.key_env, self.secret_env, self.project_env = key_env, secret_env, project_env
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else None
        self.poll_s, self.timeout_s, self._client = poll_s, timeout_s, client

    @property
    def client(self) -> ScenarioClient:
        if self._client is None:
            k, s = os.environ.get(self.key_env), os.environ.get(self.secret_env)
            if not (k and s):
                raise CartwheelError(f"set {self.key_env} and {self.secret_env} (Scenario API key + secret)")
            self._client = ScenarioClient(self.base_url, k, s, os.environ.get(self.project_env))
        return self._client

    # ------------------------------------------------------------------------------------------ API
    def video_to_glb(self, video: Path) -> tuple[bytes, str]:
        """Run Comic on a video; returns (GLB bytes, the comic model version used). Cached by file content."""
        import hashlib

        h = hashlib.sha1(video.read_bytes()).hexdigest()[:16]
        cache = self.cache_dir / f"{h}_{self.comic_model}_{self.frame_rate}.glb" if self.cache_dir else None
        if cache and cache.exists():
            return cache.read_bytes(), json.loads(cache.with_suffix(".json").read_text())["comic_model"]
        asset = self.client.upload_video(video)
        used = self.comic_model
        params = {"video": asset, "comicModel": used, "outputFormat": "glb", "frameRate": self.frame_rate,
                  "numPeople": self.num_people, **self.extra_params}
        try:
            job_id = self.client.run(self.model_id, params)
        except CartwheelError as e:
            if not self.fallback_model or "HTTP 4" not in str(e):
                raise
            used = self.fallback_model
            job_id = self.client.run(self.model_id, {**params, "comicModel": used})
        job = self.client.wait(job_id, self.poll_s, self.timeout_s)
        ids = job.get("metadata", {}).get("assetIds") or []
        if not ids:
            raise CartwheelError(f"job {job_id} returned no assets: {job}")
        with urllib.request.urlopen(self.client.asset_url(ids[0]), timeout=300) as r:
            glb = r.read()
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(glb)
            cache.with_suffix(".json").write_text(json.dumps({"comic_model": used, "job": job_id}))
        return glb, used

    # ------------------------------------------------------------------------------------------ tracking
    def track(self, video: str | Path | np.ndarray, fps: float | None = None) -> HandTrack:
        used = None
        if isinstance(video, np.ndarray):
            tmp = (self.cache_dir or Path(".")) / "_upload.mp4"
            video = write_video(tmp, video, fps or self.frame_rate)
        video = Path(video)
        if video.suffix.lower() == ".glb":
            glb = video.read_bytes()
        else:
            glb, used = self.video_to_glb(video)
        return self.glb_to_track(glb, fps or self.frame_rate, used)

    def glb_to_track(self, glb: bytes, fps: float, comic_model: str | None = None) -> HandTrack:
        gltf, binc = read_glb(glb)
        pos, _t = sample_skeleton(gltf, binc, fps)
        kps = []
        for side in self.hands:
            kp = hand_keypoints(pos, side, self.name_map.get(side))
            if kp is None:
                kp = np.full((len(_t), 21, 3), np.nan)
            kps.append(kp)
        kp = np.stack(kps, 1)
        if self.up_axis.upper() == "Y":
            kp = kp @ Y_UP_TO_Z_UP.T
        conf = np.isfinite(kp).all(-1).astype(float)
        return HandTrack(kp, conf, fps, list(self.hands), "world", f"cartwheel:{comic_model or 'glb'}",
                         meta={"comic_model": comic_model, "bones": sorted(pos)})
