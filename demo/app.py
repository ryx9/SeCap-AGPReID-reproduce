#!/usr/bin/env python3
"""Local SeCap Re-ID Command Center server.

Provides a zero-extra-dependency, thread-safe multi-task web application for:
- Asynchronous gallery image retrieval (single-model or CARGO vs LAGPeR comparison)
- Batch / multi-video Re-ID annotation (self-contained tracking or gallery-guided)
- Live multi-camera MJPEG wall (independent or shared cross-camera identity bank)
- Unified multi-task queue with cooperative cancellation, progress/ETA, and structured errors
- HTTP Range streaming for smooth browser playback and curated demo serving
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import io
import json
import logging
import mimetypes
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
DEMO = Path(__file__).resolve().parent
STATIC = DEMO / "web"
OUT = DEMO / "outputs"
TASKS_OUT = OUT / "tasks"
DEMOS_DIR = ROOT / "results" / "video-demos"
REPRO_DIR = ROOT / "results" / "reproduction"
ASSETS_DIR = ROOT / "assets"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".ts"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOG = logging.getLogger("secap.demo")


# ---------------------------------------------------------------------------
# Structured Exceptions
# ---------------------------------------------------------------------------

class DemoError(Exception):
    """Base structured error surfaced cleanly to the API and UI."""

    status: int = HTTPStatus.BAD_REQUEST
    code: str = "DEMO_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status: int | None = None,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status is not None:
            self.status = status
        self.hint = hint

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": False,
            "error": self.message,
            "code": self.code,
        }
        if self.hint:
            payload["hint"] = self.hint
        return payload


class ValidationError(DemoError):
    status = HTTPStatus.BAD_REQUEST
    code = "VALIDATION_ERROR"


class NotFoundError(DemoError):
    status = HTTPStatus.NOT_FOUND
    code = "NOT_FOUND"


class ArtifactMissingError(DemoError):
    status = HTTPStatus.SERVICE_UNAVAILABLE
    code = "ARTIFACT_MISSING"

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(
            message,
            hint=hint or "Extract checkpoints via `uv run python demo/setup_artifacts.py` or pass --cargo-checkpoint / --lagper-checkpoint.",
        )


class SourceOpenError(DemoError):
    status = HTTPStatus.UNPROCESSABLE_ENTITY
    code = "SOURCE_OPEN_FAILED"


class InferenceError(DemoError):
    status = HTTPStatus.INTERNAL_SERVER_ERROR
    code = "INFERENCE_ERROR"


class TaskCancelledError(DemoError):
    status = 499
    code = "TASK_CANCELLED"


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sanitize_filename(raw_name: str, fallback: str = "file") -> str:
    base = Path(raw_name.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or fallback


def parse_bool(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    val = str(raw).strip().lower()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off", ""}:
        return False
    return default


def parse_float(raw: Any, default: float, *, low: float, high: float, name: str) -> float:
    if raw is None or (isinstance(raw, (bytes, str)) and not str(raw.decode() if isinstance(raw, bytes) else raw).strip()):
        return default
    try:
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        val = float(text.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid numeric value for `{name}`.") from exc
    if not (low <= val <= high):
        raise ValidationError(f"`{name}` must be between {low} and {high} (got {val}).")
    return val


def parse_int(raw: Any, default: int, *, low: int, high: int, name: str) -> int:
    if raw is None or (isinstance(raw, (bytes, str)) and not str(raw.decode() if isinstance(raw, bytes) else raw).strip()):
        return default
    try:
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        val = int(text.strip())
    except ValueError as exc:
        raise ValidationError(f"Invalid integer value for `{name}`.") from exc
    if not (low <= val <= high):
        raise ValidationError(f"`{name}` must be between {low} and {high} (got {val}).")
    return val


def resolve_safe_subpath(base: Path, rel: str) -> Path:
    base_resolved = base.resolve()
    cleaned = unquote(rel).lstrip("/")
    candidate = (base_resolved / cleaned).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise NotFoundError("Invalid path.")
    return candidate


def collect_images_from_path(raw: str, limit: int = 2000) -> list[Path]:
    text = (raw or "").strip()
    if not text:
        raise ValidationError("Path cannot be empty.")
    p = Path(text).expanduser().resolve()
    if not p.exists():
        raise ValidationError(
            f"Path does not exist: {p}",
            hint="Check that the local path exists on the machine running demo/app.py.",
        )
    if p.is_file():
        if p.suffix.lower() not in IMAGE_EXTS:
            raise ValidationError(f"Unsupported image extension: {p.suffix or '(none)'}")
        return [p]
    files = sorted(x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in IMAGE_EXTS)[:limit]
    if not files:
        raise ValidationError(
            f"No supported images found under {p}.",
            hint=f"Supported extensions: {', '.join(sorted(IMAGE_EXTS))}.",
        )
    return files


def save_uploaded_images(
    items: list[tuple[str, bytes]],
    dest: Path,
    *,
    limit: int | None = None,
) -> tuple[list[Path], dict[Path, str], int]:
    dest.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    display_names: dict[Path, str] = {}
    skipped = 0
    for idx, (raw_name, data) in enumerate(items):
        if limit and len(saved) >= limit:
            break
        clean = sanitize_filename(raw_name, fallback=f"img_{idx:04d}.jpg")
        if Path(clean).suffix.lower() not in IMAGE_EXTS or not data:
            skipped += 1
            continue
        target = (dest / f"{idx:04d}_{clean}").resolve()
        target.write_bytes(data)
        saved.append(target)
        display_names[target] = Path(raw_name.replace("\\", "/")).name or clean
    return saved, display_names, skipped


def parse_multipart(body: bytes, content_type: str) -> tuple[dict[str, bytes], dict[str, list[tuple[str, bytes]]]]:
    match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "")
    if not match:
        raise ValidationError("Expected multipart/form-data submission.")
    boundary = (match.group(1) or match.group(2)).encode("latin-1")
    fields_out: dict[str, bytes] = {}
    files_out: dict[str, list[tuple[str, bytes]]] = {}
    delimiter = b"--" + boundary
    for part in body.split(delimiter):
        part = part.lstrip(b"\r\n")
        if not part or part.startswith(b"--"):
            continue
        header_bytes, sep, value = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        if value.endswith(b"\r\n"):
            value = value[:-2]
        name_match = re.search(rb'name="([^"]+)"', header_bytes)
        if not name_match:
            continue
        key = name_match.group(1).decode("utf-8", "replace")
        fn_match = re.search(rb'filename="([^"]*)"', header_bytes)
        if fn_match:
            filename = fn_match.group(1).decode("utf-8", "replace")
            if filename:
                files_out.setdefault(key, []).append((filename, value))
        else:
            fields_out[key] = value
    return fields_out, files_out


def _git_common_root() -> Path | None:
    """If running inside a git worktree, resolve the parent repository root."""
    git_entry = ROOT / ".git"
    if not git_entry.is_file():
        return None
    try:
        line = git_entry.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (ROOT / gitdir).resolve()
            if gitdir.parent.name == "worktrees" and gitdir.parents[1].name == ".git":
                return gitdir.parents[2]
    except OSError:
        return None
    return None


def resolve_artifact_paths(primary_cfg: Path, primary_ck: Path, fallback_name: str) -> tuple[Path, Path]:
    """Use configured paths if present; otherwise search repo/worktree checkpoint folders."""
    if primary_cfg.is_file() and primary_ck.is_file():
        return primary_cfg, primary_ck

    lower = fallback_name.lower()
    roots = [ROOT]
    common = _git_common_root()
    if common and common != ROOT:
        roots.append(common)

    cfg_candidates = [primary_cfg]
    ck_candidates = [primary_ck]
    for base in roots:
        cfg_candidates.extend([
            base / "demo" / "artifacts" / lower / "config.yaml",
            base / fallback_name / "config.yaml",
            base / "checkpoints" / fallback_name / "config.yaml",
            base / "results" / "reproduction" / lower / fallback_name / "config.yaml",
        ])
        ck_candidates.extend([
            base / "demo" / "artifacts" / lower / "model_best.pth",
            base / "checkpoints" / fallback_name / "model_best.pth",
        ])

    cfg = next((p for p in cfg_candidates if p.is_file()), primary_cfg)
    ck = next((p for p in ck_candidates if p.is_file()), primary_ck)
    return cfg, ck


# ---------------------------------------------------------------------------
# ML Engines (Thread-safe, Resilient, OOM-aware)
# ---------------------------------------------------------------------------

class ReIDEngine:
    """Thread-safe lazy loader and batch embedder for a SeCap FastReID checkpoint."""

    def __init__(self, name: str, cfg_path: Path, ck_path: Path) -> None:
        self.name = name
        self.cfg_path = cfg_path
        self.ck_path = ck_path
        self.model = None
        self.cfg = None
        self.device = "cpu"
        self.torch = None
        self.np = None
        self.Image = None
        self.lock = threading.RLock()
        self.load_error: str | None = None

    @property
    def available(self) -> bool:
        return self.cfg_path.is_file() and self.ck_path.is_file()

    def status_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": str(self.cfg_path),
            "checkpoint": str(self.ck_path),
            "available": self.available,
            "loaded": self.model is not None,
            "device": self.device if self.model is not None else None,
            "error": self.load_error,
        }

    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            if not self.cfg_path.is_file() or not self.ck_path.is_file():
                missing = []
                if not self.cfg_path.is_file():
                    missing.append(f"config ({self.cfg_path})")
                if not self.ck_path.is_file():
                    missing.append(f"checkpoint ({self.ck_path})")
                msg = f"Missing {self.name.upper()} artifacts: {', '.join(missing)}."
                self.load_error = msg
                raise ArtifactMissingError(msg)
            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            try:
                import numpy as np
                import torch
                from PIL import Image
                from fastreid.config import get_cfg
                from fastreid.modeling import build_model
                from fastreid.utils.checkpoint import Checkpointer

                cfg = get_cfg()
                cfg.merge_from_file(str(self.cfg_path))
                cfg.defrost()
                cfg.MODEL.BACKBONE.PRETRAIN = False
                device = "cuda" if torch.cuda.is_available() else "cpu"
                cfg.MODEL.DEVICE = device
                cfg.freeze()

                model = build_model(cfg).eval()
                Checkpointer(model).load(str(self.ck_path))

                self.np = np
                self.torch = torch
                self.Image = Image
                self.cfg = cfg
                self.device = device
                self.model = model
                self.load_error = None
                LOG.info("Loaded SeCap %s model on %s", self.name.upper(), device)
            except DemoError:
                raise
            except Exception as exc:
                self.load_error = str(exc)
                raise InferenceError(
                    f"Failed to load {self.name.upper()} checkpoint: {exc}",
                    hint="Verify the checkpoint file is intact (`uv run python demo/setup_artifacts.py --force`).",
                ) from exc

    def _preprocess_bgr(self, im: Any) -> Any:
        np = self.np
        Image = self.Image
        if im is None or getattr(im, "size", 0) == 0:
            raise ValueError("Empty image crop")
        if im.ndim == 2:
            rgb = np.stack([im, im, im], axis=-1)
        elif im.ndim == 3 and im.shape[2] == 4:
            rgb = im[:, :, [2, 1, 0]]
        elif im.ndim == 3 and im.shape[2] == 3:
            rgb = im[:, :, ::-1]
        else:
            raise ValueError(f"Unsupported image shape: {im.shape}")
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        target_w, target_h = int(self.cfg.INPUT.SIZE_TEST[1]), int(self.cfg.INPUT.SIZE_TEST[0])
        resized = np.asarray(
            Image.fromarray(rgb).resize((target_w, target_h), Image.Resampling.BICUBIC),
            dtype="float32",
        )
        return self.torch.from_numpy(resized.transpose(2, 0, 1).copy())

    def embed(
        self,
        images_bgr: list[Any],
        *,
        batch_size: int = 24,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        with self.lock:
            self.load()
            if not images_bgr:
                return self.torch.empty((0, 0), dtype=self.torch.float32)

            tensors = [self._preprocess_bgr(im) for im in images_bgr]
            dev = next(self.model.parameters()).device
            out_chunks = []
            idx = 0
            cur_bs = max(1, batch_size)
            while idx < len(tensors):
                if cancel_event is not None and cancel_event.is_set():
                    raise TaskCancelledError("Embedding cancelled.")
                batch = self.torch.stack(tensors[idx : idx + cur_bs])
                try:
                    with self.torch.inference_mode():
                        feats = self.model({"images": batch.to(dev)})
                    feats = self.torch.nn.functional.normalize(feats, dim=1).cpu()
                    out_chunks.append(feats)
                    idx += cur_bs
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        LOG.warning("CUDA OOM at batch=%d; retrying with batch=%d", cur_bs, cur_bs // 2)
                        if self.torch.cuda.is_available():
                            self.torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    raise InferenceError(
                        f"Re-ID inference failed ({self.name.upper()}): {exc}",
                        hint="If running on a small GPU, stop concurrent video/live tasks to free VRAM.",
                    ) from exc
            return self.torch.cat(out_chunks, dim=0)

    def embed_paths(
        self,
        paths: list[Path],
        *,
        batch_size: int = 24,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[tuple[Path, Any]], int]:
        import cv2

        self.load()
        pairs: list[tuple[Path, Any]] = []
        skipped = 0
        total = len(paths)
        for offset in range(0, total, batch_size):
            if cancel_event is not None and cancel_event.is_set():
                raise TaskCancelledError("Cancelled while reading/embedding images.")
            chunk_paths = paths[offset : offset + batch_size]
            valid_paths: list[Path] = []
            valid_imgs: list[Any] = []
            for p in chunk_paths:
                img = cv2.imread(str(p))
                if img is None or img.size == 0:
                    skipped += 1
                    continue
                valid_paths.append(p)
                valid_imgs.append(img)
            if valid_imgs:
                embs = self.embed(valid_imgs, batch_size=batch_size, cancel_event=cancel_event)
                for p, emb in zip(valid_paths, embs):
                    pairs.append((p, emb))
            if on_progress is not None:
                on_progress(min(offset + len(chunk_paths), total), total)
        return pairs, skipped


class GalleryStore:
    """Thread-safe LRU cache for embedded gallery folders/uploads."""

    def __init__(self, reid: ReIDEngine, max_entries: int = 12) -> None:
        self.reid = reid
        self.max_entries = max_entries
        self.cache: OrderedDict[tuple[Any, ...], tuple[list[Path], Any, int]] = OrderedDict()
        self.lock = threading.Lock()

    def get(
        self,
        raw: str,
        limit: int = 2000,
        *,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Path], Any, int]:
        files = collect_images_from_path(raw, limit=limit)
        root = Path(raw).expanduser().resolve()
        max_mtime = max(x.stat().st_mtime_ns for x in files)
        key = (str(root), len(files), max_mtime, limit)

        with self.lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                if on_progress is not None:
                    on_progress(len(files), len(files))
                return cached

        pairs, skipped = self.reid.embed_paths(
            files, cancel_event=cancel_event, on_progress=on_progress
        )
        if not pairs:
            raise ValidationError(
                "Gallery contains no readable images.",
                hint="All selected files failed to decode as valid images.",
            )
        valid_paths = [p for p, _ in pairs]
        feats = self.reid.torch.stack([e for _, e in pairs], dim=0)
        entry = (valid_paths, feats, skipped)
        with self.lock:
            self.cache[key] = entry
            self.cache.move_to_end(key)
            while len(self.cache) > self.max_entries:
                self.cache.popitem(last=False)
        return entry


class DetectorEngine:
    """Thread-safe lazy YOLO person detector."""

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.model = None
        self.lock = threading.Lock()
        self.load_error: str | None = None

    def status_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "loaded": self.model is not None,
            "error": self.load_error,
        }

    def load(self) -> None:
        with self.lock:
            if self.model is not None:
                return
            try:
                from ultralytics import YOLO

                self.model = YOLO(self.weights)
                self.load_error = None
                LOG.info("Loaded YOLO detector (%s)", self.weights)
            except Exception as exc:
                self.load_error = str(exc)
                raise InferenceError(
                    f"Failed to load person detector ({self.weights}): {exc}",
                    hint="Ensure Ultralytics can access the weights file locally or via network.",
                ) from exc

    def detect_people(self, frame: Any, conf: float = 0.25) -> list[tuple[tuple[int, int, int, int], float]]:
        with self.lock:
            if self.model is None:
                self.load()
            try:
                result = self.model(frame, classes=[0], conf=conf, verbose=False)[0]
            except Exception as exc:
                raise InferenceError(f"Person detection failed: {exc}") from exc
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        return [(tuple(map(int, b)), float(c)) for b, c in zip(xyxy, confs)]


# ---------------------------------------------------------------------------
# Tracking & Re-ID Association (Single-Source & Cross-Camera Shared Bank)
# ---------------------------------------------------------------------------

def box_area(box: tuple[int, int, int, int]) -> float:
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def box_ios(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection over smaller box area (catches nested partial YOLO detections)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    min_area = min(box_area(a), box_area(b))
    return inter / min_area if min_area > 0 else 0.0


def expand_box(box: tuple[int, int, int, int], ratio: float = 0.30) -> tuple[float, float, float, float]:
    w = max(1.0, float(box[2] - box[0]))
    h = max(1.0, float(box[3] - box[1]))
    dw, dh = w * ratio, h * ratio
    return (box[0] - dw, box[1] - dh, box[2] + dw, box[3] + dh)


def box_iou_float(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0.0 else 0.0


def shift_box(box: tuple[int, int, int, int], dx: float, dy: float) -> tuple[float, float, float, float]:
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def box_center_norm_dist(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    acx, acy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bcx, bcy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    scale = max(
        0.5 * ((a[3] - a[1]) + (b[3] - b[1])),
        0.5 * ((a[2] - a[0]) + (b[2] - b[0])),
        1.0,
    )
    return (((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5) / scale


def box_size_ratio(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ha = max(1.0, float(a[3] - a[1]))
    hb = max(1.0, float(b[3] - b[1]))
    return min(ha, hb) / max(ha, hb)


def linear_sum_assignment_min(cost_matrix: list[list[float]]) -> list[tuple[int, int]]:
    """Exact minimum-cost linear assignment (scipy C++ solver with zero-dependency fallback).

    Handles rectangular matrices of any shape (rows <= cols or rows > cols).
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return []
    n_cols = len(cost_matrix[0])
    if n_cols == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment as _scipy_lsa

        rows, cols = _scipy_lsa(cost_matrix)
        return [(int(r), int(c)) for r, c in zip(rows, cols)]
    except Exception:
        pass

    transposed = False
    if n_rows > n_cols:
        mat = [[cost_matrix[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = cost_matrix

    # Standard O(n^2 * m) shortest-augmenting-path Hungarian solver (1-indexed)
    inf = float("inf")
    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_i0 = mat[i0 - 1]
            ui0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - ui0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            if delta == inf:
                break
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0 != 0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r, c = p[j] - 1, j - 1
            pairs.append((c, r) if transposed else (r, c))
    return pairs


def suppress_duplicate_detections(
    boxes: list[tuple[int, int, int, int]],
    confs: list[float],
    embs: Any | None = None,
) -> tuple[list[int], list[float]]:
    """Remove duplicate/nested YOLO detections on the same person before track assignment.

    Preserves distinct foreground/background people whose boxes happen to overlap in 2D.
    Returns (kept_indices, max_peer_iou_for_each_kept_detection).
    """
    n = len(boxes)
    if n <= 1:
        return list(range(n)), [0.0] * n

    order = sorted(range(n), key=lambda i: (confs[i], box_area(boxes[i])), reverse=True)
    kept: list[int] = []
    for idx in order:
        box = boxes[idx]
        conf = confs[idx]
        area = box_area(box)
        is_dup = False
        for k in kept:
            kbox = boxes[k]
            karea = box_area(kbox)
            iou = box_iou(box, kbox)
            ios = box_ios(box, kbox)
            # Nearly identical duplicate box
            if iou >= 0.65:
                is_dup = True
                break
            # Pre-embedding conservative nested-crop check (low-conf, similar scale only)
            if embs is None:
                if ios >= 0.88 and conf < 0.36 and area >= 0.35 * karea:
                    is_dup = True
                    break
            else:
                # Appearance-verified duplicate/partial detection on the same person
                if iou >= 0.25 or ios >= 0.70:
                    pair_sim = float(embs[idx] @ embs[k])
                    if iou >= 0.55 and pair_sim >= 0.48:
                        is_dup = True
                        break
                    if (iou >= 0.28 or ios >= 0.70) and pair_sim >= 0.72:
                        is_dup = True
                        break
                    if (iou >= 0.25 or ios >= 0.78) and conf < 0.38 and pair_sim >= 0.56:
                        is_dup = True
                        break
        if not is_dup:
            kept.append(idx)

    # Compute peer overlap among surviving detections (flags mutual occlusion)
    peer_ious: list[float] = []
    for i_pos, idx in enumerate(kept):
        max_iou = 0.0
        for j_pos, other in enumerate(kept):
            if i_pos == j_pos:
                continue
            ov = box_iou(boxes[idx], boxes[other])
            if ov > max_iou:
                max_iou = ov
        peer_ious.append(max_iou)
    return kept, peer_ious


class TrackBank:
    """Thread-safe multi-stage Re-ID tracker with motion continuity, diverse multi-view
    appearance memory, tentative tracklet confirmation, cannot-link constraints,
    and online non-overlapping identity consolidation."""

    def __init__(
        self,
        *,
        sim_threshold: float = 0.38,
        iou_threshold: float = 0.25,
        iou_min_sim: float | None = None,
        ema_update_threshold: float | None = None,
        max_spatial_age: int = 15,
        max_views: int = 16,
        min_confirm_frames: int = 3,
        max_tentative_age: int = 5,
        allow_low_sim_view_update: bool = True,
    ) -> None:
        self.sim_threshold = float(sim_threshold)
        self.iou_threshold = float(iou_threshold)
        if iou_min_sim is not None:
            self.iou_min_sim = float(iou_min_sim)
        elif self.sim_threshold <= 0.45:
            self.iou_min_sim = float(min(0.18, max(0.12, self.sim_threshold - 0.16)))
        else:
            self.iou_min_sim = float(max(0.18, self.sim_threshold - 0.27))
        self.ema_update_threshold = (
            float(ema_update_threshold)
            if ema_update_threshold is not None
            else max(0.32, float(sim_threshold))
        )
        self.max_spatial_age = max(1, int(max_spatial_age))
        self.max_views = max(4, int(max_views))
        self.min_confirm_frames = max(1, int(min_confirm_frames))
        self.max_tentative_age = max(2, int(max_tentative_age))
        self.allow_low_sim_view_update = bool(allow_low_sim_view_update)
        self.refs: list[dict[str, Any]] = []
        self.tentatives: dict[str, list[dict[str, Any]]] = {}
        self.source_steps: dict[str, int] = {}
        self.next_display_id: int = 1
        self.reid_recoveries: int = 0
        self.merges: int = 0
        self.lock = threading.Lock()

    def reset(self) -> None:
        with self.lock:
            self.refs.clear()
            self.tentatives.clear()
            self.source_steps.clear()
            self.next_display_id = 1
            self.reid_recoveries = 0
            self.merges = 0

    def unique_count(self) -> int:
        with self.lock:
            return sum(1 for r in self.refs if r["merged_into"] is None)

    def stats(self) -> dict[str, int]:
        with self.lock:
            return {
                "unique_identities": sum(1 for r in self.refs if r["merged_into"] is None),
                "reid_recoveries": self.reid_recoveries,
                "consolidations": self.merges,
            }

    @staticmethod
    def _app_sim(emb: Any, trk: dict[str, Any]) -> float:
        ema_sim = float(trk["ema"] @ emb)
        mean_sim = float(trk["mean"] @ emb)
        views = trk["views"]
        if len(views) == 1:
            best_v = float(views[0] @ emb)
            return max(
                0.45 * best_v + 0.35 * ema_sim + 0.20 * mean_sim,
                0.50 * ema_sim + 0.50 * mean_sim,
            )
        view_sims = sorted((float(v @ emb) for v in views), reverse=True)
        best_v = view_sims[0]
        top_k = view_sims[: min(3, len(view_sims))]
        top_v_mean = sum(top_k) / len(top_k)
        return max(
            0.45 * best_v + 0.35 * ema_sim + 0.20 * mean_sim,
            0.45 * best_v + 0.30 * top_v_mean + 0.25 * mean_sim,
            0.50 * ema_sim + 0.50 * mean_sim,
        )

    @staticmethod
    def _app_sim_matrix(
        query_embs: list[Any],
        trks: list[dict[str, Any]],
        torch_mod: Any,
    ) -> list[list[float]]:
        """Vectorized exact equivalent of _app_sim(q, trk) for all (q, trk) pairs."""
        if not query_embs or not trks:
            return []
        with torch_mod.no_grad():
            q_mat = torch_mod.stack(query_embs, dim=0)
            ema_mat = torch_mod.stack([t["ema"] for t in trks], dim=0)
            mean_mat = torch_mod.stack([t["mean"] for t in trks], dim=0)
            ema_s = q_mat @ ema_mat.T
            mean_s = q_mat @ mean_mat.T

            v_mats = [t["views_mat"] for t in trks]
            counts = [int(vm.shape[0]) for vm in v_mats]
            all_v = torch_mod.cat(v_mats, dim=0)
            v_s = q_mat @ all_v.T

            if all(c == 1 for c in counts):
                a = 0.45 * v_s + 0.35 * ema_s + 0.20 * mean_s
                b = 0.50 * ema_s + 0.50 * mean_s
                return torch_mod.maximum(a, b).tolist()

            n_q = len(query_embs)
            n_t = len(trks)
            best_v = torch_mod.empty((n_q, n_t), dtype=ema_s.dtype, device=ema_s.device)
            top_m = torch_mod.empty((n_q, n_t), dtype=ema_s.dtype, device=ema_s.device)
            multi_mask = torch_mod.zeros((1, n_t), dtype=torch_mod.bool, device=ema_s.device)
            chunks = torch_mod.split(v_s, counts, dim=1)
            for ti, (chunk, c) in enumerate(zip(chunks, counts)):
                if c == 1:
                    col = chunk[:, 0]
                    best_v[:, ti] = col
                    top_m[:, ti] = col
                else:
                    multi_mask[0, ti] = True
                    tk = 3 if c >= 3 else c
                    top_vals = torch_mod.topk(chunk, k=tk, dim=1).values
                    best_v[:, ti] = top_vals[:, 0]
                    top_m[:, ti] = top_vals.mean(dim=1)

            a = 0.45 * best_v + 0.35 * ema_s + 0.20 * mean_s
            b = 0.45 * best_v + 0.30 * top_m + 0.25 * mean_s
            d = 0.50 * ema_s + 0.50 * mean_s
            res_single = torch_mod.maximum(a, d)
            res_multi = torch_mod.maximum(res_single, b)
            return torch_mod.where(multi_mask, res_multi, res_single).tolist()

    def _add_view(self, trk: dict[str, Any], emb: Any, torch_mod: Any, *, weight: float = 1.0) -> None:
        trk["ema"] = torch_mod.nn.functional.normalize(0.88 * trk["ema"] + 0.12 * emb, dim=0)
        trk["emb_sum"] = trk["emb_sum"] + weight * emb
        trk["emb_weight"] += weight
        trk["mean"] = torch_mod.nn.functional.normalize(trk["emb_sum"], dim=0)

        views = trk["views"]
        max_v_sim = float((trk["views_mat"] @ emb).max())
        if max_v_sim < 0.85:
            if len(views) < self.max_views:
                views.append(emb)
            else:
                # Replace the most redundant non-anchor exemplar to preserve viewpoint diversity
                vm = trk["views_mat"]
                sim_vv = (vm @ vm.T).tolist()
                best_replace = 1
                highest_redundancy = -1.0
                for vi in range(1, len(views)):
                    row = sim_vv[vi]
                    redundancy = max(row[vj] for vj in range(len(views)) if vj != vi)
                    if redundancy > highest_redundancy:
                        highest_redundancy = redundancy
                        best_replace = vi
                views[best_replace] = emb
            trk["views_mat"] = torch_mod.stack(views, dim=0)

    @staticmethod
    def _update_source_motion(
        trk: dict[str, Any],
        source_key: str,
        box: tuple[int, int, int, int],
        step: int,
    ) -> None:
        prev = trk["sources"].get(source_key)
        if prev is not None:
            age = step - prev["last_step"]
            if 1 <= age <= 6:
                pbox = prev["box"]
                pcx, pcy = 0.5 * (pbox[0] + pbox[2]), 0.5 * (pbox[1] + pbox[3])
                cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                inst_vx = (cx - pcx) / age
                inst_vy = (cy - pcy) / age
                max_v = max(float(box[2] - box[0]), float(box[3] - box[1]), 40.0) * 1.2
                inst_vx = max(-max_v, min(max_v, inst_vx))
                inst_vy = max(-max_v, min(max_v, inst_vy))
                vx = 0.6 * prev["vx"] + 0.4 * inst_vx
                vy = 0.6 * prev["vy"] + 0.4 * inst_vy
            else:
                vx, vy = 0.0, 0.0
        else:
            vx, vy = 0.0, 0.0
        trk["sources"][source_key] = {
            "box": box,
            "vx": vx,
            "vy": vy,
            "last_step": step,
        }

    def _create_confirmed(
        self,
        embs_list: list[Any],
        weights_list: list[float],
        box: tuple[int, int, int, int],
        source_key: str,
        step: int,
        cannot_link: set[int],
        torch_mod: Any,
    ) -> dict[str, Any]:
        emb_sum = sum(w * e for w, e in zip(weights_list, embs_list))
        mean_emb = torch_mod.nn.functional.normalize(emb_sum, dim=0)
        views = [mean_emb]
        for e in embs_list:
            if len(views) < self.max_views and max(float(v @ e) for v in views) < 0.85:
                views.append(e)
        tid = len(self.refs)
        display_id = self.next_display_id
        self.next_display_id += 1
        trk = {
            "id": tid,
            "display_id": display_id,
            "ema": embs_list[-1].clone(),
            "mean": mean_emb,
            "emb_sum": emb_sum.clone(),
            "emb_weight": float(sum(weights_list)),
            "views": views,
            "views_mat": torch_mod.stack(views, dim=0),
            "sources": {source_key: {"box": box, "vx": 0.0, "vy": 0.0, "last_step": step}},
            "hits": len(embs_list),
            "cannot_link": set(cannot_link),
            "merged_into": None,
        }
        self.refs.append(trk)
        for other_id in cannot_link:
            if 0 <= other_id < len(self.refs) and self.refs[other_id]["merged_into"] is None:
                self.refs[other_id]["cannot_link"].add(tid)
        return trk

    def _merge_tracks(
        self,
        newer: dict[str, Any],
        older: dict[str, Any],
        source_key: str,
        torch_mod: Any,
    ) -> None:
        """Fold a redundant younger identity back into an earlier non-overlapping identity."""
        older["emb_sum"] = older["emb_sum"] + newer["emb_sum"]
        older["emb_weight"] += newer["emb_weight"]
        older["mean"] = torch_mod.nn.functional.normalize(older["emb_sum"], dim=0)
        older["ema"] = torch_mod.nn.functional.normalize(0.70 * older["ema"] + 0.30 * newer["ema"], dim=0)
        added_view = False
        for v in newer["views"]:
            if len(older["views"]) < self.max_views and max(float(ov @ v) for ov in older["views"]) < 0.85:
                older["views"].append(v)
                added_view = True
        if added_view:
            older["views_mat"] = torch_mod.stack(older["views"], dim=0)
        older["hits"] += newer["hits"]
        older["cannot_link"].update(newer["cannot_link"])
        older["cannot_link"].discard(older["id"])
        older["cannot_link"].discard(newer["id"])
        for other_id in list(older["cannot_link"]):
            if 0 <= other_id < len(self.refs):
                self.refs[other_id]["cannot_link"].add(older["id"])
        if source_key in newer["sources"]:
            older["sources"][source_key] = newer["sources"][source_key]
        newer["merged_into"] = older["id"]
        self.merges += 1

    def assign(
        self,
        boxes: list[tuple[int, int, int, int]],
        embs: Any,
        torch_mod: Any,
        *,
        source_key: str = "default",
        confs: list[float] | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[tuple[tuple[int, int, int, int], str, float, bool]]:
        """Assign persistent Person IDs. Returns (box, label, similarity, is_matched)."""
        with self.lock:
            step = self.source_steps.get(source_key, 0) + 1
            self.source_steps[source_key] = step
            tent_list = self.tentatives.setdefault(source_key, [])

            if not boxes:
                tent_list[:] = [t for t in tent_list if (step - t["last_step"]) <= self.max_tentative_age]
                return []

            n_raw = len(boxes)
            raw_confs = list(confs) if confs is not None else [1.0] * n_raw
            kept_idxs, peer_ious = suppress_duplicate_detections(boxes, raw_confs, embs)

            k_boxes = [boxes[i] for i in kept_idxs]
            k_confs = [raw_confs[i] for i in kept_idxs]
            k_embs = [embs[i] for i in kept_idxs]
            n_det = len(kept_idxs)

            frame_h, frame_w = frame_shape if frame_shape is not None else (0, 0)
            k_clean: list[bool] = []
            for box, conf, piou in zip(k_boxes, k_confs, peer_ious):
                bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
                border_clipped = False
                if frame_w > 0 and frame_h > 0:
                    touches_edge = box[0] <= 2 or box[1] <= 2 or box[2] >= frame_w - 2 or box[3] >= frame_h - 2
                    border_clipped = touches_edge and (bh / bw < 1.25)
                k_clean.append(conf >= 0.38 and piou < 0.28 and (not border_clipped) and bh >= 36)

            canonical_refs = [r for r in self.refs if r["merged_into"] is None]
            assigned_det: dict[int, tuple[int, float, bool]] = {}  # di -> (tid, sim, is_pass1)
            assigned_trk: set[int] = set()
            infeasible = 1e6

            # ------------------------------------------------------------------
            # Pass 1: Active Spatial + Appearance Continuity (Hungarian)
            # ------------------------------------------------------------------
            active_refs = [
                r
                for r in canonical_refs
                if source_key in r["sources"]
                and 1 <= (step - r["sources"][source_key]["last_step"]) <= self.max_spatial_age
            ]
            if active_refs:
                sim_mat1 = self._app_sim_matrix(k_embs, active_refs, torch_mod)
                cost1 = [[infeasible] * len(active_refs) for _ in range(n_det)]
                sims1 = [[-1.0] * len(active_refs) for _ in range(n_det)]
                for di in range(n_det):
                    box = k_boxes[di]
                    exp_box = expand_box(box, 0.30)
                    box_f = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    sim_row1 = sim_mat1[di]
                    for j, trk in enumerate(active_refs):
                        src = trk["sources"][source_key]
                        age = step - src["last_step"]
                        dt = min(age, 5)
                        pbox = src["box"]
                        pred_box = shift_box(pbox, src["vx"] * dt, src["vy"] * dt)
                        pbox_f = (float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3]))

                        iou = max(box_iou_float(box_f, pbox_f), box_iou_float(box_f, pred_box))
                        exp_iou = max(
                            box_iou_float(exp_box, expand_box(pbox, 0.30)),
                            box_iou_float(exp_box, (pred_box[0] - 0.30 * (pbox[2] - pbox[0]), pred_box[1] - 0.30 * (pbox[3] - pbox[1]), pred_box[2] + 0.30 * (pbox[2] - pbox[0]), pred_box[3] + 0.30 * (pbox[3] - pbox[1]))),
                        )
                        norm_dist = min(box_center_norm_dist(box_f, pbox_f), box_center_norm_dist(box_f, pred_box))
                        size_ratio = box_size_ratio(box_f, pbox_f)
                        sim = sim_row1[j]

                        strong_overlap = iou >= 0.45 and size_ratio >= 0.55 and sim >= max(0.10, self.iou_min_sim - 0.06)
                        normal_spatial = iou >= self.iou_threshold and size_ratio >= 0.45 and sim >= self.iou_min_sim
                        motion_bridge = (
                            age <= min(8, self.max_spatial_age)
                            and exp_iou >= 0.24
                            and norm_dist <= 0.90
                            and size_ratio >= 0.48
                            and sim >= max(self.iou_min_sim + 0.04, self.sim_threshold - 0.14)
                        )
                        if strong_overlap or normal_spatial or motion_bridge:
                            combined = 0.58 * sim + 0.32 * iou + 0.10 * exp_iou
                            cost1[di][j] = 1.0 - combined
                            sims1[di][j] = sim

                for di, j in linear_sum_assignment_min(cost1):
                    if cost1[di][j] < infeasible * 0.5:
                        trk = active_refs[j]
                        tid = trk["id"]
                        assigned_det[di] = (tid, sims1[di][j], True)
                        assigned_trk.add(tid)

            # ------------------------------------------------------------------
            # Pass 2: Global Re-ID Against Unassigned Confirmed Bank (Hungarian)
            # ------------------------------------------------------------------
            unmatched_dets = [di for di in range(n_det) if di not in assigned_det]
            unassigned_refs = [r for r in canonical_refs if r["id"] not in assigned_trk]
            near_max_age = min(35, max(4, self.max_spatial_age * 2 + 5))
            if unmatched_dets and unassigned_refs:
                sim_mat2 = self._app_sim_matrix([k_embs[di] for di in unmatched_dets], unassigned_refs, torch_mod)
                cost2 = [[infeasible] * len(unassigned_refs) for _ in range(len(unmatched_dets))]
                sims2 = [[-1.0] * len(unassigned_refs) for _ in range(len(unmatched_dets))]
                for r_i, di in enumerate(unmatched_dets):
                    box = k_boxes[di]
                    box_f = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    sim_row2 = sim_mat2[r_i]
                    for c_j, trk in enumerate(unassigned_refs):
                        sim = sim_row2[c_j]
                        src = trk["sources"].get(source_key)
                        near_bonus = 0.0
                        local_th = self.sim_threshold
                        if src is not None:
                            age = step - src["last_step"]
                            pbox = src["box"]
                            pbox_f = (float(pbox[0]), float(pbox[1]), float(pbox[2]), float(pbox[3]))
                            ndist = box_center_norm_dist(box_f, pbox_f)
                            sratio = box_size_ratio(box_f, pbox_f)
                            if age <= near_max_age and ndist <= 1.8 and sratio >= 0.50:
                                near_bonus = 0.03
                                local_th = max(0.28, self.sim_threshold - 0.05)
                        if sim >= local_th:
                            cost2[r_i][c_j] = 1.0 - (sim + near_bonus)
                            sims2[r_i][c_j] = sim

                for r_i, c_j in linear_sum_assignment_min(cost2):
                    if cost2[r_i][c_j] < infeasible * 0.5:
                        di = unmatched_dets[r_i]
                        trk = unassigned_refs[c_j]
                        tid = trk["id"]
                        src = trk["sources"].get(source_key)
                        if src is None or (step - src["last_step"]) > 2:
                            self.reid_recoveries += 1
                        assigned_det[di] = (tid, sims2[r_i][c_j], False)
                        assigned_trk.add(tid)

            # Update spatial motion and appearance memory for Pass 1 & Pass 2 matches
            for di, (tid, sim, is_pass1) in assigned_det.items():
                trk = self.refs[tid]
                prev_src = trk["sources"].get(source_key)
                prev_iou = box_iou(k_boxes[di], prev_src["box"]) if prev_src is not None else 0.0
                self._update_source_motion(trk, source_key, k_boxes[di], step)
                trk["hits"] += 1
                allow_smooth_turn_update = (
                    self.allow_low_sim_view_update
                    and is_pass1
                    and prev_iou >= 0.52
                    and peer_ious[di] < 0.18
                    and k_confs[di] >= 0.48
                )
                if k_clean[di] and (sim >= self.ema_update_threshold or allow_smooth_turn_update):
                    self._add_view(trk, k_embs[di], torch_mod, weight=max(0.5, k_confs[di]))

            # ------------------------------------------------------------------
            # Pass 3: Tentative Tracklet Buffering & Multi-Frame Re-ID Consensus
            # ------------------------------------------------------------------
            still_unmatched = [di for di in range(n_det) if di not in assigned_det]
            det_tentative_map: dict[int, dict[str, Any]] = {}

            if still_unmatched and tent_list:
                cost_t = [[infeasible] * len(tent_list) for _ in range(len(still_unmatched))]
                for r_i, di in enumerate(still_unmatched):
                    box = k_boxes[di]
                    emb = k_embs[di]
                    box_f = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    exp_b = expand_box(box, 0.35)
                    for c_j, tent in enumerate(tent_list):
                        age = step - tent["last_step"]
                        if age > self.max_tentative_age:
                            continue
                        tbox = tent["box"]
                        tbox_f = (float(tbox[0]), float(tbox[1]), float(tbox[2]), float(tbox[3]))
                        exp_iou = box_iou_float(exp_b, expand_box(tbox, 0.35))
                        ndist = box_center_norm_dist(box_f, tbox_f)
                        tsim = float(tent["mean"] @ emb)
                        if exp_iou >= 0.20 or ndist <= 0.90 or tsim >= max(0.32, self.sim_threshold - 0.06):
                            cost_t[r_i][c_j] = 1.0 - (0.55 * tsim + 0.45 * exp_iou)

                for r_i, c_j in linear_sum_assignment_min(cost_t):
                    if cost_t[r_i][c_j] < infeasible * 0.5:
                        di = still_unmatched[r_i]
                        tent = tent_list[c_j]
                        w = max(0.35, k_confs[di]) * (1.2 if k_clean[di] else 0.5)
                        tent["embs"].append(k_embs[di])
                        tent["weights"].append(w)
                        tent["emb_sum"] = tent["emb_sum"] + w * k_embs[di]
                        tent["mean"] = torch_mod.nn.functional.normalize(tent["emb_sum"], dim=0)
                        tent["box"] = k_boxes[di]
                        tent["last_step"] = step
                        tent["hits"] += 1
                        if k_clean[di]:
                            tent["clean_hits"] += 1
                        tent["seen_with_ids"].update(assigned_trk)
                        det_tentative_map[di] = tent

            for di in still_unmatched:
                if di in det_tentative_map:
                    continue
                w = max(0.35, k_confs[di]) * (1.2 if k_clean[di] else 0.5)
                tent = {
                    "embs": [k_embs[di]],
                    "weights": [w],
                    "emb_sum": (w * k_embs[di]).clone(),
                    "mean": k_embs[di].clone(),
                    "box": k_boxes[di],
                    "first_step": step,
                    "last_step": step,
                    "hits": 1,
                    "clean_hits": 1 if k_clean[di] else 0,
                    "seen_with_ids": set(assigned_trk),
                }
                tent_list.append(tent)
                det_tentative_map[di] = tent

            # Multi-frame consensus Re-ID check: try to match updated tentative tracklets
            # back to any unassigned canonical identity BEFORE minting new Person IDs.
            active_tents = [(di, tent) for di, tent in det_tentative_map.items()]
            reid_pool = [r for r in canonical_refs if r["id"] not in assigned_trk]
            reidentified_tents: set[int] = set()
            tent_mean_sims: list[list[float]] = []
            if active_tents and reid_pool:
                tent_mean_sims = self._app_sim_matrix([tent["mean"] for _, tent in active_tents], reid_pool, torch_mod)
                all_tent_embs: list[Any] = []
                tent_emb_ranges: list[tuple[int, int]] = []
                for _, tent in active_tents:
                    s0 = len(all_tent_embs)
                    all_tent_embs.extend(tent["embs"])
                    tent_emb_ranges.append((s0, len(all_tent_embs)))
                tent_crop_sims = self._app_sim_matrix(all_tent_embs, reid_pool, torch_mod)

                cost_r = [[infeasible] * len(reid_pool) for _ in range(len(active_tents))]
                sims_r = [[-1.0] * len(reid_pool) for _ in range(len(active_tents))]
                for r_i, (di, tent) in enumerate(active_tents):
                    th = max(0.28, self.sim_threshold - 0.04) if tent["hits"] >= 2 else self.sim_threshold
                    m_row = tent_mean_sims[r_i]
                    e0, e1 = tent_emb_ranges[r_i]
                    for c_j, trk in enumerate(reid_pool):
                        # Never match to a track that co-existed in the same frame with this tracklet
                        if trk["id"] in tent["seen_with_ids"]:
                            continue
                        c_sim = m_row[c_j]
                        best_crop_sim = max(tent_crop_sims[ei][c_j] for ei in range(e0, e1))
                        score = max(c_sim, 0.70 * c_sim + 0.30 * best_crop_sim)
                        if score >= th:
                            cost_r[r_i][c_j] = 1.0 - score
                            sims_r[r_i][c_j] = score

                for r_i, c_j in linear_sum_assignment_min(cost_r):
                    if cost_r[r_i][c_j] < infeasible * 0.5:
                        di, tent = active_tents[r_i]
                        trk = reid_pool[c_j]
                        tid = trk["id"]
                        assigned_det[di] = (tid, sims_r[r_i][c_j], False)
                        assigned_trk.add(tid)
                        reidentified_tents.add(id(tent))
                        self._update_source_motion(trk, source_key, k_boxes[di], step)
                        trk["hits"] += tent["hits"]
                        if tent["clean_hits"] > 0:
                            self._add_view(trk, tent["mean"], torch_mod, weight=1.0)
                        self.reid_recoveries += 1

            if reidentified_tents:
                tent_list[:] = [t for t in tent_list if id(t) not in reidentified_tents]

            # Adaptive promotion of remaining tentative tracklets to confirmed new IDs
            promoted_tents: set[int] = set()
            tentative_outputs: dict[int, tuple[str, float]] = {}
            cold_start = len(canonical_refs) == 0

            for r_i, (di, tent) in enumerate(active_tents):
                if di in assigned_det:
                    continue
                # Find best non-conflicting inactive identity similarity for adaptive confirmation
                best_inactive = 0.0
                if tent_mean_sims:
                    m_row = tent_mean_sims[r_i]
                    for c_j, trk in enumerate(reid_pool):
                        if trk["id"] in assigned_trk or trk["id"] in tent["seen_with_ids"]:
                            continue
                        s = m_row[c_j]
                        if s > best_inactive:
                            best_inactive = s

                should_promote = False
                if cold_start and k_confs[di] >= 0.40:
                    should_promote = True
                elif self.min_confirm_frames == 1:
                    if k_confs[di] >= 0.40 or tent["hits"] >= 2:
                        should_promote = True
                else:
                    if best_inactive >= self.sim_threshold - 0.10 or tent["clean_hits"] == 0:
                        req_hits = self.min_confirm_frames + 2
                    elif best_inactive < self.sim_threshold - 0.14 and tent["clean_hits"] >= 2:
                        req_hits = max(2, self.min_confirm_frames - 1)
                    else:
                        req_hits = self.min_confirm_frames
                    if tent["hits"] >= req_hits and (tent["clean_hits"] >= 1 or tent["hits"] >= req_hits + 2):
                        should_promote = True

                if should_promote:
                    new_trk = self._create_confirmed(
                        tent["embs"],
                        tent["weights"],
                        k_boxes[di],
                        source_key,
                        step,
                        tent["seen_with_ids"] | assigned_trk,
                        torch_mod,
                    )
                    assigned_det[di] = (new_trk["id"], 1.0, False)
                    assigned_trk.add(new_trk["id"])
                    canonical_refs.append(new_trk)
                    promoted_tents.add(id(tent))
                else:
                    tentative_outputs[di] = ("Matching...", best_inactive)

            if promoted_tents:
                tent_list[:] = [t for t in tent_list if id(t) not in promoted_tents]
            # Expire stale tentative tracklets that vanished before confirmation
            tent_list[:] = [t for t in tent_list if (step - t["last_step"]) <= self.max_tentative_age]

            # Record cannot-link between simultaneously visible, well-separated confirmed IDs
            matched_items = list(assigned_det.items())
            for a_idx in range(len(matched_items)):
                di_a, (tid_a, _, _) = matched_items[a_idx]
                for b_idx in range(a_idx + 1, len(matched_items)):
                    di_b, (tid_b, _, _) = matched_items[b_idx]
                    if tid_a != tid_b and box_iou(k_boxes[di_a], k_boxes[di_b]) < 0.35:
                        self.refs[tid_a]["cannot_link"].add(tid_b)
                        self.refs[tid_b]["cannot_link"].add(tid_a)

            # ------------------------------------------------------------------
            # Pass 4: Online Non-Overlapping Identity Consolidation (Second-Chance Merge)
            # ------------------------------------------------------------------
            merge_th = min(0.92, max(self.sim_threshold + 0.08, 0.48))
            clean_active_list: list[tuple[int, int, float, bool, dict[str, Any]]] = []
            for di, (tid, sim, is_pass1) in list(assigned_det.items()):
                if not k_clean[di]:
                    continue
                trk = self.refs[tid]
                if trk["merged_into"] is not None:
                    continue
                clean_active_list.append((di, tid, sim, is_pass1, trk))

            inactive_cands = [
                cand
                for cand in self.refs
                if cand["merged_into"] is None
                and cand["id"] not in assigned_trk
                and not (source_key in cand["sources"] and (step - cand["sources"][source_key]["last_step"]) <= 2)
            ]

            case_a_entries = [(di, tid, sim, is_pass1, trk) for (di, tid, sim, is_pass1, trk) in clean_active_list if trk["hits"] >= 2]
            s_mean_cand: list[list[float]] = []
            s_ema_cand: list[list[float]] = []
            s_emb_cand: list[list[float]] = []
            s_cand_trk: list[list[float]] = []
            if case_a_entries and inactive_cands:
                ca_trks = [x[4] for x in case_a_entries]
                s_mean_cand = self._app_sim_matrix([t["mean"] for t in ca_trks], inactive_cands, torch_mod)
                s_ema_cand = self._app_sim_matrix([t["ema"] for t in ca_trks], inactive_cands, torch_mod)
                s_emb_cand = self._app_sim_matrix([k_embs[x[0]] for x in case_a_entries], inactive_cands, torch_mod)
                s_cand_trk = self._app_sim_matrix([c["mean"] for c in inactive_cands], ca_trks, torch_mod)

            case_a_idx_map = {x[0]: idx for idx, x in enumerate(case_a_entries)}

            for di, tid, sim, is_pass1, trk in clean_active_list:
                if trk["merged_into"] is not None:
                    continue

                # Case A: Younger active track just revealed a clean view matching an older inactive ID
                ca_i = case_a_idx_map.get(di)
                if ca_i is not None and inactive_cands:
                    best_older: dict[str, Any] | None = None
                    best_score = -1.0
                    second_score = -1.0
                    rm = s_mean_cand[ca_i]
                    re_ = s_ema_cand[ca_i]
                    rk = s_emb_cand[ca_i]
                    for ci, cand in enumerate(inactive_cands):
                        if cand["merged_into"] is not None:
                            continue
                        if cand["display_id"] >= trk["display_id"]:
                            continue
                        if cand["id"] in assigned_trk or cand["id"] in trk["cannot_link"]:
                            continue
                        if self.allow_low_sim_view_update:
                            c_sim = max(rm[ci], s_cand_trk[ci][ca_i], re_[ci], rk[ci])
                        else:
                            c_sim = max(rm[ci], s_cand_trk[ci][ca_i], 0.5 * (re_[ci] + rk[ci]))
                        if c_sim > best_score:
                            second_score = best_score
                            best_score = c_sim
                            best_older = cand
                        elif c_sim > second_score:
                            second_score = c_sim
                    if (
                        best_older is not None
                        and best_score >= merge_th
                        and (second_score < 0.0 or (best_score - second_score) >= 0.04)
                    ):
                        self._merge_tracks(trk, best_older, source_key, torch_mod)
                        assigned_trk.discard(tid)
                        assigned_trk.add(best_older["id"])
                        assigned_det[di] = (best_older["id"], best_score, is_pass1)
                        continue

                # Case B: Pass 2 recovered an older inactive identity directly on top of a
                # spatially coincident younger stub from the previous frame -> absorb the stub
                if not is_pass1 and sim >= merge_th:
                    for stub in self.refs:
                        if stub["merged_into"] is not None or stub["id"] == trk["id"]:
                            continue
                        if stub["display_id"] <= trk["display_id"]:
                            continue
                        if stub["id"] in assigned_trk or trk["id"] in stub["cannot_link"]:
                            continue
                        s_src = stub["sources"].get(source_key)
                        if s_src is None or (step - s_src["last_step"]) != 1:
                            continue
                        if box_iou(k_boxes[di], s_src["box"]) >= 0.50:
                            self._merge_tracks(stub, trk, source_key, torch_mod)
                            # Keep the recovered identity's fresh box at current step
                            self._update_source_motion(trk, source_key, k_boxes[di], step)
                            break

            # Build frame output
            output: list[tuple[tuple[int, int, int, int], str, float, bool]] = []
            for di, box in enumerate(k_boxes):
                if di in assigned_det:
                    tid, score, _ = assigned_det[di]
                    disp = self.refs[tid]["display_id"]
                    output.append((box, f"Person {disp}", score, True))
                else:
                    lbl, score = tentative_outputs.get(di, ("Matching...", 0.0))
                    output.append((box, lbl, score, False))
            return output


def run_frame_reid(
    frame: Any,
    reid: ReIDEngine,
    detector: DetectorEngine,
    *,
    mode: str,
    det_conf: float,
    min_box_px: int,
    sim_threshold: float,
    track_bank: TrackBank | None = None,
    gallery_data: tuple[list[Path], Any, dict[Path, str]] | None = None,
    source_key: str = "default",
) -> list[tuple[tuple[int, int, int, int], str, float, bool]]:
    """Detect pedestrians in `frame` and assign either local tracking IDs or gallery identities."""
    boxes_conf = detector.detect_people(frame, conf=det_conf)
    h, w = frame.shape[:2]
    raw_boxes: list[tuple[int, int, int, int]] = []
    raw_confs: list[float] = []
    for (x1, y1, x2, y2), conf in boxes_conf:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
            continue
        raw_boxes.append((x1, y1, x2, y2))
        raw_confs.append(float(conf))
    if not raw_boxes:
        if mode != "gallery" and track_bank is not None:
            track_bank.assign([], None, reid.torch, source_key=source_key, confs=[], frame_shape=(h, w))
        return []

    # Pre-embedding duplicate/nested box suppression saves Re-ID compute too
    kept_pre, _ = suppress_duplicate_detections(raw_boxes, raw_confs, embs=None)
    crops: list[Any] = []
    keep: list[tuple[int, int, int, int]] = []
    keep_confs: list[float] = []
    for idx in kept_pre:
        x1, y1, x2, y2 = raw_boxes[idx]
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(crop)
            keep.append((x1, y1, x2, y2))
            keep_confs.append(raw_confs[idx])
    if not crops:
        return []

    embs = reid.embed(crops)
    if mode == "gallery" and gallery_data is not None:
        g_paths, g_feats, g_names = gallery_data
        sims_matrix = embs @ g_feats.T  # (N_det, N_gal)
        best_scores, best_indices = reid.torch.max(sims_matrix, dim=1)
        out: list[tuple[tuple[int, int, int, int], str, float, bool]] = []
        for box, score_t, idx_t in zip(keep, best_scores.tolist(), best_indices.tolist()):
            score = float(score_t)
            matched = score >= sim_threshold
            raw_label = g_names.get(g_paths[idx_t].resolve(), g_paths[idx_t].stem)
            short_label = Path(raw_label).stem[:22]
            label = short_label if matched else f"? {short_label}"
            out.append((box, label, score, matched))
        return out

    assert track_bank is not None
    return track_bank.assign(
        keep,
        embs,
        reid.torch,
        source_key=source_key,
        confs=keep_confs,
        frame_shape=(h, w),
    )


def annotate_frame(
    frame: Any,
    hits: list[tuple[tuple[int, int, int, int], str, float, bool]],
    *,
    model_name: str,
    mode: str,
    fps: float,
    unique_ids: int | None = None,
    sim_threshold: float = 0.38,
    shared_bank: bool = False,
) -> None:
    import cv2

    for (x1, y1, x2, y2), label, score, matched in hits:
        strong = matched and score >= sim_threshold
        color = (100, 255, 160) if strong else (90, 178, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        caption = f"{label} | {score:.2f}"
        (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(th + 8, y1 - 4)
        cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 10, ty + 2), (10, 24, 17), -1)
        cv2.putText(frame, caption, (x1 + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    mode_tag = "Gallery Re-ID" if mode == "gallery" else ("Cross-Cam Bank" if shared_bank else "Local Tracking")
    hud_w = min(frame.shape[1] - 16, 600)
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + hud_w, 66), (8, 20, 14), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + hud_w, 66), (110, 220, 160), 1)
    id_part = f" | IDs {unique_ids}" if unique_ids is not None else ""
    line1 = f"SeCap-{model_name.upper()} | {mode_tag} | People {len(hits)}{id_part} | {fps:.1f} FPS"
    line2 = f"threshold >= {sim_threshold:.2f} (green = confident match, amber = tentative)"
    cv2.putText(frame, line1, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (238, 248, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (165, 200, 180), 1, cv2.LINE_AA)


def make_status_jpeg(title: str, subtitle: str, width: int = 960, height: int = 540) -> bytes | None:
    import cv2
    import numpy as np

    canvas = np.full((height, width, 3), (13, 24, 17), dtype=np.uint8)
    cv2.rectangle(canvas, (28, 28), (width - 28, height - 28), (52, 96, 72), 1)
    cv2.putText(canvas, "SeCap Re-ID Live Stream", (56, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 255, 212), 2, cv2.LINE_AA)
    cv2.putText(canvas, title[:72], (56, height // 2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 248, 242), 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle[:92], (56, height // 2 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (160, 192, 175), 1, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


# ---------------------------------------------------------------------------
# Multi-Task Manager
# ---------------------------------------------------------------------------

ACTIVE_STATES = {"queued", "initializing", "running", "encoding"}
TERMINAL_STATES = {"complete", "stopped", "failed"}


@dataclass
class TaskRecord:
    id: str
    kind: str  # "search" | "video" | "live"
    title: str
    model: str
    mode: str = "tracking"
    source: str = ""
    status: str = "queued"
    stage: str = "Queued"
    progress_pct: float = 0.0
    progress_text: str = "Waiting for worker…"
    created_at: str = field(default_factory=utc_iso)
    started_at: str | None = None
    finished_at: str | None = None
    created_ts: float = field(default_factory=time.time)
    started_ts: float | None = None
    finished_ts: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    output_video: Path | None = None
    output_report: Path | None = None
    work_dir: Path | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    jpeg: bytes | None = None
    track_bank: TrackBank | None = None
    shared_bank: bool = False

    def snapshot(self) -> dict[str, Any]:
        now = self.finished_ts or time.time()
        elapsed = round(max(0.0, now - (self.started_ts or self.created_ts)), 2)
        return {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "model": self.model,
            "mode": self.mode,
            "source": self.source,
            "status": self.status,
            "stage": self.stage,
            "progress_pct": round(self.progress_pct, 1),
            "progress": self.progress_text,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": elapsed,
            "metrics": copy.deepcopy(self.metrics),
            "warnings": list(self.warnings),
            "error": copy.deepcopy(self.error),
            "result": copy.deepcopy(self.result),
            "shared_bank": self.shared_bank,
            "has_video": bool(self.output_video and self.output_video.is_file()),
            "has_report": bool(self.output_report and self.output_report.is_file()),
        }


class TaskManager:
    """Thread-safe multi-task scheduler for retrieval, batch video, and live streams."""

    def __init__(
        self,
        models: dict[str, ReIDEngine],
        galleries: dict[str, GalleryStore],
        detector: DetectorEngine,
        *,
        max_workers: int = 2,
    ) -> None:
        self.models = models
        self.galleries = galleries
        self.detector = detector
        self.tasks: OrderedDict[str, TaskRecord] = OrderedDict()
        self.lock = threading.RLock()
        self.executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, max_workers),
            thread_name_prefix="secap-worker",
        )
        self.started_at = time.time()

    def create(self, *, kind: str, title: str, model: str, mode: str = "tracking", source: str = "", shared_bank: bool = False) -> TaskRecord:
        tid = secrets.token_urlsafe(8)
        work_dir = (TASKS_OUT / tid).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        rec = TaskRecord(
            id=tid,
            kind=kind,
            title=title,
            model=model,
            mode=mode,
            source=source,
            work_dir=work_dir,
            shared_bank=shared_bank,
        )
        with self.lock:
            self.tasks[tid] = rec
            self.tasks.move_to_end(tid, last=False)  # newest first
        return rec

    def get(self, tid: str) -> TaskRecord | None:
        with self.lock:
            return self.tasks.get(tid)

    def update(self, tid: str, **kwargs: Any) -> None:
        with self.lock:
            rec = self.tasks.get(tid)
            if rec is None:
                return
            for k, v in kwargs.items():
                setattr(rec, k, v)

    def update_metrics(self, tid: str, **metrics: Any) -> None:
        with self.lock:
            rec = self.tasks.get(tid)
            if rec is not None:
                rec.metrics.update(metrics)

    def add_warning(self, tid: str, msg: str) -> None:
        with self.lock:
            rec = self.tasks.get(tid)
            if rec is not None and msg not in rec.warnings:
                rec.warnings.append(msg)

    def fail(self, tid: str, exc: Exception) -> None:
        if isinstance(exc, TaskCancelledError):
            self.update(
                tid,
                status="stopped",
                stage="Stopped",
                progress_text="Stopped by user",
                finished_at=utc_iso(),
                finished_ts=time.time(),
            )
            return
        if isinstance(exc, DemoError):
            err_obj = {"code": exc.code, "message": exc.message, "hint": exc.hint}
        else:
            LOG.error("Task %s crashed:\n%s", tid, traceback.format_exc())
            err_obj = {
                "code": "INTERNAL_ERROR",
                "message": str(exc) or exc.__class__.__name__,
                "hint": "Check server terminal logs for the full traceback.",
            }
        rec = self.get(tid)
        if rec:
            rec.stop_event.set()
            if rec.kind == "live":
                rec.jpeg = make_status_jpeg("Stream failed", err_obj["message"])
        self.update(
            tid,
            status="failed",
            stage="Failed",
            progress_text=err_obj["message"],
            error=err_obj,
            finished_at=utc_iso(),
            finished_ts=time.time(),
        )

    def stop(self, tid: str) -> bool:
        with self.lock:
            rec = self.tasks.get(tid)
            if rec is None:
                return False
            rec.stop_event.set()
            if rec.status == "queued":
                rec.status = "stopped"
                rec.stage = "Cancelled"
                rec.progress_text = "Cancelled before start"
                rec.finished_at = utc_iso()
                rec.finished_ts = time.time()
            elif rec.status in ACTIVE_STATES:
                rec.stage = "Stopping…"
                rec.progress_text = "Stopping…"
            return True

    def stop_all(self) -> int:
        count = 0
        with self.lock:
            for tid, rec in list(self.tasks.items()):
                if rec.status in ACTIVE_STATES:
                    self.stop(tid)
                    count += 1
        return count

    def delete(self, tid: str) -> bool:
        with self.lock:
            rec = self.tasks.get(tid)
            if rec is None:
                return False
            rec.stop_event.set()
            self.tasks.pop(tid, None)
        if rec.work_dir and rec.work_dir.exists() and rec.work_dir.is_relative_to(TASKS_OUT.resolve()):
            shutil.rmtree(rec.work_dir, ignore_errors=True)
        return True

    def clear_finished(self) -> int:
        to_remove: list[str] = []
        with self.lock:
            for tid, rec in self.tasks.items():
                if rec.status in TERMINAL_STATES:
                    to_remove.append(tid)
        for tid in to_remove:
            self.delete(tid)
        return len(to_remove)

    def reset_live_ids(self, tid: str) -> bool:
        rec = self.get(tid)
        if rec is None or rec.track_bank is None:
            return False
        rec.track_bank.reset()
        self.update_metrics(tid, unique_ids=0)
        return True

    def summary_counts(self) -> dict[str, int]:
        counts = {"total": 0, "active": 0, "queued": 0, "running": 0, "complete": 0, "failed": 0, "stopped": 0}
        with self.lock:
            counts["total"] = len(self.tasks)
            for rec in self.tasks.values():
                if rec.status in ACTIVE_STATES:
                    counts["active"] += 1
                if rec.status == "queued":
                    counts["queued"] += 1
                elif rec.status in ("initializing", "running", "encoding"):
                    counts["running"] += 1
                elif rec.status in counts:
                    counts[rec.status] += 1
        return counts

    def list_snapshots(self) -> list[dict[str, Any]]:
        with self.lock:
            return [rec.snapshot() for rec in self.tasks.values()]

    # ---- Workers ----

    def submit_search(
        self,
        *,
        model_choice: str,
        query_uploads: list[tuple[str, bytes]],
        gallery_uploads: list[tuple[str, bytes]],
        query_path: str,
        gallery_path: str,
        max_gallery: int,
        top_k: int,
    ) -> TaskRecord:
        model_list = ["cargo", "lagper"] if model_choice == "both" else [model_choice]
        for m in model_list:
            if m not in self.models:
                raise ValidationError(f"Unknown model `{m}`. Choose cargo, lagper, or both.")
            if not self.models[m].available:
                raise ArtifactMissingError(f"{m.upper()} checkpoint is missing on disk.")

        label = f"Gallery Retrieval ({'CARGO vs LAGPeR' if model_choice == 'both' else model_choice.upper()})"
        rec = self.create(kind="search", title=label, model=model_choice, mode="retrieval")
        assert rec.work_dir is not None

        # Materialize uploads synchronously while request bytes are in scope
        display_names: dict[Path, str] = {}
        url_map: dict[Path, str] = {}
        try:
            if query_uploads:
                q_dir = rec.work_dir / "query"
                q_paths, q_names, q_skip = save_uploaded_images(query_uploads, q_dir, limit=100)
                if not q_paths:
                    raise ValidationError("Query selection contains no supported image files.")
                display_names.update(q_names)
                for p in q_paths:
                    url_map[p.resolve()] = f"/api/media/{rec.id}/query/{p.name}"
                if q_skip:
                    self.add_warning(rec.id, f"Skipped {q_skip} unsupported or empty query file(s).")
            elif query_path:
                q_paths = collect_images_from_path(query_path, limit=100)
                q_thumb_dir = rec.work_dir / "query_thumbs"
                q_thumb_dir.mkdir(parents=True, exist_ok=True)
                for idx, p in enumerate(q_paths):
                    display_names[p.resolve()] = p.name
                    url_map[p.resolve()] = self._link_or_copy_thumb(p, q_thumb_dir, idx, rec.id, "query_thumbs")
            else:
                raise ValidationError("Select at least one query image or provide a local query path.")

            if gallery_uploads:
                g_dir = rec.work_dir / "gallery"
                g_paths_saved, g_names, g_skip = save_uploaded_images(gallery_uploads, g_dir, limit=max_gallery)
                if not g_paths_saved:
                    raise ValidationError("Gallery selection contains no supported image files.")
                display_names.update(g_names)
                for p in g_paths_saved:
                    url_map[p.resolve()] = f"/api/media/{rec.id}/gallery/{p.name}"
                if g_skip:
                    self.add_warning(rec.id, f"Skipped {g_skip} unsupported or empty gallery file(s).")
                gallery_source = str(g_dir)
                gallery_is_local = False
            elif gallery_path:
                # Validate path exists immediately before queuing
                collect_images_from_path(gallery_path, limit=max_gallery)
                gallery_source = gallery_path
                gallery_is_local = True
            else:
                raise ValidationError("Select at least one gallery image/folder or provide a local gallery path.")
        except Exception:
            self.delete(rec.id)
            raise

        self.executor.submit(
            self._run_search_task,
            rec.id,
            model_list,
            q_paths,
            gallery_source,
            gallery_is_local,
            display_names,
            url_map,
            max_gallery,
            top_k,
        )
        return rec

    def _link_or_copy_thumb(self, src: Path, dest_dir: Path, idx: int, tid: str, sub: str) -> str:
        """Create a compact preview JPEG for local-path images so the browser can render them safely."""
        try:
            from PIL import Image

            out_name = f"{idx:04d}_{sanitize_filename(src.stem, 'img')}.jpg"
            out_path = dest_dir / out_name
            if not out_path.exists():
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    im.thumbnail((320, 480))
                    im.save(out_path, format="JPEG", quality=84)
            return f"/api/media/{tid}/{sub}/{out_name}"
        except Exception:
            return ""

    def _run_search_task(
        self,
        tid: str,
        model_list: list[str],
        q_paths: list[Path],
        gallery_source: str,
        gallery_is_local: bool,
        display_names: dict[Path, str],
        url_map: dict[Path, str],
        max_gallery: int,
        top_k: int,
    ) -> None:
        rec = self.get(tid)
        if rec is None or rec.stop_event.is_set():
            return
        self.update(
            tid,
            status="initializing",
            stage="Loading model",
            progress_pct=5.0,
            progress_text=f"Initializing {', '.join(m.upper() for m in model_list)}…",
            started_at=utc_iso(),
            started_ts=time.time(),
        )
        try:
            per_model_results: dict[str, Any] = {}
            n_models = len(model_list)
            g_thumb_dir = (rec.work_dir / "gallery_thumbs") if rec.work_dir else None
            if gallery_is_local and g_thumb_dir is not None:
                g_thumb_dir.mkdir(parents=True, exist_ok=True)
            thumb_counter = 0

            for m_idx, m_name in enumerate(model_list):
                if rec.stop_event.is_set():
                    raise TaskCancelledError("Search cancelled.")
                reid = self.models[m_name]
                gallery_store = self.galleries[m_name]
                base_pct = (m_idx / n_models) * 100.0
                span_pct = 100.0 / n_models

                self.update(
                    tid,
                    status="running",
                    stage=f"Embedding gallery ({m_name.upper()})",
                    progress_pct=base_pct + span_pct * 0.1,
                    progress_text=f"[{m_name.upper()}] Loading checkpoint and embedding gallery…",
                )

                def _gal_progress(done: int, total: int) -> None:
                    frac = done / max(total, 1)
                    self.update(
                        tid,
                        progress_pct=base_pct + span_pct * (0.1 + 0.65 * frac),
                        progress_text=f"[{m_name.upper()}] Embedded {done}/{total} gallery images",
                    )

                g_files, g_feats, g_skipped = gallery_store.get(
                    gallery_source,
                    limit=max_gallery,
                    cancel_event=rec.stop_event,
                    on_progress=_gal_progress,
                )
                if g_skipped:
                    self.add_warning(tid, f"[{m_name.upper()}] Skipped {g_skipped} unreadable gallery image(s).")

                self.update(
                    tid,
                    stage=f"Embedding queries ({m_name.upper()})",
                    progress_pct=base_pct + span_pct * 0.8,
                    progress_text=f"[{m_name.upper()}] Ranking {len(q_paths)} queries against {len(g_files)} gallery images…",
                )
                q_pairs, q_skipped = reid.embed_paths(q_paths, cancel_event=rec.stop_event)
                if q_skipped:
                    self.add_warning(tid, f"[{m_name.upper()}] Skipped {q_skipped} unreadable query image(s).")
                if not q_pairs:
                    raise ValidationError("None of the query images could be decoded.")

                k = min(top_k, len(g_files))
                ranked_rows = []
                top1_scores = []
                for qp, q_emb in q_pairs:
                    scores_1d = (q_emb.unsqueeze(0) @ g_feats.T).squeeze(0)  # always 1D (N_gal,)
                    top_vals, top_idxs = reid.torch.topk(scores_1d, k=k, largest=True, sorted=True)
                    matches = []
                    for rank_idx, (val, gi) in enumerate(zip(top_vals.tolist(), top_idxs.tolist()), start=1):
                        gp = g_files[gi].resolve()
                        if gallery_is_local and gp not in url_map and g_thumb_dir is not None:
                            url_map[gp] = self._link_or_copy_thumb(gp, g_thumb_dir, thumb_counter, tid, "gallery_thumbs")
                            thumb_counter += 1
                        matches.append(
                            {
                                "rank": rank_idx,
                                "name": display_names.get(gp, gp.name),
                                "path": str(gp),
                                "score": round(float(val), 4),
                                "thumb": url_map.get(gp, ""),
                            }
                        )
                    if matches:
                        top1_scores.append(matches[0]["score"])
                    q_res = qp.resolve()
                    ranked_rows.append(
                        {
                            "query": display_names.get(q_res, q_res.name),
                            "query_path": str(q_res),
                            "query_thumb": url_map.get(q_res, ""),
                            "matches": matches,
                        }
                    )

                per_model_results[m_name] = {
                    "model": m_name,
                    "gallery_images": len(g_files),
                    "query_images": len(ranked_rows),
                    "mean_top1": round(sum(top1_scores) / max(len(top1_scores), 1), 4),
                    "results": ranked_rows,
                }

            primary_model = model_list[0]
            primary = per_model_results[primary_model]
            payload = {
                "compare": len(model_list) > 1,
                "models": model_list,
                "gallery_images": primary["gallery_images"],
                "query_images": primary["query_images"],
                "by_model": per_model_results,
                "results": primary["results"],
            }
            report_path = (rec.work_dir / "retrieval_report.json") if rec.work_dir else None
            if report_path:
                report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            self.update_metrics(
                tid,
                gallery_images=primary["gallery_images"],
                query_images=primary["query_images"],
                mean_top1=primary["mean_top1"],
                models_evaluated=len(model_list),
            )
            self.update(
                tid,
                status="complete",
                stage="Complete",
                progress_pct=100.0,
                progress_text=f"Ranked {primary['query_images']} query image(s) against {primary['gallery_images']} gallery images",
                result=payload,
                output_report=report_path,
                finished_at=utc_iso(),
                finished_ts=time.time(),
            )
        except Exception as exc:
            self.fail(tid, exc)

    def submit_videos(
        self,
        *,
        model: str,
        mode: str,
        video_uploads: list[tuple[str, bytes]],
        video_paths: list[str],
        gallery_uploads: list[tuple[str, bytes]],
        gallery_path: str,
        sim_threshold: float,
        det_conf: float,
        frame_stride: int,
        max_frames: int,
        min_box_px: int,
    ) -> list[TaskRecord]:
        if model not in self.models:
            raise ValidationError("Choose CARGO or LAGPeR.")
        if not self.models[model].available:
            raise ArtifactMissingError(f"{model.upper()} checkpoint is missing on disk.")
        if mode not in {"tracking", "gallery"}:
            raise ValidationError("Video mode must be `tracking` or `gallery`.")

        # Validate gallery if gallery-guided mode
        shared_gallery_dir: Path | None = None
        gallery_names: dict[Path, str] = {}
        gallery_source = ""
        if mode == "gallery":
            if gallery_uploads:
                shared_gallery_dir = (OUT / "shared_galleries" / secrets.token_urlsafe(8)).resolve()
                saved, g_names, _ = save_uploaded_images(gallery_uploads, shared_gallery_dir, limit=2000)
                if not saved:
                    raise ValidationError("Gallery-guided mode requires at least one supported gallery image.")
                gallery_names = g_names
                gallery_source = str(shared_gallery_dir)
            elif gallery_path:
                collect_images_from_path(gallery_path, limit=2000)
                gallery_source = gallery_path
            else:
                raise ValidationError("Gallery-guided mode requires gallery images or a gallery path.")

        sources: list[tuple[str, str]] = []  # (display_title, resolved_source_path)
        if video_uploads:
            up_dir = (OUT / "uploads" / "videos").resolve()
            up_dir.mkdir(parents=True, exist_ok=True)
            for idx, (raw_name, data) in enumerate(video_uploads):
                if not data:
                    continue
                clean = sanitize_filename(raw_name, fallback=f"video_{idx}.mp4")
                if Path(clean).suffix.lower() not in VIDEO_EXTS:
                    raise ValidationError(
                        f"Unsupported video file: {raw_name}",
                        hint=f"Supported video extensions: {', '.join(sorted(VIDEO_EXTS))}.",
                    )
                target = (up_dir / f"{secrets.token_urlsafe(6)}_{clean}").resolve()
                target.write_bytes(data)
                sources.append((Path(raw_name.replace("\\", "/")).name or clean, str(target)))

        for raw_p in video_paths:
            p = Path(raw_p).expanduser().resolve()
            if not p.is_file():
                raise ValidationError(f"Video file not found: {p}")
            sources.append((p.name, str(p)))

        if not sources:
            raise ValidationError("Select at least one video file or provide a local video path.")

        created: list[TaskRecord] = []
        for display_name, src_path in sources:
            rec = self.create(
                kind="video",
                title=f"Video · {display_name}",
                model=model,
                mode=mode,
                source=src_path,
            )
            created.append(rec)
            self.executor.submit(
                self._run_video_task,
                rec.id,
                src_path,
                model,
                mode,
                gallery_source,
                gallery_names,
                sim_threshold,
                det_conf,
                frame_stride,
                max_frames,
                min_box_px,
            )
        return created

    def _run_video_task(
        self,
        tid: str,
        src_path: str,
        model_name: str,
        mode: str,
        gallery_source: str,
        gallery_names: dict[Path, str],
        sim_threshold: float,
        det_conf: float,
        frame_stride: int,
        max_frames: int,
        min_box_px: int,
    ) -> None:
        import cv2

        rec = self.get(tid)
        if rec is None or rec.stop_event.is_set():
            return
        assert rec.work_dir is not None

        self.update(
            tid,
            status="initializing",
            stage="Initializing models",
            progress_pct=2.0,
            progress_text="Loading detector and SeCap Re-ID weights…",
            started_at=utc_iso(),
            started_ts=time.time(),
        )
        cap = None
        writer = None
        raw_target = rec.work_dir / "annotated.raw.mp4"
        final_target = rec.work_dir / "annotated.mp4"
        keyframe_path = rec.work_dir / "keyframe.jpg"
        report_path = rec.work_dir / "report.json"

        try:
            reid = self.models[model_name]
            reid.load()
            self.detector.load()

            gallery_data = None
            if mode == "gallery":
                self.update(tid, stage="Embedding gallery", progress_text="Embedding target gallery…")
                g_files, g_feats, g_skipped = self.galleries[model_name].get(
                    gallery_source, limit=2000, cancel_event=rec.stop_event
                )
                if g_skipped:
                    self.add_warning(tid, f"Skipped {g_skipped} unreadable gallery image(s).")
                gallery_data = (g_files, g_feats, gallery_names)

            cap = cv2.VideoCapture(src_path)
            if not cap.isOpened():
                raise SourceOpenError(
                    f"Cannot open video source: {src_path}",
                    hint="Confirm the file is a valid video codec supported by OpenCV/FFmpeg.",
                )

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if src_fps <= 0 or src_fps > 240:
                src_fps = 25.0
            out_fps = max(1.0, src_fps / max(1, frame_stride))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if width <= 0 or height <= 0:
                raise SourceOpenError(f"Video reported invalid dimensions ({width}x{height}).")

            planned_frames = (
                (total_src_frames + frame_stride - 1) // frame_stride if total_src_frames > 0 else 0
            )
            if max_frames > 0:
                planned_frames = min(planned_frames, max_frames) if planned_frames > 0 else max_frames

            writer = cv2.VideoWriter(
                str(raw_target),
                cv2.VideoWriter_fourcc(*"mp4v"),
                out_fps,
                (width, height),
            )
            if not writer.isOpened():
                raise InferenceError("Failed to initialize OpenCV VideoWriter for annotated output.")

            track_bank = TrackBank(sim_threshold=sim_threshold)
            self.update(tid, status="running", stage="Annotating frames", progress_pct=5.0)

            start_t = time.time()
            src_idx = 0
            processed = 0
            total_detections = 0
            peak_people = 0
            sim_sum = 0.0
            sim_count = 0
            identity_hits: dict[str, int] = {}
            best_kf_people = -1

            while not rec.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                if src_idx % frame_stride != 0:
                    src_idx += 1
                    continue
                src_idx += 1
                if max_frames > 0 and processed >= max_frames:
                    break

                hits = run_frame_reid(
                    frame,
                    reid,
                    self.detector,
                    mode=mode,
                    det_conf=det_conf,
                    min_box_px=min_box_px,
                    sim_threshold=sim_threshold,
                    track_bank=track_bank,
                    gallery_data=gallery_data,
                    source_key=tid,
                )
                processed += 1
                elapsed = max(time.time() - start_t, 1e-3)
                proc_fps = processed / elapsed
                unique_ids = track_bank.unique_count() if mode == "tracking" else len(identity_hits)

                annotate_frame(
                    frame,
                    hits,
                    model_name=model_name,
                    mode=mode,
                    fps=proc_fps,
                    unique_ids=unique_ids if mode == "tracking" else None,
                    sim_threshold=sim_threshold,
                )
                writer.write(frame)

                n_people = len(hits)
                total_detections += n_people
                peak_people = max(peak_people, n_people)
                for _, lbl, score, matched in hits:
                    if matched or mode == "gallery":
                        sim_sum += score
                        sim_count += 1
                    if matched:
                        identity_hits[lbl] = identity_hits.get(lbl, 0) + 1

                if n_people > best_kf_people or (best_kf_people <= 0 and processed == 1):
                    best_kf_people = n_people
                    cv2.imwrite(str(keyframe_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 86])

                pct = 5.0 + 85.0 * (processed / max(planned_frames, 1)) if planned_frames > 0 else min(85.0, 5.0 + processed * 0.2)
                eta_s = round((planned_frames - processed) / max(proc_fps, 0.1), 1) if planned_frames > processed else 0.0
                self.update_metrics(
                    tid,
                    frames_done=processed,
                    frames_total=planned_frames or None,
                    fps=round(proc_fps, 2),
                    people_now=n_people,
                    peak_people=peak_people,
                    total_detections=total_detections,
                    unique_ids=track_bank.unique_count() if mode == "tracking" else len(identity_hits),
                    eta_s=eta_s,
                    resolution=f"{width}x{height}",
                )
                self.update(
                    tid,
                    progress_pct=min(90.0, pct),
                    progress_text=f"{processed}/{planned_frames or '?'} frames · {proc_fps:.1f} FPS · {n_people} people",
                )

            writer.release()
            writer = None
            cap.release()
            cap = None

            if processed == 0:
                raise SourceOpenError("No frames could be read from the video source.")

            if rec.stop_event.is_set():
                raw_target.unlink(missing_ok=True)
                raise TaskCancelledError("Video processing stopped by user.")

            # Encode browser-compatible H.264
            ffmpeg = shutil.which("ffmpeg")
            codec_used = "mp4v"
            if ffmpeg and raw_target.is_file():
                self.update(
                    tid,
                    status="encoding",
                    stage="Encoding H.264",
                    progress_pct=93.0,
                    progress_text="Transcoding to browser-compatible H.264 (yuv420p + faststart)…",
                )
                proc = subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-i",
                        str(raw_target),
                        "-vf",
                        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(final_target),
                    ],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and final_target.is_file():
                    raw_target.unlink(missing_ok=True)
                    codec_used = "h264"
                else:
                    self.add_warning(tid, "FFmpeg H.264 encode failed; serving raw mp4v output instead.")
                    LOG.warning("ffmpeg stderr: %s", proc.stderr[-500:])
                    raw_target.replace(final_target)
            else:
                if not ffmpeg:
                    self.add_warning(tid, "ffmpeg not found on PATH; output uses mp4v (inline browser playback may require download).")
                raw_target.replace(final_target)

            total_elapsed = round(max(time.time() - start_t, 1e-3), 2)
            top_identities = [
                {"label": k, "detections": v}
                for k, v in sorted(identity_hits.items(), key=lambda kv: kv[1], reverse=True)[:12]
            ]
            summary = {
                "task_id": tid,
                "model": model_name,
                "mode": mode,
                "source": Path(src_path).name,
                "resolution": f"{width}x{height}",
                "source_fps": round(src_fps, 2),
                "output_fps": round(out_fps, 2),
                "frame_stride": frame_stride,
                "frames_processed": processed,
                "processing_fps": round(processed / total_elapsed, 2),
                "elapsed_s": total_elapsed,
                "total_detections": total_detections,
                "peak_people": peak_people,
                "unique_identities": track_bank.unique_count() if mode == "tracking" else len(identity_hits),
                "reid_recoveries": track_bank.stats()["reid_recoveries"] if mode == "tracking" else 0,
                "consolidations": track_bank.stats()["consolidations"] if mode == "tracking" else 0,
                "mean_similarity": round(sim_sum / sim_count, 4) if sim_count else None,
                "sim_threshold": sim_threshold,
                "det_conf": det_conf,
                "codec": codec_used,
                "top_identities": top_identities,
                "video_url": f"/api/download/{tid}",
                "download_url": f"/api/download/{tid}?download=1",
                "report_url": f"/api/tasks/{tid}/report",
                "keyframe_url": f"/api/media/{tid}/keyframe.jpg" if keyframe_path.is_file() else "",
            }
            report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            self.update_metrics(
                tid,
                frames_done=processed,
                frames_total=processed,
                fps=summary["processing_fps"],
                peak_people=peak_people,
                total_detections=total_detections,
                unique_ids=summary["unique_identities"],
                mean_similarity=summary["mean_similarity"],
                eta_s=0.0,
            )
            self.update(
                tid,
                status="complete",
                stage="Complete",
                progress_pct=100.0,
                progress_text=f"Annotated {processed} frames ({summary['unique_identities']} IDs · {summary['processing_fps']} FPS)",
                output_video=final_target,
                output_report=report_path,
                result=summary,
                finished_at=utc_iso(),
                finished_ts=time.time(),
            )
        except Exception as exc:
            raw_target.unlink(missing_ok=True)
            self.fail(tid, exc)
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()

    def submit_live(
        self,
        *,
        sources: list[str],
        model: str,
        mode: str,
        shared_bank: bool,
        loop_video: bool,
        gallery_uploads: list[tuple[str, bytes]],
        gallery_path: str,
        sim_threshold: float,
        det_conf: float,
        min_box_px: int,
    ) -> list[TaskRecord]:
        if model not in self.models:
            raise ValidationError("Choose CARGO or LAGPeR.")
        if not self.models[model].available:
            raise ArtifactMissingError(f"{model.upper()} checkpoint is missing on disk.")
        if not sources:
            raise ValidationError("Provide at least one camera index, RTSP URL, or video path.")

        gallery_names: dict[Path, str] = {}
        gallery_source = ""
        if mode == "gallery":
            if gallery_uploads:
                g_dir = (OUT / "shared_galleries" / secrets.token_urlsafe(8)).resolve()
                saved, g_names, _ = save_uploaded_images(gallery_uploads, g_dir, limit=2000)
                if not saved:
                    raise ValidationError("Gallery-guided live mode requires supported gallery images.")
                gallery_names = g_names
                gallery_source = str(g_dir)
            elif gallery_path:
                collect_images_from_path(gallery_path, limit=2000)
                gallery_source = gallery_path
            else:
                raise ValidationError("Gallery-guided live mode requires gallery images or a gallery path.")

        bank = TrackBank(sim_threshold=sim_threshold) if (shared_bank and mode == "tracking") else None
        records: list[TaskRecord] = []
        for idx, src in enumerate(sources):
            pretty = f"Webcam {src}" if src.isdigit() else (Path(src).name if "://" not in src else src)
            rec = self.create(
                kind="live",
                title=f"Live · {pretty}",
                model=model,
                mode=mode,
                source=src,
                shared_bank=shared_bank and mode == "tracking",
            )
            rec.track_bank = bank if bank is not None else TrackBank(sim_threshold=sim_threshold)
            rec.jpeg = make_status_jpeg(f"Connecting to {pretty}…", f"SeCap-{model.upper()} initializing")
            records.append(rec)
            t = threading.Thread(
                target=self._run_live_task,
                args=(
                    rec.id,
                    src,
                    model,
                    mode,
                    gallery_source,
                    gallery_names,
                    loop_video,
                    sim_threshold,
                    det_conf,
                    min_box_px,
                ),
                name=f"secap-live-{idx}-{rec.id[:6]}",
                daemon=True,
            )
            t.start()
        return records

    def _run_live_task(
        self,
        tid: str,
        raw_src: str,
        model_name: str,
        mode: str,
        gallery_source: str,
        gallery_names: dict[Path, str],
        loop_video: bool,
        sim_threshold: float,
        det_conf: float,
        min_box_px: int,
    ) -> None:
        import cv2

        rec = self.get(tid)
        if rec is None:
            return

        self.update(
            tid,
            status="initializing",
            stage="Connecting",
            progress_text=f"Opening source {raw_src}…",
            started_at=utc_iso(),
            started_ts=time.time(),
        )
        src: int | str = int(raw_src) if raw_src.isdigit() else raw_src
        is_file_src = isinstance(src, str) and "://" not in src and Path(src).expanduser().is_file()
        if is_file_src:
            src = str(Path(raw_src).expanduser().resolve())

        cap = None
        try:
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                raise SourceOpenError(
                    f"Cannot open camera/stream source: {raw_src}",
                    hint="Verify the webcam index is unused, the RTSP URL is reachable, or the file path exists.",
                )

            reid = self.models[model_name]
            gallery_data = None

            # Show immediate preview frame while weights initialize
            ok_first, first_frame = cap.read()
            if ok_first and first_frame is not None:
                preview = first_frame.copy()
                cv2.rectangle(preview, (8, 8), (540, 52), (10, 22, 16), -1)
                cv2.putText(
                    preview,
                    f"Initializing detector & SeCap-{model_name.upper()}…",
                    (18, 37),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (100, 255, 212),
                    2,
                    cv2.LINE_AA,
                )
                ok_jpg, buf = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_jpg:
                    rec.jpeg = buf.tobytes()

            self.update(tid, stage="Loading models", progress_text=f"Loading YOLO + SeCap-{model_name.upper()}…")
            reid.load()
            self.detector.load()
            if mode == "gallery":
                self.update(tid, stage="Embedding gallery", progress_text="Embedding target gallery…")
                g_files, g_feats, g_skipped = self.galleries[model_name].get(
                    gallery_source, limit=2000, cancel_event=rec.stop_event
                )
                if g_skipped:
                    self.add_warning(tid, f"Skipped {g_skipped} unreadable gallery image(s).")
                gallery_data = (g_files, g_feats, gallery_names)

            self.update(tid, status="running", stage="Streaming", progress_text="Live stream active")
            start_t = time.time()
            n_frames = 0
            consecutive_misses = 0
            max_misses = 15

            pending_frame = first_frame if ok_first else None
            while not rec.stop_event.is_set():
                if pending_frame is not None:
                    frame = pending_frame
                    pending_frame = None
                    ok = True
                else:
                    ok, frame = cap.read()

                if not ok or frame is None:
                    if is_file_src and loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        consecutive_misses += 1
                        if consecutive_misses > 5:
                            break
                        continue
                    if is_file_src:
                        break
                    consecutive_misses += 1
                    if consecutive_misses == 3:
                        rec.jpeg = make_status_jpeg("Reconnecting stream…", f"Source {raw_src} dropped frames ({consecutive_misses}/{max_misses})")
                        self.update(tid, stage="Reconnecting", progress_text=f"Reconnecting ({consecutive_misses}/{max_misses})…")
                    if consecutive_misses >= max_misses:
                        raise SourceOpenError(
                            f"Lost connection to live source `{raw_src}` after {max_misses} attempts.",
                            hint="Check camera power/network and reopen the stream.",
                        )
                    cap.release()
                    time.sleep(0.5)
                    cap = cv2.VideoCapture(src)
                    continue

                consecutive_misses = 0
                hits = run_frame_reid(
                    frame,
                    reid,
                    self.detector,
                    mode=mode,
                    det_conf=det_conf,
                    min_box_px=min_box_px,
                    sim_threshold=sim_threshold,
                    track_bank=rec.track_bank,
                    gallery_data=gallery_data,
                    source_key=tid,
                )
                n_frames += 1
                fps = n_frames / max(time.time() - start_t, 1e-3)
                unique_ids = rec.track_bank.unique_count() if (rec.track_bank and mode == "tracking") else None
                annotate_frame(
                    frame,
                    hits,
                    model_name=model_name,
                    mode=mode,
                    fps=fps,
                    unique_ids=unique_ids,
                    sim_threshold=sim_threshold,
                    shared_bank=rec.shared_bank,
                )
                ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok_jpg:
                    rec.jpeg = buf.tobytes()

                self.update_metrics(
                    tid,
                    frames_done=n_frames,
                    fps=round(fps, 1),
                    people_now=len(hits),
                    unique_ids=unique_ids if unique_ids is not None else len({h[1] for h in hits if h[3]}),
                )
                self.update(
                    tid,
                    status="running",
                    stage="Streaming",
                    progress_text=f"{n_frames} frames · {fps:.1f} FPS · {len(hits)} people",
                )

            final_status = "stopped" if rec.stop_event.is_set() else "complete"
            rec.jpeg = make_status_jpeg(
                "Stream stopped" if final_status == "stopped" else "Stream ended",
                f"Processed {n_frames} frames",
            )
            self.update(
                tid,
                status=final_status,
                stage="Stopped" if final_status == "stopped" else "Ended",
                progress_pct=100.0 if final_status == "complete" else rec.progress_pct,
                progress_text=f"{'Stopped' if final_status == 'stopped' else 'Completed'} after {n_frames} frames",
                finished_at=utc_iso(),
                finished_ts=time.time(),
            )
        except Exception as exc:
            self.fail(tid, exc)
        finally:
            if cap is not None:
                cap.release()


# ---------------------------------------------------------------------------
# Camera Discovery & Demo Catalog Helpers
# ---------------------------------------------------------------------------

def discover_webcams(max_index: int = 6) -> list[dict[str, str]]:
    import cv2

    found: list[dict[str, str]] = []
    # Quiet OpenCV probe logs when supported
    prev_level = None
    try:
        prev_level = cv2.getLogLevel()
        cv2.setLogLevel(0)
    except Exception:
        pass
    try:
        for index in range(max_index):
            cap = cv2.VideoCapture(index)
            try:
                if cap.isOpened():
                    ok, _ = cap.read()
                    if ok:
                        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        found.append(
                            {
                                "source": str(index),
                                "name": f"Local webcam {index} ({w}x{h})" if w > 0 else f"Local webcam {index}",
                            }
                        )
            finally:
                cap.release()
    finally:
        if prev_level is not None:
            try:
                cv2.setLogLevel(prev_level)
            except Exception:
                pass
    return found


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _trackbank_catalog_entries() -> list[dict[str, Any]]:
    """Entries for the Kaggle-produced TrackBank videos (multi-camera, ground-truth, and in-the-wild)."""
    entries: list[dict[str, Any]] = []
    model_names = {"lagper": "LAGPeR", "cargo": "CARGO"}

    mc_report_rel = "multicam-trackbank-v1/multicam_trackbank_report.json"
    mc = _read_json(DEMOS_DIR / mc_report_rel)
    if mc:
        cam_a = mc.get("cam_a", "C1")
        cam_b = mc.get("cam_b", "C6")
        for model, model_label in model_names.items():
            mm = (mc.get("models") or {}).get(model)
            if not mm:
                continue
            best = mm.get("trackbank_best", {})
            entries.append(
                {
                    "id": f"mc-wildtrack-{model}",
                    "kind": "multicam",
                    "group": "Multi-camera split-screen",
                    "dataset": "wildtrack_c1_c6",
                    "model": model,
                    "title": f"WILDTRACK {cam_a} + {cam_b} ({model_label})",
                    "video": f"multicam-trackbank-v1/{mm['video_file']}",
                    "poster": f"multicam-trackbank-v1/{mm['keyframe_file']}",
                    "report": mc_report_rel,
                    "badge": f"MTMC IDF1 {best.get('mtmc_idf1_pct', 0):.1f}%, X-Cam {best.get('xcam_agreement_pct', 0):.1f}%",
                }
            )

    gt_report_rel = "gt-trackbank-v1/gt_trackbank_report.json"
    gt = _read_json(DEMOS_DIR / gt_report_rel)
    for ds_key, ds_title in (("visdrone", "VisDrone aerial"), ("towncentre", "Oxford Town Centre CCTV")):
        for model, model_label in model_names.items():
            ds = (gt or {}).get("datasets", {}).get(ds_key, {})
            mm = ds.get("models", {}).get(model)
            if not mm:
                continue
            best = mm.get("trackbank_best", {})
            entries.append(
                {
                    "id": f"gt-{ds_key}-{model}",
                    "kind": "gt",
                    "group": "Ground truth",
                    "dataset": ds_key,
                    "model": model,
                    "title": f"{ds_title} ({model_label})",
                    "video": f"gt-trackbank-v1/{mm['video_file']}",
                    "poster": f"gt-trackbank-v1/{mm['keyframe_file']}",
                    "report": gt_report_rel,
                    "badge": f"IDF1 {best.get('idf1_pct', 0):.1f}%, tau={mm.get('selected_threshold')}",
                }
            )

    wa_report_rel = "whatsapp-trackbank-v1/wild_trackbank_report.json"
    wa = _read_json(DEMOS_DIR / wa_report_rel)
    for key, entry in ((wa or {}).get("videos") or {}).items():
        pretty = key.replace("whatsapp_", "WhatsApp ")
        for model, model_label in model_names.items():
            mm = entry.get("models", {}).get(model)
            if not mm:
                continue
            tb = mm.get("trackbank", {})
            entries.append(
                {
                    "id": f"wa-{key}-{model}",
                    "kind": "wild",
                    "group": "WhatsApp (no ground truth)",
                    "dataset": key,
                    "model": model,
                    "title": f"{pretty} ({model_label})",
                    "video": f"whatsapp-trackbank-v1/{mm['output_video']}",
                    "poster": f"whatsapp-trackbank-v1/{mm['keyframe']}",
                    "report": wa_report_rel,
                    "badge": f"{tb.get('unique_ids')} IDs, peak {tb.get('peak_concurrent')}",
                }
            )
    return entries


def build_demo_catalog() -> list[dict[str, Any]]:
    """List video demos present in results/video-demos/."""
    entries = _trackbank_catalog_entries() + [
        {
            "id": "towncentre-reid-v1",
            "title": "Oxford Town Centre CCTV Re-ID",
            "video": "towncentre-reid-v1/annotated_towncentre_secap_reid.mp4",
            "poster": "towncentre-reid-v1/keyframe_annotated.png",
            "report": "towncentre-reid-v1/towncentre_secap_reid_report.json",
            "badge": "80.56% R1, 88.06% mAP",
        },
        {
            "id": "visdrone-human-v6",
            "title": "VisDrone aerial baseline",
            "video": "visdrone-human-v6/annotated_visdrone.mp4",
            "poster": "visdrone-human-v6/preview.jpg",
            "report": "visdrone-human-v6/ground_truth_metrics.json",
            "badge": "79.7% Prec, 95.9% ID cons.",
        },
        {
            "id": "mars-lagper",
            "title": "MARS cross-camera (LAGPeR)",
            "video": "mars-v1/mars_lagper_annotated.mp4",
            "poster": "mars-v1/lagper_preview.jpg",
            "report": "mars-v1/mars_reid_report.json",
            "badge": "73.3% R1, 81.2% mAP",
        },
        {
            "id": "mars-cargo",
            "title": "MARS cross-camera (CARGO)",
            "video": "mars-v1/mars_cargo_annotated.mp4",
            "poster": "mars-v1/cargo_preview.jpg",
            "report": "mars-v1/mars_reid_report.json",
            "badge": "51.7% R1, 66.7% mAP",
        },
        {
            "id": "qualitative-v3",
            "title": "Corridor qualitative Re-ID",
            "video": "qualitative-v3/annotated_secap_reid.mp4",
            "poster": "qualitative-v3/preview_5s.jpg",
            "report": "qualitative-v3/track_reid_stats.json",
            "badge": "7 tracks, 596 frames",
        },
    ]
    out = []
    for item in entries:
        item.setdefault("kind", "classic")
        item.setdefault("group", "Earlier demos")
        v_path = DEMOS_DIR / item["video"]
        if v_path.is_file():
            out.append(
                {
                    **item,
                    "video_url": f"/demos/{item['video']}",
                    "poster_url": f"/demos/{item['poster']}" if (DEMOS_DIR / item["poster"]).is_file() else "",
                    "report_url": f"/demos/{item['report']}" if (DEMOS_DIR / item["report"]).is_file() else "",
                    "size_mb": round(v_path.stat().st_size / (1024 * 1024), 2),
                }
            )
    return out


def build_unified_summary() -> dict[str, Any]:
    """Aggregate benchmark reports, TrackBank video evaluations, and visual assets."""
    cargo_eval = _read_json(REPRO_DIR / "cargo" / "CARGO" / "best-evaluation.json")
    lagper_eval = _read_json(REPRO_DIR / "lagper" / "LAGPeR" / "best-evaluation.json")
    mc_report = _read_json(DEMOS_DIR / "multicam-trackbank-v1" / "multicam_trackbank_report.json")
    gt_report = _read_json(DEMOS_DIR / "gt-trackbank-v1" / "gt_trackbank_report.json")
    wa_report = _read_json(DEMOS_DIR / "whatsapp-trackbank-v1" / "wild_trackbank_report.json")
    mars_report = _read_json(DEMOS_DIR / "mars-v1" / "mars_reid_report.json")

    rows: list[dict[str, Any]] = []
    if mc_report:
        bt = mc_report.get("bytetrack_independent", {})
        lag = (mc_report.get("models") or {}).get("lagper", {})
        car = (mc_report.get("models") or {}).get("cargo", {})
        lb, lo = lag.get("trackbank_best", {}), lag.get("legacy_greedy_shared", {})
        cb = car.get("trackbank_best", {})
        meta = mc_report.get("meta", {})
        rows.append({
            "benchmark": f"{mc_report.get('dataset', 'ETH WILDTRACK (C1 + C6)')} Multi-Cam",
            "protocol": f"{meta.get('frames')}f synced, {meta.get('gt_ids_shared')} shared GT IDs",
            "lagper": f"{lb.get('mtmc_idf1_pct', 0):.1f}% MTMC IDF1 ({lb.get('xcam_agreement_pct', 0):.1f}% X-Cam)",
            "cargo": f"{cb.get('mtmc_idf1_pct', 0):.1f}% MTMC IDF1 ({cb.get('xcam_agreement_pct', 0):.1f}% X-Cam)",
            "baseline": f"Legacy {lo.get('mtmc_idf1_pct', 0):.1f}%, ByteTrack {bt.get('mtmc_idf1_pct', 0):.1f}% (0% X-Cam)",
            "demo_id": "mc-wildtrack-lagper",
        })

    if gt_report:
        for ds_key, label in (("visdrone", "VisDrone Aerial MOT (GT)"), ("towncentre", "Oxford Town Centre CCTV (GT)")):
            ds = gt_report.get("datasets", {}).get(ds_key)
            if not ds:
                continue
            bt = ds.get("bytetrack_baseline", {})
            lag = ds.get("models", {}).get("lagper", {})
            car = ds.get("models", {}).get("cargo", {})
            lb, lo = lag.get("trackbank_best", {}), lag.get("old_greedy_baseline", {})
            cb = car.get("trackbank_best", {})
            rows.append({
                "benchmark": label,
                "protocol": f"{ds['meta']['frames']}f, {lb.get('unique_gt_ids')} GT IDs",
                "lagper": f"{lb.get('idf1_pct', 0):.1f}% IDF1 ({lb.get('idsw')} IDSW)",
                "cargo": f"{cb.get('idf1_pct', 0):.1f}% IDF1 ({cb.get('idsw')} IDSW)",
                "baseline": f"Legacy {lo.get('idf1_pct', 0):.1f}%, ByteTrack {bt.get('idf1_pct', 0):.1f}%",
                "demo_id": f"gt-{ds_key}-lagper",
            })

    if wa_report:
        for key, v in (wa_report.get("videos") or {}).items():
            bt = v.get("bytetrack", {})
            lag = v.get("models", {}).get("lagper", {})
            car = v.get("models", {}).get("cargo", {})
            ltb, log_ = lag.get("trackbank", {}), lag.get("legacy_greedy", {})
            ctb = car.get("trackbank", {})
            rows.append({
                "benchmark": f"{key.replace('whatsapp_', 'WhatsApp ')} (no GT)",
                "protocol": f"{v['meta']['frames']}f, peak {ltb.get('peak_concurrent')}",
                "lagper": f"{ltb.get('unique_ids')} IDs ({ltb.get('ids_per_peak')}x peak)",
                "cargo": f"{ctb.get('unique_ids')} IDs ({ctb.get('ids_per_peak')}x peak)",
                "baseline": f"Legacy {log_.get('unique_ids')} IDs, ByteTrack {bt.get('unique_ids')} IDs",
                "demo_id": f"wa-{key}-lagper",
            })

    if mars_report and isinstance(mars_report.get("models"), list):
        by_m = {m["model"]: m for m in mars_report["models"]}
        lag_m, car_m = by_m.get("LAGPeR", {}), by_m.get("CARGO", {})
        rows.append({
            "benchmark": "MARS Cross-Camera Tracklets",
            "protocol": f"{mars_report.get('identities', 60)} IDs, Cam 1 -> Cam 2",
            "lagper": f"{lag_m.get('rank1', 0):.1f}% R1, {lag_m.get('mAP', 0):.1f}% mAP",
            "cargo": f"{car_m.get('rank1', 0):.1f}% R1, {car_m.get('mAP', 0):.1f}% mAP",
            "baseline": "Zero-shot transfer",
            "demo_id": "mars-lagper",
        })

    visuals = {
        "cargo_training": "/reproduction/cargo/CARGO/training.png"
        if (REPRO_DIR / "cargo" / "CARGO" / "training.png").is_file()
        else None,
        "lagper_training": "/reproduction/lagper/LAGPeR/training.png"
        if (REPRO_DIR / "lagper" / "LAGPeR" / "training.png").is_file()
        else None,
        "towncentre_montage": "/demos/towncentre-reid-v1/reid_examples_montage.png"
        if (DEMOS_DIR / "towncentre-reid-v1" / "reid_examples_montage.png").is_file()
        else None,
        "secap_arch": "/assets/Secap.png" if (ASSETS_DIR / "Secap.png").is_file() else None,
        "lagper_views": "/assets/LAGPeR.png" if (ASSETS_DIR / "LAGPeR.png").is_file() else None,
        "scene_overview": "/assets/scene_overview.jpg" if (ASSETS_DIR / "scene_overview.jpg").is_file() else None,
    }
    return {
        "cross_benchmark": rows,
        "cargo_eval": cargo_eval,
        "lagper_eval": lagper_eval,
        "visuals": visuals,
    }


# ---------------------------------------------------------------------------
# HTTP Request Handler with Range Streaming & Global Exception Guard
# ---------------------------------------------------------------------------

MANAGER: TaskManager
MODELS: dict[str, ReIDEngine]
DETECTOR: DetectorEngine
GALLERIES: dict[str, GalleryStore]


class SeCapHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC), **kwargs)

    # ---- Response helpers ----

    def send_json(self, status: int, data: dict[str, Any]) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def send_file_with_range(self, file_path: Path, *, download_name: str | None = None) -> None:
        if not file_path.is_file():
            raise NotFoundError("Requested media file does not exist.")
        total_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "video/mp4" if file_path.suffix.lower() == ".mp4" else "application/octet-stream"

        range_header = self.headers.get("Range")
        start = 0
        end = total_size - 1
        status = HTTPStatus.OK

        if range_header and range_header.startswith("bytes="):
            spec = range_header[6:].split(",")[0].strip()
            s_str, _, e_str = spec.partition("-")
            try:
                if s_str:
                    start = int(s_str)
                    end = int(e_str) if e_str else total_size - 1
                elif e_str:
                    suffix_len = int(e_str)
                    start = max(0, total_size - suffix_len)
                    end = total_size - 1
                if start < 0 or start >= total_size or end < start:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total_size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, total_size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
            except ValueError:
                start, end = 0, total_size - 1

        chunk_len = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(chunk_len))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{sanitize_filename(download_name)}"')
        self.end_headers()

        with file_path.open("rb") as fh:
            fh.seek(start)
            remaining = chunk_len
            while remaining > 0:
                buf = fh.read(min(65536, remaining))
                if not buf:
                    break
                self.wfile.write(buf)
                remaining -= len(buf)

    def read_body_payload(self) -> tuple[dict[str, Any], dict[str, list[tuple[str, bytes]]]]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}, {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValidationError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValidationError(
                f"Request payload must be between 0 and {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
                hint="For very large datasets or videos, use the Local Server Path option instead of browser upload.",
            )
        if length == 0:
            return {}, {}
        body = self.rfile.read(length)
        ctype = (self.headers.get("Content-Type") or "").lower()
        if "application/json" in ctype:
            try:
                parsed = json.loads(body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise ValidationError("JSON body must be an object.")
                return parsed, {}
            except json.JSONDecodeError as exc:
                raise ValidationError(f"Malformed JSON body: {exc.msg}") from exc
        if "multipart/form-data" in ctype:
            return parse_multipart(body, self.headers.get("Content-Type") or "")
        raise ValidationError("Unsupported Content-Type; use multipart/form-data or application/json.")

    def _get_str(self, fields: dict[str, Any], key: str, default: str = "") -> str:
        val = fields.get(key)
        if val is None:
            return default
        if isinstance(val, bytes):
            return val.decode("utf-8", "replace").strip()
        return str(val).strip()

    def _handle_exception(self, exc: Exception) -> None:
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        if isinstance(exc, DemoError):
            self.send_json(exc.status, exc.to_payload())
            return
        LOG.error("Unhandled HTTP error on %s %s:\n%s", self.command, self.path, traceback.format_exc())
        self.send_json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            {
                "ok": False,
                "code": "INTERNAL_ERROR",
                "error": str(exc) or "Internal server error",
                "hint": "Check the terminal running demo/app.py for full details.",
            },
        )

    # ---- HTTP Verbs ----

    def _maybe_redirect_legacy(self, path: str) -> bool:
        if path in (
            "/results.html",
            "/demos/index.html",
            "/demos/",
            "/demos",
            "/demos/gt-trackbank-v1/index.html",
            "/demos/gt-trackbank-v1/",
            "/demos/gt-trackbank-v1",
        ):
            anchor = "#benchmarks" if path == "/results.html" else "#showcase"
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"/{anchor}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        return False

    def do_HEAD(self) -> None:
        if self._maybe_redirect_legacy(urlparse(self.path).path):
            return
        super().do_HEAD()

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if self._maybe_redirect_legacy(path):
                return
            if path == "/api/health":
                self._api_health()
                return
            if path == "/api/cameras":
                cams = discover_webcams()
                self.send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "cameras": cams,
                        "note": "Attached webcams are probed automatically. Paste RTSP URLs or local video paths manually.",
                    },
                )
                return
            if path == "/api/demos":
                self.send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "demos": build_demo_catalog(),
                    },
                )
                return
            if path == "/api/summary":
                self.send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        **build_unified_summary(),
                    },
                )
                return
            if path == "/api/tasks":
                self.send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "counts": MANAGER.summary_counts(),
                        "tasks": MANAGER.list_snapshots(),
                    },
                )
                return
            if path == "/api/job":
                # Backward-compatible single-task lookup
                tid = query.get("id", [""])[0]
                rec = MANAGER.get(tid)
                if not rec:
                    raise NotFoundError("Unknown task ID.")
                self.send_json(HTTPStatus.OK, rec.snapshot())
                return
            if path.startswith("/api/tasks/"):
                parts = [p for p in path.split("/") if p]
                # /api/tasks/<id> or /api/tasks/<id>/report
                if len(parts) == 3:
                    rec = MANAGER.get(parts[2])
                    if not rec:
                        raise NotFoundError("Unknown task ID.")
                    self.send_json(HTTPStatus.OK, {"ok": True, "task": rec.snapshot()})
                    return
                if len(parts) == 4 and parts[3] == "report":
                    rec = MANAGER.get(parts[2])
                    if not rec or not rec.output_report or not rec.output_report.is_file():
                        raise NotFoundError("Report is not ready for this task.")
                    self.send_file_with_range(rec.output_report, download_name=f"secap_{rec.id}_report.json")
                    return
            if path.startswith("/api/download/"):
                tid = path.rsplit("/", 1)[-1]
                rec = MANAGER.get(tid)
                if not rec or not rec.output_video or not rec.output_video.is_file():
                    raise NotFoundError("Annotated video output is not ready.")
                dl_name = f"secap_{rec.model}_{rec.id}.mp4" if query.get("download") else None
                self.send_file_with_range(rec.output_video, download_name=dl_name)
                return
            if path.startswith("/api/media/"):
                rel = path[len("/api/media/") :]
                target = resolve_safe_subpath(TASKS_OUT, rel)
                self.send_file_with_range(target)
                return
            if path.startswith("/api/live/"):
                parts = [p for p in path.split("/") if p]
                # /api/live/<id>/stream or /api/live/<id>/snapshot
                if len(parts) >= 3:
                    tid = parts[2]
                    action = parts[3] if len(parts) >= 4 else "stream"
                    rec = MANAGER.get(tid)
                    if not rec:
                        raise NotFoundError("Unknown live camera stream.")
                    if action == "snapshot":
                        if not rec.jpeg:
                            raise NotFoundError("No frame captured yet for this camera.")
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(rec.jpeg)))
                        if query.get("download"):
                            self.send_header("Content-Disposition", f'attachment; filename="secap_snap_{tid}.jpg"')
                        self.end_headers()
                        self.wfile.write(rec.jpeg)
                        return
                    if action == "stream":
                        self._stream_mjpeg(rec)
                        return
            if path.startswith("/demos/"):
                rel = path[len("/demos/") :]
                target = resolve_safe_subpath(DEMOS_DIR, rel)
                self.send_file_with_range(target)
                return
            if path.startswith("/reproduction/"):
                rel = path[len("/reproduction/") :]
                target = resolve_safe_subpath(REPRO_DIR, rel)
                self.send_file_with_range(target)
                return
            if path.startswith("/assets/"):
                rel = path[len("/assets/") :]
                target = resolve_safe_subpath(ASSETS_DIR, rel)
                self.send_file_with_range(target)
                return

            if path == "/":
                self.path = "/index.html"
            super().do_GET()
        except Exception as exc:
            self._handle_exception(exc)

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            fields, uploads = self.read_body_payload()

            if path == "/api/search":
                model = self._get_str(fields, "model", "cargo").lower()
                max_g = parse_int(fields.get("max_gallery"), 2000, low=1, high=50000, name="max_gallery")
                top_k = parse_int(fields.get("top_k"), 10, low=1, high=50, name="top_k")
                rec = MANAGER.submit_search(
                    model_choice=model,
                    query_uploads=uploads.get("query_files", []),
                    gallery_uploads=uploads.get("gallery_files", []),
                    query_path=self._get_str(fields, "query_path"),
                    gallery_path=self._get_str(fields, "gallery_path"),
                    max_gallery=max_g,
                    top_k=top_k,
                )
                self.send_json(HTTPStatus.ACCEPTED, {"ok": True, "id": rec.id, "task": rec.snapshot()})
                return

            if path == "/api/video":
                model = self._get_str(fields, "model", "cargo").lower()
                mode = self._get_str(fields, "mode", "tracking").lower()
                sim_th = parse_float(fields.get("sim_threshold"), 0.38, low=0.05, high=0.99, name="sim_threshold")
                det_conf = parse_float(fields.get("det_conf"), 0.25, low=0.05, high=0.95, name="det_conf")
                stride = parse_int(fields.get("frame_stride"), 1, low=1, high=30, name="frame_stride")
                max_f = parse_int(fields.get("max_frames"), 0, low=0, high=200000, name="max_frames")
                min_px = parse_int(fields.get("min_box_px"), 24, low=8, high=512, name="min_box_px")
                raw_paths = self._get_str(fields, "video_paths") or self._get_str(fields, "source")
                v_paths = [line.strip() for line in raw_paths.splitlines() if line.strip()]
                recs = MANAGER.submit_videos(
                    model=model,
                    mode=mode,
                    video_uploads=uploads.get("video_file", []),
                    video_paths=v_paths,
                    gallery_uploads=uploads.get("gallery_files", []),
                    gallery_path=self._get_str(fields, "gallery_path"),
                    sim_threshold=sim_th,
                    det_conf=det_conf,
                    frame_stride=stride,
                    max_frames=max_f,
                    min_box_px=min_px,
                )
                self.send_json(
                    HTTPStatus.ACCEPTED,
                    {
                        "ok": True,
                        "ids": [r.id for r in recs],
                        "tasks": [r.snapshot() for r in recs],
                    },
                )
                return

            if path == "/api/live":
                model = self._get_str(fields, "model", "cargo").lower()
                mode = self._get_str(fields, "mode", "tracking").lower()
                shared_bank = parse_bool(fields.get("shared_bank"), default=False)
                loop_video = parse_bool(fields.get("loop_video"), default=True)
                sim_th = parse_float(fields.get("sim_threshold"), 0.38, low=0.05, high=0.99, name="sim_threshold")
                det_conf = parse_float(fields.get("det_conf"), 0.25, low=0.05, high=0.95, name="det_conf")
                min_px = parse_int(fields.get("min_box_px"), 24, low=8, high=512, name="min_box_px")
                raw_sources = self._get_str(fields, "sources") or self._get_str(fields, "source")
                sources = [line.strip() for line in raw_sources.splitlines() if line.strip()]
                recs = MANAGER.submit_live(
                    sources=sources,
                    model=model,
                    mode=mode,
                    shared_bank=shared_bank,
                    loop_video=loop_video,
                    gallery_uploads=uploads.get("gallery_files", []),
                    gallery_path=self._get_str(fields, "gallery_path"),
                    sim_threshold=sim_th,
                    det_conf=det_conf,
                    min_box_px=min_px,
                )
                self.send_json(
                    HTTPStatus.ACCEPTED,
                    {
                        "ok": True,
                        "ids": [r.id for r in recs],
                        "tasks": [r.snapshot() for r in recs],
                    },
                )
                return

            if path == "/api/tasks/clear":
                cleared = MANAGER.clear_finished()
                self.send_json(HTTPStatus.OK, {"ok": True, "cleared": cleared})
                return

            if path == "/api/tasks/stop-all":
                stopped = MANAGER.stop_all()
                self.send_json(HTTPStatus.OK, {"ok": True, "stopped": stopped})
                return

            if path == "/api/stop":
                tid = self._get_str(fields, "id")
                self.send_json(HTTPStatus.OK, {"ok": True, "stopped": MANAGER.stop(tid)})
                return

            if path.startswith("/api/tasks/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[3] == "stop":
                    tid = parts[2]
                    if not MANAGER.stop(tid):
                        raise NotFoundError("Unknown task ID.")
                    self.send_json(HTTPStatus.OK, {"ok": True, "stopped": True, "id": tid})
                    return

            if path.startswith("/api/live/"):
                parts = [p for p in path.split("/") if p]
                if len(parts) == 4 and parts[3] == "reset-ids":
                    tid = parts[2]
                    if not MANAGER.reset_live_ids(tid):
                        raise NotFoundError("Unknown live camera or gallery-mode stream.")
                    self.send_json(HTTPStatus.OK, {"ok": True, "reset": True, "id": tid})
                    return

            raise NotFoundError(f"Unknown POST endpoint: {path}")
        except Exception as exc:
            self._handle_exception(exc)

    def do_DELETE(self) -> None:
        try:
            parsed = urlparse(self.path)
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) == 3 and parts[0] == "api" and parts[1] == "tasks":
                tid = parts[2]
                if not MANAGER.delete(tid):
                    raise NotFoundError("Unknown task ID.")
                self.send_json(HTTPStatus.OK, {"ok": True, "deleted": tid})
                return
            raise NotFoundError(f"Unknown DELETE endpoint: {parsed.path}")
        except Exception as exc:
            self._handle_exception(exc)

    # ---- Helpers ----

    def _api_health(self) -> None:
        device_info: dict[str, Any] = {"device": "cpu", "cuda_available": False, "gpu_name": None}
        try:
            import torch

            if torch.cuda.is_available():
                device_info["device"] = "cuda"
                device_info["cuda_available"] = True
                device_info["gpu_name"] = torch.cuda.get_device_name(0)
        except Exception:
            pass

        self.send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "uptime_s": round(time.time() - MANAGER.started_at, 1),
                "runtime": {
                    **device_info,
                    "ffmpeg": bool(shutil.which("ffmpeg")),
                    "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                },
                "detector": DETECTOR.status_dict(),
                "models": {k: v.status_dict() for k, v in MODELS.items()},
                "tasks": MANAGER.summary_counts(),
            },
        )

    def _stream_mjpeg(self, rec: TaskRecord) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        last_sent: bytes | None = None
        while not rec.stop_event.is_set() and rec.status in ACTIVE_STATES:
            frame_bytes = rec.jpeg
            if frame_bytes and frame_bytes is not last_sent:
                try:
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + frame_bytes + b"\r\n")
                    self.wfile.flush()
                    last_sent = frame_bytes
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            time.sleep(0.06)
        # Flush one terminal frame (stopped/failed banner) if present
        if rec.jpeg and rec.jpeg is not last_sent:
            try:
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(rec.jpeg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(header + rec.jpeg + b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    def log_message(self, fmt: str, *args: Any) -> None:
        msg = fmt % args
        if "/api/tasks" in msg or "/api/health" in msg:
            return
        LOG.info("[http] %s", msg)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Local SeCap Re-ID multi-task web command center.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent offline worker threads (retrieval/video).")
    parser.add_argument("--cargo-config", type=Path, default=DEMO / "artifacts/cargo/config.yaml")
    parser.add_argument("--cargo-checkpoint", type=Path, default=DEMO / "artifacts/cargo/model_best.pth")
    parser.add_argument("--lagper-config", type=Path, default=DEMO / "artifacts/lagper/config.yaml")
    parser.add_argument("--lagper-checkpoint", type=Path, default=DEMO / "artifacts/lagper/model_best.pth")
    parser.add_argument("--detector", default="yolo11n.pt")
    args = parser.parse_args()

    cargo_cfg, cargo_ck = resolve_artifact_paths(args.cargo_config, args.cargo_checkpoint, "CARGO")
    lagper_cfg, lagper_ck = resolve_artifact_paths(args.lagper_config, args.lagper_checkpoint, "LAGPeR")

    global MODELS, DETECTOR, GALLERIES, MANAGER
    MODELS = {
        "cargo": ReIDEngine("cargo", cargo_cfg, cargo_ck),
        "lagper": ReIDEngine("lagper", lagper_cfg, lagper_ck),
    }
    DETECTOR = DetectorEngine(args.detector)
    GALLERIES = {k: GalleryStore(v) for k, v in MODELS.items()}
    MANAGER = TaskManager(MODELS, GALLERIES, DETECTOR, max_workers=args.workers)

    TASKS_OUT.mkdir(parents=True, exist_ok=True)
    server = ReusableThreadingHTTPServer((args.host, args.port), SeCapHandler)

    def _shutdown(signum: int, _frame: Any) -> None:
        LOG.info("Received signal %s; stopping active tasks…", signum)
        MANAGER.stop_all()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    LOG.info("SeCap Command Center listening at http://%s:%d (workers=%d)", args.host, args.port, args.workers)
    for key, engine in MODELS.items():
        LOG.info("  model %-6s: %s (%s)", key.upper(), "ready" if engine.available else "MISSING", engine.ck_path)
    try:
        server.serve_forever()
    finally:
        MANAGER.stop_all()
        MANAGER.executor.shutdown(wait=False, cancel_futures=True)
        server.server_close()
        LOG.info("Server stopped cleanly.")


if __name__ == "__main__":
    main()
