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


def resolve_artifact_paths(primary_cfg: Path, primary_ck: Path, fallback_name: str) -> tuple[Path, Path]:
    """Use configured paths if present; otherwise fall back to repo checkpoints/ folder."""
    if primary_cfg.is_file() and primary_ck.is_file():
        return primary_cfg, primary_ck
    alt_cfg = ROOT / fallback_name / "config.yaml"
    alt_ck = ROOT / "checkpoints" / fallback_name / "model_best.pth"
    cfg = primary_cfg if primary_cfg.is_file() else (alt_cfg if alt_cfg.is_file() else primary_cfg)
    ck = primary_ck if primary_ck.is_file() else (alt_ck if alt_ck.is_file() else primary_ck)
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

def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class TrackBank:
    """Thread-safe EMA + multi-view appearance bank with per-source IoU continuity."""

    def __init__(
        self,
        *,
        sim_threshold: float = 0.38,
        iou_threshold: float = 0.30,
        iou_min_sim: float = 0.25,
        ema_update_threshold: float = 0.42,
    ) -> None:
        self.sim_threshold = sim_threshold
        self.iou_threshold = iou_threshold
        self.iou_min_sim = iou_min_sim
        self.ema_update_threshold = ema_update_threshold
        self.refs: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def reset(self) -> None:
        with self.lock:
            self.refs.clear()

    def unique_count(self) -> int:
        with self.lock:
            return len(self.refs)

    def assign(
        self,
        boxes: list[tuple[int, int, int, int]],
        embs: Any,
        torch_mod: Any,
        *,
        source_key: str = "default",
    ) -> list[tuple[tuple[int, int, int, int], str, float, bool]]:
        """Assign persistent Person IDs. Returns (box, label, similarity, is_matched)."""
        with self.lock:
            candidates: list[tuple[float, float, int, int]] = []
            assigned_det: dict[int, tuple[int, float]] = {}
            assigned_trk: set[int] = set()

            for di, (box, emb) in enumerate(zip(boxes, embs)):
                for ti, trk in enumerate(self.refs):
                    sim = max(float(trk["ema"] @ emb), *(float(v @ emb) for v in trk["views"]))
                    prev_box = trk["boxes"].get(source_key)
                    iou = box_iou(box, prev_box) if prev_box is not None else 0.0
                    if sim >= self.sim_threshold or (iou >= self.iou_threshold and sim >= self.iou_min_sim):
                        candidates.append((sim + 0.15 * iou, sim, di, ti))

            for _, sim, di, ti in sorted(candidates, reverse=True):
                if di in assigned_det or ti in assigned_trk:
                    continue
                assigned_det[di] = (ti, sim)
                assigned_trk.add(ti)
                trk = self.refs[ti]
                trk["boxes"][source_key] = boxes[di]
                emb = embs[di]
                if sim >= self.ema_update_threshold:
                    trk["ema"] = torch_mod.nn.functional.normalize(0.85 * trk["ema"] + 0.15 * emb, dim=0)
                    if max(float(v @ emb) for v in trk["views"]) < 0.88:
                        trk["views"] = trk["views"][:1] + trk["views"][1:][-4:] + [emb]

            output: list[tuple[tuple[int, int, int, int], str, float, bool]] = []
            for di, (box, emb) in enumerate(zip(boxes, embs)):
                if di in assigned_det:
                    ti, score = assigned_det[di]
                    output.append((box, f"Person {ti + 1}", score, True))
                else:
                    self.refs.append({"ema": emb, "views": [emb], "boxes": {source_key: box}})
                    ti = len(self.refs) - 1
                    output.append((box, f"Person {ti + 1}", 1.0, True))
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
    crops: list[Any] = []
    keep: list[tuple[int, int, int, int]] = []
    for (x1, y1, x2, y2), _ in boxes_conf:
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
            continue
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(crop)
            keep.append((x1, y1, x2, y2))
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
    return track_bank.assign(keep, embs, reid.torch, source_key=source_key)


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


def build_demo_catalog() -> list[dict[str, Any]]:
    """List curated video demos present in results/video-demos/."""
    entries = [
        {
            "id": "towncentre-reid-v1",
            "title": "Oxford Town Centre · Distant CCTV Re-ID",
            "video": "towncentre-reid-v1/annotated_towncentre_secap_reid.mp4",
            "poster": "towncentre-reid-v1/keyframe_annotated.png",
            "report": "towncentre-reid-v1/towncentre_secap_reid_report.json",
            "badge": "80.56% Rank-1 · 88.06% mAP",
        },
        {
            "id": "visdrone-human-v6",
            "title": "VisDrone · Aerial Drone Person Tracking",
            "video": "visdrone-human-v6/annotated_visdrone.mp4",
            "poster": "visdrone-human-v6/preview.jpg",
            "report": "visdrone-human-v6/visdrone_gt_report.json",
            "badge": "79.7% Prec · 95.9% ID Cons.",
        },
        {
            "id": "mars-lagper",
            "title": "MARS · Cross-Camera Re-ID (LAGPeR)",
            "video": "mars-v1/mars_lagper_annotated.mp4",
            "poster": "mars-v1/mars_lagper_preview.png",
            "report": "mars-v1/mars_reid_report.json",
            "badge": "73.3% Rank-1 · 81.2% mAP",
        },
        {
            "id": "mars-cargo",
            "title": "MARS · Cross-Camera Re-ID (CARGO)",
            "video": "mars-v1/mars_cargo_annotated.mp4",
            "poster": "mars-v1/mars_cargo_preview.png",
            "report": "mars-v1/mars_reid_report.json",
            "badge": "51.7% Rank-1 · 66.7% mAP",
        },
        {
            "id": "qualitative-v3",
            "title": "Corridor · Qualitative Same-Track Re-ID",
            "video": "qualitative-v3/annotated_secap_reid.mp4",
            "poster": "qualitative-v3/preview.jpg",
            "report": "qualitative-v3/demo_summary.json",
            "badge": "Qualitative Clip",
        },
    ]
    out = []
    for item in entries:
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

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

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
                        "showcase_url": "/demos/index.html" if (DEMOS_DIR / "index.html").is_file() else None,
                        "demos": build_demo_catalog(),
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
            if path == "/demos" or path == "/demos/":
                target = resolve_safe_subpath(DEMOS_DIR, "index.html")
                self.send_file_with_range(target)
                return
            if path.startswith("/demos/"):
                rel = path[len("/demos/") :]
                target = resolve_safe_subpath(DEMOS_DIR, rel)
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
