#!/usr/bin/env python3
"""Multi-camera split-screen SeCap TrackBank evaluation and demo on ETH WILDTRACK.

Runs on Kaggle GPU across two synchronized HD cameras (default C1 + C6) with full
cross-camera ground-truth person IDs (`annotations_positions/*.json`), testing BOTH
SeCap checkpoints (LAGPeR and CARGO):

  1. Ground-Truth Cross-Camera Re-ID Retrieval (C1 -> C6 and C6 -> C1):
     Rank-1, Rank-5, and mAP on every identity observed in both cameras.
  2. Online Multi-Camera Tracking & Cross-Camera Re-ID:
     - Shared `demo.app.TrackBank` across C1 and C6 (swept over tau)
     - Legacy greedy shared-bank Re-ID baseline
     - Independent single-camera Raw ByteTrack baseline (cannot link across cameras)
     Evaluated with unified Multi-Camera IDF1 (MTMC-IDF1), per-camera IDF1,
     Cross-Camera ID Agreement Rate (when a GT person appears in both cameras
     simultaneously, how often both views share the exact same predicted Person ID),
     and cross-camera unique-ID fragmentation.
  3. Renders side-by-side split-screen H.264 MP4s (1280x448 @ 8 fps) for both
     checkpoints + keyframes + `multicam_trackbank_report.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.app import TrackBank, box_iou, linear_sum_assignment_min, suppress_duplicate_detections  # noqa: E402
from video_demo.run_gt_trackbank_eval import embed_crops_batch, load_secap_model  # noqa: E402

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None

TAU_SWEEP = [0.54, 0.60, 0.66, 0.72, 0.78]

# Distinct BGR palette shared identically across Cam A and Cam B for the same Person ID
PALETTE = [
    (220, 120, 40),   # blue
    (60, 190, 80),    # green
    (50, 150, 240),   # orange
    (200, 90, 210),   # purple
    (40, 200, 210),   # yellow-cyan
    (80, 90, 235),    # red
    (180, 190, 40),   # teal
    (150, 110, 245),  # pink
    (120, 220, 150),  # mint
    (235, 165, 95),   # sky
    (70, 130, 180),   # amber
    (195, 135, 185),  # lavender
]


def _lsa(cost: np.ndarray) -> tuple[list[int], list[int]]:
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return r.tolist(), c.tolist()
    pairs = linear_sum_assignment_min(cost.tolist())
    return [p[0] for p in pairs], [p[1] for p in pairs]


# ---------------------------------------------------------------------------
# WILDTRACK Discovery & Ground-Truth Loader
# ---------------------------------------------------------------------------

def discover_wildtrack(data_root: Path, cam_a: int, cam_b: int, max_frames: int | None) -> dict[str, Any]:
    """Locate synchronized WILDTRACK frames for cam_a, cam_b (1-indexed) and GT JSONs."""
    ann_dirs = [p for p in data_root.rglob("annotations_positions") if p.is_dir()]
    if not ann_dirs:
        raise FileNotFoundError(f"Could not find annotations_positions under {data_root}")
    ann_dir = ann_dirs[0]
    wt_root = ann_dir.parent

    def find_cam_dir(cam_num: int) -> Path:
        for cand in [
            wt_root / "Image_subsets" / f"C{cam_num}",
            wt_root / f"C{cam_num}",
        ]:
            if cand.is_dir():
                return cand
        matches = [p for p in wt_root.rglob(f"C{cam_num}") if p.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Could not find camera folder C{cam_num} under {wt_root}")
        return matches[0]

    dir_a = find_cam_dir(cam_a)
    dir_b = find_cam_dir(cam_b)

    anns = sorted(ann_dir.glob("*.json"))
    stems = [p.stem for p in anns]
    frames: list[dict[str, Any]] = []
    for stem, ann_path in zip(stems, anns):
        fa = dir_a / f"{stem}.png"
        fb = dir_b / f"{stem}.png"
        if not fa.is_file():
            fa = dir_a / f"{stem}.jpg"
        if not fb.is_file():
            fb = dir_b / f"{stem}.jpg"
        if fa.is_file() and fb.is_file():
            frames.append({"stem": stem, "ann": ann_path, "cam_a": fa, "cam_b": fb})
    if max_frames is not None:
        frames = frames[:max_frames]
    if not frames:
        raise RuntimeError(f"No synchronized frames found for C{cam_a} and C{cam_b}")

    im_a = cv2.imread(str(frames[0]["cam_a"]))
    im_b = cv2.imread(str(frames[0]["cam_b"]))
    if im_a is None or im_b is None:
        raise RuntimeError("Failed to read first frame from camera directories")
    ha, wa = im_a.shape[:2]
    hb, wb = im_b.shape[:2]
    return {
        "wt_root": wt_root,
        "cam_a": cam_a,
        "cam_b": cam_b,
        "frames": frames,
        "shape_a": (ha, wa),
        "shape_b": (hb, wb),
    }


def load_wildtrack_gt(
    frames: list[dict[str, Any]],
    view_a: int,
    view_b: int,
    shape_a: tuple[int, int],
    shape_b: tuple[int, int],
) -> tuple[dict[int, list[tuple[int, tuple[int, int, int, int]]]], dict[int, list[tuple[int, tuple[int, int, int, int]]]]]:
    """Load 0-indexed viewNum GT boxes clipped to each camera's image bounds."""
    ha, wa = shape_a
    hb, wb = shape_b
    gt_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    gt_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)

    for fidx, entry in enumerate(frames):
        records = json.loads(entry["ann"].read_text(encoding="utf-8"))
        for rec in records:
            pid = int(rec["personID"])
            for vw in rec.get("views", []):
                vnum = int(vw["viewNum"])
                if vnum not in (view_a, view_b):
                    continue
                x1, y1, x2, y2 = int(vw["xmin"]), int(vw["ymin"]), int(vw["xmax"]), int(vw["ymax"])
                if x1 < 0 and x2 < 0:
                    continue
                h, w = (ha, wa) if vnum == view_a else (hb, wb)
                cx1 = max(0, min(w - 1, x1))
                cy1 = max(0, min(h - 1, y1))
                cx2 = max(0, min(w, x2))
                cy2 = max(0, min(h, y2))
                if (cx2 - cx1) < 12 or (cy2 - cy1) < 20:
                    continue
                if vnum == view_a:
                    gt_a[fidx].append((pid, (cx1, cy1, cx2, cy2)))
                else:
                    gt_b[fidx].append((pid, (cx1, cy1, cx2, cy2)))
    return gt_a, gt_b


# ---------------------------------------------------------------------------
# Detection + Independent ByteTrack Baseline
# ---------------------------------------------------------------------------

def detect_camera_sequence(
    frame_paths: list[Path],
    cam_label: str,
    detector_weights: str,
    imgsz: int,
    conf: float,
    min_box_px: int,
) -> tuple[list[dict[str, Any]], dict[int, list[tuple[int, tuple[int, int, int, int]]]]]:
    """Run YOLO detection (for Re-ID) and independent ByteTrack (baseline) on one camera."""
    from ultralytics import YOLO

    t0 = time.time()
    det_model = YOLO(detector_weights)
    frames_det: list[dict[str, Any]] = []
    total_crops = 0
    for fidx, fpath in enumerate(frame_paths):
        img = cv2.imread(str(fpath))
        h, w = img.shape[:2]
        res = det_model(img, classes=[0], imgsz=imgsz, conf=conf, verbose=False)[0]
        raw_boxes: list[tuple[int, int, int, int]] = []
        raw_confs: list[float] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for b, c in zip(xyxy, confs):
                x1 = max(0, min(w - 1, int(b[0])))
                y1 = max(0, min(h - 1, int(b[1])))
                x2 = max(0, min(w, int(b[2])))
                y2 = max(0, min(h, int(b[3])))
                if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                    continue
                raw_boxes.append((x1, y1, x2, y2))
                raw_confs.append(float(c))
        kept, _ = suppress_duplicate_detections(raw_boxes, raw_confs, embs=None)
        boxes = [raw_boxes[i] for i in kept]
        confs_k = [raw_confs[i] for i in kept]
        frames_det.append({"frame": fidx, "boxes": boxes, "confs": confs_k})
        total_crops += len(boxes)
        if (fidx + 1) % 100 == 0:
            print(f"  [detect {cam_label}] {fidx + 1}/{len(frame_paths)} frames, {total_crops} crops ({time.time() - t0:.1f}s)", flush=True)

    # Independent ByteTrack baseline on this camera
    bt_model = YOLO(detector_weights)
    bt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for fidx, fpath in enumerate(frame_paths):
        img = cv2.imread(str(fpath))
        h, w = img.shape[:2]
        res = bt_model.track(
            img, classes=[0], imgsz=imgsz, conf=conf, persist=True, tracker="bytetrack.yaml", verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0 and res.boxes.id is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            tids = res.boxes.id.int().cpu().tolist()
            for b, tid in zip(xyxy, tids):
                x1 = max(0, min(w - 1, int(b[0])))
                y1 = max(0, min(h - 1, int(b[1])))
                x2 = max(0, min(w, int(b[2])))
                y2 = max(0, min(h, int(b[3])))
                if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                    continue
                bt_by_frame[fidx].append((int(tid), (x1, y1, x2, y2)))

    print(f"  [detect+bt {cam_label}] DONE {len(frame_paths)} frames, {total_crops} crops in {time.time() - t0:.1f}s", flush=True)
    return frames_det, bt_by_frame


def extract_sequence_embeddings(
    frame_paths: list[Path],
    frames_det: list[dict[str, Any]],
    model: torch.nn.Module,
    size_hw: tuple[int, int],
    cam_label: str,
) -> list[torch.Tensor]:
    """Extract L2-normalized SeCap embeddings per frame for detected crops."""
    embs_by_frame: list[torch.Tensor] = []
    pending_crops: list[np.ndarray] = []
    pending_counts: list[int] = []

    def flush() -> None:
        if not pending_counts:
            return
        if pending_crops:
            all_e = embed_crops_batch(model, pending_crops, size_hw, batch_size=64)
        else:
            all_e = torch.empty((0, 0), dtype=torch.float32)
        cursor = 0
        for cnt in pending_counts:
            embs_by_frame.append(all_e[cursor : cursor + cnt])
            cursor += cnt
        pending_crops.clear()
        pending_counts.clear()

    t0 = time.time()
    for fidx, fpath in enumerate(frame_paths):
        boxes = frames_det[fidx]["boxes"]
        if not boxes:
            pending_counts.append(0)
        else:
            img = cv2.imread(str(fpath))
            for x1, y1, x2, y2 in boxes:
                pending_crops.append(img[y1:y2, x1:x2])
            pending_counts.append(len(boxes))
        if len(pending_crops) >= 512:
            flush()
    flush()
    print(f"  [embed {cam_label}] DONE {len(embs_by_frame)} frames in {time.time() - t0:.1f}s", flush=True)
    return embs_by_frame


# ---------------------------------------------------------------------------
# Ground-Truth Cross-Camera Retrieval Benchmark (C1 <-> C6)
# ---------------------------------------------------------------------------

def evaluate_gt_cross_camera_retrieval(
    frames: list[dict[str, Any]],
    gt_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    gt_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    model: torch.nn.Module,
    size_hw: tuple[int, int],
    max_crops_per_id: int = 8,
) -> dict[str, Any]:
    """Compute cross-camera Rank-1, Rank-5, and mAP using GT boxes for shared IDs."""
    # Collect frame/box lists per PID per camera
    obs_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    obs_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for fidx, items in gt_a.items():
        for pid, box in items:
            obs_a[pid].append((fidx, box))
    for fidx, items in gt_b.items():
        for pid, box in items:
            obs_b[pid].append((fidx, box))

    shared_pids = sorted(pid for pid in (set(obs_a) & set(obs_b)) if len(obs_a[pid]) >= 2 and len(obs_b[pid]) >= 2)
    if len(shared_pids) < 2:
        return {"shared_gt_ids": len(shared_pids), "rank1_pct": 0.0, "rank5_pct": 0.0, "mAP_pct": 0.0}

    def sample_obs(obs_map: dict[int, list[tuple[int, tuple[int, int, int, int]]]]) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
        out: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}
        for pid in shared_pids:
            lst = obs_map[pid]
            idxs = np.linspace(0, len(lst) - 1, min(max_crops_per_id, len(lst)), dtype=int)
            out[pid] = [lst[int(i)] for i in idxs]
        return out

    samp_a = sample_obs(obs_a)
    samp_b = sample_obs(obs_b)

    def embed_cam_pids(cam_key: str, samp: dict[int, list[tuple[int, tuple[int, int, int, int]]]]) -> torch.Tensor:
        by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
        for pid, items in samp.items():
            for fidx, box in items:
                by_frame[fidx].append((pid, box))
        per_pid: dict[int, list[torch.Tensor]] = defaultdict(list)
        crops: list[np.ndarray] = []
        owners: list[int] = []

        def flush_gt() -> None:
            if not crops:
                return
            embs = embed_crops_batch(model, crops, size_hw, batch_size=64)
            for pid, e in zip(owners, embs):
                per_pid[pid].append(e)
            crops.clear()
            owners.clear()

        for fidx in sorted(by_frame):
            img = cv2.imread(str(frames[fidx][cam_key]))
            for pid, (x1, y1, x2, y2) in by_frame[fidx]:
                crops.append(img[y1:y2, x1:x2])
                owners.append(pid)
            if len(crops) >= 512:
                flush_gt()
        flush_gt()

        vecs = []
        for pid in shared_pids:
            mean_e = F.normalize(torch.stack(per_pid[pid], dim=0).mean(dim=0, keepdim=True), dim=1)
            vecs.append(mean_e)
        return torch.cat(vecs, dim=0)

    emb_a = embed_cam_pids("cam_a", samp_a)
    emb_b = embed_cam_pids("cam_b", samp_b)

    def dir_metrics(q: torch.Tensor, g: torch.Tensor) -> dict[str, float]:
        sim = (q @ g.T).numpy()
        n = sim.shape[0]
        r1 = r5 = 0
        aps = []
        for i in range(n):
            order = np.argsort(-sim[i])
            rank = int(np.where(order == i)[0][0]) + 1
            if rank <= 1:
                r1 += 1
            if rank <= 5:
                r5 += 1
            aps.append(1.0 / rank)
        return {
            "rank1_pct": round(100.0 * r1 / n, 2),
            "rank5_pct": round(100.0 * r5 / n, 2),
            "mAP_pct": round(100.0 * float(np.mean(aps)), 2),
        }

    m_ab = dir_metrics(emb_a, emb_b)
    m_ba = dir_metrics(emb_b, emb_a)
    return {
        "shared_gt_ids": len(shared_pids),
        "c1_to_c6": m_ab,
        "c6_to_c1": m_ba,
        "avg_rank1_pct": round(0.5 * (m_ab["rank1_pct"] + m_ba["rank1_pct"]), 2),
        "avg_rank5_pct": round(0.5 * (m_ab["rank5_pct"] + m_ba["rank5_pct"]), 2),
        "avg_mAP_pct": round(0.5 * (m_ab["mAP_pct"] + m_ba["mAP_pct"]), 2),
    }


# ---------------------------------------------------------------------------
# Multi-Camera Online Trackers (Shared TrackBank & Legacy Greedy Shared Bank)
# ---------------------------------------------------------------------------

def run_shared_trackbank(
    frames_det_a: list[dict[str, Any]],
    embs_a: list[torch.Tensor],
    shape_a: tuple[int, int],
    frames_det_b: list[dict[str, Any]],
    embs_b: list[torch.Tensor],
    shape_b: tuple[int, int],
    sim_threshold: float,
    cam_a_key: str,
    cam_b_key: str,
) -> dict[str, Any]:
    """Run one shared TrackBank across both cameras at every synchronized timestamp."""
    bank = TrackBank(
        sim_threshold=sim_threshold,
        iou_threshold=0.35,
        iou_min_sim=max(0.42, sim_threshold - 0.14),
        max_spatial_age=2,
        max_views=6,
        min_confirm_frames=1,
        max_tentative_age=2,
        allow_low_sim_view_update=False,
    )
    n_frames = len(frames_det_a)
    pred_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    pred_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    hits_a: list[list[tuple[tuple[int, int, int, int], str, float, bool]]] = []
    hits_b: list[list[tuple[tuple[int, int, int, int], str, float, bool]]] = []

    cum_ids: list[int] = []
    cum_xcam_ids: list[int] = []
    shared_now_series: list[int] = []
    seen_a_ids: set[int] = set()
    seen_b_ids: set[int] = set()
    all_seen_ids: set[int] = set()

    for fidx in range(n_frames):
        # Cam A
        ha = bank.assign(
            frames_det_a[fidx]["boxes"],
            embs_a[fidx],
            torch,
            source_key=cam_a_key,
            confs=frames_det_a[fidx]["confs"],
            frame_shape=shape_a,
        )
        # Cam B (immediately shares the same TrackBank!)
        hb = bank.assign(
            frames_det_b[fidx]["boxes"],
            embs_b[fidx],
            torch,
            source_key=cam_b_key,
            confs=frames_det_b[fidx]["confs"],
            frame_shape=shape_b,
        )
        hits_a.append(ha)
        hits_b.append(hb)

        cur_a: set[int] = set()
        for box, label, _sim, matched in ha:
            if matched and label.startswith("Person "):
                pid = int(label.split()[-1])
                pred_a[fidx].append((pid, box))
                cur_a.add(pid)
                seen_a_ids.add(pid)
                all_seen_ids.add(pid)

        cur_b: set[int] = set()
        for box, label, _sim, matched in hb:
            if matched and label.startswith("Person "):
                pid = int(label.split()[-1])
                pred_b[fidx].append((pid, box))
                cur_b.add(pid)
                seen_b_ids.add(pid)
                all_seen_ids.add(pid)

        cum_ids.append(len(all_seen_ids))
        cum_xcam_ids.append(len(seen_a_ids & seen_b_ids))
        shared_now_series.append(len(cur_a & cur_b))

    st = bank.stats()
    return {
        "pred_a": pred_a,
        "pred_b": pred_b,
        "hits_a": hits_a,
        "hits_b": hits_b,
        "cum_ids": cum_ids,
        "cum_xcam_ids": cum_xcam_ids,
        "shared_now": shared_now_series,
        "linked_cross_cam_ids": len(seen_a_ids & seen_b_ids),
        "reid_recoveries": st["reid_recoveries"],
        "consolidations": st["consolidations"],
    }


def run_legacy_greedy_shared(
    frames_det_a: list[dict[str, Any]],
    embs_a: list[torch.Tensor],
    frames_det_b: list[dict[str, Any]],
    embs_b: list[torch.Tensor],
    sim_threshold: float = 0.58,
) -> tuple[dict[int, list[tuple[int, tuple[int, int, int, int]]]], dict[int, list[tuple[int, tuple[int, int, int, int]]]], list[int]]:
    """Legacy single-prototype greedy cosine matcher shared across both cameras."""
    refs: list[torch.Tensor] = []
    pred_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    pred_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    cum_ids: list[int] = []

    def assign_cam(boxes: list[tuple[int, int, int, int]], embs: torch.Tensor) -> list[tuple[int, tuple[int, int, int, int]]]:
        used: set[int] = set()
        out: list[tuple[int, tuple[int, int, int, int]]] = []
        for box, emb in zip(boxes, embs):
            best_id, best_sim = -1, -1.0
            for idx, r in enumerate(refs):
                if idx in used:
                    continue
                s = float(emb @ r)
                if s > best_sim:
                    best_sim, best_id = s, idx
            if best_id >= 0 and best_sim >= sim_threshold:
                used.add(best_id)
                refs[best_id] = F.normalize(0.8 * refs[best_id] + 0.2 * emb, dim=0)
                out.append((best_id + 1, box))
            else:
                refs.append(emb.clone())
                nid = len(refs) - 1
                used.add(nid)
                out.append((nid + 1, box))
        return out

    for fidx in range(len(frames_det_a)):
        pred_a[fidx] = assign_cam(frames_det_a[fidx]["boxes"], embs_a[fidx])
        pred_b[fidx] = assign_cam(frames_det_b[fidx]["boxes"], embs_b[fidx])
        cum_ids.append(len(refs))
    return pred_a, pred_b, cum_ids


# ---------------------------------------------------------------------------
# Multi-Camera MOT + Cross-Camera Re-ID Metrics (MTMC-IDF1 & X-Cam Agreement)
# ---------------------------------------------------------------------------

def _match_frame_boxes(
    gts: list[tuple[int, tuple[int, int, int, int]]],
    preds: list[tuple[int, tuple[int, int, int, int]]],
    iou_th: float = 0.45,
) -> list[tuple[int, int]]:
    """Return optimal (gt_pid, pred_pid) pairs on a single camera frame."""
    if not gts or not preds:
        return []
    cost = np.full((len(gts), len(preds)), 1e6, dtype=np.float64)
    for i, (_, gb) in enumerate(gts):
        for j, (_, pb) in enumerate(preds):
            ov = box_iou(gb, pb)
            if ov >= iou_th:
                cost[i, j] = 1.0 - ov
    rows, cols = _lsa(cost)
    matched: list[tuple[int, int]] = []
    for r, c in zip(rows, cols):
        if cost[r, c] < 1e5:
            matched.append((gts[r][0], preds[c][0]))
    return matched


def _compute_idf1(
    gt_counts: Counter,
    pred_counts: Counter,
    pair_counts: Counter,
) -> tuple[float, float, float, dict[int, int]]:
    """Compute exact global optimal IDF1, IDP, IDR and pred->gt optimal map."""
    gt_ids = sorted(gt_counts)
    pred_ids = sorted(pred_counts)
    total_gt = sum(gt_counts.values())
    total_pred = sum(pred_counts.values())
    if not gt_ids or not pred_ids:
        return 0.0, 0.0, 0.0, {}
    g_idx = {g: i for i, g in enumerate(gt_ids)}
    p_idx = {p: j for j, p in enumerate(pred_ids)}
    cost = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    for (g, p), cnt in pair_counts.items():
        cost[g_idx[g], p_idx[p]] = -float(cnt)
    rows, cols = _lsa(cost)
    idtp = 0
    pred_to_gt: dict[int, int] = {}
    for r, c in zip(rows, cols):
        cnt = int(-cost[r, c])
        if cnt > 0:
            idtp += cnt
            pred_to_gt[pred_ids[c]] = gt_ids[r]
    idf1 = (2.0 * idtp / (total_gt + total_pred)) if (total_gt + total_pred) else 0.0
    idp = (idtp / total_pred) if total_pred else 0.0
    idr = (idtp / total_gt) if total_gt else 0.0
    return round(100.0 * idf1, 2), round(100.0 * idp, 2), round(100.0 * idr, 2), pred_to_gt


def evaluate_multicam_tracking(
    gt_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    gt_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    pred_a: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    pred_b: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    n_frames: int,
    iou_th: float = 0.45,
) -> dict[str, Any]:
    """Evaluate unified Multi-Camera IDF1, per-camera IDF1, and Cross-Camera ID Agreement."""
    gt_cnt_a, pred_cnt_a, pair_a = Counter(), Counter(), Counter()
    gt_cnt_b, pred_cnt_b, pair_b = Counter(), Counter(), Counter()
    gt_cnt_all, pred_cnt_all, pair_all = Counter(), Counter(), Counter()

    xcam_opportunities = 0
    xcam_same_id = 0
    xcam_rate_per_frame: list[float] = []
    gt_shared_per_frame: list[int] = []
    xcam_correct_gt_ids: set[int] = set()
    xcam_opportunity_gt_ids: set[int] = set()

    # Track per-frame matched pairs for visualization
    matched_a_by_frame: list[dict[int, int]] = []
    matched_b_by_frame: list[dict[int, int]] = []

    for fidx in range(n_frames):
        ga = gt_a.get(fidx, [])
        gb = gt_b.get(fidx, [])
        pa = pred_a.get(fidx, [])
        pb = pred_b.get(fidx, [])

        for g, _ in ga:
            gt_cnt_a[g] += 1
            gt_cnt_all[g] += 1
        for g, _ in gb:
            gt_cnt_b[g] += 1
            gt_cnt_all[g] += 1
        for p, _ in pa:
            pred_cnt_a[p] += 1
            pred_cnt_all[p] += 1
        for p, _ in pb:
            pred_cnt_b[p] += 1
            pred_cnt_all[p] += 1

        ma = _match_frame_boxes(ga, pa, iou_th)
        mb = _match_frame_boxes(gb, pb, iou_th)
        gt_to_pred_a = {g: p for g, p in ma}
        gt_to_pred_b = {g: p for g, p in mb}
        matched_a_by_frame.append({p: g for g, p in ma})
        matched_b_by_frame.append({p: g for g, p in mb})

        for g, p in ma:
            pair_a[(g, p)] += 1
            pair_all[(g, p)] += 1
        for g, p in mb:
            pair_b[(g, p)] += 1
            pair_all[(g, p)] += 1

        # Cross-camera agreement on this frame: GT people detected in BOTH Cam A and Cam B
        both_gt = set(gt_to_pred_a) & set(gt_to_pred_b)
        gt_shared_per_frame.append(len({g for g, _ in ga} & {g for g, _ in gb}))
        f_ok = 0
        for g in both_gt:
            xcam_opportunities += 1
            xcam_opportunity_gt_ids.add(g)
            if gt_to_pred_a[g] == gt_to_pred_b[g]:
                xcam_same_id += 1
                f_ok += 1
                xcam_correct_gt_ids.add(g)
        xcam_rate_per_frame.append(round(100.0 * f_ok / len(both_gt), 1) if both_gt else 0.0)

    mtmc_idf1, mtmc_idp, mtmc_idr, pred_to_gt_all = _compute_idf1(gt_cnt_all, pred_cnt_all, pair_all)
    idf1_a, _, _, _ = _compute_idf1(gt_cnt_a, pred_cnt_a, pair_a)
    idf1_b, _, _, _ = _compute_idf1(gt_cnt_b, pred_cnt_b, pair_b)

    xcam_agree_pct = round(100.0 * xcam_same_id / xcam_opportunities, 2) if xcam_opportunities else 0.0

    # Cross-camera purity of predicted IDs that appear in both cameras
    pred_seen_a = set(pred_cnt_a)
    pred_seen_b = set(pred_cnt_b)
    linked_preds = pred_seen_a & pred_seen_b
    linked_correct = 0
    for p in linked_preds:
        # Dominant GT in cam A vs dominant GT in cam B
        best_ga = max(((cnt, g) for (g, pp), cnt in pair_a.items() if pp == p), default=(0, -1))[1]
        best_gb = max(((cnt, g) for (g, pp), cnt in pair_b.items() if pp == p), default=(0, -2))[1]
        if best_ga >= 0 and best_ga == best_gb:
            linked_correct += 1
    link_precision_pct = round(100.0 * linked_correct / len(linked_preds), 2) if linked_preds else 0.0

    return {
        "mtmc_idf1_pct": mtmc_idf1,
        "mtmc_idp_pct": mtmc_idp,
        "mtmc_idr_pct": mtmc_idr,
        "cam_a_idf1_pct": idf1_a,
        "cam_b_idf1_pct": idf1_b,
        "xcam_agreement_pct": xcam_agree_pct,
        "xcam_same_id_frames": xcam_same_id,
        "xcam_opportunities": xcam_opportunities,
        "xcam_matched_gt_ids": len(xcam_correct_gt_ids),
        "xcam_total_detected_shared_gt_ids": len(xcam_opportunity_gt_ids),
        "linked_pred_ids": len(linked_preds),
        "linked_pred_correct": linked_correct,
        "link_precision_pct": link_precision_pct,
        "unique_pred_ids": len(pred_cnt_all),
        "unique_gt_ids": len(gt_cnt_all),
        "total_gt_boxes": sum(gt_cnt_all.values()),
        "total_pred_boxes": sum(pred_cnt_all.values()),
        "xcam_rate_per_frame": xcam_rate_per_frame,
        "gt_shared_per_frame": gt_shared_per_frame,
        "matched_a_by_frame": matched_a_by_frame,
        "matched_b_by_frame": matched_b_by_frame,
        "pred_to_gt_all": pred_to_gt_all,
    }


# ---------------------------------------------------------------------------
# Split-Screen Video Renderer (1280x448 H.264)
# ---------------------------------------------------------------------------

def render_split_screen_video(
    frames: list[dict[str, Any]],
    hits_a: list[list[tuple[tuple[int, int, int, int], str, float, bool]]],
    hits_b: list[list[tuple[tuple[int, int, int, int], str, float, bool]]],
    matched_a: list[dict[int, int]],
    matched_b: list[dict[int, int]],
    metrics: dict[str, Any],
    *,
    cam_a_label: str,
    cam_b_label: str,
    model_name: str,
    tau: float,
    out_mp4: Path,
    keyframe_jpg: Path,
    fps: float = 8.0,
) -> None:
    """Render synchronized side-by-side split-screen H.264 video (640x360 | 640x360 + bars)."""
    pw, ph = 640, 360
    top_h, bot_h = 44, 44
    cw, ch = pw * 2, top_h + ph + bot_h  # 1280 x 448

    raw_mp4 = out_mp4.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw, ch))

    n_frames = len(frames)
    best_kf, best_kf_score = None, (-1, -1)
    kf_min = int(n_frames * 0.15)

    for fidx in range(n_frames):
        im_a = cv2.imread(str(frames[fidx]["cam_a"]))
        im_b = cv2.imread(str(frames[fidx]["cam_b"]))
        ha, wa = im_a.shape[:2]
        hb, wb = im_b.shape[:2]
        pan_a = cv2.resize(im_a, (pw, ph), interpolation=cv2.INTER_AREA)
        pan_b = cv2.resize(im_b, (pw, ph), interpolation=cv2.INTER_AREA)

        # Find IDs active in BOTH cameras on this frame
        ids_a = {int(lbl.split()[-1]) for _, lbl, _, m in hits_a[fidx] if m and lbl.startswith("Person ")}
        ids_b = {int(lbl.split()[-1]) for _, lbl, _, m in hits_b[fidx] if m and lbl.startswith("Person ")}
        shared_now = sorted(ids_a & ids_b)
        shared_set = set(shared_now)

        def draw_panel(
            panel: np.ndarray,
            hits: list[tuple[tuple[int, int, int, int], str, float, bool]],
            src_w: int,
            src_h: int,
            cam_title: str,
            gt_map_self: dict[int, int],
            gt_map_other: dict[int, int],
        ) -> int:
            sx = pw / float(src_w)
            sy = ph / float(src_h)
            active = 0
            for (x1, y1, x2, y2), label, score, matched in hits:
                bx1, by1 = int(round(x1 * sx)), int(round(y1 * sy))
                bx2, by2 = int(round(x2 * sx)), int(round(y2 * sy))
                if not matched or not label.startswith("Person "):
                    cv2.rectangle(panel, (bx1, by1), (bx2, by2), (160, 160, 160), 1)
                    continue
                active += 1
                pid = int(label.split()[-1])
                color = PALETTE[pid % len(PALETTE)]
                is_shared = pid in shared_set
                thick = 3 if is_shared else 1
                cv2.rectangle(panel, (bx1, by1), (bx2, by2), color, thick)

                # Tag shows P<id>; add '+' if currently linked across BOTH cameras
                tag = f"P{pid}+" if is_shared else f"P{pid}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                ty = max(th + 6, by1 - 2)
                pad_r = 14 if is_shared else 6
                cv2.rectangle(panel, (bx1, ty - th - 4), (bx1 + tw + pad_r, ty + 2), color, -1)
                cv2.putText(panel, tag, (bx1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)

                # Small GT verification dot for cross-camera shared IDs (green = true GT match, red = mismatch)
                if is_shared and pid in gt_map_self and pid in gt_map_other:
                    ok_gt = gt_map_self[pid] == gt_map_other[pid]
                    dot_col = (40, 220, 40) if ok_gt else (40, 40, 230)
                    cv2.circle(panel, (bx1 + tw + 9, ty - th // 2 - 1), 3, dot_col, -1)

            # Corner camera badge
            cv2.rectangle(panel, (8, 8), (168, 32), (18, 22, 28), -1)
            cv2.putText(panel, f"{cam_title}  ({active} active)", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
            return active

        draw_panel(pan_a, hits_a[fidx], wa, ha, cam_a_label, matched_a[fidx], matched_b[fidx])
        draw_panel(pan_b, hits_b[fidx], wb, hb, cam_b_label, matched_b[fidx], matched_a[fidx])

        canvas = np.full((ch, cw, 3), (20, 24, 30), dtype=np.uint8)
        canvas[top_h : top_h + ph, 0:pw] = pan_a
        canvas[top_h : top_h + ph, pw:cw] = pan_b
        cv2.line(canvas, (pw, top_h), (pw, top_h + ph), (235, 238, 242), 2)

        # Top bar
        header_l = f"SeCap-{model_name.upper()} TrackBank | WILDTRACK Split-Screen ({cam_a_label} + {cam_b_label}) | tau={tau:.2f}"
        header_r = f"Frame {fidx + 1}/{n_frames}  (t={fidx * 0.5:.1f}s)"
        cv2.putText(canvas, header_l, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 250), 1, cv2.LINE_AA)
        (rw, _), _ = cv2.getTextSize(header_r, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(canvas, header_r, (cw - rw - 14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 195, 210), 1, cv2.LINE_AA)

        # Bottom bar (dynamically fit shared IDs so left and right texts never collide)
        bot_r = "Same color + P# = same ID across views (green dot = GT verified)"
        (brw, _), _ = cv2.getTextSize(bot_r, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        max_bot_l_w = cw - brw - 42
        bot_prefix = (
            f"MTMC IDF1: {metrics['mtmc_idf1_pct']:.1f}%  |  X-Cam Match: {metrics['xcam_agreement_pct']:.1f}%  |  "
            f"Shared now ({len(shared_now)}): "
        )
        if not shared_now:
            bot_l = bot_prefix + "none"
        else:
            bot_l = bot_prefix + f"P{shared_now[0]}"
            for k in range(len(shared_now), 0, -1):
                preview = ", ".join(f"P{p}" for p in shared_now[:k])
                if k < len(shared_now):
                    preview += f" (+{len(shared_now) - k})"
                cand_l = bot_prefix + preview
                (blw, _), _ = cv2.getTextSize(cand_l, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                if blw <= max_bot_l_w:
                    bot_l = cand_l
                    break
        cv2.putText(canvas, bot_l, (14, top_h + ph + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, bot_r, (cw - brw - 14, top_h + ph + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 190), 1, cv2.LINE_AA)

        writer.write(canvas)
        gt_ok_now = sum(
            1
            for p in shared_now
            if p in matched_a[fidx] and p in matched_b[fidx] and matched_a[fidx][p] == matched_b[fidx][p]
        )
        kf_score = (gt_ok_now, len(shared_now))
        if fidx >= kf_min and (best_kf is None or kf_score > best_kf_score):
            best_kf_score = kf_score
            best_kf = canvas.copy()

    writer.release()
    if best_kf is not None:
        cv2.imwrite(str(keyframe_jpg), best_kf, [cv2.IMWRITE_JPEG_QUALITY, 92])

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(raw_mp4),
                "-c:v", "libx264", "-preset", "fast", "-crf", "22",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_mp4),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            raw_mp4.unlink(missing_ok=True)
            return
        print(f"  [warn] ffmpeg failed: {proc.stderr[-300:]}", flush=True)
    raw_mp4.replace(out_mp4)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--cam-a", type=int, default=1, help="First camera index (1-indexed, default 1 = C1)")
    ap.add_argument("--cam-b", type=int, default=6, help="Second camera index (1-indexed, default 6 = C6)")
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--cargo-config", type=Path, required=True)
    ap.add_argument("--cargo-checkpoint", type=Path, required=True)
    ap.add_argument("--lagper-config", type=Path, required=True)
    ap.add_argument("--lagper-checkpoint", type=Path, required=True)
    ap.add_argument("--detector", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--min-box-px", type=int, default=26)
    ap.add_argument("--render-fps", type=float, default=8.0)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    info = discover_wildtrack(args.data_root, args.cam_a, args.cam_b, args.max_frames)
    frames = info["frames"]
    n_frames = len(frames)
    cam_a_lbl = f"C{args.cam_a}"
    cam_b_lbl = f"C{args.cam_b}"
    print(f"WILDTRACK {cam_a_lbl} + {cam_b_lbl}: {n_frames} synchronized frames, shapes {info['shape_a']} & {info['shape_b']}", flush=True)

    gt_a, gt_b = load_wildtrack_gt(frames, args.cam_a - 1, args.cam_b - 1, info["shape_a"], info["shape_b"])
    gt_ids_a = {pid for lst in gt_a.values() for pid, _ in lst}
    gt_ids_b = {pid for lst in gt_b.values() for pid, _ in lst}
    gt_ids_shared = gt_ids_a & gt_ids_b
    print(f"GT IDs: {cam_a_lbl}={len(gt_ids_a)}, {cam_b_lbl}={len(gt_ids_b)}, shared={len(gt_ids_shared)}, union={len(gt_ids_a | gt_ids_b)}", flush=True)

    # Detect + independent ByteTrack on both cameras
    det_a, bt_a = detect_camera_sequence([f["cam_a"] for f in frames], cam_a_lbl, args.detector, args.imgsz, args.conf, args.min_box_px)
    det_b, bt_b = detect_camera_sequence([f["cam_b"] for f in frames], cam_b_lbl, args.detector, args.imgsz, args.conf, args.min_box_px)

    # Offset ByteTrack IDs on Cam B so independent single-cam IDs never accidentally collide
    bt_b_disjoint: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {
        f: [(tid + 100000, box) for tid, box in items] for f, items in bt_b.items()
    }
    bt_eval = evaluate_multicam_tracking(gt_a, gt_b, bt_a, bt_b_disjoint, n_frames)
    # Cumulative unique IDs for ByteTrack across both cameras
    bt_seen: set[int] = set()
    bt_cum_ids: list[int] = []
    for fidx in range(n_frames):
        for tid, _ in bt_a.get(fidx, []):
            bt_seen.add(tid)
        for tid, _ in bt_b_disjoint.get(fidx, []):
            bt_seen.add(tid)
        bt_cum_ids.append(len(bt_seen))

    # Ground-truth cumulative unique IDs (union across both cameras)
    gt_seen: set[int] = set()
    gt_cum_ids: list[int] = []
    for fidx in range(n_frames):
        for pid, _ in gt_a.get(fidx, []):
            gt_seen.add(pid)
        for pid, _ in gt_b.get(fidx, []):
            gt_seen.add(pid)
        gt_cum_ids.append(len(gt_seen))

    print(
        f"Baseline Raw ByteTrack (independent): MTMC IDF1={bt_eval['mtmc_idf1_pct']:.1f}% "
        f"(C{args.cam_a}={bt_eval['cam_a_idf1_pct']:.1f}%, C{args.cam_b}={bt_eval['cam_b_idf1_pct']:.1f}%), "
        f"X-Cam Agree={bt_eval['xcam_agreement_pct']:.1f}%, IDs={bt_eval['unique_pred_ids']}",
        flush=True,
    )

    def strip_heavy(ev: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ev.items() if k not in ("xcam_rate_per_frame", "gt_shared_per_frame", "matched_a_by_frame", "matched_b_by_frame", "pred_to_gt_all")}

    report: dict[str, Any] = {
        "kind": "multicam-trackbank",
        "dataset": f"ETH WILDTRACK ({cam_a_lbl} + {cam_b_lbl})",
        "cam_a": cam_a_lbl,
        "cam_b": cam_b_lbl,
        "meta": {
            "frames": n_frames,
            "source_fps": 2.0,
            "render_fps": args.render_fps,
            "detector": args.detector,
            "gt_ids_cam_a": len(gt_ids_a),
            "gt_ids_cam_b": len(gt_ids_b),
            "gt_ids_shared": len(gt_ids_shared),
            "gt_ids_union": len(gt_ids_a | gt_ids_b),
        },
        "bytetrack_independent": {
            **strip_heavy(bt_eval),
            "cum_ids": bt_cum_ids,
        },
        "gt_cum_ids": gt_cum_ids,
        "seconds": [round(i / args.render_fps, 2) for i in range(n_frames)],
        "models": {},
    }

    model_specs = [
        ("lagper", args.lagper_config, args.lagper_checkpoint),
        ("cargo", args.cargo_config, args.cargo_checkpoint),
    ]

    for model_name, cfg_path, ckpt_path in model_specs:
        print(f"\n=== Model: {model_name.upper()} ===", flush=True)
        model, cfg = load_secap_model(cfg_path, ckpt_path)
        size_hw = (int(cfg.INPUT.SIZE_TEST[0]), int(cfg.INPUT.SIZE_TEST[1]))

        t_m = time.time()
        gt_retrieval = evaluate_gt_cross_camera_retrieval(frames, gt_a, gt_b, model, size_hw)
        print(
            f"  [GT retrieval {model_name}] {gt_retrieval['shared_gt_ids']} shared IDs: "
            f"avg R1={gt_retrieval['avg_rank1_pct']:.1f}%, R5={gt_retrieval['avg_rank5_pct']:.1f}%, mAP={gt_retrieval['avg_mAP_pct']:.1f}%",
            flush=True,
        )

        embs_a = extract_sequence_embeddings([f["cam_a"] for f in frames], det_a, model, size_hw, cam_a_lbl)
        embs_b = extract_sequence_embeddings([f["cam_b"] for f in frames], det_b, model, size_hw, cam_b_lbl)
        embed_s = round(time.time() - t_m, 1)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Legacy greedy shared bank baseline
        old_a, old_b, old_cum = run_legacy_greedy_shared(det_a, embs_a, det_b, embs_b, sim_threshold=0.58)
        old_eval = evaluate_multicam_tracking(gt_a, gt_b, old_a, old_b, n_frames)
        print(
            f"  [legacy greedy {model_name}] MTMC IDF1={old_eval['mtmc_idf1_pct']:.1f}%, "
            f"X-Cam Agree={old_eval['xcam_agreement_pct']:.1f}%, Link Prec={old_eval['link_precision_pct']:.1f}%, "
            f"IDs={old_eval['unique_pred_ids']}",
            flush=True,
        )

        # Shared TrackBank sweep over tau
        sweep_rows: list[dict[str, Any]] = []
        best_tau = TAU_SWEEP[0]
        best_score = -1.0
        best_run: dict[str, Any] | None = None
        best_eval: dict[str, Any] | None = None

        for tau in TAU_SWEEP:
            run = run_shared_trackbank(det_a, embs_a, info["shape_a"], det_b, embs_b, info["shape_b"], tau, cam_a_lbl, cam_b_lbl)
            ev = evaluate_multicam_tracking(gt_a, gt_b, run["pred_a"], run["pred_b"], n_frames)
            row = {
                "tau": tau,
                **strip_heavy(ev),
                "reid_recoveries": run["reid_recoveries"],
                "consolidations": run["consolidations"],
            }
            sweep_rows.append(row)
            print(
                f"  [TrackBank {model_name} tau={tau:.2f}] MTMC IDF1={ev['mtmc_idf1_pct']:.1f}% "
                f"(C1={ev['cam_a_idf1_pct']:.1f}%, C6={ev['cam_b_idf1_pct']:.1f}%), "
                f"X-Cam Agree={ev['xcam_agreement_pct']:.1f}%, Link Prec={ev['link_precision_pct']:.1f}%, "
                f"IDs={ev['unique_pred_ids']}/{ev['unique_gt_ids']} GT",
                flush=True,
            )
            if ev["mtmc_idf1_pct"] > best_score:
                best_score = ev["mtmc_idf1_pct"]
                best_tau = tau
                best_run = run
                best_eval = ev

        assert best_run is not None and best_eval is not None

        # Render split-screen MP4 at best tau
        vid_name = f"wildtrack_{cam_a_lbl.lower()}_{cam_b_lbl.lower()}_{model_name}.mp4"
        kf_name = f"wildtrack_{cam_a_lbl.lower()}_{cam_b_lbl.lower()}_{model_name}_keyframe.jpg"
        t_r = time.time()
        render_split_screen_video(
            frames,
            best_run["hits_a"],
            best_run["hits_b"],
            best_eval["matched_a_by_frame"],
            best_eval["matched_b_by_frame"],
            best_eval,
            cam_a_label=cam_a_lbl,
            cam_b_label=cam_b_lbl,
            model_name=model_name,
            tau=best_tau,
            out_mp4=args.output_dir / vid_name,
            keyframe_jpg=args.output_dir / kf_name,
            fps=args.render_fps,
        )
        render_s = round(time.time() - t_r, 1)
        print(f"  [render {model_name}] {vid_name} in {render_s}s", flush=True)

        report["models"][model_name] = {
            "selected_threshold": best_tau,
            "video_file": vid_name,
            "keyframe_file": kf_name,
            "embed_seconds": embed_s,
            "render_seconds": render_s,
            "gt_cross_camera_retrieval": gt_retrieval,
            "trackbank_best": {
                **strip_heavy(best_eval),
                "reid_recoveries": best_run["reid_recoveries"],
                "consolidations": best_run["consolidations"],
            },
            "legacy_greedy_shared": {
                **strip_heavy(old_eval),
                "cum_ids": old_cum,
            },
            "threshold_sweep": sweep_rows,
            "timeline": {
                "trackbank_cum_ids": best_run["cum_ids"],
                "trackbank_cum_xcam_ids": best_run["cum_xcam_ids"],
                "shared_now": best_run["shared_now"],
                "gt_shared_now": best_eval["gt_shared_per_frame"],
                "xcam_agreement_frame": best_eval["xcam_rate_per_frame"],
                "legacy_cum_ids": old_cum,
            },
        }

    report["total_seconds"] = round(time.time() - t_all, 1)
    out_json = args.output_dir / "multicam_trackbank_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nDONE in {report['total_seconds']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
