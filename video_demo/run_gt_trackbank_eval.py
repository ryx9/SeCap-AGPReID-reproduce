#!/usr/bin/env python3
"""Evaluate and annotate ground-truth videos using the upgraded SeCap TrackBank Re-ID tracker.

Runs on Kaggle GPU across:
  1. Oxford Town Centre CCTV (`TownCentreXVID.mp4` + `TownCentre-groundtruth.top`)
  2. VisDrone2019-MOT-Val Aerial (`visdrone_human.mp4` + VisDrone MOT `annotations/*.txt`)

For each ground-truth video and each SeCap checkpoint (CARGO and LAGPeR):
  - Runs YOLO person detection and batched GPU SeCap embedding extraction.
  - Compares three online trackers on the exact same video and ground truth:
      (a) Raw ByteTrack (detector tracker, no Re-ID)
      (b) Old Greedy Re-ID (legacy single-prototype greedy cosine matcher)
      (c) New TrackBank Re-ID (demo.app.TrackBank: Hungarian + motion + multi-view memory
          + tentative multi-frame consensus + cannot-link + online consolidation)
  - Sweeps TrackBank `sim_threshold` across [0.38, 0.45, 0.52, 0.58, 0.65, 0.72].
  - Computes full MOT + Re-ID GT metrics (Precision, Recall, F1, MOTA, IDF1, IDP, IDR,
    IDSW, Unique IDs, Tracks/GT, Track Purity, ARI, NMI, Re-ID Recoveries, Consolidations).
  - Renders 720p H.264 annotated MP4 videos + keyframes + JSON report with timeline curves.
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

from demo.app import TrackBank, box_iou, linear_sum_assignment_min, suppress_duplicate_detections

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except ImportError:
    _scipy_lsa = None

try:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
except ImportError:
    adjusted_rand_score = None
    normalized_mutual_info_score = None


def _lsa(cost: np.ndarray) -> tuple[list[int], list[int]]:
    if _scipy_lsa is not None:
        r, c = _scipy_lsa(cost)
        return r.tolist(), c.tolist()
    pairs = linear_sum_assignment_min(cost.tolist())
    return [p[0] for p in pairs], [p[1] for p in pairs]


# ---------------------------------------------------------------------------
# SeCap Model Loading & Batched GPU Embedding Extraction
# ---------------------------------------------------------------------------

def load_secap_model(config_path: Path, checkpoint_path: Path):
    from fastreid.config import get_cfg
    from fastreid.modeling import build_model
    from fastreid.utils.checkpoint import Checkpointer

    cfg = get_cfg()
    cfg.merge_from_file(str(config_path))
    cfg.defrost()
    cfg.MODEL.BACKBONE.PRETRAIN = False
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.freeze()

    model = build_model(cfg).eval()
    Checkpointer(model).load(str(checkpoint_path))
    return model, cfg


@torch.inference_mode()
def embed_crops_batch(
    model: torch.nn.Module,
    crops_bgr: list[np.ndarray],
    size_hw: tuple[int, int],
    batch_size: int = 64,
) -> torch.Tensor:
    if not crops_bgr:
        return torch.empty((0, 0), dtype=torch.float32)
    device = next(model.parameters()).device
    target_wh = (int(size_hw[1]), int(size_hw[0]))
    chunks: list[torch.Tensor] = []
    for start in range(0, len(crops_bgr), batch_size):
        sub = crops_bgr[start : start + batch_size]
        tensors = []
        for crop in sub:
            resized = cv2.resize(crop, target_wh, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensors.append(rgb.astype(np.float32).transpose(2, 0, 1))
        batch = torch.from_numpy(np.stack(tensors)).to(device, non_blocking=True)
        out = F.normalize(model({"images": batch}).float(), dim=1).cpu()
        chunks.append(out)
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Ground-Truth Loaders
# ---------------------------------------------------------------------------

def load_towncentre_gt(
    gt_path: Path,
    frame_w: int,
    frame_h: int,
    max_frame: int | None = None,
) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for raw_line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 12:
            continue
        try:
            vals = [float(x) for x in parts[:12]]
        except ValueError:
            continue
        pid = int(vals[0])
        frame_idx = int(vals[1])
        body_valid = int(vals[3])
        if max_frame is not None and frame_idx >= max_frame:
            continue
        if body_valid == 0:
            continue
        x1 = int(np.clip(round(vals[8]), 0, frame_w - 1))
        y1 = int(np.clip(round(vals[9]), 0, frame_h - 1))
        x2 = int(np.clip(round(vals[10]), 0, frame_w - 1))
        y2 = int(np.clip(round(vals[11]), 0, frame_h - 1))
        if (x2 - x1) < 4 or (y2 - y1) < 8:
            continue
        gt_by_frame[frame_idx].append((pid, (x1, y1, x2, y2)))
    return gt_by_frame


def load_visdrone_gt(
    gt_path: Path,
    frame_w: int,
    frame_h: int,
    max_frame: int | None = None,
) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for raw_line in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 8:
            continue
        try:
            f, tid, x, y, w, h, score, cls = [int(float(v)) for v in parts[:8]]
        except ValueError:
            continue
        # VisDrone classes 1=pedestrian, 2=people; frame is 1-indexed
        if cls not in (1, 2) or score == 0:
            continue
        fidx = f - 1
        if max_frame is not None and fidx >= max_frame:
            continue
        x1 = int(np.clip(x, 0, frame_w - 1))
        y1 = int(np.clip(y, 0, frame_h - 1))
        x2 = int(np.clip(x + w, 0, frame_w - 1))
        y2 = int(np.clip(y + h, 0, frame_h - 1))
        if (x2 - x1) < 3 or (y2 - y1) < 5:
            continue
        gt_by_frame[fidx].append((tid, (x1, y1, x2, y2)))
    return gt_by_frame


# ---------------------------------------------------------------------------
# Detection + ByteTrack Baseline + Streamed Embedding Extraction
# ---------------------------------------------------------------------------

def detect_and_bytetrack(
    video_path: Path,
    detector_weights: str,
    person_classes: list[int],
    imgsz: int,
    conf: float,
    min_box_px: int,
    max_frames: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[int, list[tuple[int, tuple[int, int, int, int]]]]]:
    """Run YOLO detection (for Re-ID trackers) and YOLO+ByteTrack (baseline)."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    limit = min(total_src, max_frames) if max_frames is not None and total_src > 0 else max_frames

    # Pass A: Pure YOLO detections + pre-embedding dedup (identical to demo/app.py)
    t0 = time.time()
    det_model = YOLO(detector_weights)
    cap = cv2.VideoCapture(str(video_path))
    frames_det: list[dict[str, Any]] = []
    fidx = 0
    total_crops = 0
    while True:
        if limit is not None and fidx >= limit:
            break
        ok, frame = cap.read()
        if not ok:
            break
        res = det_model(frame, classes=person_classes, imgsz=imgsz, conf=conf, verbose=False)[0]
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
        fidx += 1
        if fidx % 150 == 0:
            print(f"  [detect] {video_path.name}: {fidx} frames, {total_crops} crops ({time.time() - t0:.1f}s)", flush=True)
    cap.release()
    det_elapsed = time.time() - t0
    print(f"  [detect] DONE {video_path.name}: {fidx} frames, {total_crops} crops in {det_elapsed:.1f}s", flush=True)

    # Pass B: Raw ByteTrack baseline (fresh YOLO instance so tracker state is clean)
    t1 = time.time()
    bt_model = YOLO(detector_weights)
    cap = cv2.VideoCapture(str(video_path))
    bt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    bt_fidx = 0
    while bt_fidx < fidx:
        ok, frame = cap.read()
        if not ok:
            break
        res = bt_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=person_classes,
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )[0]
        if res.boxes is not None and res.boxes.id is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            ids = res.boxes.id.cpu().numpy().astype(int)
            for b, tid in zip(xyxy, ids):
                x1 = max(0, min(w - 1, int(b[0])))
                y1 = max(0, min(h - 1, int(b[1])))
                x2 = max(0, min(w, int(b[2])))
                y2 = max(0, min(h, int(b[3])))
                if (x2 - x1) < min_box_px or (y2 - y1) < min_box_px:
                    continue
                bt_by_frame[bt_fidx].append((int(tid), (x1, y1, x2, y2)))
        bt_fidx += 1
    cap.release()
    print(f"  [bytetrack] DONE {video_path.name}: {bt_fidx} frames in {time.time() - t1:.1f}s", flush=True)

    del det_model, bt_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    meta = {
        "video_name": video_path.name,
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "frames": fidx,
        "duration_s": round(fidx / max(fps, 1e-3), 2),
        "total_crops": total_crops,
        "detector": Path(detector_weights).name,
        "imgsz": imgsz,
        "conf": conf,
        "min_box_px": min_box_px,
        "detect_seconds": round(det_elapsed, 2),
    }
    return meta, frames_det, bt_by_frame


def extract_video_embeddings(
    video_path: Path,
    frames_det: list[dict[str, Any]],
    model_name: str,
    config_path: Path,
    checkpoint_path: Path,
    batch_size: int = 64,
) -> tuple[list[torch.Tensor | None], float]:
    t0 = time.time()
    model, cfg = load_secap_model(config_path, checkpoint_path)
    size_hw = tuple(cfg.INPUT.SIZE_TEST)

    cap = cv2.VideoCapture(str(video_path))
    per_frame_embs: list[torch.Tensor | None] = []
    buf_crops: list[np.ndarray] = []
    buf_counts: list[int] = []

    def flush() -> None:
        if not buf_counts:
            return
        feats = embed_crops_batch(model, buf_crops, size_hw, batch_size=batch_size) if buf_crops else None
        off = 0
        for cnt in buf_counts:
            if cnt > 0 and feats is not None:
                per_frame_embs.append(feats[off : off + cnt])
                off += cnt
            else:
                per_frame_embs.append(None)
        buf_crops.clear()
        buf_counts.clear()

    total_crops = 0
    for item in frames_det:
        ok, frame = cap.read()
        if not ok:
            buf_counts.append(0)
            continue
        cnt = 0
        for (x1, y1, x2, y2) in item["boxes"]:
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                buf_crops.append(crop)
                cnt += 1
        buf_counts.append(cnt)
        total_crops += cnt
        if len(buf_crops) >= batch_size * 2:
            flush()
    flush()
    cap.release()

    elapsed = time.time() - t0
    print(
        f"  [embed] {video_path.name} / {model_name}: {len(frames_det)} frames, "
        f"{total_crops} crops in {elapsed:.1f}s ({total_crops / max(elapsed, 1e-3):.1f} crops/s)",
        flush=True,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return per_frame_embs, round(elapsed, 2)


# ---------------------------------------------------------------------------
# Trackers: Old Greedy Re-ID Baseline & New TrackBank Re-ID
# ---------------------------------------------------------------------------

def run_old_greedy_reid(
    frames_det: list[dict[str, Any]],
    per_frame_embs: list[torch.Tensor | None],
    sim_threshold: float = 0.58,
) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    """Legacy naive single-prototype greedy cosine tracker (before our fix)."""
    refs: list[torch.Tensor] = []
    pred_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for item, embs in zip(frames_det, per_frame_embs):
        fidx = item["frame"]
        boxes = item["boxes"]
        if embs is None or not boxes:
            continue
        used: set[int] = set()
        for box, emb in zip(boxes, embs):
            best_j = -1
            best_sim = -1.0
            for j, ref in enumerate(refs):
                if j in used:
                    continue
                s = float(ref @ emb)
                if s > best_sim:
                    best_sim = s
                    best_j = j
            if best_j >= 0 and best_sim >= sim_threshold:
                refs[best_j] = F.normalize(0.85 * refs[best_j] + 0.15 * emb, dim=0)
                used.add(best_j)
                pid = best_j + 1
            else:
                refs.append(emb.clone())
                pid = len(refs)
                used.add(pid - 1)
            pred_by_frame[fidx].append((pid, box))
    return pred_by_frame


def run_trackbank_reid(
    frames_det: list[dict[str, Any]],
    per_frame_embs: list[torch.Tensor | None],
    frame_shape: tuple[int, int],
    sim_threshold: float,
    source_key: str,
) -> dict[str, Any]:
    """Run our production demo.app.TrackBank tracker and capture full telemetry."""
    bank = TrackBank(sim_threshold=sim_threshold)
    pred_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    hits_by_frame: list[list[tuple[tuple[int, int, int, int], str, float, bool]]] = []
    cum_ids_per_frame: list[int] = []
    cum_recov_per_frame: list[int] = []

    sim_sum = 0.0
    sim_cnt = 0
    tentative_filtered = 0

    for item, embs in zip(frames_det, per_frame_embs):
        fidx = item["frame"]
        boxes = item["boxes"]
        confs = item["confs"]
        if embs is not None and boxes:
            hits = bank.assign(
                boxes,
                embs,
                torch,
                source_key=source_key,
                confs=confs,
                frame_shape=frame_shape,
            )
        else:
            hits = bank.assign([], None, torch, source_key=source_key, confs=[], frame_shape=frame_shape)

        hits_by_frame.append(hits)
        for box, lbl, score, matched in hits:
            if matched and lbl.startswith("Person "):
                pid = int(lbl.split()[-1])
                pred_by_frame[fidx].append((pid, box))
                sim_sum += float(score)
                sim_cnt += 1
            else:
                tentative_filtered += 1

        st = bank.stats()
        cum_ids_per_frame.append(st["unique_identities"])
        cum_recov_per_frame.append(st["reid_recoveries"])

    stats = bank.stats()
    return {
        "pred_by_frame": pred_by_frame,
        "hits_by_frame": hits_by_frame,
        "cum_ids_per_frame": cum_ids_per_frame,
        "cum_recov_per_frame": cum_recov_per_frame,
        "unique_identities": stats["unique_identities"],
        "reid_recoveries": stats["reid_recoveries"],
        "consolidations": stats["consolidations"],
        "mean_similarity": round(sim_sum / sim_cnt, 4) if sim_cnt else 0.0,
        "tentative_filtered": tentative_filtered,
    }


# ---------------------------------------------------------------------------
# Rigorous MOT + Re-ID Ground-Truth Evaluation
# ---------------------------------------------------------------------------

def evaluate_predictions_against_gt(
    pred_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    n_frames: int,
    iou_thresh: float = 0.5,
) -> tuple[dict[str, Any], dict[int, dict[tuple[int, int, int, int], bool]]]:
    """Compute exact Detection P/R/F1, MOTA, IDF1/IDP/IDR, IDSW, Tracks/GT, Purity, ARI, NMI."""
    tp = fp = fn = idsw = 0
    last_pred_for_gt: dict[int, int] = {}
    cooccur: Counter[tuple[int, int]] = Counter()
    gt_counts: Counter[int] = Counter()
    pred_counts: Counter[int] = Counter()
    gt_to_pred_set: dict[int, set[int]] = defaultdict(set)
    pred_to_gt_counter: dict[int, Counter[int]] = defaultdict(Counter)
    matched_gt_labels: list[int] = []
    matched_pred_labels: list[int] = []

    frame_matches: dict[int, list[tuple[int, int, tuple[int, int, int, int]]]] = defaultdict(list)

    for fidx in range(n_frames):
        gts = gt_by_frame.get(fidx, [])
        preds = pred_by_frame.get(fidx, [])
        for gid, _ in gts:
            gt_counts[gid] += 1
        for pid, _ in preds:
            pred_counts[pid] += 1

        if not gts:
            fp += len(preds)
            continue
        if not preds:
            fn += len(gts)
            continue

        cost = np.full((len(gts), len(preds)), 10.0, dtype=np.float64)
        ious = np.zeros((len(gts), len(preds)), dtype=np.float64)
        for i, (_, gbox) in enumerate(gts):
            for j, (_, pbox) in enumerate(preds):
                v = box_iou(gbox, pbox)
                ious[i, j] = v
                if v >= iou_thresh:
                    cost[i, j] = 1.0 - v

        rows, cols = _lsa(cost)
        matched_g: set[int] = set()
        matched_p: set[int] = set()
        for r, c in zip(rows, cols):
            if ious[r, c] >= iou_thresh:
                matched_g.add(r)
                matched_p.add(c)
                gid = gts[r][0]
                pid, pbox = preds[c]
                tp += 1
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    idsw += 1
                last_pred_for_gt[gid] = pid
                cooccur[(gid, pid)] += 1
                gt_to_pred_set[gid].add(pid)
                pred_to_gt_counter[pid][gid] += 1
                matched_gt_labels.append(gid)
                matched_pred_labels.append(pid)
                frame_matches[fidx].append((gid, pid, pbox))

        fp += len(preds) - len(matched_p)
        fn += len(gts) - len(matched_g)

    total_gt = sum(gt_counts.values())
    total_pred = sum(pred_counts.values())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else 0.0

    # Global optimal 1-to-1 bipartite matching for IDF1 / IDP / IDR
    unique_gts = sorted(gt_counts.keys())
    unique_preds = sorted(pred_counts.keys())
    gt_idx = {g: i for i, g in enumerate(unique_gts)}
    pred_idx = {p: j for j, p in enumerate(unique_preds)}

    gt_to_opt_pred: dict[int, int] = {}
    idtp = 0
    if unique_gts and unique_preds:
        weight = np.zeros((len(unique_gts), len(unique_preds)), dtype=np.float64)
        for (g, p), cnt in cooccur.items():
            weight[gt_idx[g], pred_idx[p]] = cnt
        rows, cols = _lsa(-weight)
        for r, c in zip(rows, cols):
            w_val = int(weight[r, c])
            if w_val > 0:
                idtp += w_val
                gt_to_opt_pred[unique_gts[r]] = unique_preds[c]

    idfp = total_pred - idtp
    idfn = total_gt - idtp
    idp = idtp / (idtp + idfp) if (idtp + idfp) else 0.0
    idr = idtp / (idtp + idfn) if (idtp + idfn) else 0.0
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0

    purity_vals = [
        cnt.most_common(1)[0][1] / sum(cnt.values())
        for cnt in pred_to_gt_counter.values()
        if cnt
    ]
    frag_vals = [len(s) for s in gt_to_pred_set.values()]
    ari = float(adjusted_rand_score(matched_gt_labels, matched_pred_labels)) if (matched_gt_labels and adjusted_rand_score) else 0.0
    nmi = float(normalized_mutual_info_score(matched_gt_labels, matched_pred_labels)) if (matched_gt_labels and normalized_mutual_info_score) else 0.0

    # Track purity histogram bins
    purity_bins = {
        "100%": sum(1 for v in purity_vals if v >= 0.9999),
        "90-99%": sum(1 for v in purity_vals if 0.90 <= v < 0.9999),
        "75-89%": sum(1 for v in purity_vals if 0.75 <= v < 0.90),
        "<75%": sum(1 for v in purity_vals if v < 0.75),
    }

    # Per-frame box GT consistency lookup for annotation
    box_consistent: dict[int, dict[tuple[int, int, int, int], bool]] = defaultdict(dict)
    for fidx, triples in frame_matches.items():
        for gid, pid, pbox in triples:
            box_consistent[fidx][pbox] = bool(gt_to_opt_pred.get(gid) == pid)

    metrics = {
        "iou_threshold": iou_thresh,
        "total_gt_boxes": int(total_gt),
        "total_pred_boxes": int(total_pred),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision_pct": round(100.0 * precision, 2),
        "recall_pct": round(100.0 * recall, 2),
        "f1_pct": round(100.0 * f1, 2),
        "mota_pct": round(100.0 * mota, 2),
        "idf1_pct": round(100.0 * idf1, 2),
        "idp_pct": round(100.0 * idp, 2),
        "idr_pct": round(100.0 * idr, 2),
        "idsw": int(idsw),
        "unique_gt_ids": len(unique_gts),
        "unique_pred_ids": len(unique_preds),
        "matched_gt_ids": len(gt_to_pred_set),
        "tracks_per_gt": round(len(unique_preds) / max(len(unique_gts), 1), 3),
        "mean_gt_fragmentation": round(float(np.mean(frag_vals)), 3) if frag_vals else 0.0,
        "mean_purity_pct": round(100.0 * float(np.mean(purity_vals)), 2) if purity_vals else 0.0,
        "median_purity_pct": round(100.0 * float(np.median(purity_vals)), 2) if purity_vals else 0.0,
        "ari_pct": round(100.0 * ari, 2),
        "nmi_pct": round(100.0 * nmi, 2),
        "purity_bins": purity_bins,
    }
    return metrics, box_consistent


def cumulative_ids_series(
    by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    n_frames: int,
) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for fidx in range(n_frames):
        for pid, _ in by_frame.get(fidx, []):
            seen.add(pid)
        out.append(len(seen))
    return out


# ---------------------------------------------------------------------------
# Annotated Video Renderer (720p H.264)
# ---------------------------------------------------------------------------

def render_annotated_video(
    video_path: Path,
    hits_by_frame: list[list[tuple[tuple[int, int, int, int], str, float, bool]]],
    box_consistent: dict[int, dict[tuple[int, int, int, int], bool]],
    gt_cum_ids: list[int],
    cum_ids: list[int],
    cum_recov: list[int],
    *,
    dataset_label: str,
    model_name: str,
    sim_threshold: float,
    metrics: dict[str, Any],
    out_mp4: Path,
    keyframe_jpg: Path,
    max_width: int = 1280,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, max_width / max(src_w, 1))
    out_w = int(round(src_w * scale)) // 2 * 2
    out_h = int(round(src_h * scale)) // 2 * 2

    raw_mp4 = out_mp4.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    n_frames = len(hits_by_frame)
    best_kf_score = -1
    target_kf_min = int(n_frames * 0.25)

    for fidx in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if scale < 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        hits = hits_by_frame[fidx]
        f_cons = box_consistent.get(fidx, {})
        n_confirmed = 0

        for (x1, y1, x2, y2), label, score, matched in hits:
            sx1, sy1 = int(round(x1 * scale)), int(round(y1 * scale))
            sx2, sy2 = int(round(x2 * scale)), int(round(y2 * scale))
            if not matched:
                color = (90, 178, 255)  # Amber = tentative buffer
                caption = f"Tentative | {score:.2f}"
                thick = 1
            else:
                n_confirmed += 1
                is_gt_ok = f_cons.get((x1, y1, x2, y2), False)
                if is_gt_ok:
                    color = (100, 255, 160)  # Green = GT-consistent identity
                else:
                    color = (60, 210, 255)  # Gold = ID diff / unmatched FP
                pid_short = label.replace("Person ", "P")
                caption = f"{pid_short} | {score:.2f}"
                thick = 2

            cv2.rectangle(frame, (sx1, sy1), (sx2, sy2), color, thick)
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            ty = max(th + 6, sy1 - 3)
            cv2.rectangle(frame, (sx1, ty - th - 5), (sx1 + tw + 8, ty + 2), (10, 18, 16), -1)
            cv2.putText(frame, caption, (sx1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

        # Crisp translucent HUD
        hud_w = min(out_w - 16, 760)
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + hud_w, 72), (8, 15, 22), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
        cv2.rectangle(frame, (8, 8), (8 + hud_w, 72), (56, 189, 248), 1)

        line1 = (
            f"SeCap-{model_name.upper()} TrackBank | {dataset_label} | "
            f"Frame {fidx + 1}/{n_frames} | Active {n_confirmed} | "
            f"IDs {cum_ids[fidx]} (GT {gt_cum_ids[fidx]}) | Recov {cum_recov[fidx]}"
        )
        line2 = (
            f"tau={sim_threshold:.2f} | IDF1 {metrics['idf1_pct']:.1f}% | "
            f"MOTA {metrics['mota_pct']:.1f}% | Tracks/GT {metrics['tracks_per_gt']:.2f} | "
            f"green=GT-consistent, gold=ID-diff/FP, amber=tentative"
        )
        cv2.putText(frame, line1, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 246, 252), 1, cv2.LINE_AA)
        cv2.putText(frame, line2, (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (168, 198, 220), 1, cv2.LINE_AA)

        writer.write(frame)

        # Save a busy, representative mid-clip keyframe
        if fidx >= target_kf_min and n_confirmed > best_kf_score:
            best_kf_score = n_confirmed
            cv2.imwrite(str(keyframe_jpg), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

    cap.release()
    writer.release()

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and raw_mp4.is_file():
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and out_mp4.is_file():
            raw_mp4.unlink(missing_ok=True)
        else:
            print(f"  [warn] ffmpeg failed ({proc.returncode}): {proc.stderr[-300:]}", flush=True)
            raw_mp4.replace(out_mp4)
    else:
        raw_mp4.replace(out_mp4)


# ---------------------------------------------------------------------------
# Full Benchmark Orchestrator (One Dataset)
# ---------------------------------------------------------------------------

def evaluate_dataset(
    *,
    dataset_id: str,
    dataset_label: str,
    video_path: Path,
    gt_loader: str,
    gt_path: Path,
    detector_weights: str,
    person_classes: list[int],
    imgsz: int,
    conf: float,
    min_box_px: int,
    max_frames: int | None,
    models_spec: list[tuple[str, Path, Path]],
    thresholds: list[float],
    output_dir: Path,
) -> dict[str, Any]:
    print(f"\n==================== {dataset_label} ====================", flush=True)
    meta, frames_det, bt_by_frame = detect_and_bytetrack(
        video_path=video_path,
        detector_weights=detector_weights,
        person_classes=person_classes,
        imgsz=imgsz,
        conf=conf,
        min_box_px=min_box_px,
        max_frames=max_frames,
    )
    n_frames = meta["frames"]
    w, h = meta["width"], meta["height"]

    if gt_loader == "towncentre":
        gt_by_frame = load_towncentre_gt(gt_path, w, h, max_frame=n_frames)
    else:
        gt_by_frame = load_visdrone_gt(gt_path, w, h, max_frame=n_frames)

    gt_cum_ids = cumulative_ids_series(gt_by_frame, n_frames)
    bt_cum_ids = cumulative_ids_series(bt_by_frame, n_frames)
    bt_metrics, _ = evaluate_predictions_against_gt(bt_by_frame, gt_by_frame, n_frames)
    print(
        f"  [baseline ByteTrack] IDF1={bt_metrics['idf1_pct']:.2f}% MOTA={bt_metrics['mota_pct']:.2f}% "
        f"IDs={bt_metrics['unique_pred_ids']}/{bt_metrics['unique_gt_ids']} "
        f"(Tracks/GT={bt_metrics['tracks_per_gt']:.2f}) IDSW={bt_metrics['idsw']}",
        flush=True,
    )

    models_out: dict[str, Any] = {}
    for model_name, cfg_path, ckpt_path in models_spec:
        per_frame_embs, embed_s = extract_video_embeddings(
            video_path=video_path,
            frames_det=frames_det,
            model_name=model_name,
            config_path=cfg_path,
            checkpoint_path=ckpt_path,
            batch_size=64,
        )

        # Baseline 2: Legacy greedy cosine tracker (tau=0.58)
        old_pred = run_old_greedy_reid(frames_det, per_frame_embs, sim_threshold=0.58)
        old_cum_ids = cumulative_ids_series(old_pred, n_frames)
        old_metrics, _ = evaluate_predictions_against_gt(old_pred, gt_by_frame, n_frames)
        print(
            f"  [baseline OldGreedy/{model_name}] IDF1={old_metrics['idf1_pct']:.2f}% "
            f"MOTA={old_metrics['mota_pct']:.2f}% IDs={old_metrics['unique_pred_ids']}/{old_metrics['unique_gt_ids']} "
            f"(Tracks/GT={old_metrics['tracks_per_gt']:.2f}) IDSW={old_metrics['idsw']}",
            flush=True,
        )

        # Ours: New TrackBank threshold sweep
        sweep_rows: list[dict[str, Any]] = []
        best_th = thresholds[0]
        best_idf1 = -1.0
        best_run: dict[str, Any] | None = None
        best_metrics: dict[str, Any] | None = None
        best_box_cons: dict[int, dict[tuple[int, int, int, int], bool]] | None = None
        default_row: dict[str, Any] | None = None

        for th in thresholds:
            run = run_trackbank_reid(
                frames_det=frames_det,
                per_frame_embs=per_frame_embs,
                frame_shape=(h, w),
                sim_threshold=th,
                source_key=f"{dataset_id}_{model_name}_{th:.2f}",
            )
            m, bcons = evaluate_predictions_against_gt(run["pred_by_frame"], gt_by_frame, n_frames)
            row = {
                "sim_threshold": th,
                **m,
                "reid_recoveries": run["reid_recoveries"],
                "consolidations": run["consolidations"],
                "mean_similarity": run["mean_similarity"],
                "tentative_filtered": run["tentative_filtered"],
            }
            sweep_rows.append(row)
            if abs(th - 0.38) < 1e-6:
                default_row = row
            print(
                f"  [TrackBank/{model_name} tau={th:.2f}] IDF1={m['idf1_pct']:.2f}% "
                f"MOTA={m['mota_pct']:.2f}% P={m['precision_pct']:.1f}% R={m['recall_pct']:.1f}% "
                f"IDs={m['unique_pred_ids']}/{m['unique_gt_ids']} (T/GT={m['tracks_per_gt']:.2f}) "
                f"IDSW={m['idsw']} Recov={run['reid_recoveries']} Consol={run['consolidations']}",
                flush=True,
            )
            if m["idf1_pct"] > best_idf1:
                best_idf1 = m["idf1_pct"]
                best_th = th
                best_run = run
                best_metrics = row
                best_box_cons = bcons

        assert best_run is not None and best_metrics is not None and best_box_cons is not None

        # Render H.264 annotated video for the best TrackBank operating point
        mp4_name = f"{dataset_id}_trackbank_{model_name}.mp4"
        kf_name = f"{dataset_id}_trackbank_{model_name}_keyframe.jpg"
        out_mp4 = output_dir / mp4_name
        out_kf = output_dir / kf_name
        t_ren = time.time()
        render_annotated_video(
            video_path=video_path,
            hits_by_frame=best_run["hits_by_frame"],
            box_consistent=best_box_cons,
            gt_cum_ids=gt_cum_ids,
            cum_ids=best_run["cum_ids_per_frame"],
            cum_recov=best_run["cum_recov_per_frame"],
            dataset_label=dataset_label,
            model_name=model_name,
            sim_threshold=best_th,
            metrics=best_metrics,
            out_mp4=out_mp4,
            keyframe_jpg=out_kf,
        )
        print(
            f"  [render] {mp4_name} ({out_mp4.stat().st_size / 1e6:.2f} MB) in {time.time() - t_ren:.1f}s",
            flush=True,
        )

        # Sampled timeline (~50 evenly spaced points) for interactive HTML plots
        sample_idx = np.linspace(0, n_frames - 1, min(50, n_frames), dtype=int).tolist()
        timeline = {
            "frames": sample_idx,
            "seconds": [round(i / max(meta["fps"], 1e-3), 1) for i in sample_idx],
            "gt_cum_ids": [gt_cum_ids[i] for i in sample_idx],
            "trackbank_cum_ids": [best_run["cum_ids_per_frame"][i] for i in sample_idx],
            "bytetrack_cum_ids": [bt_cum_ids[i] for i in sample_idx],
            "old_greedy_cum_ids": [old_cum_ids[i] for i in sample_idx],
            "reid_recoveries_cum": [best_run["cum_recov_per_frame"][i] for i in sample_idx],
            "gt_active": [len(gt_by_frame.get(i, [])) for i in sample_idx],
            "trackbank_active": [len(best_run["pred_by_frame"].get(i, [])) for i in sample_idx],
        }

        models_out[model_name] = {
            "model": model_name,
            "embed_seconds": embed_s,
            "selected_threshold": best_th,
            "trackbank_best": best_metrics,
            "trackbank_default_038": default_row,
            "old_greedy_baseline": old_metrics,
            "threshold_sweep": sweep_rows,
            "timeline": timeline,
            "video_file": mp4_name,
            "keyframe_file": kf_name,
            "video_size_mb": round(out_mp4.stat().st_size / 1e6, 2),
        }

    return {
        "dataset_id": dataset_id,
        "dataset_label": dataset_label,
        "meta": meta,
        "bytetrack_baseline": bt_metrics,
        "models": models_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--towncentre-video", required=True)
    ap.add_argument("--towncentre-gt", required=True)
    ap.add_argument("--towncentre-frames", type=int, default=750)
    ap.add_argument("--visdrone-video", required=True)
    ap.add_argument("--visdrone-gt", required=True)
    ap.add_argument("--visdrone-detector", required=True)
    ap.add_argument("--visdrone-seq-name", default="VisDrone-MOT-Human")
    ap.add_argument("--cargo-config", required=True)
    ap.add_argument("--cargo-checkpoint", required=True)
    ap.add_argument("--lagper-config", required=True)
    ap.add_argument("--lagper-checkpoint", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models_spec = [
        ("cargo", Path(args.cargo_config), Path(args.cargo_checkpoint)),
        ("lagper", Path(args.lagper_config), Path(args.lagper_checkpoint)),
    ]
    thresholds = [0.38, 0.45, 0.52, 0.58, 0.65, 0.72]

    t_all = time.time()
    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "approach": "SeCap TrackBank (Hungarian 2-pass motion+Re-ID, diverse multi-view bank, tentative multi-frame consensus, cannot-link, online consolidation)",
        "thresholds_swept": thresholds,
        "datasets": {},
    }

    report["datasets"]["towncentre"] = evaluate_dataset(
        dataset_id="towncentre",
        dataset_label="Oxford Town Centre CCTV",
        video_path=Path(args.towncentre_video),
        gt_loader="towncentre",
        gt_path=Path(args.towncentre_gt),
        detector_weights="yolo11m.pt",
        person_classes=[0],
        imgsz=1280,
        conf=0.25,
        min_box_px=24,
        max_frames=args.towncentre_frames,
        models_spec=models_spec,
        thresholds=thresholds,
        output_dir=out_dir,
    )

    report["datasets"]["visdrone"] = evaluate_dataset(
        dataset_id="visdrone",
        dataset_label=f"VisDrone Aerial MOT ({args.visdrone_seq_name})",
        video_path=Path(args.visdrone_video),
        gt_loader="visdrone",
        gt_path=Path(args.visdrone_gt),
        detector_weights=args.visdrone_detector,
        person_classes=[0, 1],
        imgsz=1280,
        conf=0.15,
        min_box_px=12,
        max_frames=None,
        models_spec=models_spec,
        thresholds=thresholds,
        output_dir=out_dir,
    )

    report["total_runtime_seconds"] = round(time.time() - t_all, 1)
    report_path = out_dir / "gt_trackbank_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {report['total_runtime_seconds']}s -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
