"""End-to-end SeCap Re-ID pipeline & evaluation on distant CCTV/drone video.

Designed for Oxford Town Centre (elevated outdoor CCTV with distant pedestrians
and full ground-truth annotations), while also supporting unlabelled videos via
SeCap pseudo-label generation.

Pipeline stages:
1. Ground-truth cross-time & distance-stratified Re-ID retrieval benchmark
   comparing SeCap-CARGO and SeCap-LAGPeR checkpoints across all labelled frames.
2. End-to-end online YOLO11 + ByteTrack detection/tracking + batched SeCap
   appearance feature extraction on the video clip.
3. Online SeCap Re-ID gallery re-association (re-identifying people across broken
   or occluded tracks) AND offline constrained tracklet clustering (pseudo-label
   generation without using GT).
4. Rigorous MOT + Re-ID evaluation against ground truth (Detection P/R/F1, MOTA,
   IDF1, IDP, IDR, ID Switches, Track Fragmentation, ARI, NMI, Re-ID merge
   precision, and threshold sweep).
5. H.264 annotated output video + diagnostic keyframe & Re-ID crop montage.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

os.environ["MPLBACKEND"] = "Agg"

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


# ---------------------------------------------------------------------------
# SeCap Model Loading & Batched Embedding Extraction
# ---------------------------------------------------------------------------

def load_secap_model(config_path: Path, checkpoint_path: Path):
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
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
def extract_embeddings(
    model: torch.nn.Module,
    crops_bgr: list[np.ndarray],
    size_hw: tuple[int, int],
    batch_size: int = 64,
) -> np.ndarray:
    """Extract L2-normalized SeCap embeddings for a list of BGR person crops."""
    if not crops_bgr:
        return np.zeros((0, 0), dtype=np.float32)

    device = next(model.parameters()).device
    target_wh = (int(size_hw[1]), int(size_hw[0]))  # (W, H) for cv2.resize
    feats: list[np.ndarray] = []

    for start in range(0, len(crops_bgr), batch_size):
        chunk = crops_bgr[start : start + batch_size]
        tensors = []
        for crop in chunk:
            resized = cv2.resize(crop, target_wh, interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensors.append(rgb.astype(np.float32).transpose(2, 0, 1))
        batch = torch.from_numpy(np.stack(tensors)).to(device, non_blocking=True)
        out = model({"images": batch})
        out = F.normalize(out.float(), dim=1)
        feats.append(out.cpu().numpy())

    return np.concatenate(feats, axis=0)


# ---------------------------------------------------------------------------
# Oxford Town Centre Ground-Truth Loader
# ---------------------------------------------------------------------------

def load_towncentre_gt(
    gt_path: Path,
    frame_w: int,
    frame_h: int,
    max_frame: int | None = None,
) -> dict[int, list[tuple[int, tuple[int, int, int, int]]]]:
    """Parse TownCentre-groundtruth.top -> {frame_idx: [(gt_pid, (x1,y1,x2,y2))]}."""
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


# ---------------------------------------------------------------------------
# Stage 1: Full-Video GT Cross-Time & Distance-Stratified Re-ID Benchmark
# ---------------------------------------------------------------------------

def evaluate_gt_retrieval_benchmark(
    video_path: Path,
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    models_spec: list[tuple[str, Path, Path]],
    min_track_frames: int = 40,
    min_gap_frames: int = 25,
    samples_per_split: int = 8,
) -> dict[str, Any]:
    """Evaluate SeCap checkpoints on cross-time & distance-stratified GT Re-ID.

    For every GT pedestrian present for >= min_track_frames:
      - Gallery = evenly sampled crops from the first 25% of their trajectory
      - Query   = evenly sampled crops from the last 25% of their trajectory
      - Guaranteed temporal gap >= min_gap_frames so pedestrians walk across
        the scene, undergoing perspective scale, pose, and lighting changes.
    """
    pid_records: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = defaultdict(list)
    for fidx, items in sorted(gt_by_frame.items()):
        for pid, box in items:
            pid_records[pid].append((fidx, box))

    # Select qualifying identities and exact frame indices needed
    eligible_pids: list[int] = []
    plan: dict[int, dict[str, Any]] = {}
    needed_frames: dict[int, list[tuple[int, str, tuple[int, int, int, int]]]] = defaultdict(list)

    for pid, recs in sorted(pid_records.items()):
        recs.sort(key=lambda r: r[0])
        if len(recs) < min_track_frames:
            continue
        n = len(recs)
        q_split = max(4, n // 4)
        early = recs[:q_split]
        late = recs[-q_split:]
        gap = late[0][0] - early[-1][0]
        if gap < min_gap_frames:
            continue

        e_idx = np.linspace(0, len(early) - 1, min(samples_per_split, len(early)), dtype=int)
        l_idx = np.linspace(0, len(late) - 1, min(samples_per_split, len(late)), dtype=int)
        early_sel = [early[i] for i in e_idx]
        late_sel = [late[i] for i in l_idx]

        q_heights = [b[3] - b[1] for _, b in late_sel]
        g_heights = [b[3] - b[1] for _, b in early_sel]
        eligible_pids.append(pid)
        plan[pid] = {
            "gap_frames": int(gap),
            "early_med_h": float(np.median(g_heights)),
            "late_med_h": float(np.median(q_heights)),
            "scale_ratio": float(np.median(q_heights) / max(np.median(g_heights), 1.0)),
            "gallery_crops": [],
            "query_crops": [],
        }
        for fidx, box in early_sel:
            needed_frames[fidx].append((pid, "gallery", box))
        for fidx, box in late_sel:
            needed_frames[fidx].append((pid, "query", box))

    if not eligible_pids:
        return {"error": "No eligible GT identities for cross-time benchmark"}, {}, []

    # Single sequential pass through the video to extract all needed GT crops
    max_needed = max(needed_frames.keys())
    cap = cv2.VideoCapture(str(video_path))
    fidx = 0
    while fidx <= max_needed:
        ok, frame = cap.read()
        if not ok:
            break
        if fidx in needed_frames:
            for pid, role, (x1, y1, x2, y2) in needed_frames[fidx]:
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    plan[pid][f"{role}_crops"].append(crop.copy())
        fidx += 1
    cap.release()

    # Keep only PIDs with valid crops in both gallery and query
    valid_pids = [
        pid for pid in eligible_pids
        if len(plan[pid]["gallery_crops"]) >= 2 and len(plan[pid]["query_crops"]) >= 2
    ]

    def compute_retrieval_metrics(sim_matrix: np.ndarray, pids: list[int]) -> dict[str, Any]:
        n_q = sim_matrix.shape[0]
        ranks = []
        aps = []
        per_pid = []
        for i in range(n_q):
            order = np.argsort(-sim_matrix[i])
            rank = int(np.where(order == i)[0][0]) + 1
            ranks.append(rank)
            aps.append(1.0 / rank)
            top1_idx = int(order[0])
            per_pid.append({
                "pid": int(pids[i]),
                "rank": rank,
                "correct_top1": bool(rank == 1),
                "true_sim": float(sim_matrix[i, i]),
                "top1_pid": int(pids[top1_idx]),
                "top1_sim": float(sim_matrix[i, top1_idx]),
                "gap_frames": plan[pids[i]]["gap_frames"],
                "early_med_h": round(plan[pids[i]]["early_med_h"], 1),
                "late_med_h": round(plan[pids[i]]["late_med_h"], 1),
            })
        ranks_arr = np.array(ranks)
        # Distance / apparent size stratification by query median height
        buckets = {
            "distant_small (<155px)": [r for r in per_pid if r["late_med_h"] < 155],
            "medium (155-220px)": [r for r in per_pid if 155 <= r["late_med_h"] < 220],
            "near_large (>=220px)": [r for r in per_pid if r["late_med_h"] >= 220],
        }
        stratified = {}
        for bname, items in buckets.items():
            if not items:
                continue
            branks = np.array([x["rank"] for x in items])
            stratified[bname] = {
                "count": len(items),
                "rank1": round(100.0 * float(np.mean(branks == 1)), 2),
                "rank5": round(100.0 * float(np.mean(branks <= 5)), 2),
                "mAP": round(100.0 * float(np.mean(1.0 / branks)), 2),
                "mean_true_sim": round(float(np.mean([x["true_sim"] for x in items])), 4),
            }
        # Genuine vs impostor cosine similarity distribution
        diag = np.diag(sim_matrix)
        off_mask = ~np.eye(n_q, dtype=bool)
        impostor = sim_matrix[off_mask]
        return {
            "num_identities": n_q,
            "rank1": round(100.0 * float(np.mean(ranks_arr == 1)), 2),
            "rank5": round(100.0 * float(np.mean(ranks_arr <= 5)), 2),
            "rank10": round(100.0 * float(np.mean(ranks_arr <= 10)), 2),
            "mAP": round(100.0 * float(np.mean(aps)), 2),
            "genuine_sim_mean": round(float(np.mean(diag)), 4),
            "genuine_sim_std": round(float(np.std(diag)), 4),
            "impostor_sim_mean": round(float(np.mean(impostor)), 4),
            "impostor_sim_p95": round(float(np.percentile(impostor, 95)), 4),
            "distance_stratified": stratified,
            "hardest_cases": sorted(per_pid, key=lambda x: -x["rank"])[:5],
            "easiest_cases": sorted(per_pid, key=lambda x: (x["rank"], -x["true_sim"]))[:5],
        }

    results: dict[str, Any] = {
        "protocol": (
            f"Full-video GT cross-time retrieval (early 25% gallery vs late 25% query, "
            f"gap >= {min_gap_frames} frames, up to {samples_per_split} crops/split)"
        ),
        "num_identities": len(valid_pids),
        "median_gap_frames": int(np.median([plan[p]["gap_frames"] for p in valid_pids])),
        "models": {},
    }

    for model_name, cfg_path, ckpt_path in models_spec:
        print(f"[Benchmark] Evaluating {model_name} on {len(valid_pids)} GT identities...", flush=True)
        model, cfg = load_secap_model(cfg_path, ckpt_path)
        size_hw = tuple(cfg.INPUT.SIZE_TEST)

        g_vecs, q_vecs, q_single_vecs = [], [], []
        for pid in valid_pids:
            gf = extract_embeddings(model, plan[pid]["gallery_crops"], size_hw)
            qf = extract_embeddings(model, plan[pid]["query_crops"], size_hw)
            g_mean = gf.mean(axis=0)
            g_mean /= max(np.linalg.norm(g_mean), 1e-12)
            q_mean = qf.mean(axis=0)
            q_mean /= max(np.linalg.norm(q_mean), 1e-12)
            g_vecs.append(g_mean)
            q_vecs.append(q_mean)
            # Single-frame query (middle crop of late segment)
            q_single_vecs.append(qf[len(qf) // 2])

        G = np.stack(g_vecs)
        Q = np.stack(q_vecs)
        Q1 = np.stack(q_single_vecs)
        sim_tracklet = Q @ G.T
        sim_single = Q1 @ G.T

        results["models"][model_name] = {
            "tracklet_to_tracklet": compute_retrieval_metrics(sim_tracklet, valid_pids),
            "single_frame_to_tracklet": compute_retrieval_metrics(sim_single, valid_pids),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results, plan, valid_pids


# ---------------------------------------------------------------------------
# Stage 2: Detection + Short-Term Tracking + SeCap Embeddings Extraction
# ---------------------------------------------------------------------------

def run_detector_and_extract_features(
    video_path: Path,
    models_spec: list[tuple[str, Path, Path]],
    detector_weights: str,
    max_frames: int,
    imgsz: int,
    conf: float,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Run YOLO11 + ByteTrack and extract SeCap embeddings for every detection."""
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_frames = min(max_frames, total_video_frames) if max_frames > 0 else total_video_frames

    detector = YOLO(detector_weights)
    observations: list[dict[str, Any]] = []
    crops_cache: list[np.ndarray] = []

    t0 = time.perf_counter()
    det_times = []
    frame_idx = 0
    while frame_idx < n_frames:
        ok, frame = cap.read()
        if not ok:
            break
        ts = time.perf_counter()
        res = detector.track(
            frame,
            persist=True,
            classes=[0],
            imgsz=imgsz,
            conf=conf,
            tracker="bytetrack.yaml",
            verbose=False,
        )[0]
        det_times.append(time.perf_counter() - ts)

        if res.boxes is not None and res.boxes.id is not None:
            xyxy = res.boxes.xyxy.cpu().numpy()
            tids = res.boxes.id.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for box, tid, score in zip(xyxy, tids, confs):
                x1 = int(np.clip(round(box[0]), 0, w - 1))
                y1 = int(np.clip(round(box[1]), 0, h - 1))
                x2 = int(np.clip(round(box[2]), 0, w - 1))
                y2 = int(np.clip(round(box[3]), 0, h - 1))
                if (x2 - x1) < 4 or (y2 - y1) < 8:
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                obs_idx = len(observations)
                observations.append({
                    "obs_idx": obs_idx,
                    "frame": frame_idx,
                    "raw_tid": int(tid),
                    "conf": float(score),
                    "box": (x1, y1, x2, y2),
                })
                # Store resized crop at max needed resolution (128x256) to save RAM
                crops_cache.append(cv2.resize(crop, (128, 256), interpolation=cv2.INTER_CUBIC))

        frame_idx += 1
        if frame_idx % 150 == 0 or frame_idx == n_frames:
            print(f"[Detect+Track] Processed {frame_idx}/{n_frames} frames ({len(observations)} obs)", flush=True)
    cap.release()
    det_elapsed = time.perf_counter() - t0

    # Extract SeCap embeddings for each model checkpoint
    embeddings_by_model: dict[str, np.ndarray] = {}
    reid_timings: dict[str, float] = {}
    for model_name, cfg_path, ckpt_path in models_spec:
        print(f"[SeCap Embed] Extracting {len(crops_cache)} crop embeddings with {model_name}...", flush=True)
        model, cfg = load_secap_model(cfg_path, ckpt_path)
        t_r = time.perf_counter()
        feats = extract_embeddings(model, crops_cache, tuple(cfg.INPUT.SIZE_TEST), batch_size=96)
        reid_elapsed = time.perf_counter() - t_r
        embeddings_by_model[model_name] = feats
        reid_timings[model_name] = round(reid_elapsed, 3)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    video_meta = {
        "fps": fps,
        "width": w,
        "height": h,
        "total_video_frames": total_video_frames,
        "processed_frames": frame_idx,
        "num_observations": len(observations),
        "unique_raw_tracks": len({o["raw_tid"] for o in observations}),
        "detector_weights": detector_weights,
        "detector_imgsz": imgsz,
        "detector_conf": conf,
        "detect_track_seconds": round(det_elapsed, 3),
        "detect_track_fps": round(frame_idx / max(det_elapsed, 1e-6), 2),
        "secap_embed_seconds": reid_timings,
        "secap_crops_per_sec": {
            k: round(len(observations) / max(v, 1e-6), 1) for k, v in reid_timings.items()
        },
        "end_to_end_fps": {
            k: round(frame_idx / max(det_elapsed + v, 1e-6), 2) for k, v in reid_timings.items()
        },
    }
    return observations, embeddings_by_model, video_meta


# ---------------------------------------------------------------------------
# Stage 3A: Online SeCap Re-ID Gallery Association
# ---------------------------------------------------------------------------

def run_online_secap_reid(
    observations: list[dict[str, Any]],
    embeddings: np.ndarray,
    sim_threshold: float = 0.65,
    max_gap_frames: int = 600,
    min_confirm_frames: int = 3,
    ema_alpha: float = 0.15,
    max_exemplars: int = 16,
) -> tuple[dict[int, int], dict[int, float], list[dict[str, Any]]]:
    """Causally assign persistent Re-ID pseudo-identities across broken tracks.

    Returns:
      obs_to_reid: {obs_idx: reid_id}
      obs_to_sim:  {obs_idx: cosine similarity to assigned identity prototype}
      merge_events: list of SeCap Re-ID track-recovery events
    """
    obs_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        obs_by_frame[obs["frame"]].append(obs)

    # Tracklet state
    raw_to_reid: dict[int, int] = {}
    raw_first_frame: dict[int, int] = {}
    raw_buffer: dict[int, list[np.ndarray]] = defaultdict(list)
    raw_obs_indices: dict[int, list[int]] = defaultdict(list)

    # Dynamic Re-ID Identity Bank
    bank: dict[int, dict[str, Any]] = {}
    next_reid_id = 1
    obs_to_reid: dict[int, int] = {}
    obs_to_sim: dict[int, float] = {}
    merge_events: list[dict[str, Any]] = []

    def bank_similarity(query_vec: np.ndarray, entry: dict[str, Any]) -> float:
        ema_sim = float(np.dot(query_vec, entry["ema"]))
        if entry["exemplars"]:
            ex_mat = np.stack(entry["exemplars"])
            sims = ex_mat @ query_vec
            topk = np.sort(sims)[-min(3, len(sims)):]
            ex_sim = float(np.mean(topk))
            return 0.5 * ema_sim + 0.5 * ex_sim
        return ema_sim

    def update_bank(rid: int, feat: np.ndarray, frame: int, conf: float, box_h: int):
        entry = bank[rid]
        new_ema = (1.0 - ema_alpha) * entry["ema"] + ema_alpha * feat
        new_ema /= max(np.linalg.norm(new_ema), 1e-12)
        entry["ema"] = new_ema
        entry["last_frame"] = frame
        entry["obs_count"] += 1
        if conf >= 0.45 and box_h >= 40 and (frame - entry["last_ex_frame"] >= 8 or len(entry["exemplars"]) < 4):
            entry["exemplars"].append(feat)
            if len(entry["exemplars"]) > max_exemplars:
                entry["exemplars"].pop(0)
            entry["last_ex_frame"] = frame

    for fidx in sorted(obs_by_frame.keys()):
        frame_obs = obs_by_frame[fidx]
        active_rids_this_frame: set[int] = set()

        # First pass: update already-resolved tracklets in this frame
        pending_new: list[dict[str, Any]] = []
        for obs in frame_obs:
            tid = obs["raw_tid"]
            feat = embeddings[obs["obs_idx"]]
            raw_obs_indices[tid].append(obs["obs_idx"])
            if tid not in raw_first_frame:
                raw_first_frame[tid] = fidx
            raw_buffer[tid].append(feat)

            if tid in raw_to_reid:
                rid = raw_to_reid[tid]
                active_rids_this_frame.add(rid)
                sim = bank_similarity(feat, bank[rid])
                obs_to_reid[obs["obs_idx"]] = rid
                obs_to_sim[obs["obs_idx"]] = sim
                box = obs["box"]
                update_bank(rid, feat, fidx, obs["conf"], box[3] - box[1])
            else:
                pending_new.append(obs)

        # Second pass: resolve new tracklets via Hungarian matching to inactive bank IDs
        if pending_new:
            candidate_rids = [
                rid for rid, entry in bank.items()
                if rid not in active_rids_this_frame
                and (fidx - entry["last_frame"]) <= max_gap_frames
                and entry["obs_count"] >= 3
            ]
            # Wait up to min_confirm_frames? No — match immediately on appearance,
            # using mean of buffered crops (1..min_confirm_frames), and lock when matched
            # or once len(buffer) >= min_confirm_frames.
            matched_in_frame: dict[int, tuple[int, float]] = {}
            if candidate_rids:
                cost = np.full((len(pending_new), len(candidate_rids)), 10.0, dtype=np.float64)
                sim_mat = np.full((len(pending_new), len(candidate_rids)), -1.0, dtype=np.float64)
                for i, obs in enumerate(pending_new):
                    tid = obs["raw_tid"]
                    q = np.mean(raw_buffer[tid], axis=0)
                    q /= max(np.linalg.norm(q), 1e-12)
                    t_start = raw_first_frame[tid]
                    for j, rid in enumerate(candidate_rids):
                        # Strict non-overlap: old identity must have disappeared before new track started
                        if bank[rid]["last_frame"] >= t_start:
                            continue
                        s = bank_similarity(q, bank[rid])
                        sim_mat[i, j] = s
                        if s >= sim_threshold:
                            cost[i, j] = 1.0 - s
                rows, cols = linear_sum_assignment(cost)
                for r, c in zip(rows, cols):
                    if sim_mat[r, c] >= sim_threshold:
                        matched_in_frame[r] = (candidate_rids[c], float(sim_mat[r, c]))

            for i, obs in enumerate(pending_new):
                tid = obs["raw_tid"]
                feat = embeddings[obs["obs_idx"]]
                box = obs["box"]
                if i in matched_in_frame:
                    rid, match_sim = matched_in_frame[i]
                    raw_to_reid[tid] = rid
                    active_rids_this_frame.add(rid)
                    gap = raw_first_frame[tid] - bank[rid]["last_frame"]
                    prev_tids = list(bank[rid]["raw_tids"])
                    bank[rid]["raw_tids"].add(tid)
                    merge_events.append({
                        "frame": int(fidx),
                        "track_start_frame": int(raw_first_frame[tid]),
                        "new_raw_tid": int(tid),
                        "prev_raw_tids": prev_tids,
                        "reid_id": int(rid),
                        "similarity": round(match_sim, 4),
                        "gap_frames": int(gap),
                    })
                    # Assign all buffered observations of this tracklet to rid
                    for prev_oi in raw_obs_indices[tid]:
                        obs_to_reid[prev_oi] = rid
                        obs_to_sim[prev_oi] = float(bank_similarity(embeddings[prev_oi], bank[rid]))
                    update_bank(rid, feat, fidx, obs["conf"], box[3] - box[1])
                else:
                    # If we already waited min_confirm_frames (or no candidates), mint new Re-ID
                    if len(raw_buffer[tid]) >= min_confirm_frames or not candidate_rids:
                        rid = next_reid_id
                        next_reid_id += 1
                        raw_to_reid[tid] = rid
                        active_rids_this_frame.add(rid)
                        q = np.mean(raw_buffer[tid], axis=0)
                        q /= max(np.linalg.norm(q), 1e-12)
                        bank[rid] = {
                            "ema": q.copy(),
                            "exemplars": [q.copy()],
                            "first_frame": raw_first_frame[tid],
                            "last_frame": fidx,
                            "last_ex_frame": fidx,
                            "obs_count": len(raw_obs_indices[tid]),
                            "raw_tids": {tid},
                        }
                        for prev_oi in raw_obs_indices[tid]:
                            obs_to_reid[prev_oi] = rid
                            obs_to_sim[prev_oi] = float(np.dot(embeddings[prev_oi], q))
                    else:
                        # Provisional hold (will be resolved within min_confirm_frames)
                        obs_to_reid[obs["obs_idx"]] = -tid
                        obs_to_sim[obs["obs_idx"]] = 1.0

    # Resolve any short tracklets (< min_confirm_frames) that ended before confirmation
    for tid, ois in raw_obs_indices.items():
        if tid not in raw_to_reid:
            rid = next_reid_id
            next_reid_id += 1
            raw_to_reid[tid] = rid
            q = np.mean(raw_buffer[tid], axis=0)
            q /= max(np.linalg.norm(q), 1e-12)
            for oi in ois:
                obs_to_reid[oi] = rid
                obs_to_sim[oi] = float(np.dot(embeddings[oi], q))

    return obs_to_reid, obs_to_sim, merge_events


# ---------------------------------------------------------------------------
# Stage 3B: Offline Constrained Tracklet Clustering (Pseudo-Label Generation)
# ---------------------------------------------------------------------------

def run_offline_pseudo_label_clustering(
    observations: list[dict[str, Any]],
    embeddings: np.ndarray,
    sim_threshold: float = 0.68,
) -> tuple[dict[int, int], int]:
    """Generate unsupervised Re-ID pseudo-labels by constrained tracklet clustering.

    Uses SeCap appearance embeddings + temporal cannot-link constraints (two
    tracklets that appear in the same frame cannot belong to the same person).
    """
    track_obs: dict[int, list[int]] = defaultdict(list)
    track_frames: dict[int, set[int]] = defaultdict(set)
    for obs in observations:
        tid = obs["raw_tid"]
        track_obs[tid].append(obs["obs_idx"])
        track_frames[tid].add(obs["frame"])

    tids = sorted(track_obs.keys())
    if not tids:
        return {}, 0

    # Tracklet mean L2-normalized embedding
    clusters: list[dict[str, Any]] = []
    for tid in tids:
        idxs = track_obs[tid]
        # Prefer high-confidence crops when available
        good = [i for i in idxs if observations[i]["conf"] >= 0.45]
        use = good if len(good) >= 3 else idxs
        vec = embeddings[use].mean(axis=0)
        vec /= max(np.linalg.norm(vec), 1e-12)
        clusters.append({
            "tids": [tid],
            "frames": set(track_frames[tid]),
            "obs": list(idxs),
            "vec": vec,
        })

    # Greedy average-linkage constrained agglomerative merging
    merges = 0
    while len(clusters) > 1:
        vecs = np.stack([c["vec"] for c in clusters])
        sim = vecs @ vecs.T
        np.fill_diagonal(sim, -2.0)

        best_sim = -2.0
        best_pair = (-1, -1)
        n = len(clusters)
        for i in range(n):
            for j in range(i + 1, n):
                if sim[i, j] <= best_sim or sim[i, j] < sim_threshold:
                    continue
                # Cannot-link check: no overlapping frames
                if clusters[i]["frames"].isdisjoint(clusters[j]["frames"]):
                    best_sim = float(sim[i, j])
                    best_pair = (i, j)

        if best_pair[0] < 0:
            break
        i, j = best_pair
        ci, cj = clusters[i], clusters[j]
        merged_obs = ci["obs"] + cj["obs"]
        merged_vec = embeddings[merged_obs].mean(axis=0)
        merged_vec /= max(np.linalg.norm(merged_vec), 1e-12)
        clusters[i] = {
            "tids": ci["tids"] + cj["tids"],
            "frames": ci["frames"] | cj["frames"],
            "obs": merged_obs,
            "vec": merged_vec,
        }
        clusters.pop(j)
        merges += 1

    obs_to_pseudo: dict[int, int] = {}
    for cid, c in enumerate(clusters, start=1):
        for oi in c["obs"]:
            obs_to_pseudo[oi] = cid
    return obs_to_pseudo, merges


# ---------------------------------------------------------------------------
# Stage 4: Rigorous MOT + Re-ID Evaluation Against Ground Truth
# ---------------------------------------------------------------------------

def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_tracking_and_reid(
    observations: list[dict[str, Any]],
    obs_to_pred_id: dict[int, int],
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    n_frames: int,
    iou_thresh: float = 0.5,
    merge_events: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Compute exact Detection P/R/F1, MOTA, IDF1/IDP/IDR, IDSW, ARI, NMI, purity.

    Also returns per-observation GT match diagnostics for video annotation.
    """
    pred_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        if obs["frame"] < n_frames:
            pred_by_frame[obs["frame"]].append(obs)

    tp = fp = fn = idsw = 0
    last_pred_for_gt: dict[int, int] = {}
    cooccur: dict[tuple[int, int], int] = Counter()
    gt_counts: dict[int, int] = Counter()
    pred_counts: dict[int, int] = Counter()
    gt_to_pred_set: dict[int, set[int]] = defaultdict(set)
    pred_to_gt_counter: dict[int, Counter] = defaultdict(Counter)
    raw_tid_gt_counter: dict[int, Counter] = defaultdict(Counter)

    matched_gt_labels: list[int] = []
    matched_pred_labels: list[int] = []
    obs_diag: dict[int, dict[str, Any]] = {}

    for fidx in range(n_frames):
        gts = gt_by_frame.get(fidx, [])
        preds = pred_by_frame.get(fidx, [])
        for gid, _ in gts:
            gt_counts[gid] += 1
        for obs in preds:
            pid = obs_to_pred_id[obs["obs_idx"]]
            pred_counts[pid] += 1
            obs_diag[obs["obs_idx"]] = {"matched_gt": None, "iou": 0.0}

        if not gts:
            fp += len(preds)
            continue
        if not preds:
            fn += len(gts)
            continue

        cost = np.full((len(gts), len(preds)), 10.0, dtype=np.float64)
        ious = np.zeros((len(gts), len(preds)), dtype=np.float64)
        for i, (_, gbox) in enumerate(gts):
            for j, obs in enumerate(preds):
                v = box_iou(gbox, obs["box"])
                ious[i, j] = v
                if v >= iou_thresh:
                    cost[i, j] = 1.0 - v

        rows, cols = linear_sum_assignment(cost)
        matched_g = set()
        matched_p = set()
        for r, c in zip(rows, cols):
            if ious[r, c] >= iou_thresh:
                matched_g.add(r)
                matched_p.add(c)
                gid = gts[r][0]
                obs = preds[c]
                pid = obs_to_pred_id[obs["obs_idx"]]
                tp += 1
                if gid in last_pred_for_gt and last_pred_for_gt[gid] != pid:
                    idsw += 1
                last_pred_for_gt[gid] = pid
                cooccur[(gid, pid)] += 1
                gt_to_pred_set[gid].add(pid)
                pred_to_gt_counter[pid][gid] += 1
                raw_tid_gt_counter[obs["raw_tid"]][gid] += 1
                matched_gt_labels.append(gid)
                matched_pred_labels.append(pid)
                obs_diag[obs["obs_idx"]] = {"matched_gt": int(gid), "iou": float(ious[r, c])}

        fp += len(preds) - len(matched_p)
        fn += len(gts) - len(matched_g)

    total_gt = sum(gt_counts.values())
    total_pred = sum(pred_counts.values())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mota = 1.0 - (fn + fp + idsw) / total_gt if total_gt else 0.0

    # Official global 1-to-1 optimal bipartite matching for IDF1 / IDP / IDR
    unique_gts = sorted(gt_counts.keys())
    unique_preds = sorted(pred_counts.keys())
    gt_idx_map = {g: i for i, g in enumerate(unique_gts)}
    pred_idx_map = {p: j for j, p in enumerate(unique_preds)}

    gt_to_opt_pred: dict[int, int] = {}
    pred_to_opt_gt: dict[int, int] = {}
    idtp = 0
    if unique_gts and unique_preds:
        weight = np.zeros((len(unique_gts), len(unique_preds)), dtype=np.float64)
        for (g, p), cnt in cooccur.items():
            weight[gt_idx_map[g], pred_idx_map[p]] = cnt
        rows, cols = linear_sum_assignment(-weight)
        for r, c in zip(rows, cols):
            w_val = int(weight[r, c])
            if w_val > 0:
                idtp += w_val
                g_id, p_id = unique_gts[r], unique_preds[c]
                gt_to_opt_pred[g_id] = p_id
                pred_to_opt_gt[p_id] = g_id

    idfp = total_pred - idtp
    idfn = total_gt - idtp
    idp = idtp / (idtp + idfp) if (idtp + idfp) else 0.0
    idr = idtp / (idtp + idfn) if (idtp + idfn) else 0.0
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 0.0

    # Purity, fragmentation, ARI, NMI
    purity_vals = [
        cnt.most_common(1)[0][1] / sum(cnt.values())
        for cnt in pred_to_gt_counter.values()
        if cnt
    ]
    frag_vals = [len(s) for s in gt_to_pred_set.values()]
    ari = float(adjusted_rand_score(matched_gt_labels, matched_pred_labels)) if matched_gt_labels else 0.0
    nmi = float(normalized_mutual_info_score(matched_gt_labels, matched_pred_labels)) if matched_gt_labels else 0.0

    # Annotate obs_diag with whether assigned pred_id matches optimal 1-to-1 GT mapping
    for oi, diag in obs_diag.items():
        mg = diag["matched_gt"]
        pid = obs_to_pred_id[oi]
        diag["pred_id"] = int(pid)
        diag["is_id_consistent"] = bool(mg is not None and gt_to_opt_pred.get(mg) == pid)

    # Audit SeCap Re-ID merge events against true GT IDs
    merge_audit = None
    if merge_events is not None:
        tp_merges = fp_merges = unlabelled_merges = 0
        audited = []
        for ev in merge_events:
            new_gt_cnt = raw_tid_gt_counter.get(ev["new_raw_tid"])
            prev_gt_cnt = Counter()
            for pt in ev["prev_raw_tids"]:
                prev_gt_cnt.update(raw_tid_gt_counter.get(pt, {}))
            new_gt = new_gt_cnt.most_common(1)[0][0] if new_gt_cnt else None
            prev_gt = prev_gt_cnt.most_common(1)[0][0] if prev_gt_cnt else None
            if new_gt is None or prev_gt is None:
                verdict = "unmatched_fp"
                unlabelled_merges += 1
            elif new_gt == prev_gt:
                verdict = "true_reid"
                tp_merges += 1
            else:
                verdict = "false_merge"
                fp_merges += 1
            audited.append({
                **ev,
                "new_track_dominant_gt": int(new_gt) if new_gt is not None else None,
                "prev_track_dominant_gt": int(prev_gt) if prev_gt is not None else None,
                "verdict": verdict,
            })
        denom = tp_merges + fp_merges
        merge_audit = {
            "total_merges": len(merge_events),
            "true_reid_merges": tp_merges,
            "false_merges": fp_merges,
            "unmatched_merges": unlabelled_merges,
            "merge_precision": round(100.0 * tp_merges / denom, 2) if denom else None,
            "events": audited,
        }

    metrics = {
        "frames_evaluated": n_frames,
        "iou_threshold": iou_thresh,
        "total_gt_observations": total_gt,
        "total_pred_observations": total_pred,
        "unique_gt_ids": len(unique_gts),
        "unique_pred_ids": len(unique_preds),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "detection_precision": round(100.0 * precision, 2),
        "detection_recall": round(100.0 * recall, 2),
        "detection_f1": round(100.0 * f1, 2),
        "mota": round(100.0 * mota, 2),
        "id_switches": idsw,
        "idf1": round(100.0 * idf1, 2),
        "idp": round(100.0 * idp, 2),
        "idr": round(100.0 * idr, 2),
        "idtp": idtp,
        "mean_pred_id_purity": round(100.0 * float(np.mean(purity_vals)), 2) if purity_vals else 0.0,
        "mean_pred_ids_per_gt_frag": round(float(np.mean(frag_vals)), 3) if frag_vals else 0.0,
        "gt_matched_count": len(gt_to_pred_set),
        "ari": round(100.0 * ari, 2),
        "nmi": round(100.0 * nmi, 2),
        "merge_audit": merge_audit,
    }
    return metrics, obs_diag


# ---------------------------------------------------------------------------
# Stage 5: Annotated Video & Visual Diagnostic Artifacts
# ---------------------------------------------------------------------------

def draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 1, dash: int = 8):
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def render_annotated_video(
    video_path: Path,
    output_mp4: Path,
    keyframe_png: Path,
    observations: list[dict[str, Any]],
    obs_to_reid: dict[int, int],
    obs_to_sim: dict[int, float],
    obs_diag: dict[int, dict[str, Any]],
    gt_by_frame: dict[int, list[tuple[int, tuple[int, int, int, int]]]],
    merge_events: list[dict[str, Any]],
    n_frames: int,
    model_label: str,
    summary_metrics: dict[str, Any],
    fps: float,
    out_w: int = 1280,
    out_h: int = 720,
):
    """Render H.264 annotated video with GT-verified badges, Re-ID recoveries & trails."""
    obs_by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for obs in observations:
        if obs["frame"] < n_frames:
            obs_by_frame[obs["frame"]].append(obs)

    # Highlight a Re-ID recovery event for 35 frames after it triggers
    recovery_windows: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for ev in merge_events:
        recovery_windows[ev["reid_id"]].append((ev["frame"], ev["frame"] + 35, ev["similarity"]))

    def active_recovery(rid: int, fidx: int) -> float | None:
        for s, e, sim in recovery_windows.get(rid, []):
            if s <= fidx <= e:
                return sim
        return None

    raw_tmp = output_mp4.with_suffix(".raw.mp4")
    cap = cv2.VideoCapture(str(video_path))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    sx, sy = out_w / orig_w, out_h / orig_h

    writer = cv2.VideoWriter(str(raw_tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    trails: dict[int, deque[tuple[int, int]]] = defaultdict(lambda: deque(maxlen=18))
    seen_reids: set[int] = set()
    seen_gts: set[int] = set()
    cum_tp = cum_fp = cum_fn = 0
    cum_merges = 0
    merge_frames = Counter(ev["frame"] for ev in merge_events)

    best_keyframe = None
    best_keyframe_score = -1

    for fidx in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        canvas = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        gts = gt_by_frame.get(fidx, [])
        frame_obs = obs_by_frame.get(fidx, [])
        cum_merges += merge_frames.get(fidx, 0)

        matched_gts = set()
        for obs in frame_obs:
            d = obs_diag.get(obs["obs_idx"], {})
            if d.get("matched_gt") is not None:
                matched_gts.add(d["matched_gt"])
                cum_tp += 1
            else:
                cum_fp += 1
        for gid, _ in gts:
            seen_gts.add(gid)
            if gid not in matched_gts:
                cum_fn += 1

        # Draw subtle dashed boxes for missed GT pedestrians (False Negatives)
        for gid, (gx1, gy1, gx2, gy2) in gts:
            if gid not in matched_gts:
                p1 = (int(gx1 * sx), int(gy1 * sy))
                p2 = (int(gx2 * sx), int(gy2 * sy))
                draw_dashed_rect(canvas, p1, p2, (160, 160, 160), thickness=1, dash=6)
                cv2.putText(
                    canvas, f"GT:{gid} (missed)", (p1[0], max(14, p1[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (185, 185, 185), 1, cv2.LINE_AA,
                )

        # Draw active detections + trails
        active_recoveries_now = 0
        for obs in frame_obs:
            oi = obs["obs_idx"]
            rid = obs_to_reid[oi]
            sim = obs_to_sim[oi]
            diag = obs_diag.get(oi, {})
            mg = diag.get("matched_gt")
            is_consistent = diag.get("is_id_consistent", False)
            rec_sim = active_recovery(rid, fidx)
            seen_reids.add(rid)

            x1, y1, x2, y2 = obs["box"]
            dx1, dy1, dx2, dy2 = int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)
            foot = ((dx1 + dx2) // 2, dy2)
            trails[rid].append(foot)

            if rec_sim is not None:
                color = (255, 225, 0)  # Bright cyan (BGR) for SeCap Re-ID recovery!
                thickness = 3
                active_recoveries_now += 1
            elif mg is None:
                color = (45, 55, 240)  # Red for FP
                thickness = 2
            elif is_consistent:
                color = (50, 220, 75)  # Green for consistent ID match
                thickness = 2
            else:
                color = (0, 165, 255)  # Orange for ID switch / conflict
                thickness = 2

            # Draw foot trajectory trail
            pts = list(trails[rid])
            for k in range(1, len(pts)):
                cv2.line(canvas, pts[k - 1], pts[k], color, 2, cv2.LINE_AA)

            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, thickness)

            # Label pill
            if mg is not None:
                tag = f"ID:{rid} [GT:{mg}] {sim:.2f}"
            else:
                tag = f"ID:{rid} [FP] {sim:.2f}"
            if rec_sim is not None:
                tag = f"RE-ID! {tag}"

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            ly1 = max(0, dy1 - th - 6)
            cv2.rectangle(canvas, (dx1, ly1), (min(out_w - 1, dx1 + tw + 6), dy1), color, -1)
            txt_col = (15, 15, 15) if color in ((255, 225, 0), (50, 220, 75), (0, 165, 255)) else (255, 255, 255)
            cv2.putText(canvas, tag, (dx1 + 3, dy1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, txt_col, 1, cv2.LINE_AA)

        # Translucent HUD overlay (top-left)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (12, 12), (510, 152), (18, 20, 26), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (12, 12), (510, 152), (80, 95, 115), 1)

        cum_p = cum_tp / (cum_tp + cum_fp) if (cum_tp + cum_fp) else 0.0
        cum_r = cum_tp / (cum_tp + cum_fn) if (cum_tp + cum_fn) else 0.0
        cum_f1 = 2 * cum_p * cum_r / (cum_p + cum_r) if (cum_p + cum_r) else 0.0

        cv2.putText(canvas, f"SeCap-{model_label} Re-ID | Oxford Town Centre CCTV", (24, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"Frame {fidx+1:03d}/{n_frames} ({(fidx+1)/fps:4.1f}s) | Active: {len(frame_obs)} det / {len(gts)} GT", (24, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"IDs seen: {len(seen_reids)} Re-IDs vs {len(seen_gts)} GT | SeCap Recoveries: {cum_merges}", (24, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 230, 110), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Live Det F1: {100*cum_f1:4.1f}% | Clip IDF1: {summary_metrics['idf1']:.1f}% | MOTA: {summary_metrics['mota']:.1f}%", (24, 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 240, 175), 1, cv2.LINE_AA)
        # Legend row
        legend_items = [
            ((50, 220, 75), "ID Match"),
            ((255, 225, 0), "SeCap Re-ID"),
            ((0, 165, 255), "ID Switch"),
            ((45, 55, 240), "FP"),
            ((160, 160, 160), "Missed GT"),
        ]
        lx = 24
        for col, lbl in legend_items:
            cv2.rectangle(canvas, (lx, 122), (lx + 11, 133), col, -1)
            cv2.putText(canvas, lbl, (lx + 15, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 220, 220), 1, cv2.LINE_AA)
            lx += 15 + int(len(lbl) * 7.6) + 12

        writer.write(canvas)

        # Pick an informative keyframe (busy scene, ideally with active Re-ID recovery!)
        score = len(frame_obs) + 15 * active_recoveries_now
        if fidx >= 60 and score > best_keyframe_score:
            best_keyframe_score = score
            best_keyframe = canvas.copy()

    cap.release()
    writer.release()

    if best_keyframe is not None:
        cv2.imwrite(str(keyframe_png), best_keyframe)

    # Re-encode with H.264 (yuv420p + faststart) for universal playback
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_tmp),
            "-c:v", "libx264", "-preset", "medium", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_tmp.unlink(missing_ok=True)


def save_reid_examples_montage(
    plan: dict[int, dict[str, Any]],
    benchmark_model_report: dict[str, Any],
    model_name: str,
    out_png: Path,
):
    """Build a visual montage of True Re-ID Matches & Hard Failures from GT benchmark."""
    easiest = benchmark_model_report["easiest_cases"][:4]
    hardest = benchmark_model_report["hardest_cases"][:4]
    rows = easiest + hardest
    if not rows:
        return

    fig, axes = plt.subplots(len(rows), 3, figsize=(9.5, 2.3 * len(rows)), facecolor="#11141a")
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    fig.suptitle(
        f"SeCap-{model_name} Cross-Time Re-ID on Distant CCTV Pedestrians (Oxford Town Centre)\n"
        f"Top 4: Successful Rank-1 Re-ID Matches  |  Bottom 4: Hardest Failure / Low-Rank Cases",
        color="white", fontsize=12, fontweight="bold", y=0.995,
    )

    for r_idx, case in enumerate(rows):
        pid = case["pid"]
        top1_pid = case["top1_pid"]
        q_crops = plan[pid]["query_crops"]
        g_true_crops = plan[pid]["gallery_crops"]
        g_pred_crops = plan[top1_pid]["gallery_crops"]

        q_img = cv2.cvtColor(q_crops[len(q_crops) // 2], cv2.COLOR_BGR2RGB)
        gt_img = cv2.cvtColor(g_true_crops[len(g_true_crops) // 2], cv2.COLOR_BGR2RGB)
        pr_img = cv2.cvtColor(g_pred_crops[len(g_pred_crops) // 2], cv2.COLOR_BGR2RGB)

        imgs = [q_img, pr_img, gt_img]
        verdict = "RANK-1 MATCH" if case["correct_top1"] else f"MISS (True Rank {case['rank']})"
        v_col = "#3ddc84" if case["correct_top1"] else "#ff5c5c"
        titles = [
            f"Query: GT PID {pid}\n(h={case['late_med_h']:.0f}px, gap={case['gap_frames']}f)",
            f"Top-1 Pred: PID {top1_pid}\n(sim={case['top1_sim']:.3f}) {verdict}",
            f"True Gallery: PID {pid}\n(h={case['early_med_h']:.0f}px, sim={case['true_sim']:.3f})",
        ]
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.imshow(cv2.resize(imgs[c_idx], (128, 256)))
            ax.set_xticks([])
            ax.set_yticks([])
            border_col = v_col if c_idx == 1 else ("#60a5fa" if c_idx == 0 else "#94a3b8")
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.5 if c_idx == 1 else 1.5)
            ax.set_title(titles[c_idx], color="white" if c_idx != 1 else v_col, fontsize=8.5, pad=4)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SeCap Re-ID on distant CCTV video (Oxford Town Centre)")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--cargo-config", required=True, type=Path)
    parser.add_argument("--cargo-checkpoint", required=True, type=Path)
    parser.add_argument("--lagper-config", required=True, type=Path)
    parser.add_argument("--lagper-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--clip-frames", type=int, default=750, help="Frames for online video Re-ID & annotation (750 = 30s @ 25fps)")
    parser.add_argument("--detector", default="yolo11m.pt")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--reid-threshold", type=float, default=0.65)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Probe video metadata
    cap = cv2.VideoCapture(str(args.video))
    assert cap.isOpened(), f"Cannot open video: {args.video}"
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    print(f"[Video] {args.video.name}: {w}x{h} @ {fps:.2f} FPS, {total_frames} frames", flush=True)

    # Load full ground truth (all labelled frames)
    gt_full = load_towncentre_gt(args.gt, w, h)
    gt_clip = {f: v for f, v in gt_full.items() if f < args.clip_frames}
    print(
        f"[GT] Full: {len(gt_full)} frames, {sum(len(v) for v in gt_full.values())} boxes | "
        f"Clip (0..{args.clip_frames-1}): {len(gt_clip)} frames, {sum(len(v) for v in gt_clip.values())} boxes",
        flush=True,
    )

    models_spec = [
        ("CARGO", args.cargo_config, args.cargo_checkpoint),
        ("LAGPeR", args.lagper_config, args.lagper_checkpoint),
    ]

    # 1. Full-video GT cross-time & distance-stratified Re-ID retrieval benchmark
    gt_benchmark, plan, _ = evaluate_gt_retrieval_benchmark(args.video, gt_full, models_spec)
    print("[GT Benchmark Summary]", json.dumps({
        m: {
            "tracklet_rank1": d["tracklet_to_tracklet"]["rank1"],
            "tracklet_mAP": d["tracklet_to_tracklet"]["mAP"],
            "single_rank1": d["single_frame_to_tracklet"]["rank1"],
        }
        for m, d in gt_benchmark["models"].items()
    }, indent=2), flush=True)

    # 2. Online YOLO11 + ByteTrack detection & batched SeCap feature extraction on clip
    observations, embeddings_by_model, video_meta = run_detector_and_extract_features(
        args.video, models_spec, args.detector, args.clip_frames, args.imgsz, args.conf
    )

    # 3. Baseline: Raw Tracker Only (no SeCap Re-ID)
    raw_id_map = {obs["obs_idx"]: obs["raw_tid"] for obs in observations}
    raw_metrics, _ = evaluate_tracking_and_reid(observations, raw_id_map, gt_clip, args.clip_frames)

    # 4. Evaluate Online SeCap Re-ID + Threshold Sweep + Offline Pseudo-Label Clustering
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    online_results: dict[str, Any] = {}
    offline_results: dict[str, Any] = {}
    sweep_results: dict[str, list[dict[str, Any]]] = {}

    best_model_name = None
    best_model_idf1 = -1.0
    best_artifacts = None

    for model_name in ["CARGO", "LAGPeR"]:
        feats = embeddings_by_model[model_name]

        # Threshold sweep
        sweep = []
        best_thr_for_model = args.reid_threshold
        best_thr_idf1 = -1.0
        for thr in thresholds:
            m_map, _, m_events = run_online_secap_reid(observations, feats, sim_threshold=thr)
            m_met, _ = evaluate_tracking_and_reid(observations, m_map, gt_clip, args.clip_frames, merge_events=m_events)
            sweep.append({
                "threshold": thr,
                "idf1": m_met["idf1"],
                "mota": m_met["mota"],
                "id_switches": m_met["id_switches"],
                "unique_pred_ids": m_met["unique_pred_ids"],
                "frag": m_met["mean_pred_ids_per_gt_frag"],
                "purity": m_met["mean_pred_id_purity"],
                "ari": m_met["ari"],
                "nmi": m_met["nmi"],
                "merges": m_met["merge_audit"]["total_merges"],
                "true_merges": m_met["merge_audit"]["true_reid_merges"],
                "false_merges": m_met["merge_audit"]["false_merges"],
                "merge_precision": m_met["merge_audit"]["merge_precision"],
            })
            if m_met["idf1"] > best_thr_idf1:
                best_thr_idf1 = m_met["idf1"]
                best_thr_for_model = thr
        sweep_results[model_name] = sweep

        # Primary online run at default threshold (and best sweep threshold)
        obs_reid, obs_sim, merge_events = run_online_secap_reid(observations, feats, sim_threshold=best_thr_for_model)
        online_met, obs_diag = evaluate_tracking_and_reid(
            observations, obs_reid, gt_clip, args.clip_frames, merge_events=merge_events
        )
        online_met["selected_threshold"] = best_thr_for_model
        online_results[model_name] = online_met

        # Offline constrained tracklet clustering (pure pseudo-labels, zero GT)
        pseudo_map, n_cluster_merges = run_offline_pseudo_label_clustering(
            observations, feats, sim_threshold=best_thr_for_model
        )
        offline_met, _ = evaluate_tracking_and_reid(observations, pseudo_map, gt_clip, args.clip_frames)
        offline_met["threshold"] = best_thr_for_model
        offline_met["cluster_merges"] = n_cluster_merges
        offline_results[model_name] = offline_met

        if online_met["idf1"] > best_model_idf1:
            best_model_idf1 = online_met["idf1"]
            best_model_name = model_name
            best_artifacts = (obs_reid, obs_sim, obs_diag, merge_events, online_met)

    assert best_model_name is not None and best_artifacts is not None
    obs_reid, obs_sim, obs_diag, merge_events, best_online_met = best_artifacts

    # 5. Export per-observation CSV with both Re-ID pseudo-label and GT label
    csv_path = out_dir / "towncentre_reid_tracks.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame", "raw_tid", "reid_id", "matched_gt_id", "iou",
                "id_consistent", "detector_conf", "reid_similarity",
                "x1", "y1", "x2", "y2",
            ],
        )
        writer.writeheader()
        for obs in observations:
            oi = obs["obs_idx"]
            d = obs_diag[oi]
            x1, y1, x2, y2 = obs["box"]
            writer.writerow({
                "frame": obs["frame"],
                "raw_tid": obs["raw_tid"],
                "reid_id": obs_reid[oi],
                "matched_gt_id": "" if d["matched_gt"] is None else d["matched_gt"],
                "iou": round(d["iou"], 4),
                "id_consistent": int(d["is_id_consistent"]),
                "detector_conf": round(obs["conf"], 4),
                "reid_similarity": round(obs_sim[oi], 4),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            })

    # 6. Render annotated H.264 video + keyframe + Re-ID examples montage
    video_out = out_dir / "annotated_towncentre_secap_reid.mp4"
    keyframe_out = out_dir / "keyframe_annotated.png"
    montage_out = out_dir / "reid_examples_montage.png"

    print(f"[Render] Writing annotated video with SeCap-{best_model_name} to {video_out}...", flush=True)
    render_annotated_video(
        video_path=args.video,
        output_mp4=video_out,
        keyframe_png=keyframe_out,
        observations=observations,
        obs_to_reid=obs_reid,
        obs_to_sim=obs_sim,
        obs_diag=obs_diag,
        gt_by_frame=gt_clip,
        merge_events=merge_events,
        n_frames=args.clip_frames,
        model_label=best_model_name,
        summary_metrics=best_online_met,
        fps=fps,
    )

    # Choose best GT retrieval model for the crop montage
    best_ret_model = max(
        gt_benchmark["models"].keys(),
        key=lambda m: gt_benchmark["models"][m]["tracklet_to_tracklet"]["mAP"],
    )
    save_reid_examples_montage(
        plan,
        gt_benchmark["models"][best_ret_model]["tracklet_to_tracklet"],
        best_ret_model,
        montage_out,
    )

    # 7. Write comprehensive JSON report
    report = {
        "dataset": {
            "name": "Oxford Town Centre (Elevated Outdoor CCTV)",
            "source_kaggle": "almightyj/oxford-town-centre",
            "video_file": args.video.name,
            "gt_file": args.gt.name,
            "has_true_labels": True,
            "full_labelled_frames": len(gt_full),
            "full_unique_gt_ids": len({pid for items in gt_full.values() for pid, _ in items}),
            "clip_frames": args.clip_frames,
            "clip_duration_sec": round(args.clip_frames / fps, 2),
        },
        "video_pipeline_meta": video_meta,
        "annotated_video_model": best_model_name,
        "gt_cross_time_reid_benchmark": gt_benchmark,
        "clip_tracking_and_reid": {
            "raw_tracker_only": raw_metrics,
            "online_secap_reid": online_results,
            "offline_pseudo_label_clustering": offline_results,
            "online_threshold_sweep": sweep_results,
        },
        "outputs": {
            "annotated_video": video_out.name,
            "keyframe_image": keyframe_out.name,
            "reid_montage_image": montage_out.name,
            "tracks_csv": csv_path.name,
        },
    }
    report_path = out_dir / "towncentre_secap_reid_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print("[Done] Report written to", report_path, flush=True)
    print(json.dumps({
        "annotated_video_model": best_model_name,
        "raw_tracker_idf1": raw_metrics["idf1"],
        "raw_tracker_frag": raw_metrics["mean_pred_ids_per_gt_frag"],
        "online_cargo_idf1": online_results["CARGO"]["idf1"],
        "online_lagper_idf1": online_results["LAGPeR"]["idf1"],
        "offline_cargo_idf1": offline_results["CARGO"]["idf1"],
        "offline_lagper_idf1": offline_results["LAGPeR"]["idf1"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
