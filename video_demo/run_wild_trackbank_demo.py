"""Run the upgraded SeCap TrackBank on in-the-wild videos that have NO ground truth.

Designed for Kaggle (T4 GPU). For every video and for BOTH SeCap checkpoints (CARGO, LAGPeR):

  * YOLO detection + raw ByteTrack baseline (shared across checkpoints)
  * batched SeCap embedding extraction on every detected person crop
  * legacy greedy re-ID baseline vs. the production ``demo.app.TrackBank``
  * a tau sweep of TrackBank (unique identities, recoveries, consolidations)
  * a GT-free annotated H.264 video + keyframe + JSON telemetry

Without ground truth we report unsupervised fragmentation proxies instead of IDF1:
unique identities, peak concurrent people (a hard lower bound on the true head count),
IDs / peak ratio, short-lived (<15 frame) identity fragments and mean frames per identity.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video_demo.run_gt_trackbank_eval import (  # noqa: E402
    cumulative_ids_series,
    detect_and_bytetrack,
    extract_video_embeddings,
    run_old_greedy_reid,
    run_trackbank_reid,
)

TAU_SWEEP = [0.38, 0.45, 0.52, 0.58, 0.65, 0.72]
SHORT_TRACK_FRAMES = 15


def fragmentation_stats(by_frame: dict[int, list], n_frames: int) -> dict:
    """Unsupervised identity-fragmentation proxies for any {frame: [(id, box)]} prediction."""
    frames_per_id: dict[int, int] = {}
    peak = 0
    for fidx in range(n_frames):
        entries = by_frame.get(fidx, [])
        peak = max(peak, len(entries))
        for pid, _ in entries:
            frames_per_id[pid] = frames_per_id.get(pid, 0) + 1
    uniq = len(frames_per_id)
    short = sum(1 for v in frames_per_id.values() if v < SHORT_TRACK_FRAMES)
    mean_len = sum(frames_per_id.values()) / uniq if uniq else 0.0
    return {
        "unique_ids": uniq,
        "peak_concurrent": peak,
        "ids_per_peak": round(uniq / peak, 2) if peak else 0.0,
        "short_fragments": short,
        "stable_ids": uniq - short,
        "mean_frames_per_id": round(mean_len, 1),
    }


def render_wild_video(
    video_path: Path,
    hits_by_frame: list,
    cum_ids: list[int],
    cum_recov: list[int],
    *,
    title: str,
    model_name: str,
    sim_threshold: float,
    out_mp4: Path,
    keyframe_jpg: Path,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) // 2 * 2
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) // 2 * 2
    raw_mp4 = out_mp4.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    palette = [
        (100, 255, 160), (255, 190, 90), (120, 160, 255), (90, 230, 255), (255, 120, 200),
        (170, 255, 120), (255, 150, 120), (200, 140, 255), (120, 255, 230), (255, 230, 120),
    ]
    n_frames = len(hits_by_frame)
    best_kf, best_score = None, -1
    kf_min = int(n_frames * 0.2)
    for fidx in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        frame = frame[:h, :w]
        active = 0
        for (x1, y1, x2, y2), label, score, matched in hits_by_frame[fidx]:
            if not matched:
                color, caption, thick = (90, 178, 255), f"? {score:.2f}", 1
            else:
                active += 1
                pid = int(label.split()[-1]) if label.startswith("Person ") else 0
                color = palette[pid % len(palette)]
                caption, thick = f"P{pid} {score:.2f}", 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(th + 6, y1 - 3)
            cv2.rectangle(frame, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), (10, 18, 16), -1)
            cv2.putText(frame, caption, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        hud_w = min(w - 16, 640)
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + hud_w, 58), (8, 15, 22), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.rectangle(frame, (8, 8), (8 + hud_w, 58), (56, 189, 248), 1)
        cv2.putText(
            frame,
            f"SeCap-{model_name.upper()} TrackBank | {title} | Frame {fidx + 1}/{n_frames}",
            (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 246, 252), 1, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Active {active} | Unique IDs {cum_ids[fidx]} | Re-ID recoveries {cum_recov[fidx]} | tau={sim_threshold:.2f}",
            (16, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (168, 198, 220), 1, cv2.LINE_AA,
        )
        writer.write(frame)
        if fidx >= kf_min and active > best_score:
            best_score, best_kf = active, frame.copy()
    cap.release()
    writer.release()
    if best_kf is not None:
        cv2.imwrite(str(keyframe_jpg), best_kf, [cv2.IMWRITE_JPEG_QUALITY, 90])

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(raw_mp4), "-c:v", "libx264", "-preset", "fast", "-crf", "22",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            raw_mp4.unlink(missing_ok=True)
            return
        print(f"  [warn] ffmpeg failed: {proc.stderr[-300:]}", flush=True)
    raw_mp4.replace(out_mp4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", action="append", required=True, help="KEY=PATH (repeatable)")
    ap.add_argument("--cargo-config", type=Path, required=True)
    ap.add_argument("--cargo-checkpoint", type=Path, required=True)
    ap.add_argument("--lagper-config", type=Path, required=True)
    ap.add_argument("--lagper-checkpoint", type=Path, required=True)
    ap.add_argument("--detector", default="yolo11m.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--min-box-px", type=int, default=28)
    ap.add_argument("--render-tau", type=float, default=0.55)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "cargo": (args.cargo_config, args.cargo_checkpoint),
        "lagper": (args.lagper_config, args.lagper_checkpoint),
    }
    report: dict = {
        "kind": "wild-trackbank",
        "detector": args.detector,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "min_box_px": args.min_box_px,
        "render_tau": args.render_tau,
        "tau_sweep": TAU_SWEEP,
        "legacy_greedy_tau": 0.58,
        "short_track_frames": SHORT_TRACK_FRAMES,
        "videos": {},
    }
    t_all = time.time()
    for spec in args.video:
        key, _, path_str = spec.partition("=")
        video_path = Path(path_str)
        print(f"\n=== {key}: {video_path} ===", flush=True)
        meta, frames_det, bt_by_frame = detect_and_bytetrack(
            video_path, args.detector, [0], args.imgsz, args.conf, args.min_box_px, None
        )
        n_frames = meta["frames"]
        shape = (meta["height"], meta["width"])
        bt = fragmentation_stats(bt_by_frame, n_frames)
        bt["cum_ids"] = cumulative_ids_series(bt_by_frame, n_frames)
        entry: dict = {"key": key, "meta": meta, "bytetrack": bt, "models": {}}

        for model_name, (cfg_path, ckpt_path) in models.items():
            embs, embed_s = extract_video_embeddings(video_path, frames_det, model_name, cfg_path, ckpt_path)
            old = run_old_greedy_reid(frames_det, embs, sim_threshold=0.58)
            old_stats = fragmentation_stats(old, n_frames)
            old_stats["cum_ids"] = cumulative_ids_series(old, n_frames)

            sweep = []
            chosen = None
            for tau in sorted(set(TAU_SWEEP + [args.render_tau])):
                res = run_trackbank_reid(frames_det, embs, shape, tau, f"{key}-{model_name}")
                frag = fragmentation_stats(res["pred_by_frame"], n_frames)
                row = {
                    "tau": tau,
                    **frag,
                    "reid_recoveries": res["reid_recoveries"],
                    "consolidations": res["consolidations"],
                    "mean_similarity": res["mean_similarity"],
                    "tentative_filtered": res["tentative_filtered"],
                }
                sweep.append(row)
                print(f"  [{model_name}] tau={tau:.2f}: IDs={frag['unique_ids']} peak={frag['peak_concurrent']} "
                      f"short={frag['short_fragments']} recov={res['reid_recoveries']}", flush=True)
                if abs(tau - args.render_tau) < 1e-9:
                    chosen = (res, row)
            assert chosen is not None
            res, row = chosen

            stem = f"{key}_{model_name}"
            out_mp4 = args.output_dir / f"{stem}.mp4"
            kf = args.output_dir / f"{stem}_keyframe.jpg"
            t_r = time.time()
            render_wild_video(
                video_path, res["hits_by_frame"], res["cum_ids_per_frame"], res["cum_recov_per_frame"],
                title=key, model_name=model_name, sim_threshold=args.render_tau, out_mp4=out_mp4, keyframe_jpg=kf,
            )
            active_series = [sum(1 for _, _, _, m in hits if m) for hits in res["hits_by_frame"]]
            entry["models"][model_name] = {
                "embed_seconds": embed_s,
                "render_seconds": round(time.time() - t_r, 2),
                "output_video": out_mp4.name,
                "keyframe": kf.name,
                "trackbank": row,
                "legacy_greedy": old_stats,
                "sweep": sweep,
                "timeline": {
                    "cum_ids_trackbank": res["cum_ids_per_frame"],
                    "cum_recoveries": res["cum_recov_per_frame"],
                    "active": active_series,
                },
            }
        report["videos"][key] = entry
    report["total_seconds"] = round(time.time() - t_all, 1)
    (args.output_dir / "wild_trackbank_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"DONE in {report['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
