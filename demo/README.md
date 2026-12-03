# SeCap Re-ID Command Center (Local Web Demo)

This folder contains the unified single-page browser demo (`demo/app.py` + `demo/web/`) combining:

- **Demo showcase (`/#showcase`):** Interactive chooser for all Kaggle-annotated H.264 videos (Ground-Truth VisDrone & Oxford Town Centre TrackBank runs, in-the-wild WhatsApp clips, and earlier MARS/VisDrone/CCTV demos) with synchronized playback-cursor plots, threshold sweeps, and comparison tables.
- **Reproduced results (`/#results`):** Native CARGO, LAGPeR, and zero-shot Oxford Town Centre benchmark tables.
- **Live workbench (`/#search`, `/#video`, `/#live`, `/#tasks`):** Local multi-task gallery retrieval, batch video annotation, and live multi-camera walls powered by the same `TrackBank` tracker.

## Key capabilities

- **Multi-task queue & activity center (`/api/tasks`):** Run gallery retrieval, batch video annotation, and multiple live camera streams concurrently on a bounded background worker pool (`--workers`, default `2`) + dedicated live stream threads. Supports cooperative cancellation (`Stop` / `Stop all active`), progress & ETA tracking, task history filtering, and cleanup (`Clear finished` / `DELETE /api/tasks/<id>`).
- **Gallery retrieval & model comparison:** Upload images/folders or pass local server paths. Choose `CARGO`, `LAGPeR`, or **Compare CARGO vs LAGPeR** side by side with visual thumbnail grids, similarity bars, lightbox inspection, and JSON report export.
- **Batch video analysis:** Upload multiple videos or pass local paths in either **Self-contained tracking** (EMA + multi-view bank + IoU continuity) or **Gallery-guided Re-ID** mode. Configurable similarity threshold, YOLO confidence, frame stride, max frames, and min box size. Outputs H.264 (`yuv420p` + `+faststart`) MP4s played inline via HTTP `Range` streaming, plus per-video JSON analytics.
- **Live multi-camera wall:** Auto-scan local webcams or open multiple RTSP / local video feeds at once, with optional **Shared cross-camera identity bank**, auto-reconnect on dropped frames, per-camera JPEG snapshots, live ID-bank reset, and per-stream stop controls.
- **Structured exception handling:** Consistent JSON error contracts (`{ ok, code, error, hint }`) across validation, missing checkpoints, unreadable media/streams, CUDA OOM auto-batch-backoff, and FFmpeg fallback—surfaced cleanly in inline alerts and toast notifications.

## Setup & run

Model checkpoints are deliberately excluded from Git. Extract both reproduced checkpoints (`CARGO` and `LAGPeR`) from the archive (or let `demo/app.py` auto-detect `checkpoints/CARGO/` and `checkpoints/LAGPeR/`):

```bash
uv run python demo/setup_artifacts.py
```

Install dependencies and launch the unified demo:

```bash
uv sync
uv run demo/app.py --host 0.0.0.0 --port 8000 --workers 2
```

Open `http://localhost:8000` (legacy `/results.html` and `/demos/index.html` links automatically redirect into the unified page).

### CLI flags

- `--host` / `--port` — bind address (default `127.0.0.1:8000`)
- `--workers` — concurrent offline worker threads for retrieval & batch video jobs (default `2`)
- `--cargo-config`, `--cargo-checkpoint`, `--lagper-config`, `--lagper-checkpoint` — custom checkpoint paths
- `--detector` — Ultralytics YOLO weights (default `yolo11n.pt`)

All uploads, thumbnails, reports, and annotated videos remain local under `demo/outputs/tasks/`.

---

# Legacy FastReID CLI demo

We provide a command line tool to run a simple demo of builtin models.

You can run this command to get cosine similarites between different images

```bash
CUDA_VISIBLE_DEVICES=5 python demo/visualize_result.py --config-file logs/dukemtmc/mgn_R50-ibn/config.yaml \
--parallel --vis-label --dataset-name DukeMTMC --output logs/mgn_duke_vis \
--opts MODEL.WEIGHTS logs/dukemtmc/mgn_R50-ibn/model_final.pth


CUDA_VISIBLE_DEVICES=4 python demo/visualize_result.py --config-file logs/GAReID/Vit_base_new/config.yaml --parallel --vis-label --dataset-name GAReID_G2A --output VDT-AGPRID/logs/GAReID/G2A_baseline --opts MODEL.WEIGHTS logs/GAReID/Vit_base_new/model_final.pth

CUDA_VISIBLE_DEVICES=5 python demo/visualize_result.py --config-file logs/GAReID/VQD_128/config.yaml --parallel --vis-label --dataset-name GAReID_G2A --output VDT-AGPRID/logs/GAReID/G2A_ours --opts MODEL.WEIGHTS logs/GAReID/VQD_128/model_final.pth

CUDA_VISIBLE_DEVICES=4 python demo/visualize_result.py --config-file logs/GAReID/Vit_base_new/config.yaml --parallel --vis-label --dataset-name GAReID_A2GG --output VDT-AGPRID/logs/GAReID/A2GG_baseline --opts MODEL.WEIGHTS logs/GAReID/Vit_base_new/model_final.pth

CUDA_VISIBLE_DEVICES=5 python demo/visualize_result.py --config-file logs/GAReID/VQD_128/config.yaml --parallel --vis-label --dataset-name GAReID_A2GG --output VDT-AGPRID/logs/GAReID/A2GG_ours --opts MODEL.WEIGHTS logs/GAReID/VQD_128/model_final.pth

CUDA_VISIBLE_DEVICES=4 python demo/visualize_result.py --config-file logs/GAReID/Vit_base_new/config.yaml --parallel --vis-label --dataset-name GAReID_G2AA --output VDT-AGPRID/logs/GAReID/G2AA_baseline --opts MODEL.WEIGHTS logs/GAReID/Vit_base_new/model_final.pth

CUDA_VISIBLE_DEVICES=5 python demo/visualize_result.py --config-file logs/GAReID/VQD_128/config.yaml --parallel --vis-label --dataset-name GAReID_G2AA --output VDT-AGPRID/logs/GAReID/G2AA_ours --opts MODEL.WEIGHTS logs/GAReID/VQD_128/model_final.pth

CUDA_VISIBLE_DEVICES=6 python demo/visualize_result.py --config-file logs/GAReID/Vit_base_new/config.yaml --parallel --vis-label --dataset-name GAReID_G2AG --output VDT-AGPRID/logs/GAReID/G2AG_baseline --opts MODEL.WEIGHTS logs/GAReID/Vit_base_new/model_final.pth

CUDA_VISIBLE_DEVICES=6 python demo/visualize_result.py --config-file logs/GAReID/VQD_128/config.yaml --parallel --vis-label --dataset-name GAReID_G2AG --output VDT-AGPRID/logs/GAReID/G2AG_ours --opts MODEL.WEIGHTS logs/GAReID/VQD_128/model_final.pth


CUDA_VISIBLE_DEVICES=6 python demo/visualize_result.py --config-file logs/AGReID/sbs_vit_base/config.yaml --parallel --vis-label --dataset-name AG_ReID --output VDT-AGPRID/logs/AG_ReID/AG_baseline --opts MODEL.WEIGHTS logs/AGReID/sbs_vit_base/model_final.pth

CUDA_VISIBLE_DEVICES=5 python demo/visualize_result.py --config-file logs/AGReID/VQD_128_10view/config.yaml --parallel --vis-label --dataset-name AG_ReID --output VDT-AGPRID/logs/AG_ReID/AG_ours --opts MODEL.WEIGHTS logs/AGReID/VQD_128_10view/model_final.pth

CUDA_VISIBLE_DEVICES=4 python demo/visualize_result.py --config-file logs/AGReID/VQD_128_10view/config.yaml --parallel --vis-label --dataset-name AG_ReID_G2A --output VDT-AGPRID/logs/AGReID/GA_ours --opts MODEL.WEIGHTS logs/AGReID/VQD_128_10view/model_final.pth

CUDA_VISIBLE_DEVICES=6 python demo/visualize_result.py --config-file logs/AGReID/sbs_vit_base/config.yaml --parallel --vis-label --dataset-name AG_ReID_G2A --output VDT-AGPRID/logs/AGReID/GA_baseline --opts MODEL.WEIGHTS logs/AGReID/sbs_vit_base/model_final.pth


CUDA_VISIBLE_DEVICES=0 python demo/visualize_result.py --config-file logs/CARGO/secap_64/config.yaml --parallel --vis-label --dataset-name CARGO_AA --output VDT-AGPRID/logs/CARGO/secap_64 --opts MODEL.WEIGHTS logs/CARGO/secap_64/model_best.pth

CUDA_VISIBLE_DEVICES=0 python demo/visualize_tSNE.py --config-file logs/GAReID/VQD_128/config.yaml --vis-label --dataset-name GAReID --output VDT-AGPRID/logs/GAReID/tSNE --opts MODEL.WEIGHTS logs/GAReID/VQD_128/model_best.pth DATALOADER.NUM_INSTANCE 32 SOLVER.IMS_PER_BATCH 64

CUDA_VISIBLE_DEVICES=1 python demo/visualize_tSNE.py --config-file logs/GAReID/Vit_base/config.yaml --vis-label --dataset-name GAReID --output VDT-AGPRID/logs/GAReID/tSNE/vit --opts MODEL.WEIGHTS logs/GAReID/Vit_base/model_best.pth DATALOADER.NUM_INSTANCE 32 SOLVER.IMS_PER_BATCH 64

```
