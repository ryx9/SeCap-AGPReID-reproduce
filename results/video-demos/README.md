# Video demonstrations

Run `uv run demo/app.py` and open `http://localhost:8000` for the unified single-page
demo combining all annotated H.264 videos (Ground-Truth TrackBank benchmarks,
in-the-wild WhatsApp clips, and earlier MARS/VisDrone/TownCentre demos), synchronized
plots, reproduced benchmark tables, and the live Re-ID workbench.

## TrackBank ground-truth benchmarks (`gt-trackbank-v1/`)

Evaluates the upgraded [`demo.app.TrackBank`](../../demo/app.py) tracker on Kaggle T4
across both **VisDrone2019-MOT-Val** aerial footage and **Oxford Town Centre** CCTV
with both `CARGO` and `LAGPeR`, directly compared against raw ByteTrack and the legacy
greedy tracker (`gt_trackbank_report.json`):

- **VisDrone Aerial (`464f`, 79 GT IDs):** TrackBank LAGPeR **64.06% IDF1** (vs. legacy 57.05%, ByteTrack 59.78%); TrackBank CARGO **63.32% IDF1** (vs. legacy 56.17%).
- **Oxford Town Centre CCTV (`750f`, 47 GT IDs):** TrackBank LAGPeR **56.27% IDF1** (vs. legacy 53.10%); TrackBank CARGO **51.23% IDF1** (vs. legacy 50.23%).

## TrackBank in-the-wild WhatsApp clips (`whatsapp-trackbank-v1/`)

Full-frame-rate Kaggle T4 runs (`yolo11m.pt`, `τ = 0.55`, sweep `0.38 → 0.72` in
`wild_trackbank_report.json`) on two unlabeled outdoor clips, evaluated with unsupervised
fragmentation proxies (unique IDs vs. peak concurrent people):

- **`whatsapp_2026-11-29` (`283f`, peak 10 people):** TrackBank 15 IDs (CARGO & LAGPeR, `1.50× peak`) vs. ByteTrack 26 IDs and legacy greedy 45–58 IDs.
- **`whatsapp_2026-12-03` (`955f`, peak 6 people):** TrackBank 13–14 IDs (`2.17–2.33× peak`) vs. legacy greedy 22–31 IDs.

## MARS labelled cross-camera ReID

`mars-v1/` is the primary ReID demonstration. MARS provides known person IDs
and camera labels, so its two videos show a genuine cross-camera query/gallery
retrieval decision for each checkpoint. The result is reported in
`mars_reid_report.json` on a controlled 60-identity subset (not the official
full MARS leaderboard protocol).

| checkpoint | Rank-1 | mAP | displayed hard query |
|---|---:|---:|---|
| CARGO | 51.7% | 66.7% | PID 0106, rank 33/60 |
| LAGPeR | 73.3% | 81.2% | PID 0078, rank 29/60 |

## VisDrone human ground-truth demo

`visdrone-human-v6/` validates person detection/tracking against annotated
video. It is **not** a cross-camera identity benchmark. Its ground-truth
report records precision 79.7%, recall 65.8%, F1 72.1%, and mean dominant
tracker-ID consistency 95.9%.

## Oxford Town Centre distant CCTV Re-ID

`towncentre-reid-v1/` runs end-to-end YOLO11m + ByteTrack + SeCap Re-ID gallery
re-association and offline constrained pseudo-label clustering on elevated outdoor
CCTV footage (`almightyj/oxford-town-centre`, 1920x1080 @ 25 FPS) with ground-truth
pedestrian IDs (`TownCentre-groundtruth.top`).

- **Full-video GT cross-time retrieval (144 identities, median gap 173 frames):**
  - **SeCap-LAGPeR:** 80.56% Rank-1, 97.22% Rank-5, 88.06% mAP (distant `<155px`: 87.72% Rank-1 / 90.11% mAP)
  - **SeCap-CARGO:** 45.14% Rank-1, 68.75% Rank-5, 55.81% mAP
- **Online 750-frame (30s) CCTV tracking + SeCap Re-ID:**
  - Raw ByteTrack: 58.13% IDF1, 95.31% ARI, 1.595 tracks/GT
  - + Online SeCap-LAGPeR Re-ID (τ=0.70): **59.81% IDF1** (+1.68), **96.77% ARI**, **1.500 tracks/GT**, 80.0% GT-matched merge precision (100.0% at τ=0.75 with 59.79% IDF1)
  - Offline constrained pseudo-label clustering (LAGPeR, zero GT): 58.17% IDF1, 96.48% purity, 94.56% ARI, 97.47% NMI

## Qualitative single-video demo

`qualitative-v3/` is retained as a compact qualitative detector/tracker and
same-track similarity example. It has no external identity ground truth.
