"""Build the private Kaggle notebook for Ground-Truth Video Evaluation with SeCap TrackBank.

Runs on Kaggle NvidiaTeslaT4 GPU across BOTH ground-truth video benchmarks:
  1. Oxford Town Centre CCTV (`almightyj/oxford-town-centre`)
  2. VisDrone2019-MOT-Val Aerial (`nandhanivasmalasani/visdrone2019-mot-val`)

Using BOTH SeCap checkpoints (CARGO and LAGPeR) and our upgraded `demo.app.TrackBank`
tracker, directly benchmarked against Raw ByteTrack and the legacy greedy Re-ID tracker.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle/gt_trackbank_notebook"
OUT.mkdir(exist_ok=True)

raw = subprocess.check_output(["git", "archive", "HEAD", "fastreid", "configs", "LICENSE"], cwd=ROOT)
blob = io.BytesIO()
with tarfile.open(fileobj=blob, mode="w:gz") as dest:
    with tarfile.open(fileobj=io.BytesIO(raw)) as src:
        for member in src:
            if not member.name.endswith((".so", ".pyc", ".c")):
                dest.addfile(member, src.extractfile(member) if member.isfile() else None)
    for rel in [
        "kaggle/runtime.py",
        "kaggle/requirements-training.txt",
        "demo/app.py",
        "video_demo/run_gt_trackbank_eval.py",
    ]:
        dest.add(ROOT / rel, arcname=rel)

payload = blob.getvalue()
encoded = base64.b64encode(payload).decode()
digest = hashlib.sha256(payload).hexdigest()


def cell(kind: str, source: str) -> dict:
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


code = f'''import base64, hashlib, io, tarfile, urllib.request
from pathlib import Path

payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}

repo = Path('/tmp/secap-gt-trackbank')
repo.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(payload)) as bundle:
    bundle.extractall(repo, filter='data')

ns = {{'__name__': 'secap_gt_trackbank_runtime'}}
exec(compile((repo / 'kaggle/runtime.py').read_text(), 'runtime.py', 'exec'), ns)
ns['REPO'] = repo
ns['ART'] = Path('/tmp/secap-gt-trackbank-runtime')
ns['ART'].mkdir(exist_ok=True)

py = ns['install_environment']()
ns['run'](['uv', 'pip', 'install', '--python', py, 'ultralytics==8.3.0', 'lapx==0.5.11'])

cargo_ckpt = next(Path('/kaggle/input').rglob('checkpoints/CARGO/model_best.pth'))
lagper_ckpt = next(Path('/kaggle/input').rglob('checkpoints/LAGPeR/model_best.pth'))
art_root = cargo_ckpt.parents[2]

# Discover Oxford Town Centre inputs
tc_video = next(Path('/kaggle/input').rglob('TownCentreXVID.mp4'))
tc_gt = next(Path('/kaggle/input').rglob('TownCentre-groundtruth.top'))
print('SECAP_TOWNCENTRE', tc_video, tc_gt, flush=True)

# Discover best human-heavy VisDrone2019-MOT-Val sequence (exact same rule as build_visdrone_gt_notebook.py)
anns = list(Path('/kaggle/input').rglob('annotations/*.txt'))
candidates = []
for candidate in anns:
    labels = [line.split(',') for line in candidate.read_text().splitlines() if line.strip()]
    people = sum(int(x[7]) in (1, 2) for x in labels if len(x) >= 8)
    other = sum(int(x[7]) in range(3, 11) for x in labels if len(x) >= 8)
    frames = max((int(x[0]) for x in labels if len(x) >= 8), default=0)
    if people >= 100 and frames >= 100:
        candidates.append((people / (other + 1), people, frames, candidate))
_, people_count, vd_frames, vd_ann = max(candidates)
vd_seq = next(Path('/kaggle/input').rglob('sequences/' + vd_ann.stem))
print('SECAP_VISDRONE', vd_ann.stem, people_count, vd_frames, vd_seq, flush=True)

vd_video = Path('/tmp/visdrone_human.mp4')
ns['run']([
    'ffmpeg', '-y', '-framerate', '20', '-i', vd_seq / '%07d.jpg',
    '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', vd_video,
])

vd_weights = Path('/tmp/visdrone_yolov8n_1280.pt')
urllib.request.urlretrieve(
    'https://raw.githubusercontent.com/baturalpoz06/aerial-object-detection-yolov8/main/visdrone_yolov8n_1280.pt',
    vd_weights,
)

out_dir = Path('/kaggle/working/secap_gt_trackbank')
out_dir.mkdir(exist_ok=True)

ns['run']([
    py, 'video_demo/run_gt_trackbank_eval.py',
    '--towncentre-video', tc_video,
    '--towncentre-gt', tc_gt,
    '--towncentre-frames', '750',
    '--visdrone-video', vd_video,
    '--visdrone-gt', vd_ann,
    '--visdrone-detector', vd_weights,
    '--visdrone-seq-name', vd_ann.stem,
    '--cargo-config', art_root / 'CARGO/config.yaml',
    '--cargo-checkpoint', cargo_ckpt,
    '--lagper-config', art_root / 'LAGPeR/config.yaml',
    '--lagper-checkpoint', lagper_ckpt,
    '--output-dir', out_dir,
], cwd=repo)

for p in sorted(out_dir.iterdir()):
    print(f'OUTPUT_FILE {{p.name}} ({{p.stat().st_size / 1e6:.2f}} MB)', flush=True)
'''

cells = [
    cell(
        "markdown",
        "# SeCap TrackBank Ground-Truth Video Evaluation & Annotation\n\n"
        "Tests and annotates **both ground-truth video benchmarks** on Kaggle GPU using our upgraded "
        "`demo.app.TrackBank` Re-ID tracker across **CARGO** and **LAGPeR**:\n\n"
        "1. **Oxford Town Centre CCTV** (`TownCentreXVID.mp4` + `TownCentre-groundtruth.top`)\n"
        "2. **VisDrone2019-MOT-Val Aerial** (`visdrone_human.mp4` + VisDrone MOT pedestrian annotations)\n\n"
        "Benchmarks `TrackBank` directly against **Raw ByteTrack** and the **Legacy Greedy Re-ID** baseline, "
        "runs a threshold sweep (`0.38` → `0.72`), and renders 4 H.264 annotated videos + keyframes + full JSON telemetry.",
    ),
    cell("code", code),
    cell(
        "markdown",
        "## Artifacts\n\n"
        "`/kaggle/working/secap_gt_trackbank/` contains:\n"
        "- `towncentre_trackbank_cargo.mp4` & `towncentre_trackbank_lagper.mp4`\n"
        "- `visdrone_trackbank_cargo.mp4` & `visdrone_trackbank_lagper.mp4`\n"
        "- 4 representative JPG keyframes\n"
        "- `gt_trackbank_report.json` (MOT + Re-ID metrics, baselines, threshold sweeps, and per-frame timelines)",
    ),
]
for idx, c in enumerate(cells):
    c["id"] = f"secap-gt-tb-{idx}"

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "cells": cells,
}
(OUT / "secap_gt_trackbank_eval.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")

metadata = {
    "id": "rizwanabdullah05/secap-gt-trackbank-eval",
    "title": "SeCap GT TrackBank Video Evaluation",
    "code_file": "secap_gt_trackbank_eval.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [
        "rizwanabdullah05/secap-reproduction-artifacts",
        "almightyj/oxford-town-centre",
        "nandhanivasmalasani/visdrone2019-mot-val",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Built", OUT, f"(payload {len(payload) / 1e3:.1f} KB)")
