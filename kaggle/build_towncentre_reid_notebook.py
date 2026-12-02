"""Build the private Kaggle Oxford Town Centre distant CCTV SeCap Re-ID notebook."""
import base64
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle/towncentre_reid_notebook"
OUT.mkdir(exist_ok=True)

raw = subprocess.check_output(["git", "archive", "HEAD", "fastreid", "configs", "LICENSE"], cwd=ROOT)
blob = io.BytesIO()
with tarfile.open(fileobj=blob, mode="w:gz") as dest:
    with tarfile.open(fileobj=io.BytesIO(raw)) as src:
        for member in src:
            if not member.name.endswith((".so", ".pyc", ".c")):
                dest.addfile(member, src.extractfile(member) if member.isfile() else None)
    for path in [
        ROOT / "kaggle/runtime.py",
        ROOT / "kaggle/requirements-training.txt",
        ROOT / "video_demo/run_towncentre_secap_reid.py",
    ]:
        dest.add(path, arcname=str(path.relative_to(ROOT)))

payload = blob.getvalue()
encoded = base64.b64encode(payload).decode()
digest = hashlib.sha256(payload).hexdigest()


def cell(kind: str, source: str) -> dict:
    result = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


code = f'''import base64, hashlib, io, json, tarfile
from pathlib import Path

payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}

repo = Path('/tmp/secap-towncentre')
repo.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(payload)) as bundle:
    bundle.extractall(repo, filter='data')

ns = {{'__name__': 'secap_towncentre_runtime'}}
exec(compile((repo / 'kaggle/runtime.py').read_text(), 'runtime.py', 'exec'), ns)
ns['REPO'] = repo
ns['ART'] = Path('/kaggle/working/secap-towncentre-runtime')
ns['ART'].mkdir(exist_ok=True)

py = ns['install_environment']()
ns['run'](['uv', 'pip', 'install', '--python', py, 'ultralytics==8.3.0', 'lapx==0.5.11'])

cargo_ckpt = next(Path('/kaggle/input').rglob('checkpoints/CARGO/model_best.pth'))
lagper_ckpt = next(Path('/kaggle/input').rglob('checkpoints/LAGPeR/model_best.pth'))
art_root = cargo_ckpt.parents[2]

video_path = next(Path('/kaggle/input').rglob('TownCentreXVID.mp4'))
gt_path = next(Path('/kaggle/input').rglob('TownCentre-groundtruth.top'))
print('SECAP_INPUTS', video_path, gt_path, art_root, flush=True)

out_dir = Path('/kaggle/working/secap_towncentre_reid')
out_dir.mkdir(exist_ok=True)

ns['run']([
    py, 'video_demo/run_towncentre_secap_reid.py',
    '--video', video_path,
    '--gt', gt_path,
    '--cargo-config', art_root / 'CARGO/config.yaml',
    '--cargo-checkpoint', cargo_ckpt,
    '--lagper-config', art_root / 'LAGPeR/config.yaml',
    '--lagper-checkpoint', lagper_ckpt,
    '--output-dir', out_dir,
    '--clip-frames', '750',
    '--detector', 'yolo11m.pt',
    '--imgsz', '1280',
    '--conf', '0.25',
    '--reid-threshold', '0.65',
], cwd=repo)

for p in sorted(out_dir.iterdir()):
    print(f'OUTPUT_FILE {{p.name}} ({{p.stat().st_size / 1e6:.2f}} MB)', flush=True)
'''

cells = [
    cell(
        "markdown",
        "# SeCap Distant CCTV Video Re-ID (Oxford Town Centre)\n\n"
        "Applies reproduced **SeCap** (CARGO & LAGPeR ViT-Base checkpoints) to elevated outdoor CCTV street footage "
        "(`TownCentreXVID.mp4`, 1920x1080 @ 25 FPS) with ground-truth pedestrian IDs (`TownCentre-groundtruth.top`).\n\n"
        "- Full-video cross-time & distance-stratified GT Re-ID benchmark (CARGO vs LAGPeR)\n"
        "- Online YOLO11m + ByteTrack + SeCap Re-ID identity gallery re-association\n"
        "- Offline constrained tracklet clustering (unsupervised pseudo-label evaluation)\n"
        "- Annotated H.264 video (`annotated_towncentre_secap_reid.mp4`), keyframe & Re-ID montage",
    ),
    cell("code", code),
    cell(
        "markdown",
        "## Outputs\n\n"
        "`/kaggle/working/secap_towncentre_reid/` contains:\n"
        "- `annotated_towncentre_secap_reid.mp4` (H.264 720p annotated video)\n"
        "- `towncentre_secap_reid_report.json` (full metrics, distance stratification, threshold sweep, merge audit)\n"
        "- `keyframe_annotated.png` & `reid_examples_montage.png`\n"
        "- `towncentre_reid_tracks.csv`",
    ),
]
for idx, c in enumerate(cells):
    c["id"] = f"secap-towncentre-{idx}"

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    },
    "cells": cells,
}
(OUT / "secap_towncentre_reid.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")

metadata = {
    "id": "rizwanabdullah05/secap-towncentre-cctv-reid",
    "title": "SeCap TownCentre CCTV ReID",
    "code_file": "secap_towncentre_reid.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [
        "rizwanabdullah05/secap-reproduction-artifacts",
        "almightyj/oxford-town-centre",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Built", OUT)
