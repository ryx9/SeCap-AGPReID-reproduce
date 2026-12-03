"""Build the private Kaggle notebook that runs the multi-camera split-screen TrackBank demo on ETH WILDTRACK.

Inputs on Kaggle:
  * `rizwanabdullah05/secap-reproduction-artifacts`  (CARGO + LAGPeR checkpoints/configs)
  * `ngphmng/wildtrack-dataset`                      (ETH Zurich WILDTRACK 7-camera synchronized dataset)

Source files are taken from the working tree so uncommitted changes are bundled.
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
OUT = ROOT / "kaggle/multicam_trackbank_notebook"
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
        "video_demo/run_multicam_trackbank_demo.py",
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


code = f'''import base64, hashlib, io, tarfile
from pathlib import Path

payload = base64.b64decode({encoded!r})
assert hashlib.sha256(payload).hexdigest() == {digest!r}

repo = Path('/tmp/secap-multicam-trackbank')
repo.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(payload)) as bundle:
    bundle.extractall(repo, filter='data')

ns = {{'__name__': 'secap_multicam_trackbank_runtime'}}
exec(compile((repo / 'kaggle/runtime.py').read_text(), 'runtime.py', 'exec'), ns)
ns['REPO'] = repo
ns['ART'] = Path('/tmp/secap-multicam-trackbank-runtime')
ns['ART'].mkdir(exist_ok=True)

py = ns['install_environment']()
ns['run'](['uv', 'pip', 'install', '--python', py, 'ultralytics==8.3.0', 'lapx==0.5.11'])

cargo_ckpt = next(Path('/kaggle/input').rglob('checkpoints/CARGO/model_best.pth'))
lagper_ckpt = next(Path('/kaggle/input').rglob('checkpoints/LAGPeR/model_best.pth'))
art_root = cargo_ckpt.parents[2]

wt_ann = next(p for p in Path('/kaggle/input').rglob('annotations_positions') if p.is_dir())
wt_root = wt_ann.parent
print('WILDTRACK_ROOT', wt_root, flush=True)

out_dir = Path('/kaggle/working/secap_multicam_trackbank')
out_dir.mkdir(exist_ok=True)

cmd = [
    py, 'video_demo/run_multicam_trackbank_demo.py',
    '--data-root', wt_root,
    '--cam-a', '1',
    '--cam-b', '6',
    '--max-frames', '400',
    '--render-fps', '8',
    '--cargo-config', art_root / 'CARGO/config.yaml',
    '--cargo-checkpoint', cargo_ckpt,
    '--lagper-config', art_root / 'LAGPeR/config.yaml',
    '--lagper-checkpoint', lagper_ckpt,
    '--output-dir', out_dir,
]
ns['run'](cmd, cwd=repo)

for p in sorted(out_dir.iterdir()):
    print(f'OUTPUT_FILE {{p.name}} ({{p.stat().st_size / 1e6:.2f}} MB)', flush=True)
'''

cells = [
    cell(
        "markdown",
        "# SeCap Multi-Camera Split-Screen TrackBank Demo (ETH WILDTRACK C1 + C6)\n\n"
        "Evaluates both **LAGPeR** and **CARGO** checkpoints on synchronized 1080p cameras C1 and C6 "
        "from ETH WILDTRACK (400 frames with full cross-camera ground truth): GT cross-camera retrieval "
        "(Rank-1/Rank-5/mAP), shared `demo.app.TrackBank` vs legacy greedy shared bank vs independent "
        "ByteTrack (MTMC-IDF1, cross-camera ID agreement, link precision), and renders side-by-side "
        "split-screen H.264 MP4s + keyframes + `multicam_trackbank_report.json`.",
    ),
    cell("code", code),
]
for idx, c in enumerate(cells):
    c["id"] = f"secap-multicam-tb-{idx}"

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    "cells": cells,
}
(OUT / "secap_multicam_trackbank_demo.ipynb").write_text(json.dumps(notebook, indent=1) + "\n")

metadata = {
    "id": "rizwanabdullah05/secap-multi-camera-split-screen-trackbank-demo",
    "title": "SeCap Multi-Camera Split-Screen TrackBank Demo",
    "code_file": "secap_multicam_trackbank_demo.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "machine_shape": "NvidiaTeslaT4",
    "dataset_sources": [
        "rizwanabdullah05/secap-reproduction-artifacts",
        "ngphmng/wildtrack-dataset",
    ],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}
(OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print("Built", OUT, f"(payload {len(payload) / 1e3:.1f} KB)")
