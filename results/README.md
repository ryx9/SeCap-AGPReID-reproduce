# Result layout

- `video-demos/`: curated, shareable H.264 annotated demo videos and compact
  JSON reports (`gt-trackbank-v1/`, `whatsapp-trackbank-v1/`, `towncentre-reid-v1/`,
  `visdrone-human-v6/`, `mars-v1/`, `qualitative-v3/`), all presented inside the
  unified single-page app via `uv run demo/app.py`.
- `secap-evaluation-v10/`: curated model-evaluation metrics and failure audits.
- `reproduction/`: compact training summaries and curves.
- `raw/`: local Kaggle downloads retained for provenance and intentionally not
  version-controlled.

Large archives are in `artifacts/archives/`, while model checkpoints remain in
`checkpoints/`. Neither is committed to Git.
