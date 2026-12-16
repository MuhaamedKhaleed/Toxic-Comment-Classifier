# Toxic Comment Classifier

A local binary-toxicity classifier with an offline data validator and explicit training/inference commands. This version fixes unsafe archive validation, implicit training on import, and a scalar regression head that did not match the binary task. The working model route is a fine-tuned DistilBERT.

## Results (honest)

- **Held-out evaluation (4 Dec 2026):** DistilBERT fully fine-tuned on 60,000 Civil Comments train-split comments (30k per class), scored on the official test split the model never saw. **Balanced 10,000 comments: F1 0.891, precision 0.873, recall 0.909, AUROC 0.958.** Natural prevalence (30,000 comments, 7.8% toxic): F1 0.523, precision 0.368, recall 0.903, AUROC 0.957. The earlier demo model scored F1 0.812 / AUROC 0.883 on the same balanced slice. Setup and caveats: `docs/large-heldout-eval.md`; script: `scripts/train_large.py`.
- Earlier small runs, for history only (300 balanced development comments, validation split): fresh-clone CPU run F1 0.8012, precision 0.7135, recall 0.9133, AUROC 0.8725 (25 Nov 2026); separate Kaggle CPU run F1 0.7754, AUROC 0.8822.
- Still one run and one seed, binary `toxic` only, not calibrated, no subgroup analysis. Low precision at natural prevalence at threshold 0.5.
- 25 tests, 94% statement coverage, including a real optimizer epoch on a tiny DistilBERT with changed weights and safetensors reload. Coverage is not toxicity accuracy.

![Held-out confusion matrices](docs/figures/toxic-confusion.png)

![Before vs after the larger training run](docs/figures/toxic-metrics.png)

The same model scored two ways: a balanced 10,000-comment slice, and the natural 30,000-comment mix where only 7.8% are toxic. The second panel is why precision drops to 0.37 at the 0.5 cutoff on real-world mix. Raw numbers: `docs/large-heldout-eval.json`.

![Live demo output for its toxic example](docs/figures/demo-example-2.png)

The live demo on its built-in example-2 comment: the model scores it 1.00 and flags it. This is `demo/app.py` running the same weights as the link above.

## Live demo

Try it in the browser: https://toxic-comment-classifier-demo.streamlit.app/ (code: https://github.com/MuhaamedKhaleed/toxic-comment-demo). Type a comment or use the example buttons to get a toxic score. The weights behind the demo (the 60,000-comment model from the held-out evaluation above, hosted for demo use only) are at https://huggingface.co/muhamedkhaleed/toxic-distilbert. The app source is in [`demo/`](demo/) in this repository. Run it yourself:

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r demo/requirements.txt     # streamlit, torch, transformers
streamlit run demo/app.py
```

Same caveat as above: a small development slice, not a held-out benchmark, and the score is not calibrated. Not for moderation decisions.

## Quickstart (fresh clone, about 2 minutes)

Needs Python 3.11 or 3.12 (locked wheels have no 3.13+ build), internet for the first install/downloads, ~2 GB free RAM.

```sh
uv sync --python 3.11 --locked --extra dev --extra ml
uv run --no-sync python scripts/fetch_encoder.py --output ./encoder                      # pinned DistilBERT, Apache-2.0
uv run --with pyarrow==19.0.1 python scripts/fetch_real_data.py --output ./real-source   # ~21 MB Civil Comments validation
uv run --with pyarrow==19.0.1 python scripts/distilbert_pilot.py --data ./real-source --encoder ./encoder --output ./toxic-out --per-class 200 --epochs 2
uv run --no-sync toxic-comments predict --text "have a lovely day" --model-dir ./toxic-out/best-model
```

A small 60-per-class, 1-epoch run finishes in ~25 s (dev F1 0.71, weak). More `--per-class`/`--epochs` is the main knob. Offline data checks need no ML stack: `toxic-comments check-data --data YOUR.csv` (also reads a ZIP containing exactly one `train.csv`, rejecting unsafe paths).

## Limits

- No stratified held-out evaluation, subgroup/fairness analysis, calibration or latency measurement. A returned score is not calibrated.
- Training uses your supplied local artifacts only; nothing is downloaded implicitly, and old one-output regression checkpoints are incompatible.
- On free Kaggle/Colab notebooks the locked environment does not install (no `torch==2.4.1+cpu` wheel there); use the preinstalled Python/torch/transformers route documented in `docs/distilbert-pilot.md`.
- Verified on Linux x86_64; the container is a data-check image without the ML stack. Free hosted CI runs tests, lint, CLI and the Docker build.
- No moderation policy, deployment, release or dataset/model redistribution.

## License

MIT for the new project-owned code (see `LICENSE` and `LICENSE-SCOPE.md`). Third-party models, datasets and historical code keep their own terms; rights review is still required before redistribution. Details and evidence: `docs/verification.md`, `docs/distilbert-pilot.md`, `docs/real-data.md`, `CHANGELOG.md`.
