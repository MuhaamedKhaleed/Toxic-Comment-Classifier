# Larger held-out evaluation (4 Dec 2026)

Why: earlier numbers came from 300 and 240 comment development slices. This run trains on 60,000 comments and scores on 40,000 comments the model never saw.

## Setup

- Data: Civil Comments (google/civil_comments on Hugging Face), label `toxic` = toxicity >= 0.5. Exact-text duplicates removed.
- Train: official TRAIN split, 30,000 toxic + 30,000 non-toxic comments (60,000 rows, about 40x the earlier 1,500-row sample). A separate 5,000-row dev slice from TRAIN picks the best epoch.
- Test: official TEST split (95,470 unique comments after removing any text that also appears in TRAIN). Earlier runs only sampled the validation split, so none of them saw TEST. Two slices: 10,000 balanced (5,000 per class) and 30,000 at natural prevalence (7.8% toxic).
- Model: distilbert-base-uncased, full fine-tune (no frozen layers), 2 epochs, batch 32, max length 128, AdamW lr 3e-5 with warmup and linear decay, fp16 on a free Kaggle GPU. Training took about 8.5 minutes. Threshold 0.5.
- Script: `scripts/train_large.py`. Raw numbers: `docs/large-heldout-eval.json`. The weights of this exact run replace the old ones in the demo repo only (muhamedkhaleed/toxic-distilbert, demo use, not a general release); the previous weights stay in that repo's commit history.
- Before/after: the previous demo model (muhamedkhaleed/toxic-distilbert, 1,200 training rows, frozen lower layers) was scored on the exact same test slices in the same job.

## Results (threshold 0.5)

| Slice | Model | F1 | Precision | Recall | Accuracy | ROC-AUC |
|---|---|---|---|---|---|---|
| Balanced 10,000 | previous (1,200 train rows) | 0.812 | 0.782 | 0.844 | 0.805 | 0.883 |
| Balanced 10,000 | this run (60,000 train rows) | 0.891 | 0.873 | 0.909 | 0.889 | 0.958 |
| Natural 30,000 (7.8% toxic) | previous | 0.361 | 0.229 | 0.846 | 0.765 | 0.881 |
| Natural 30,000 (7.8% toxic) | this run | 0.523 | 0.368 | 0.903 | 0.871 | 0.957 |

Dev F1 by epoch: 0.890, 0.894.

## Reading the numbers

- Balanced F1 rises from 0.81 to 0.89 and ROC-AUC from 0.88 to 0.96 on 10,000 held-out comments.
- On real-world mix (about 1 in 13 toxic) precision is low: at threshold 0.5 about 63% of flagged comments are not toxic. ROC-AUC is unchanged by prevalence (0.957), so a higher threshold would trade recall for precision. No threshold tuning was done.
- One run, one seed, no confidence intervals. Labels are averaged annotator scores. No subgroup or fairness evaluation, and the score is not a calibrated probability. Not for moderation decisions.
