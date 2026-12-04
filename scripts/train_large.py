import os; os.system("pip -q install scikit-learn pyarrow")
os.chdir("/tmp")
"""Larger DistilBERT toxicity run with a real held-out evaluation.

Train: official Civil Comments TRAIN split (balanced sample, exact-deduplicated).
Model selection: a dev slice carved from TRAIN (never the test split).
Final evaluation: official TEST split, untouched by every earlier run
(earlier runs sampled the validation split). The previous demo model is
scored on the exact same test slices for a like-for-like comparison.
"""
import argparse, json, os, random, time, urllib.request
import numpy as np, pyarrow.parquet as pq, torch
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--per-class", type=int, default=30000)
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--max-length", type=int, default=128)
ap.add_argument("--out", default="/kaggle/working/out")
ap.add_argument("--seed", type=int, default=20261204)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
BASE = "https://huggingface.co/datasets/google/civil_comments/resolve/main/data/"
FILES = ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet", "test-00000-of-00001.parquet"]
for f in FILES:
    if not os.path.exists(f):
        print("download", f, flush=True)
        urllib.request.urlretrieve(BASE + f, f)

def load(files):
    seen, rows = set(), []
    for f in files:
        for b in pq.ParquetFile(f).iter_batches(batch_size=8192, columns=["text", "toxicity"]):
            for r in b.to_pylist():
                t = " ".join(r["text"].split())
                if t and t not in seen:
                    seen.add(t); rows.append((t, int(r["toxicity"] >= 0.5)))
    return rows

rng = random.Random(a.seed)
train_all = load(FILES[:2]); rng.shuffle(train_all)
test_all = load(FILES[2:]); rng.shuffle(test_all)
train_texts = {t for t, _ in train_all}
test_all = [r for r in test_all if r[0] not in train_texts]   # no train/test text overlap
by = {0: [r for r in train_all if r[1] == 0], 1: [r for r in train_all if r[1] == 1]}
dev_n = 2500
fit = by[0][dev_n:dev_n + a.per_class] + by[1][dev_n:dev_n + a.per_class]
dev = by[0][:dev_n] + by[1][:dev_n]
rng.shuffle(fit); rng.shuffle(dev)
tb = {0: [r for r in test_all if r[1] == 0], 1: [r for r in test_all if r[1] == 1]}
n_bal = min(5000, len(tb[1]))
test_bal = tb[0][:n_bal] + tb[1][:n_bal]; rng.shuffle(test_bal)
test_nat = test_all[:30000]
info = {"train_rows_unique": len(train_all), "fit_rows": len(fit), "fit_per_class": a.per_class,
        "dev_rows": len(dev), "test_unique_rows": len(test_all),
        "test_balanced_rows": len(test_bal), "test_natural_rows": len(test_nat),
        "test_natural_toxic_share": sum(l for _, l in test_nat) / len(test_nat)}
print(info, flush=True)

dev_ = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev_, flush=True)

def metrics(y, p):
    y = np.asarray(y); pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return {"f1": 2 * tp / max(1, 2 * tp + fp + fn), "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn), "accuracy": (tp + tn) / len(y),
            "roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "n": len(y)}

@torch.inference_mode()
def predict(model, tok, rows, maxlen, bs=128):
    model.eval(); out = []
    for i in range(0, len(rows), bs):
        enc = tok([r[0] for r in rows[i:i + bs]], truncation=True, padding=True, max_length=maxlen, return_tensors="pt").to(dev_)
        with torch.autocast(device_type="cuda", enabled=dev_ == "cuda"):
            lg = model(**enc).logits.float()
        out.append(torch.softmax(lg, -1)[:, 1].cpu().numpy())
    return np.concatenate(out)

def eval_sets(model, tok, maxlen):
    return {"balanced": metrics([l for _, l in test_bal], predict(model, tok, test_bal, maxlen)),
            "natural": metrics([l for _, l in test_nat], predict(model, tok, test_nat, maxlen))}

t0 = time.time(); res = {"data": info}
# 1) previous demo model on the same test slices
old = "muhamedkhaleed/toxic-distilbert"
otok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
omodel = AutoModelForSequenceClassification.from_pretrained(old).to(dev_)
res["old_demo_model"] = {"repo": old, "max_length": 96, **eval_sets(omodel, otok, 96)}
print("old", json.dumps(res["old_demo_model"]["balanced"]), flush=True)
del omodel; torch.cuda.empty_cache()
json.dump(res, open(f"{a.out}/report.json", "w"), indent=2)

# 2) new model
tok = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased", num_labels=2).to(dev_)
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
steps = a.epochs * ((len(fit) + a.batch_size - 1) // a.batch_size)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.06 * steps)) * max(0.0, (steps - s) / steps))
scaler = torch.cuda.amp.GradScaler(enabled=dev_ == "cuda")
best, hist = -1, []
for ep in range(1, a.epochs + 1):
    model.train(); random.Random(a.seed + ep).shuffle(fit)
    for i in range(0, len(fit), a.batch_size):
        b = fit[i:i + a.batch_size]
        enc = tok([r[0] for r in b], truncation=True, padding=True, max_length=a.max_length, return_tensors="pt").to(dev_)
        y = torch.tensor([r[1] for r in b]).to(dev_)
        with torch.autocast(device_type="cuda", enabled=dev_ == "cuda"):
            loss = model(**enc, labels=y).loss
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        if (i // a.batch_size) % 200 == 0:
            print(f"ep{ep} step{i // a.batch_size} loss {loss.item():.4f} t={time.time() - t0:.0f}s", flush=True)
    dm = metrics([l for _, l in dev], predict(model, tok, dev, a.max_length))
    hist.append({"epoch": ep, **dm}); print("dev", ep, json.dumps(dm), flush=True)
    if dm["f1"] > best:
        best = dm["f1"]; torch.save({k: v.cpu() for k, v in model.state_dict().items()}, "/tmp/best.pt")
model.load_state_dict(torch.load("/tmp/best.pt")); model.to(dev_)
model.save_pretrained("/kaggle/working/model", safe_serialization=True); tok.save_pretrained("/kaggle/working/model")
res["new_model"] = {"max_length": a.max_length, "epochs": a.epochs, "batch_size": a.batch_size,
                    "lr": 3e-5, "full_finetune": True, "dev_history": hist, **eval_sets(model, tok, a.max_length)}
res["elapsed_seconds"] = time.time() - t0
json.dump(res, open(f"{a.out}/report.json", "w"), indent=2)
print("NEW balanced", json.dumps(res["new_model"]["balanced"]), flush=True)
print("NEW natural", json.dumps(res["new_model"]["natural"]), flush=True)
print("DONE", flush=True)
