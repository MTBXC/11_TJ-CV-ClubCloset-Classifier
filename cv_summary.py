"""
cv_summary.py — podsumowanie walidacji krzyżowej (modele <nazwa>-cv0 … cv4 z train_closet.py)

Wejście: katalogi foldów (każdy z val_probs.npy, val_ids.npy, test_probs.npy; opcjonalnie *_tta.npy).
Wyjście w katalogu --out:
  cv_results.json  — trafność OOF na całym train.csv (60 000), trafność każdego foldu, OOF na id walidacji val10,
                     macierz pomyłek OOF
  oof_probs.npy / oof_ids.npy — predykcje OOF w kolejności id
  val_probs.npy    — OOF na 6 000 id walidacji val10 (kolejność jak w train_closet.py) → zgodne z make_ensemble.py
  test_probs.npy   — średnia prawdopodobieństw 5 foldów na teście (ensemble foldów)
  submission.csv   — etykiety z test_probs.npy
Użycie:
  python cv_summary.py --out runs_cv/v010_X kernel_cv/output/v010_X-cv0 … v010_X-cv4 [--tta]
    --tta: użyj val_probs_tta.npy / test_probs_tta.npy (modele z flipem)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent
args = sys.argv[1:]
TTA = "--tta" in args
OUT = BASE / args[args.index("--out") + 1]
dirs = [BASE / a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--out")]
suffix = "_tta" if TTA else ""

train = pd.read_csv(BASE / "train.csv", usecols=["id", "label"])
label = pd.Series(train["label"].values, index=train["id"].values)
split = pd.read_csv(BASE / "split_val10_seed42.csv")
val10_ids = np.sort(split.loc[split.is_val == 1, "id"].values)

oof_ids, oof_probs, folds, tests = [], [], [], []
for d in dirs:
    ids, pv = np.load(d / "val_ids.npy"), np.load(d / f"val_probs{suffix}.npy")
    acc = float((pv.argmax(1) == label[ids].values).mean())
    r = json.loads((d / "results.json").read_text(encoding="utf-8"))
    folds.append({"dir": str(d.relative_to(BASE)), "fold": r.get("cv_fold"), "n_val": int(len(ids)), "acc": acc,
                  "time_min": round(r["time_sec"] / 60, 1)})
    oof_ids.append(ids), oof_probs.append(pv), tests.append(np.load(d / f"test_probs{suffix}.npy"))
    print(f"  fold {r.get('cv_fold')}: acc={acc:.4f} na {len(ids)}  ({d.name})")

ids = np.concatenate(oof_ids)
probs = np.concatenate(oof_probs)
order = np.argsort(ids)
ids, probs = ids[order], probs[order]
if len(np.unique(ids)) != len(ids):
    raise SystemExit("Powtórzone id w OOF — foldy się nakładają")
y = label[ids].values
pred = probs.argmax(1)
oof_acc = float((pred == y).mean())
cm = np.zeros((10, 10), dtype=int)
np.add.at(cm, (y, pred), 1)
pos = pd.Series(np.arange(len(ids)), index=ids)
complete = len(ids) == len(label)
val10 = {}
if set(val10_ids) <= set(ids):
    pv10 = probs[pos[val10_ids].values]
    val10 = {"oof_acc_on_val10_ids": float((pv10.argmax(1) == label[val10_ids].values).mean())}

OUT.mkdir(parents=True, exist_ok=True)
test_mean = np.mean(tests, 0)
test_ids = pd.read_csv(BASE / "test.csv", usecols=["id"])["id"].values
pd.DataFrame({"id": test_ids, "label": test_mean.argmax(1)}).to_csv(OUT / "submission.csv", index=False)
np.save(OUT / "test_probs.npy", test_mean.astype("float32"))
np.save(OUT / "oof_probs.npy", probs.astype("float32"))
np.save(OUT / "oof_ids.npy", ids)
if val10:
    np.save(OUT / "val_probs.npy", pv10.astype("float32"))
res = {"folds": folds, "n_oof": int(len(ids)), "complete": complete, "oof_accuracy": oof_acc, **val10,
       "per_class": [round(float(cm[c, c] / cm[c].sum()), 4) for c in range(10)], "confusion_matrix": cm.tolist(),
       "tta": TTA, "test_agreement_between_folds": float(np.mean([(t.argmax(1) == test_mean.argmax(1)).mean() for t in tests]))}
(OUT / "cv_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"OOF: acc={oof_acc:.4f} na {len(ids)} obrazach ({'komplet' if complete else 'NIEKOMPLETNE'})"
      + (f", na id val10: {val10['oof_acc_on_val10_ids']:.4f}" if val10 else "") + f" → {OUT}")
