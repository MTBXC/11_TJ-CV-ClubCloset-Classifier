"""
cv_blend.py — łączenie wyników walidacji krzyżowej (katalogi z cv_summary.py) i ocena na OOF całego train.csv.

Każdy człon: katalog runs_cv/<nazwa> z oof_probs.npy, oof_ids.npy, test_probs.npy (te same foldy, seed 42).
Opcjonalna waga: runs_cv/cv5-c4fe:0.4 (domyślnie wagi równe).

Użycie:
  python cv_blend.py runs_cv/A runs_cv/B [--geo] [--grid] [--out runs_cv/A+B]
    --geo : średnia logarytmów prawdopodobieństw (średnia geometryczna) zamiast arytmetycznej
    --grid: przeszukaj wagę 1. członu w [0, 1] co 0.05 (tylko dla 2 członów), średnia arytm. i geometryczna
    --out : zapisz blend (oof_probs, oof_ids, test_probs, submission.csv, blend.json)
Wypisuje trafność OOF (60 000) każdego członu i blendu oraz test McNemara blend vs najlepszy człon.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent
args = sys.argv[1:]
GEO, GRID = "--geo" in args, "--grid" in args
OUT = BASE / args[args.index("--out") + 1] if "--out" in args else None
specs = [a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] != "--out")]

train = pd.read_csv(BASE / "train.csv", usecols=["id", "label"])
label = pd.Series(train["label"].values, index=train["id"].values)

members = []
for s in specs:
    d, w = (s.rsplit(":", 1) if ":" in s[2:] else (s, None))  # ":" po literze dysku pomijamy
    d = BASE / d
    ids = np.load(d / "oof_ids.npy")
    members.append({"name": d.name, "w": float(w) if w else None, "ids": ids,
                    "oof": np.load(d / "oof_probs.npy").astype("float64"),
                    "test": np.load(d / "test_probs.npy").astype("float64")})
ref_ids = members[0]["ids"]
for m in members[1:]:
    if not np.array_equal(m["ids"], ref_ids):
        raise SystemExit(f"{m['name']}: inne id OOF niż {members[0]['name']} — nie da się połączyć")
y = label[ref_ids].values
given = [m["w"] for m in members if m["w"] is not None]
if given:  # człony bez wagi dzielą po równo resztę do 1
    rest = (1 - sum(given)) / max(1, len(members) - len(given))
    ws = np.array([m["w"] if m["w"] is not None else rest for m in members])
else:
    ws = np.ones(len(members))
ws = ws / ws.sum()


def blend(arrs, w, geo):
    if geo:
        lg = sum(wi * np.log(np.clip(a, 1e-8, 1)) for wi, a in zip(w, arrs))
        p = np.exp(lg - lg.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    return sum(wi * a for wi, a in zip(w, arrs))


def acc(p):
    return float((p.argmax(1) == y).mean())


def mcnemar(pa, pb):
    ca, cb = pa.argmax(1) == y, pb.argmax(1) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


print(f"OOF: {len(y)} obrazów")
for m in members:
    print(f"  {m['name']:<28} acc={acc(m['oof']):.4f}  (waga {ws[members.index(m)]:.3f})")
best = max(members, key=lambda m: acc(m["oof"]))

if GRID and len(members) == 2:
    for geo in (False, True):
        row = []
        for w0 in np.round(np.arange(0, 1.0001, 0.05), 2):
            row.append((w0, acc(blend([members[0]["oof"], members[1]["oof"]], [w0, 1 - w0], geo))))
        top = max(row, key=lambda r: r[1])
        print(f"  siatka {'geo ' if geo else 'arytm'}: " + " ".join(f"{w:.2f}:{a:.4f}" for w, a in row[::2]))
        print(f"    najlepsza waga {members[0]['name']} = {top[0]:.2f} → {top[1]:.4f}")

oof = blend([m["oof"] for m in members], ws, GEO)
test = blend([m["test"] for m in members], ws, GEO)
b, c, p = mcnemar(oof, best["oof"])
print(f"BLEND ({'geo' if GEO else 'arytm'}): acc={acc(oof):.4f}   vs {best['name']}: "
      f"+{b} / -{c} (McNemar p={p:.3f})")
agree = {m["name"]: float((m["test"].argmax(1) == test.argmax(1)).mean()) for m in members}
print("  zgodność etykiet testu z członami: " + ", ".join(f"{k} {v:.4f}" for k, v in agree.items()))

if OUT:
    OUT.mkdir(parents=True, exist_ok=True)
    test_ids = pd.read_csv(BASE / "test.csv", usecols=["id"])["id"].values
    pd.DataFrame({"id": test_ids, "label": test.argmax(1)}).to_csv(OUT / "submission.csv", index=False)
    np.save(OUT / "oof_probs.npy", oof.astype("float32"))
    np.save(OUT / "oof_ids.npy", ref_ids)
    np.save(OUT / "test_probs.npy", test.astype("float32"))
    split = pd.read_csv(BASE / "split_val10_seed42.csv")
    val10_ids = np.sort(split.loc[split.is_val == 1, "id"].values)
    pos = pd.Series(np.arange(len(ref_ids)), index=ref_ids)
    pv10 = oof[pos[val10_ids].values]
    np.save(OUT / "val_probs.npy", pv10.astype("float32"))
    res = {"members": [{"dir": specs[i], "weight": float(ws[i]), "oof_acc": acc(m["oof"])} for i, m in enumerate(members)],
           "mean": "geometric" if GEO else "arithmetic", "oof_accuracy": acc(oof),
           "oof_acc_on_val10_ids": float((pv10.argmax(1) == label[val10_ids].values).mean()),
           "mcnemar_vs_best": {"best": best["name"], "blend_only": b, "best_only": c, "p": p},
           "test_agreement": agree}
    (OUT / "blend.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  zapisano → {OUT}")
