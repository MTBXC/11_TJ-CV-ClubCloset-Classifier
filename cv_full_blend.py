"""
cv_full_blend.py — blend ensembli CV (runs_cv/*) z modelami trenowanymi na pełnym train.csv (token `full`).

Modele `full` nie mają OOF, więc ich udziału nie da się dobrać na walidacji — ustalamy go z góry:
  grupa CutMix     = (1 - F) * CV_CutMix + F * FULL_CutMix
  grupa bez CutMix = (1 - F) * CV-A      + F * średnia(modeli full bez CutMix)
  blend            = W * grupa CutMix + (1 - W) * grupa bez CutMix                 (W = 0.7, F = 0.5)
  CV_CutMix   = wE * E100 + wE2 * e200 + (1 - wE - wE2)/2 * (CV-B + CV-C)        (bez --e100/--e200: średnia CV-B, CV-C)
  FULL_CutMix = wFE2 * full e200 + wFE * średnia(full e100) + (1 - wFE - wFE2) * średnia(full e50)
                (bez --full-e100/--full-e200: tylko full e50)

Opcje:
  --F 0.5 --W 0.7     jak wyżej (--F 0 = bez modeli full)
  --e100              E100 (CutMix 100 epok) w CV_CutMix: runs_cv/cv5-c4fe-cutmix-e100 (5 foldów, runda 8);
  --e100-01           …zamiast tego średnia foldów 0 i 1 z rundy 7 (odtwarza wysłany cvABCE-full-w70)
  --wE 0.3333         udział E100 w CV_CutMix (OOF 60 000: 1/3 → 0.9626, 0.5 → 0.9629 przy CV-A 0.3)
  --full-e100         modele full e100 (runda 8: seed 42, 2, 3) w FULL_CutMix; --wFE 0.5 ich udział
  --e200 --wE2 0.5    e200 (CutMix 200 epok, 5 foldów, rundy 9–10: runs_cv/cv5-c4fe-cutmix-e200) w CV_CutMix
  --full-e200 --wFE2 0.5   model full e200 (runda 10, seed 42) w FULL_CutMix z udziałem wFE2
  --e200s2            e200 = średnia 10 foldów: seed 42 + seed 2 (runda 11, runs_cv/cv5-c4fe-cutmix-e200-s2)
  --full-e200-more    full e200 = średnia 4 modeli: seed 42 + seed 2, 3, 4 (runda 11)
  --out runs_full/X   katalog wyniku (submission.csv, test_probs.npy, blend.json)

Kontrole (bez etykiet testu): zgodność etykiet testu pojedynczych modeli z niezależnym ensemblem (miara podobieństwa,
NIE jakości — E100 jest dokładniejszy, a zgadza się z CV-A rzadziej) i liczba etykiet zmienionych vs wysłane pliki.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = Path(__file__).resolve().parent
args = sys.argv[1:]


def arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


F, W, WE, WFE = arg("--F", 0.5), arg("--W", 0.7), arg("--wE", 1 / 3), arg("--wFE", 0.5)
E100, E100_01, FULL_E100 = "--e100" in args or "--e100-01" in args, "--e100-01" in args, "--full-e100" in args
E200, FULL_E200 = "--e200" in args, "--full-e200" in args
E200S2, FULL_E200_MORE = "--e200s2" in args, "--full-e200-more" in args
assert (E200 or not E200S2) and (FULL_E200 or not FULL_E200_MORE), "--e200s2 wymaga --e200, --full-e200-more wymaga --full-e200"
WE2 = arg("--wE2", 0.5) if E200 else 0.0
WFE2 = arg("--wFE2", 0.5) if FULL_E200 else 0.0
WE = WE if E100 else 0.0
WFE = WFE if FULL_E100 else 0.0
assert WE + WE2 <= 1 + 1e-9 and WFE + WFE2 <= 1 + 1e-9, "udziały w grupie CutMix > 1"
OUT = BASE / arg("--out", "runs_full/cvABC-full-w70")

CV = {"A": "runs_cv/cv5-c4fe", "B": "runs_cv/cv5-c4fe-cutmix", "C": "runs_cv/cv5-c4fe-cutmix-s2"}
FOLDS = {"A": "kernel_cv_c4fe/output/v010_crop4-flip-erase-amp-cv{k}",
         "B": "kernel_cv_c4fecm/output/v010_crop4-flip-erase-cutmix-amp-cv{k}",
         "C": "kernel_cv_c4fecm_s2/output/v010_crop4-flip-erase-cutmix-amp-s2-cv{k}"}
E100_CV = "runs_cv/cv5-c4fe-cutmix-e100"
E100_FOLDS = ([f"kernel_e100_cv/output/v010_crop4-flip-erase-cutmix-amp-e100-cv{k}" for k in (0, 1)]
              + [f"kernel_e100_cv234/output/v010_crop4-flip-erase-cutmix-amp-e100-cv{k}" for k in (2, 3, 4)])
FULL_CM = [f"kernel_full60k/output/v010_crop4-flip-erase-cutmix-amp{s}-full" for s in ("", "-s2", "-s3", "-s4")]
FULL_CM_E100 = (["kernel_e100_cv234/output/v010_crop4-flip-erase-cutmix-amp-e100-full"]
                + [f"kernel_full60k_e100/output/v010_crop4-flip-erase-cutmix-amp-e100-{s}-full" for s in ("s2", "s3")])
FULL_NC = [f"kernel_full60k/output/v010_crop4-flip-erase-amp{s}-full" for s in ("", "-s2")]
E200_CV = "runs_cv/cv5-c4fe-cutmix-e200"
E200_FOLDS = ([f"kernel_e200_cv01/output/v010_crop4-flip-erase-cutmix-amp-e200-cv{k}" for k in (0, 1)]
              + [f"kernel_e200_cv23/output/v010_crop4-flip-erase-cutmix-amp-e200-cv{k}" for k in (2, 3)]
              + ["kernel_e200_cv4full/output/v010_crop4-flip-erase-cutmix-amp-e200-cv4"])
FULL_CM_E200 = ["kernel_e200_cv4full/output/v010_crop4-flip-erase-cutmix-amp-e200-full"]
E200S2_CV = "runs_cv/cv5-c4fe-cutmix-e200-s2"
E200S2_FOLDS = ([f"kernel_e200s2_cv01/output/v010_crop4-flip-erase-cutmix-amp-e200-s2-cv{k}" for k in (0, 1)]
                + [f"kernel_e200s2_cv23/output/v010_crop4-flip-erase-cutmix-amp-e200-s2-cv{k}" for k in (2, 3)]
                + ["kernel_e200s2_cv4full/output/v010_crop4-flip-erase-cutmix-amp-e200-s2-cv4"])
FULL_CM_E200_MORE = (["kernel_e200s2_cv4full/output/v010_crop4-flip-erase-cutmix-amp-e200-s2-full"]
                     + [f"kernel_e200_full34/output/v010_crop4-flip-erase-cutmix-amp-e200-{s}-full" for s in ("s3", "s4")])
if E200S2:
    E200_FOLDS = E200_FOLDS + E200S2_FOLDS
if FULL_E200_MORE:
    FULL_CM_E200 = FULL_CM_E200 + FULL_CM_E200_MORE


def load(p):
    return np.load(BASE / p).astype("float64")


def agree(a, b):
    return float((a.argmax(1) == b.argmax(1)).mean())


cv = {k: load(f"{d}/test_probs.npy") for k, d in CV.items()}
fold = {k: [load(f"{d.format(k=i)}/test_probs_tta.npy") for i in range(5)] for k, d in FOLDS.items()}
full_cm = [load(f"{d}/test_probs_tta.npy") for d in FULL_CM]
full_nc = [load(f"{d}/test_probs_tta.npy") for d in FULL_NC]
e100_dirs = (E100_FOLDS[:2] if E100_01 else E100_FOLDS) if E100 else []
e100 = [load(f"{d}/test_probs_tta.npy") for d in e100_dirs]
full_e100 = [load(f"{d}/test_probs_tta.npy") for d in FULL_CM_E100] if FULL_E100 else []
e200 = [load(f"{d}/test_probs_tta.npy") for d in E200_FOLDS] if E200 else []
full_e200 = [load(f"{d}/test_probs_tta.npy") for d in FULL_CM_E200] if FULL_E200 else []
for k in fold:  # test_probs w runs_cv to średnia foldów — sprawdzamy, że ścieżki się zgadzają
    assert np.allclose(np.mean(fold[k], 0), cv[k], atol=1e-4), f"CV-{k}: średnia foldów != runs_cv"
if E100 and not E100_01:
    assert np.allclose(np.mean(e100, 0), load(f"{E100_CV}/test_probs.npy"), atol=1e-4), "E100: średnia foldów != runs_cv"
if E200:
    assert np.allclose(np.mean(e200[:5], 0), load(f"{E200_CV}/test_probs.npy"), atol=1e-4), "e200: średnia foldów != runs_cv"
if E200S2:  # 10 foldów (2 seedy × 5) → średnia wszystkich = średnia dwóch rodzin
    assert np.allclose(np.mean(e200[5:], 0), load(f"{E200S2_CV}/test_probs.npy"), atol=1e-4), "e200-s2: średnia != runs_cv"

print("Zgodność etykiet testu z niezależnym ensemblem odniesienia (pojedyncze modele; miara podobieństwa):")
checks = [("CV-B foldy (48k)", fold["B"], cv["A"]), ("CV-C foldy (48k)", fold["C"], cv["A"]),
          ("full CutMix (60k)", full_cm, cv["A"])]
if e100:
    checks.append(("E100 foldy (48k)", e100, cv["A"]))
if full_e100:
    checks.append(("full CutMix e100 (60k)", full_e100, cv["A"]))
if e200:
    checks.append(("e200 foldy (48k)", e200, cv["A"]))
if full_e200:
    checks.append(("full CutMix e200 (60k)", full_e200, cv["A"]))
checks +=[("CV-A foldy (48k)", fold["A"], cv["B"]), ("full bez CutMix (60k)", full_nc, cv["B"])]
for name, models, ref in checks:
    a = [agree(m, ref) for m in models]
    refname = "CV-A" if ref is cv["A"] else "CV-B"
    print(f"  {name:<22} vs {refname}: średnio {np.mean(a):.4f}  [{', '.join(f'{x:.4f}' for x in a)}]")

cm_cv = (1 - WE - WE2) / 2 * (cv["B"] + cv["C"])
if e100:
    cm_cv = cm_cv + WE * np.mean(e100, 0)
if e200:
    cm_cv = cm_cv + WE2 * np.mean(e200, 0)
if e100 or e200:
    print(f"CV_CutMix: E100 ({len(e100)} foldów) {WE:.3f}, e200 ({len(e200)} foldów) {WE2:.3f}, "
          f"CV-B i CV-C po {(1 - WE - WE2) / 2:.3f}")
cm_full = (1 - WFE - WFE2) * np.mean(full_cm, 0)
if full_e100:
    cm_full = cm_full + WFE * np.mean(full_e100, 0)
if full_e200:
    cm_full = cm_full + WFE2 * np.mean(full_e200, 0)
if full_e100 or full_e200:
    print(f"FULL_CutMix: full e200 ({len(full_e200)}) {WFE2:.2f}, full e100 ({len(full_e100)}) {WFE:.2f}, "
          f"full e50 ({len(full_cm)}) {1 - WFE - WFE2:.2f}")
nc_cv, nc_full = cv["A"], np.mean(full_nc, 0)
print("Zgodność ensembli:")
print(f"  FULL_CutMix vs CV_CutMix: {agree(cm_full, cm_cv):.4f}")
print(f"  full bez CutMix (2) vs CV-A (5 foldów): {agree(nc_full, nc_cv):.4f}")

cm = (1 - F) * cm_cv + F * cm_full
nc = (1 - F) * nc_cv + F * nc_full
test = W * cm + (1 - W) * nc

test_ids = pd.read_csv(BASE / "test.csv", usecols=["id"])["id"].values
lab = test.argmax(1)
print(f"Blend: F={F} (udział modeli full w grupie), W={W} (udział grupy CutMix)")
subs = {k: f"submission_{k}.csv" for k in ("cvAB-w70", "cvABC-w70", "cvABC-full-w70", "cvABCE-full-w70",
                                            "cvABCE5-w70", "cvABCE5-full-w70", "cvAEe200-w70", "cvAEe200-full-w70")}
changed = {}
for k, f in subs.items():
    if k == OUT.name or not (BASE / f).exists():
        continue
    s = pd.read_csv(BASE / f)
    assert np.array_equal(s["id"].values, test_ids)
    changed[k] = int((s["label"].values != lab).sum())
    print(f"  zmienione etykiety vs {k:<16}: {changed[k]} / {len(lab)}")

OUT.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": test_ids, "label": lab}).to_csv(OUT / "submission.csv", index=False)
np.save(OUT / "test_probs.npy", test.astype("float32"))
res = {"F_full_share": F, "W_cutmix_share": W, "wE_e100_share_in_cv_cutmix": WE if e100 else None,
       "wFE_e100_share_in_full_cutmix": WFE if full_e100 else None,
       "wE2_e200_share_in_cv_cutmix": WE2 if e200 else None,
       "wFE2_e200_share_in_full_cutmix": WFE2 if full_e200 else None,
       "members": {"cv": CV, "e100_folds": e100_dirs, "full_cutmix": FULL_CM,
                   "full_cutmix_e100": FULL_CM_E100 if full_e100 else [], "full_no_cutmix": FULL_NC,
                   "e200_folds": E200_FOLDS if e200 else [], "full_cutmix_e200": FULL_CM_E200 if full_e200 else []},
       "changed_vs": changed, "note": "brak OOF dla modeli full — ich udział ustalony z góry, nie dobrany"}
(OUT / "blend.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(f"  zapisano → {OUT}")
