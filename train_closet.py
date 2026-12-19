"""
================================================================================
train_closet.py — wspólny silnik treningowy (od v009 / v010)
Konkurs: TJ CV Club: Closet Classifier
================================================================================

Jeden skrypt do wszystkich eksperymentów: lokalnie (CPU / lokalne GPU przez
Keras 3 + PyTorch) i na Kaggle (TF, 2× T4 — po jednym modelu na kartę).

PODZIAŁ: 90/10 stratyfikowany, random_state=42 (MD5 id walidacji sprawdzany).

MODELE (nazwa eksperymentu = nazwa w CLI):
  v005e, v006, v008     — modele z przeliczenia val10 (bez zmian, dla porównań)
  v009[_<aug>]          — WRN-28-10 (4 bloki/grupę, 160/320/640 filtrów), wejście 28×28×1:
                          stem 3×3/16 bez stride → grupy na 28×28, 14×14, 7×7 → GAP
  v010_<aug>            — WRN-16-8 (jak v008) + augmentacja
  v011_<aug>            — PreAct ResNet-18 dla 28×28 (bloki [2,2,2,2], 64/128/256/512 filtrów, mapy 28→14→7→4)
                          — inna architektura do ensemble; ten sam przepis treningowy
  Przepis WRN: AdamW 1e-3 wd 1e-4, warmup 5 ep + cosine do 1e-5, 50 ep, batch 128,
  BEZ EarlyStopping (pełny harmonogram cosine; wniosek z val10: ES p=10 ucinał trening
  przy wysokim LR) — raportujemy val_acc najlepszej epoki i ostatniej epoki.

AUGMENTACJE (tokeny w nazwie po "_", łączone "-", kolejność stosowania: crop → flip → erase):
  none     — brak augmentacji (kontrola w tym samym potoku danych)
  crop<N>  — zero-padding N px + losowe wycięcie 28×28 (przesunięcie o ±N px)
  flip     — poziome odbicie z p=0.5
  erase    — Random Erasing (Zhong i in. 2017): p=0.5, pole 2–40%, proporcje 0.3–3.3,
             wypełnienie losowym szumem U(0,1); erase<P> — inne p w procentach (np. erase100 → p=1.0)
  mixup    — mixup (Zhang i in. 2018) na całej paczce, λ ~ Beta(0.2, 0.2); etykiety miękkie
  cutmix   — CutMix (Yun i in. 2019) na paczce z p=0.5, λ ~ Beta(1, 1), etykiety ∝ polu wklejki
             (mixup/cutmix stosowane po crop/flip/erase; wtedy loss = categorical_crossentropy na one-hot)
  s<N>     — inny seed (np. s2) — do oceny szumu między przebiegami

OPCJE TRENINGU (tokeny jak augmentacje):
  drop<N>  — dropout N/10 między konwolucjami bloku WRN (np. drop3 → 0.3, jak w pracy o WRN)
  e<N>     — liczba epok N zamiast 50 (np. e100); harmonogram LR rozciąga się na N epok
  amp      — mixed precision (float16 na rdzeniach tensorowych T4, wagi i softmax w float32, skalowanie straty)
  cv<k>    — walidacja krzyżowa: fold k z 5 (StratifiedKFold, seed 42) na CAŁYM train.csv (60 000): trening na
             48 000, walidacja (OOF) na 12 000; val_probs.npy w kolejności val_ids.npy; test_probs jak zwykle
             → cv_summary.py liczy trafność OOF na 60 000 i ensemble 5 foldów na teście
  full     — trening na CAŁYM train.csv (60 000) bez odkładania walidacji; model końcowy = ostatnia epoka
             (w CV ostatnia ≈ najlepsza: różnica śr. 0.0003). „Walidacja” w logach = id val10, które są w treningu
             → tylko kontrola, nie ocena; liczą się test_probs(_tta).npy. Nie łączy się z cv<k>/swa/ema.
  ema      — EMA wag (średnia wykładnicza po każdym kroku, momentum 0.999 ≈ ostatnie ~2.4 epoki) liczona
             w optymalizatorze; na koniec wagi EMA + przeliczenie BN; raport jak przy SWA (bez wyboru epoki)
  swa      — Stochastic Weight Averaging (Izmailov i in. 2018): cosine do SWA_LR w 75% epok, potem stałe
             LR = SWA_LR i średnia wag z końca każdej epoki; na koniec przeliczenie statystyk BatchNorm.
             Raportowany jest model uśredniony (bez wyboru epoki na walidacji) + dla porównania best/last bez SWA.
  Przykłady: v010_none, v010_crop4, v010_flip, v010_erase, v010_crop4-flip-erase, v010_none-s2, v010_erase-swa

URUCHOMIENIE:
  lokalnie:          python train_closet.py v010_crop4
  lokalne GPU:       $env:KERAS_BACKEND="torch"; python train_closet.py v010_crop4
  test (1 epoka na 4096 próbkach):  ... --smoke   [--batch=N]
  kilka GPU naraz:   python train_closet.py --jobs="v009|v010_crop2,v010_flip"
                     ("|" = osobna karta/proces, "," = kolejno na tej samej karcie)
  Kaggle:            bez argumentów → zadania z KAGGLE_JOBS (po jednym procesie na kartę)
  --fresh            ignoruj checkpoint i trenuj od zera
  --out=NAZWA        wyniki w podkatalogu NAZWA

WZNAWIANIE: checkpoint po każdej epoce (wagi + stan AdamW + historia) w <wyjście>/<model>/ckpt/.
Po przerwie wystarczy uruchomić tę samą komendę — trening ruszy od następnej epoki.

WYJŚCIE (lokalnie runs/, na Kaggle /kaggle/working/), dla każdego modelu katalog <model>/:
  results.json, submission.csv, val_probs.npy (kolejność = posortowane id walidacji),
  test_probs.npy (kolejność = test.csv), best.weights.h5 (tylko wagi modelu, najlepsza epoka);
  dla modeli z flipem także TTA (oryginał + odbicie): val_probs_tta.npy, test_probs_tta.npy
  (TTA z przesunięć 1 px sprawdzone w tta_eval.py — nie pomaga; flip-TTA szkodzi modelom bez flipu)
================================================================================
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import keras  # Keras 3: backend z KERAS_BACKEND (Kaggle: tensorflow, lokalne GPU: torch)
from keras import layers
from keras.callbacks import Callback, LearningRateScheduler

SEED = 42
VAL_SIZE = 0.10
VAL_IDS_MD5 = "49315ffdbd544af7277694fce1b08b6c"  # z make_split_val10.py
# Kaggle: lista zadań — jedna pozycja = jedna karta GPU (osobny proces), modele w pozycji trenowane kolejno
KAGGLE_JOBS = [["v009"], ["v010_crop2", "v010_flip"]]

SWA_START, SWA_LR = 0.75, 2e-4
CV_FOLDS = 5  # SWA: od 75% epok stałe LR 2e-4 (20% LR maks.)

ON_KAGGLE = Path("/kaggle/input").exists()
ARGS = sys.argv[1:]
FLAGS = {a.split("=")[0]: (a.split("=", 1)[1] if "=" in a else True) for a in ARGS if a.startswith("--")}
SMOKE, FRESH = "--smoke" in FLAGS, "--fresh" in FLAGS
BATCH_OVERRIDE = int(FLAGS["--batch"]) if "--batch" in FLAGS else None

if ON_KAGGLE:
    OUT_DIR = Path("/kaggle/working")
else:
    OUT_DIR = Path(__file__).resolve().parent / "runs"
if SMOKE:
    OUT_DIR = OUT_DIR / "smoke"
if "--out" in FLAGS:
    OUT_DIR = OUT_DIR / FLAGS["--out"]


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Modele
# ---------------------------------------------------------------------------
def simple_cnn(filters, dense_units, dropout):
    inputs = layers.Input(shape=(28, 28, 1))
    x = inputs
    for f in filters:
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs)


def wrn_block(x, filters, stride=1, dropout_rate=0.0):
    shortcut = x
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    if dropout_rate > 0:
        x = layers.Dropout(dropout_rate)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, strides=1, padding="same", use_bias=False)(x)
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding="same", use_bias=False)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)
    return layers.Add()([x, shortcut])


def wrn(depth=16, widen=8, dropout_rate=0.0):
    """Wide ResNet dla 28×28×1: stem 3×3/16 (bez stride i bez poolingu), 3 grupy na 28×28 → 14×14 → 7×7."""
    n_blocks = (depth - 4) // 6
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(inputs)
    for g, base in enumerate([16, 32, 64]):
        for i in range(n_blocks):
            stride = 2 if (g > 0 and i == 0) else 1
            x = wrn_block(x, base * widen, stride=stride, dropout_rate=dropout_rate)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(10, activation="softmax", dtype="float32")(x)  # float32 także przy amp
    return keras.Model(inputs, outputs)


def preact_resnet18():
    """PreAct ResNet-18 (He i in. 2016) dla 28×28×1: stem 3×3/64 bez stride i poolingu,
    4 etapy po 2 bloki pre-activation (64, 128, 256, 512 filtrów; stride 2 od etapu 2) → 28→14→7→4 → GAP."""
    inputs = layers.Input(shape=(28, 28, 1))
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(inputs)
    for s, width in enumerate([64, 128, 256, 512]):
        for i in range(2):
            x = wrn_block(x, width, stride=2 if (s > 0 and i == 0) else 1)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(10, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs)


WRN_RECIPE = dict(optimizer="adamw", lr=1e-3, wd=1e-4, schedule="warmup_cosine", warmup=5, lr_min=1e-5,
                  epochs=50, batch=128, patience=None)

BASE_CONFIGS = {
    "v006": dict(build=lambda: simple_cnn([32, 64], 128, 0.5), optimizer="adamw", lr=1e-3, wd=1e-4,
                 schedule="warmup_cosine", warmup=5, lr_min=1e-5, epochs=50, patience=10, batch=128,
                 desc="CNN [32,64] Dense128 Drop0.5, AdamW 1e-3 wd1e-4, warmup5+cosine, 50ep, ES p=10"),
    "v005e": dict(build=lambda: simple_cnn([64, 128], 256, 0.5), optimizer="adam", lr=1e-3,
                  schedule="none", epochs=20, patience=3, batch=128,
                  desc="CNN [64,128] Dense256 Drop0.5, Adam 1e-3, 20ep, ES p=3"),
    "v008": dict(build=lambda: wrn(16, 8), **{**WRN_RECIPE, "patience": 10},
                 desc="WRN-16-8, AdamW 1e-3 wd1e-4, warmup5+cosine, 50ep, ES p=10"),
}
# rodziny eksperymentów z augmentacją (nazwa: <rodzina>_<tokeny>)
FAMILIES = {
    "v009": dict(build=lambda: wrn(28, 10), arch=(28, 10), **WRN_RECIPE,
                 desc="WRN-28-10, AdamW 1e-3 wd1e-4, warmup5+cosine, 50ep, bez ES"),
    "v010": dict(build=lambda: wrn(16, 8), arch=(16, 8), **WRN_RECIPE,
                 desc="WRN-16-8, AdamW 1e-3 wd1e-4, warmup5+cosine, 50ep, bez ES"),
    "v011": dict(build=preact_resnet18, **WRN_RECIPE,
                 desc="PreAct ResNet-18, AdamW 1e-3 wd1e-4, warmup5+cosine, 50ep, bez ES"),
}


def parse_aug(spec):
    aug, seed, opts = {}, SEED, {}
    for tok in (spec.split("-") if spec else []):
        if tok == "none":
            continue
        elif tok == "swa":
            opts["swa"] = True
        elif tok.startswith("crop") and tok[4:].isdigit():
            aug["crop"] = int(tok[4:])
        elif tok == "flip":
            aug["flip"] = 0.5
        elif tok == "erase":
            aug["erase"] = 0.5
        elif tok.startswith("erase") and tok[5:].isdigit():
            aug["erase"] = int(tok[5:]) / 100
        elif tok == "mixup":
            aug["mixup"] = 0.2
        elif tok == "cutmix":
            aug["cutmix"] = 1.0
        elif tok.startswith("drop") and tok[4:].isdigit() and 0 < int(tok[4:]) < 10:
            opts["dropout"] = int(tok[4:]) / 10
        elif tok.startswith("e") and tok[1:].isdigit() and int(tok[1:]) > 0:
            opts["epochs"] = int(tok[1:])
        elif tok == "amp":
            opts["amp"] = True
        elif tok == "ema":
            opts["ema"] = 0.999
        elif tok.startswith("cv") and tok[2:].isdigit() and int(tok[2:]) < CV_FOLDS:
            opts["cv"] = int(tok[2:])
        elif tok == "full":
            opts["full"] = True
        elif tok.startswith("s") and tok[1:].isdigit():
            seed = int(tok[1:])
        else:
            raise ValueError(f"Nieznany token augmentacji: {tok!r} "
                             f"(dozwolone: none, crop<N>, flip, erase, erase<P>, mixup, cutmix, s<N>, swa, drop<N>, e<N>, amp, ema, cv<k>, full)")
    if "mixup" in aug and "cutmix" in aug:
        raise ValueError("mixup i cutmix naraz nie są obsługiwane")
    if opts.get("swa") and opts.get("ema"):
        raise ValueError("swa i ema naraz nie są obsługiwane")
    if opts.get("full") and ("cv" in opts or opts.get("swa") or opts.get("ema")):
        raise ValueError("full nie łączy się z cv<k>, swa ani ema")
    return aug, seed, opts


def uses_mix(cfg):
    return any(k in cfg.get("aug", {}) for k in ("mixup", "cutmix"))


def get_config(name):
    if name in BASE_CONFIGS:
        cfg = dict(BASE_CONFIGS[name], seed=SEED)
    else:
        family, _, spec = name.partition("_")
        if family not in FAMILIES:
            raise ValueError(f"Nieznany model: {name}")
        aug, seed, opts = parse_aug(spec)
        cfg = dict(FAMILIES[family], aug=aug, seed=seed, **opts)
        if "epochs" in opts:
            cfg["desc"] = cfg["desc"].replace("50ep", f"{opts['epochs']}ep")
        if "dropout" in opts:
            if "arch" not in cfg:
                raise ValueError(f"drop<N> działa tylko dla WRN (v009/v010), nie dla {family}")
            depth, widen = cfg["arch"]
            cfg["build"] = lambda: wrn(depth, widen, dropout_rate=opts["dropout"])
            cfg["desc"] += f", dropout={opts['dropout']}"
        if opts.get("amp"):
            cfg["desc"] += ", AMP float16"
        if opts.get("ema"):
            cfg["desc"] += f", EMA wag {opts['ema']}"
        if "cv" in opts:
            cfg["desc"] += f", CV fold {opts['cv']}/{CV_FOLDS} (cały train.csv)"
        if opts.get("full"):
            cfg["desc"] += ", PEŁNY train.csv 60 000 bez walidacji, model z ostatniej epoki"
        cfg["desc"] += f", aug={aug or 'brak'}" + (f", seed={seed}" if seed != SEED else "")
        if opts.get("swa"):
            cfg["desc"] += f", SWA od {SWA_START:.0%} epok lr={SWA_LR:g}"
    if SMOKE:
        cfg["epochs"] = 1
    if BATCH_OVERRIDE:
        cfg["batch"] = BATCH_OVERRIDE
    return cfg


# ---------------------------------------------------------------------------
# Augmentacje (numpy, na paczce (B, 28, 28, 1) w [0, 1]) — niezależne od backendu
# ---------------------------------------------------------------------------
def aug_crop(xb, pad, rng):
    b, h, w = xb.shape[:3]
    padded = np.pad(xb, ((0, 0), (pad, pad), (pad, pad), (0, 0)))  # tło = 0 (czarne)
    dy = rng.integers(0, 2 * pad + 1, b)
    dx = rng.integers(0, 2 * pad + 1, b)
    rows = dy[:, None] + np.arange(h)[None, :]
    cols = dx[:, None] + np.arange(w)[None, :]
    return padded[np.arange(b)[:, None, None], rows[:, :, None], cols[:, None, :]]


def aug_flip(xb, p, rng):
    m = rng.random(len(xb)) < p
    xb[m] = xb[m][:, :, ::-1]
    return xb


def aug_erase(xb, p, rng, s_lo=0.02, s_hi=0.4, r_lo=0.3):
    _, h, w = xb.shape[:3]
    for i in np.nonzero(rng.random(len(xb)) < p)[0]:
        for _ in range(100):
            area = rng.uniform(s_lo, s_hi) * h * w
            ratio = math.exp(rng.uniform(math.log(r_lo), math.log(1 / r_lo)))
            eh, ew = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
            if 0 < eh < h and 0 < ew < w:
                y0, x0 = rng.integers(0, h - eh + 1), rng.integers(0, w - ew + 1)
                xb[i, y0:y0 + eh, x0:x0 + ew, 0] = rng.random((eh, ew))
                break
    return xb


def aug_mix(xb, yb, aug, rng, cutmix_p=0.5):
    """mixup / CutMix na paczce; yb = one-hot (B, 10). Jedno λ na paczkę, partner = permutacja paczki."""
    perm = rng.permutation(len(xb))
    if "mixup" in aug:
        lam = rng.beta(aug["mixup"], aug["mixup"])
        return lam * xb + (1 - lam) * xb[perm], lam * yb + (1 - lam) * yb[perm]
    if "cutmix" in aug and rng.random() < cutmix_p:
        _, h, w = xb.shape[:3]
        lam = rng.beta(aug["cutmix"], aug["cutmix"])
        ch, cw = int(h * math.sqrt(1 - lam)), int(w * math.sqrt(1 - lam))
        cy, cx = rng.integers(0, h), rng.integers(0, w)
        y0, y1 = max(cy - ch // 2, 0), min(cy + ch // 2, h)
        x0, x1 = max(cx - cw // 2, 0), min(cx + cw // 2, w)
        xb[:, y0:y1, x0:x1] = xb[perm, y0:y1, x0:x1]
        lam = 1 - (y1 - y0) * (x1 - x0) / (h * w)  # λ dopasowane do faktycznego pola wklejki
        return xb, lam * yb + (1 - lam) * yb[perm]
    return xb, yb


def augment(xb, aug, rng):
    if "crop" in aug:
        xb = aug_crop(xb, aug["crop"], rng)
    if "flip" in aug:
        xb = aug_flip(xb, aug["flip"], rng)
    if "erase" in aug:
        xb = aug_erase(xb, aug["erase"], rng)
    return xb


class AugDataset(keras.utils.PyDataset):
    """Tasuje dane co epokę i augmentuje każdą paczkę. RNG zależy tylko od (seed, epoka, nr paczki)."""

    def __init__(self, x, y, batch, aug, seed, **kwargs):
        super().__init__(**kwargs)
        self.x, self.y, self.batch, self.aug, self.seed = x, y, batch, aug, seed
        self.mix = any(k in aug for k in ("mixup", "cutmix"))
        self.epoch = 0
        self.order = np.random.default_rng([seed, 0]).permutation(len(x))

    def __len__(self):
        return math.ceil(len(self.x) / self.batch)

    def __getitem__(self, i):
        idx = self.order[i * self.batch:(i + 1) * self.batch]
        xb = self.x[idx].copy()
        rng = np.random.default_rng([self.seed, self.epoch, i])
        xb = augment(xb, self.aug, rng)
        yb = self.y[idx]
        if self.mix:
            xb, yb = aug_mix(xb, np.eye(10, dtype="float32")[yb], self.aug, rng)
        return xb.astype("float32"), yb

    def on_epoch_end(self):
        self.epoch += 1
        self.order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.x))


# ---------------------------------------------------------------------------
# Trening: optymalizator, LR, logi, checkpoint/wznawianie
# ---------------------------------------------------------------------------
def make_optimizer(cfg):
    if cfg["optimizer"] == "adamw":
        if cfg.get("ema"):  # średnia wykładnicza wag liczona na GPU; fit() na końcu podmienia wagi na EMA
            return keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["wd"],
                                          use_ema=True, ema_momentum=cfg["ema"])
        return keras.optimizers.AdamW(learning_rate=cfg["lr"], weight_decay=cfg["wd"])
    return keras.optimizers.Adam(learning_rate=cfg["lr"])


def make_lr_fn(cfg):
    lr_max, lr_min, warmup, total = cfg["lr"], cfg["lr_min"], cfg["warmup"], cfg["epochs"]
    if cfg.get("swa"):  # cosine kończy się na SWA_LR w epoce swa_start, potem stałe LR
        swa_start, lr_min = swa_start_epoch(cfg), SWA_LR
        total = swa_start

    def lr_fn(epoch, current_lr):
        if cfg.get("swa") and epoch >= swa_start:
            return SWA_LR
        if epoch < warmup:
            return lr_max * (epoch + 1) / warmup
        progress = min((epoch - warmup) / max(1, total - warmup), 1.0)
        return lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * progress))

    return lr_fn


def swa_start_epoch(cfg):
    return int(cfg["epochs"] * SWA_START)  # 50 epok → uśredniamy epoki 38–50 (indeksy 37–49)


class SWA(Callback):
    """Średnia krocząca wag z końca epok >= start; zapis do <ckpt>/swa_avg.npz (przed state.json — wznawianie)."""

    def __init__(self, name, start, ckpt_dir):
        super().__init__()
        self.name, self.start, self.path = name, start, ckpt_dir / "swa_avg.npz"
        self.avg, self.n = None, 0

    def restore(self, epoch_done):
        if epoch_done == 0 or not self.path.exists():
            return
        z = np.load(self.path)
        if int(z["epoch"]) == epoch_done:
            self.n, self.avg = int(z["n"]), [z[f"w{i}"] for i in range(int(z["k"]))]
            log(f"[{self.name}] SWA: wczytano średnią z {self.n} epok")
        else:
            log(f"[{self.name}] SWA: checkpoint średniej z innej epoki — średnia od nowa")

    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.start:
            return
        w = self.model.get_weights()
        if self.avg is None:
            self.avg = [x.astype("float32") for x in w]
        else:
            for a, x in zip(self.avg, w):
                a += (x - a) / (self.n + 1)
        self.n += 1
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, epoch=epoch + 1, n=self.n, k=len(self.avg), **{f"w{i}": a for i, a in enumerate(self.avg)})
        os.replace(tmp, self.path)


def bn_update(model, x, cfg, max_batches=200):
    """Przelicza statystyki BatchNorm dla uśrednionych wag: średnia kumulatywna z paczek treningowych
    (augmentacja jak w treningu, bez mixup/CutMix), jak torch.optim.swa_utils.update_bn."""
    bns = [l for l in model.layers if isinstance(l, layers.BatchNormalization)]
    momenta = [l.momentum for l in bns]
    for l in bns:
        l.moving_mean.assign(np.zeros(l.moving_mean.shape, "float32"))
        l.moving_variance.assign(np.ones(l.moving_variance.shape, "float32"))
    aug = {k: v for k, v in cfg.get("aug", {}).items() if k not in ("mixup", "cutmix")}
    ds = AugDataset(x, np.zeros(len(x), "int32"), cfg["batch"], aug, cfg["seed"] + 1000)
    n = min(len(ds), max_batches)
    for k in range(n):
        for l in bns:
            l.momentum = k / (k + 1)  # nowa = k/(k+1)·stara + 1/(k+1)·paczka → średnia z k+1 paczek
        model(ds[k][0], training=True)
    for l, m in zip(bns, momenta):
        l.momentum = m
    return n


class EpochLogger(Callback):
    def __init__(self, name):
        super().__init__()
        self.name, self.t0 = name, time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        log(f"[{self.name}] EPOCH {epoch + 1}: train_acc={logs.get('accuracy', 0):.4f} "
            f"val_acc={logs.get('val_accuracy', 0):.4f} val_loss={logs.get('val_loss', 0):.4f} "
            f"t={time.time() - self.t0:.0f}s")


def _write_json_atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class TrainState(Callback):
    """EarlyStopping (opcjonalny) + restore_best_weights + checkpoint po każdej epoce (wznawianie).

    <dir>/last_eNNN.weights.h5 — wagi + stan optymalizatora po epoce NNN,
    <dir>/best_eNNN.weights.h5 — wagi + optymalizator najlepszej epoki (po val_accuracy),
    <dir>/state.json           — epoka, najlepszy wynik, licznik cierpliwości, historia metryk.
    state.json zapisywany atomowo PO wagach, więc zawsze wskazuje kompletne pliki.
    """

    def __init__(self, name, cfg, ckpt_dir, resume=True):
        super().__init__()
        self.name, self.patience, self.epochs, self.dir = name, cfg["patience"], cfg["epochs"], ckpt_dir
        self.state_path = ckpt_dir / "state.json"
        self.signature = {"desc": cfg["desc"], "epochs": cfg["epochs"], "batch": cfg["batch"],
                          "seed": cfg["seed"], "val_ids_md5": VAL_IDS_MD5}
        self.state = {**self.signature, "epoch": 0, "best": -1.0, "best_epoch": 0, "wait": 0,
                      "done": False, "last_file": None, "best_file": None, "train_sec": 0.0, "history": {}}
        if resume and self.state_path.exists():
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            if all(saved.get(k) == v for k, v in self.signature.items()):
                self.state = saved
            else:
                log(f"[{name}] checkpoint w {ckpt_dir} ma inną konfigurację — start od zera")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._t_epoch = None

    def restore(self, model):
        st = self.state
        if st["epoch"] == 0 or not st["last_file"]:
            return 0
        model.optimizer.build(model.trainable_variables)  # zmienne optymalizatora muszą istnieć przed load
        model.load_weights(self.dir / st["last_file"])
        it = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
        log(f"[{self.name}] WZNAWIAM po epoce {st['epoch']}/{self.epochs} (best val_acc={st['best']:.4f} "
            f"w epoce {st['best_epoch']}, optimizer.iterations={it})")
        return st["epoch"]

    def on_epoch_begin(self, epoch, logs=None):
        self._t_epoch = time.time()

    def on_epoch_end(self, epoch, logs=None):
        st, logs = self.state, logs or {}
        for k, v in logs.items():
            st["history"].setdefault(k, []).append(float(v))
        st["epoch"] = epoch + 1
        st["train_sec"] += time.time() - self._t_epoch
        old_last, old_best = st["last_file"], st["best_file"]

        cur = float(logs["val_accuracy"])
        if cur > st["best"]:
            st.update(best=cur, best_epoch=epoch + 1, wait=0, best_file=f"best_e{epoch + 1:03d}.weights.h5")
            self.model.save_weights(self.dir / st["best_file"])
        else:
            st["wait"] += 1
        if self.patience is not None and st["wait"] >= self.patience:
            self.model.stop_training = True
            st["done"] = True
            log(f"[{self.name}] early stopping po epoce {epoch + 1} (best epoka {st['best_epoch']})")
        if st["epoch"] >= self.epochs:
            st["done"] = True

        st["last_file"] = f"last_e{epoch + 1:03d}.weights.h5"
        self.model.save_weights(self.dir / st["last_file"])
        _write_json_atomic(self.state_path, st)
        for f in (old_last, old_best):
            if f and f not in (st["last_file"], st["best_file"]):
                (self.dir / f).unlink(missing_ok=True)

    def load_best(self, model):
        model.load_weights(self.dir / self.state["best_file"])
        log(f"[{self.name}] przywracam wagi najlepszej epoki: {self.state['best_epoch']}")


# ---------------------------------------------------------------------------
# Dane
# ---------------------------------------------------------------------------
def find_data():
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("train.csv")), next(Path("/kaggle/input").rglob("test.csv"))
    base = Path(__file__).resolve().parent
    return base / "train.csv", base / "test.csv"


def load_data():
    train_path, test_path = find_data()
    log(f"Wczytuję {train_path}")
    train = pd.read_csv(train_path)
    ids = train["id"].values
    y_all = train["label"].values.astype("int32")
    x_all = train.drop(columns=["id", "label"]).values.astype("float32").reshape(-1, 28, 28, 1) / 255.0

    from sklearn.model_selection import train_test_split
    tr_ids, va_ids = train_test_split(ids, test_size=VAL_SIZE, stratify=y_all, random_state=SEED)
    tr_ids, va_ids = np.sort(tr_ids), np.sort(va_ids)
    md5 = hashlib.md5(",".join(map(str, va_ids)).encode()).hexdigest()
    if md5 != VAL_IDS_MD5:
        raise RuntimeError(f"Podział walidacyjny różni się od referencyjnego ({md5} != {VAL_IDS_MD5})")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    tr_idx, va_idx = pos[tr_ids].values, pos[va_ids].values

    test = pd.read_csv(test_path)
    x_test = test.drop(columns=["id"]).values.astype("float32").reshape(-1, 28, 28, 1) / 255.0
    data = dict(x_train=x_all[tr_idx], y_train=y_all[tr_idx], x_val=x_all[va_idx], y_val=y_all[va_idx],
                x_test=x_test, test_ids=test["id"].values, md5=md5, x_all=x_all, y_all=y_all, ids_all=ids)
    if SMOKE:
        data["x_train"], data["y_train"] = data["x_train"][:4096], data["y_train"][:4096]
    log(f"  train {data['x_train'].shape}  val {data['x_val'].shape} (MD5 OK)  test {x_test.shape}")
    return data


def backend_info():
    backend = keras.backend.backend()
    if backend == "torch":
        import torch
        torch.backends.cudnn.benchmark = True
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "brak"
        version = f"torch {torch.__version__}"
    else:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        gpu = ", ".join(g.name for g in gpus) if gpus else "brak"
        version = f"tensorflow {tf.__version__}"
    device = "kaggle_gpu" if ON_KAGGLE else ("local_gpu" if gpu != "brak" else "local_cpu")
    return dict(backend=version, gpu=gpu, device=device, keras=keras.__version__)


# ---------------------------------------------------------------------------
# Jeden model
# ---------------------------------------------------------------------------
def run(name, data, info):
    cfg = get_config(name)
    out = OUT_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    keras.mixed_precision.set_global_policy("mixed_float16" if cfg.get("amp") else "float32")
    keras.utils.set_random_seed(cfg["seed"])
    model = cfg["build"]()
    if uses_mix(cfg):  # miękkie etykiety → one-hot (także walidacja w fit); metryka nazwana "accuracy" jak wcześniej
        model.compile(optimizer=make_optimizer(cfg), loss="categorical_crossentropy",
                      metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")])
    else:
        model.compile(optimizer=make_optimizer(cfg), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    log(f"\n[{name}] {cfg['desc']}  params={model.count_params():,}  batch={cfg['batch']}  "
        f"{info['backend']} GPU={info['gpu']}")

    state_cb = TrainState(name, cfg, out / "ckpt", resume=not FRESH)
    initial_epoch = state_cb.restore(model)
    callbacks = [state_cb, EpochLogger(name)]
    swa_cb = None
    if cfg.get("swa"):  # SWA przed TrainState: średnia zapisana, zanim state.json wskaże epokę
        swa_cb = SWA(name, swa_start_epoch(cfg), out / "ckpt")
        swa_cb.restore(initial_epoch)
        callbacks.insert(0, swa_cb)
    if cfg["schedule"] == "warmup_cosine":
        callbacks.append(LearningRateScheduler(make_lr_fn(cfg), verbose=0))

    x_tr, y_tr, x_val, y_val = data["x_train"], data["y_train"], data["x_val"], data["y_val"]
    cv_info = {}
    if "cv" in cfg:  # walidacja krzyżowa na całym train.csv: trening 4/5, walidacja (OOF) 1/5
        from sklearn.model_selection import StratifiedKFold
        folds = list(StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED).split(data["ids_all"], data["y_all"]))
        tr_idx, va_idx = folds[cfg["cv"]]
        x_tr, y_tr = data["x_all"][tr_idx], data["y_all"][tr_idx]
        x_val, y_val = data["x_all"][va_idx], data["y_all"][va_idx]
        if SMOKE:
            x_tr, y_tr = x_tr[:4096], y_tr[:4096]
        np.save(out / "val_ids.npy", data["ids_all"][va_idx])
        cv_info = {"cv_fold": cfg["cv"], "cv_folds": CV_FOLDS}
        log(f"[{name}] CV fold {cfg['cv']}/{CV_FOLDS}: trening {len(y_tr)}, walidacja OOF {len(y_val)} (cały train.csv)")
    if cfg.get("full"):  # cały train.csv; walidacja val10 jest W treningu → tylko kontrola działania
        x_tr, y_tr = data["x_all"], data["y_all"]
        if SMOKE:
            x_tr, y_tr = x_tr[:4096], y_tr[:4096]
        cv_info = {"full_data": True, "val_in_train": not SMOKE, "final_weights": "last_epoch"}
        log(f"[{name}] PEŁNY train.csv: trening {len(y_tr)}; walidacja {len(y_val)} = id val10 (w treningu, tylko kontrola)")
    if "aug" in cfg:  # rodziny v009/v010: potok z augmentacją (także "none" — kontrola w tym samym potoku)
        train_data = AugDataset(x_tr, y_tr, cfg["batch"], cfg["aug"], cfg["seed"], workers=2, max_queue_size=16)
        fit_kw = {}
    else:
        train_data, fit_kw = x_tr, dict(y=y_tr, batch_size=cfg["batch"])
    y_val_fit = np.eye(10, dtype="float32")[y_val] if uses_mix(cfg) else y_val
    if not state_cb.state["done"]:
        model.fit(train_data, validation_data=(x_val, y_val_fit), epochs=cfg["epochs"], initial_epoch=initial_epoch,
                  callbacks=callbacks, verbose=0, **fit_kw)
    else:
        log(f"[{name}] trening już zakończony w checkpoincie — tylko ewaluacja")
    st, extra = state_cb.state, {}
    if swa_cb is not None:  # model końcowy = średnia wag (bez wyboru epoki na walidacji)
        model.set_weights(swa_cb.avg)
        nb = bn_update(model, x_tr, cfg)
        extra = dict(swa_epochs=swa_cb.n, swa_start_epoch=swa_cb.start + 1, swa_lr=SWA_LR,
                     val_accuracy_best_epoch_no_swa=st["best"], best_epoch_no_swa=st["best_epoch"])
        log(f"[{name}] SWA: średnia z {swa_cb.n} epok (od {swa_cb.start + 1}.), BN przeliczone na {nb} paczkach")
    elif cfg.get("ema"):  # wagi EMA (fit robi to sam na końcu; tu także po wznowieniu zakończonego treningu)
        model.optimizer.finalize_variable_values(model.trainable_variables)
        nb = bn_update(model, x_tr, cfg)
        extra = dict(ema_momentum=cfg["ema"], val_accuracy_best_epoch_no_ema=st["best"], best_epoch_no_ema=st["best_epoch"])
        log(f"[{name}] EMA: wagi średniej wykładniczej ({cfg['ema']}), BN przeliczone na {nb} paczkach")
    elif cfg.get("full"):  # bez wyboru epoki: po fit (albo wznowieniu zakończonego) model ma wagi ostatniej epoki
        log(f"[{name}] model z ostatniej epoki ({st['epoch']}) — pełny train.csv, bez wyboru na walidacji")
    else:
        state_cb.load_best(model)

    val_probs = model.predict(x_val, batch_size=cfg["batch"], verbose=0)
    val_pred = val_probs.argmax(1)
    val_acc = float((val_pred == y_val).mean())
    val_loss = float(-np.log(np.clip(val_probs[np.arange(len(y_val)), y_val], 1e-7, 1.0)).mean())
    hist_acc = st["history"]["val_accuracy"]
    per_class = [round(float((val_pred[y_val == c] == c).mean()), 4) for c in range(10)]
    confusion = np.zeros((10, 10), dtype=int)  # wiersz = prawdziwa klasa, kolumna = predykcja
    np.add.at(confusion, (y_val, val_pred), 1)
    head = (f"SWA acc={val_acc:.4f} (średnia {swa_cb.n} epok)" if swa_cb is not None
            else f"EMA acc={val_acc:.4f}" if cfg.get("ema")
            else f"best acc={val_acc:.4f} (epoka {st['best_epoch']})")
    log(f"\n=== [{name}] WYNIK WALIDACJI (10%, n={len(y_val)}): {head}  "
        f"last acc={hist_acc[-1]:.4f} (epoka {len(hist_acc)})  loss={val_loss:.4f}  czas={st['train_sec']:.0f}s ===")
    log(f"[{name}] accuracy per klasa: {per_class}")
    if swa_cb is not None or cfg.get("ema"):
        log(f"[{name}] bez uśredniania: best epoka {st['best_epoch']} acc={st['best']:.4f}, ostatnia {hist_acc[-1]:.4f}")

    test_probs = model.predict(data["x_test"], batch_size=cfg["batch"], verbose=0)
    tta = {}
    if "flip" in cfg.get("aug", {}):  # flip-TTA: średnia z oryginału i poziomego odbicia
        flip = lambda x: np.ascontiguousarray(x[:, :, ::-1])  # noqa: E731
        val_tta = (val_probs + model.predict(flip(x_val), batch_size=cfg["batch"], verbose=0)) / 2
        test_tta = (test_probs + model.predict(flip(data["x_test"]), batch_size=cfg["batch"], verbose=0)) / 2
        np.save(out / "val_probs_tta.npy", val_tta.astype("float32"))
        np.save(out / "test_probs_tta.npy", test_tta.astype("float32"))
        tta = {"val_accuracy_tta_flip": float((val_tta.argmax(1) == y_val).mean())}
        log(f"[{name}] flip-TTA: val acc={tta['val_accuracy_tta_flip']:.4f} (bez TTA {val_acc:.4f})")
    pd.DataFrame({"id": data["test_ids"], "label": test_probs.argmax(1)}).to_csv(out / "submission.csv", index=False)
    np.save(out / "val_probs.npy", val_probs.astype("float32"))
    np.save(out / "test_probs.npy", test_probs.astype("float32"))
    clean = cfg["build"]()  # zapis samych wag modelu (bez stanu optymalizatora — 3× mniejszy plik)
    clean.set_weights(model.get_weights())
    clean.save_weights(out / "best.weights.h5")

    results = {
        "model": name, "desc": cfg["desc"], "aug": cfg.get("aug"), "seed": cfg["seed"],
        "split": {"val_size": VAL_SIZE, "seed": SEED, "n_train": int(len(y_tr)), "n_val": int(len(y_val)),
                  "val_ids_md5": data["md5"]},
        "val_accuracy": val_acc, "val_accuracy_last": hist_acc[-1], "val_loss": val_loss, **tta, **extra,
        "swa": bool(cfg.get("swa")), "ema": cfg.get("ema"), **cv_info,
        "best_epoch": st["best_epoch"], "epochs_trained": len(hist_acc), "time_sec": round(st["train_sec"], 1),
        "params": int(model.count_params()), "batch": cfg["batch"], "smoke": SMOKE,
        "val_acc_per_class": per_class, "confusion_matrix": confusion.tolist(), **info, "history": st["history"],
    }
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    shutil.rmtree(out / "ckpt", ignore_errors=True)
    log(f"[{name}] zapisano wyniki do {out}")
    return results


# ---------------------------------------------------------------------------
# Kilka GPU: osobny proces na kartę (CUDA_VISIBLE_DEVICES), modele w procesie kolejno
# ---------------------------------------------------------------------------
SOURCE_MARKER = "train_closet.py — wspólny silnik treningowy"


def script_path():
    """Ścieżka do pliku z tym skryptem — potrzebna, by uruchomić go w podprocesach.

    Kaggle zamienia kernel typu "script" na notatnik (__script__.ipynb), gdzie nie ma __file__.
    Wtedy kod bierzemy z historii komórek IPython (od komórki z nagłówkiem tego pliku) i zapisujemy do /tmp.
    """
    try:
        p = Path(__file__).resolve()
        if p.exists():
            return p
    except NameError:
        pass
    try:
        from IPython import get_ipython
        cells = list(get_ipython().user_ns["In"])
        start = min(i for i, c in enumerate(cells) if SOURCE_MARKER in c)  # pierwsza komórka = nagłówek pliku
        p = Path("/tmp/train_closet_job.py")
        p.write_text("\n".join(cells[start:]), encoding="utf-8")
        return p
    except Exception as e:  # noqa: BLE001
        log(f"[launcher] nie udało się odtworzyć pliku skryptu: {e!r}")
        return None


def launch(jobs):
    forward = [a for a in ARGS if a.startswith("--") and not a.startswith("--jobs")]
    path = script_path()
    if path is None:  # awaryjnie: wszystkie modele kolejno w tym procesie (jedna karta)
        log("[launcher] TRYB AWARYJNY: modele kolejno w jednym procesie")
        info = backend_info()
        data = load_data()
        for models in jobs:
            for m in models:
                run(m, data, info)
        return
    procs = []
    for gpu, models in enumerate(jobs):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        cmd = [sys.executable, "-u", str(path), *models, *forward]
        log(f"[launcher] GPU {gpu}: {' → '.join(models)}")
        procs.append((models, subprocess.Popen(cmd, env=env)))
    codes = [(m, p.wait()) for m, p in procs]
    log(f"\n[launcher] kody wyjścia: {codes}")
    log("[launcher] PODSUMOWANIE (val 10%):")
    for models, _ in procs:
        for m in models:
            f = OUT_DIR / m / "results.json"
            if f.exists():
                r = json.loads(f.read_text(encoding="utf-8"))
                log(f"  {m:28s} best={r['val_accuracy']:.4f} (ep {r['best_epoch']})  last={r['val_accuracy_last']:.4f}  "
                    f"czas={r['time_sec'] / 60:.0f} min")
            else:
                log(f"  {m:28s} BRAK WYNIKÓW")


def main():
    models = [a for a in ARGS if not a.startswith("--")]
    if "--jobs" in FLAGS:
        return launch([j.split(",") for j in FLAGS["--jobs"].split("|")])
    if not models:
        if ON_KAGGLE:
            return launch(KAGGLE_JOBS)
        raise SystemExit("Podaj nazwy modeli, np.: python train_closet.py v010_crop4  (albo --jobs=...)")
    for m in models:
        get_config(m)  # walidacja nazw przed wczytaniem danych
    info = backend_info()
    log(f"Keras {info['keras']}, backend {info['backend']}, GPU: {info['gpu']}")
    data = load_data()
    summary = {m: run(m, data, info)["val_accuracy"] for m in models}
    log(f"\nPODSUMOWANIE val_acc (10%): {json.dumps(summary)}")


if __name__ == "__main__":
    main()
