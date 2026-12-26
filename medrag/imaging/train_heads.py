"""Train and test the specialist heads (``medrag train-heads``) on public, de-identified images.

Rules that keep the reported numbers honest:

* **No leakage.** IU X-ray: heads are fitted on the public *train* split only, minus every study whose report also
  occurs in the test split. BreaKHis: split by patient, never by image. REFUGE: the official train/test split.
* **Same input as production.** Every image passes through MedRAG's de-identification first.
* **Thresholds from training data.** The regularisation strength and the decision threshold of each head come from
  cross-validation inside the training split; the test split is scored once, at the end.
* **Weak heads are not shipped.** A finding whose cross-validated AUROC is below ``MIN_CV_AUROC`` keeps its metrics in
  the file, but gets no head: the system then says it did not assess that finding instead of guessing.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .specialist import HEADS_DIR, build_extractor, standardise

IU_REPO = "MLforHealthcare/Indiana_University_Chest_X-ray_Collection"
APTOS_REPO = "EslamHasan/APTOS2019DiabeticRetinopathy"
# The mirror is sorted by grade, so shards are chosen to cover all five grades.
APTOS_SHARDS = (0, 1, 2, 3, 5, 9, 11, 13, 15, 17, 20, 21)
APTOS_NO_DR = 2  # class index of "No DR"
REFUGE_REPO = "jiayuanz3/REFUGE"
BREAKHIS_REPO = "hirundo-io/BreaKHis-original"

MIN_CV_AUROC = 0.70

# (group id, split, {concept: 0/1, or absent if unknown}, raw image bytes)
Sample = tuple[str, str, dict[str, int], bytes]


def iter_iu_xray() -> Iterator[Sample]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from ..datasets import label_report, split_report

    files = [("test", "data/test-00000-of-00001.parquet")] + [
        ("train", f"data/train-0000{i}-of-00003.parquet") for i in range(3)]
    test_reports: set[str] = set()
    for split, name in files:
        seen: set[str] = set()
        for batch in pq.ParquetFile(hf_hub_download(IU_REPO, name, repo_type="dataset")).iter_batches(64):
            for row in batch.to_pylist():
                report = row["report"] or ""
                findings, impression = split_report(report)
                if not impression:
                    continue
                if split == "test":
                    test_reports.add(report)
                    if report in seen:  # same rule as datasets.prepare_iu_xray: one image per report
                        continue
                elif report in test_reports:
                    continue
                seen.add(report)
                group = hashlib.sha1(report.encode()).hexdigest()[:12]
                yield group, split, label_report(f"{findings} {impression}"), row["image"]["bytes"]


def _hash_split(key: str, test_fraction: float) -> str:
    return "test" if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 1000 < test_fraction * 1000 else "train"


def iter_fundus() -> Iterator[Sample]:
    import zipfile

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    for shard in APTOS_SHARDS:
        path = hf_hub_download(APTOS_REPO, f"data/train-{shard:05d}-of-00022.parquet", repo_type="dataset")
        for batch in pq.ParquetFile(path).iter_batches(16):
            for row in batch.to_pylist()[::2]:  # every second image: about 1,000, balanced over the grades
                raw = row["image"]["bytes"]
                key = hashlib.sha1(raw).hexdigest()[:12]  # exact duplicates stay in one split
                yield key, _hash_split(key, 0.25), {"diabetic retinopathy": int(row["label"] != APTOS_NO_DR)}, raw
    with zipfile.ZipFile(hf_hub_download(REFUGE_REPO, "REFUGE.zip", repo_type="dataset")) as z:
        for name, split, label in refuge_index(z):
            yield Path(name).stem, split, {"glaucoma": label}, z.read(name)


def refuge_index(z) -> list[tuple[str, str, int]]:
    """(image name, split, glaucoma label) from the CSVs of the REFUGE mirror. Validation images join training."""
    import csv

    names = set(z.namelist())
    out: dict[str, tuple[str, int]] = {}
    for file, folder, split in (("REFUGETrain", "Training-400", "train"), ("REFUGE1Val", "Validation-400", "train"),
                                ("REFUGE1Test", "Test-400", "test")):
        for row in csv.DictReader(io.StringIO(z.read(f"REFUGE/{file}.csv").decode("utf-8"))):
            m = re.search(rf"{folder}/(\d+)/", row["multimaskName"] or "")
            name = f"REFUGE/{folder}/{m.group(1)}/{m.group(1)}.jpg" if m else ""
            if name not in names:
                continue
            label = int(row["label"])
            if name in out and out[name] != (split, label):
                raise ValueError(f"conflicting REFUGE labels for {name}")
            out[name] = (split, label)
    return [(name, split, label) for name, (split, label) in out.items()]


def iter_breakhis() -> Iterator[Sample]:
    import zipfile

    from huggingface_hub import hf_hub_download

    with zipfile.ZipFile(hf_hub_download(BREAKHIS_REPO, "breakhis.zip", repo_type="dataset")) as z:
        images = []
        for name in sorted(z.namelist()):
            m = re.search(r"/(benign|malignant)/SOB/[^/]+/SOB_[BM]_[A-Z]+[_-](\d+-[0-9A-Z]+)/\d+X/[^/]+$", name)
            if m:
                patient = re.sub(r"[A-Z]+$", "", m.group(2))  # 14-22549AB and 14-22549CD: slides of one patient
                images.append((name, patient, int(m.group(1) == "malignant")))
        test = breakhis_test_patients({(p, y) for _, p, y in images})
        for name, patient, y in images[::2]:  # neighbouring fields of one slide are near-duplicates: use every second
            yield patient, "test" if patient in test else "train", {"carcinoma": y}, z.read(name)


def breakhis_test_patients(patients: set[tuple[str, int]], fraction: float = 0.35) -> set[str]:
    """A fixed pseudo-random 35% of the patients of each class (a plain random split leaves too few benign ones)."""
    out = set()
    for cls in (0, 1):
        ids = sorted((p for p, y in patients if y == cls), key=lambda p: hashlib.sha1(p.encode()).hexdigest())
        out |= set(ids[: round(len(ids) * fraction)])
    return out


DATASETS = {"xray": iter_iu_xray, "fundus": iter_fundus, "histopathology": iter_breakhis}
DATA_NAMES = {"xray": "IU X-ray (Open-i)", "fundus": "APTOS 2019 + REFUGE", "histopathology": "BreaKHis"}


def _prepare(sample: Sample) -> Sample:
    """De-identify, then shrink to what the encoders need (runs in worker processes)."""
    from ..deid.image import deidentify_pixels

    group, split, labels, raw = sample
    img = standardise(deidentify_pixels(raw, use_ocr=False)[0])
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return group, split, labels, buf.getvalue()


def extract(modality: str, extractor, cache: Path, workers: int = 3, log=print) -> dict:
    """Features for the whole dataset of a modality, cached as .npz."""
    path = cache / f"{modality}.npz"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        X, groups, splits, labels = [], [], [], []
        it = DATASETS[modality]()
        # spawn: forking after torch has started its thread pool deadlocks
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            while batch := list(islice(it, 96)):
                rows = list(pool.map(_prepare, batch, chunksize=8))
                for i in range(0, len(rows), 32):
                    X.extend(extractor.features_batch([r[3] for r in rows[i: i + 32]]))
                groups += [r[0] for r in rows]
                splits += [r[1] for r in rows]
                labels += [json.dumps(r[2]) for r in rows]
                log(f"  {modality}: {len(X)} images", flush=True)
        np.savez_compressed(path, X=np.stack(X), groups=groups, splits=splits, labels=labels)
    d = np.load(path)
    return {"X": d["X"], "groups": d["groups"], "splits": d["splits"], "labels": [json.loads(s) for s in d["labels"]]}


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest F1."""
    order = np.argsort(-p)
    tp = np.cumsum(y[order])
    f1 = 2 * tp / (np.arange(1, len(y) + 1) + y.sum())
    i = int(np.argmax(f1))
    nxt = p[order][i + 1] if i + 1 < len(y) else p[order][i]
    return float((p[order][i] + nxt) / 2)


def _scores(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = p >= thr
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"n": int(len(y)), "positives": int(y.sum()), "auroc": round(float(roc_auc_score(y, p)), 4),
            "auprc": round(float(average_precision_score(y, p)), 4), "precision": round(prec, 4),
            "sensitivity": round(rec, 4), "specificity": round(tn / max(1, tn + fp), 4),
            "f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4)}


def train(modality: str, data: dict, log=print) -> tuple[dict, dict]:
    """Fit one head per concept. Returns (heads to store, test metrics)."""
    import warnings

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")  # C= is being renamed to alpha=
    X, splits, labels, groups = data["X"], data["splits"], data["labels"], data["groups"]
    tr = splits == "train"
    mean, scale = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mean) / scale
    heads: dict = {"concepts": {}}
    metrics: dict = {}
    for concept in sorted({c for y in labels for c in y}):
        known = np.array([concept in y for y in labels])
        y = np.array([y.get(concept, 0) for y in labels])
        a, b = tr & known, (splits == "test") & known
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        best = None
        for C in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10):
            model = LogisticRegression(C=C, max_iter=2000)
            p = cross_val_predict(model, Z[a], y[a], groups=groups[a], cv=cv, method="predict_proba")[:, 1]
            auc = roc_auc_score(y[a], p)
            if best is None or auc > best[0]:
                best = (auc, C, best_threshold(y[a], p))
        auc, C, thr = best
        model = LogisticRegression(C=C, max_iter=2000).fit(Z[a], y[a])
        if auc >= MIN_CV_AUROC:
            heads["concepts"][concept] = {"coef": [round(float(v), 6) for v in model.coef_[0]],
                                          "intercept": round(float(model.intercept_[0]), 6),
                                          "threshold": round(thr, 4)}
        metrics[concept] = {"shipped": bool(auc >= MIN_CV_AUROC),
                            "cv_auroc": round(float(auc), 4), "C": C, "threshold": round(thr, 4),
                            "train_n": int(a.sum()), "train_positives": int(y[a].sum()),
                            "test": _scores(y[b], model.predict_proba(Z[b])[:, 1], thr)}
        log(f"  {modality}/{concept}: {metrics[concept]}", flush=True)
    heads["mean"] = [round(float(v), 6) for v in mean]
    heads["scale"] = [round(float(v), 6) for v in scale]
    return heads, metrics


def run(modalities, cache: Path, out_dir: Path = HEADS_DIR, image_encoder: str | None = None, log=print) -> dict:
    from ..config import get_settings
    from .encoder import BiomedCLIPEncoder

    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    clip = BiomedCLIPEncoder(image_encoder or get_settings().image_encoder)
    for modality in modalities:
        extractor = build_extractor(modality, clip)
        heads, metrics = train(modality, extract(modality, extractor, cache, log=log), log=log)
        meta = {"modality": modality, "data": DATA_NAMES[modality],
                "features": extractor.description, "metrics": metrics}
        (out_dir / f"{modality}.json").write_text(json.dumps({**meta, **heads}) + "\n")
        results[modality] = meta
    return results
