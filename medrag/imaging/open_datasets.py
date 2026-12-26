"""Additional openly licensed image collections used to train and to externally test the specialist heads.

Each iterator yields ``(group id, split, {concept: 0/1}, raw image bytes)`` like those in ``train_heads``. Only
collections that may be used without a signed agreement are listed. MIMIC-CXR, VinDr-CXR, PadChest and Messidor are
deliberately absent: re-uploads of them exist, but using one would breach the original data-use agreements.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator

Sample = tuple[str, str, dict[str, int], bytes]

NIH_REPO = "arudaev/chest-xray-14-320"
TB_REPO = "Famatsu123/montgomery-shenzhen-tuberculosis-cxr"
RFMID_REPO = "ctmedtech/RFMID"
IDRID_REPO = "amin-nejad/idrid-disease-grading"
NCT_REPO = "1aurent/NCT-CRC-HE"

# name -> (what it is, licence or terms, source, how to cite)
SOURCES = {
    "NIH ChestX-ray14 (subset)": ("chest X-rays, labels mined from reports", "free use with attribution (NIH CC)",
                                  NIH_REPO, "Wang X et al., CVPR 2017"),
    "Shenzhen + Montgomery": ("chest X-rays with and without tuberculosis", "public, NLM; cite the papers",
                              TB_REPO, "Jaeger S et al., IEEE TMI 2014"),
    "RFMiD (subset)": ("fundus photographs, 46 conditions, graded by two experts", "CC BY 4.0",
                       RFMID_REPO, "Pachade S et al., Data 2021"),
    "IDRiD": ("fundus photographs graded for diabetic retinopathy", "CC BY 4.0",
              IDRID_REPO, "Porwal P et al., Data 2018"),
    "NCT-CRC-HE-100K / CRC-VAL-HE-7K": ("colorectal tissue patches, 9 classes", "CC BY 4.0",
                                        NCT_REPO, "Kather JN et al., Zenodo 2018"),
}


def _parquet_rows(repo: str, name: str, step: int = 1, batch: int = 64) -> Iterator[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    i = 0
    for b in pq.ParquetFile(hf_hub_download(repo, name, repo_type="dataset")).iter_batches(batch):
        for row in b.to_pylist():
            if i % step == 0:
                yield row
            i += 1


def nih_labels(text: str) -> dict[str, int]:
    """Nodule and mass are one concept, as in the report labeller."""
    found = set(text.split("|"))
    return {"pneumothorax": int("Pneumothorax" in found), "nodule": int(bool(found & {"Nodule", "Mass"})),
            "pleural effusion": int("Effusion" in found), "cardiomegaly": int("Cardiomegaly" in found),
            "atelectasis": int("Atelectasis" in found),
            "consolidation": int(bool(found & {"Consolidation", "Pneumonia"}))}


def iter_nih() -> Iterator[Sample]:
    """Two training shards (all pneumothorax/nodule images, every sixth other one) and every second image of two
    official test shards."""
    for shard in (1, 3):
        for i, row in enumerate(_parquet_rows(NIH_REPO, f"data/train-{shard:05d}-of-00012.parquet")):
            y = nih_labels(row["labels"])
            if y["pneumothorax"] or y["nodule"] or i % 6 == 0:
                yield row["filename"].split("_")[0], "nih-train", y, row["image"]["bytes"]
    for shard in (9, 10):
        for row in _parquet_rows(NIH_REPO, f"data/test-{shard:05d}-of-00012.parquet", 2):
            yield row["filename"].split("_")[0], "nih-test", nih_labels(row["labels"]), row["image"]["bytes"]


def iter_tb() -> Iterator[Sample]:
    """One image per person; the last digit of the file name is the tuberculosis label."""
    import zipfile

    from huggingface_hub import hf_hub_download

    for file, split in (("ChinaSet_AllFiles.zip", "shenzhen"), ("MontgomerySet.zip", "montgomery")):
        with zipfile.ZipFile(hf_hub_download(TB_REPO, file, repo_type="dataset")) as z:
            for name in sorted(z.namelist()):
                m = re.search(r"(?:^|/)((?:CHN|MCU)CXR_\d+)_([01])\.png$", name)
                if m and "Mask" not in name and "__MACOSX" not in name:
                    yield m.group(1), split, {"tuberculosis": int(m.group(2))}, z.read(name)


def iter_rfmid() -> Iterator[Sample]:
    """Official training images (all AMD, every fourth other one) and the complete official test set."""
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    def get(path: str) -> str:
        return hf_hub_download(RFMID_REPO, path, repo_type="dataset")

    for split, file, out in (("Training", "RFMiD_Training_Labels.csv", "rfmid-train"),
                             ("Test", "RFMiD_Testing_Labels.csv", "rfmid-test")):
        folder = f"{split}_Set/{split}_Set"
        with open(get(f"{folder}/{file}"), encoding="utf-8-sig") as f:
            rows = [r for i, r in enumerate(csv.DictReader(f)) if split == "Test" or r["ARMD"] == "1" or i % 4 == 0]
        with ThreadPoolExecutor(4) as pool:
            paths = pool.map(get, [f"{folder}/{split}/{r['ID']}.png" for r in rows])
            for r, path in zip(rows, paths, strict=True):
                with open(path, "rb") as img:
                    yield (f"{split}-{r['ID']}", out,
                           {"age-related macular degeneration": int(r["ARMD"]), "diabetic retinopathy": int(r["DR"])},
                           img.read())


def iter_idrid() -> Iterator[Sample]:
    """Used only as an external test of the diabetic retinopathy head."""
    for name in ("data/train-00000-of-00001-d81b05cdbfbe95cd.parquet",
                 "data/test-00000-of-00001-3eaaa0286c6f240e.parquet"):
        for i, row in enumerate(_parquet_rows(IDRID_REPO, name, batch=16)):
            yield f"{name[5:9]}-{i}", "idrid", {"diabetic retinopathy": int(row["label"] != 0)}, row["image"]["bytes"]


NCT_TUMOUR = 8  # class index of TUM (colorectal adenocarcinoma epithelium)
NCT_SKIP = {1}  # empty background


def iter_nct() -> Iterator[Sample]:
    """Tumour against all other tissue. CRC-VAL-HE-7K comes from other patients than NCT-CRC-HE-100K."""
    from huggingface_hub import list_repo_files

    files = sorted(list_repo_files(NCT_REPO, repo_type="dataset"))
    train = [f for f in files if re.search(r"100K-000(04|10|14|16|18|24)-of", f)]
    for split, names in (("nct-train", train), ("crc-val", [f for f in files if "CRC_VAL" in f])):
        for name in names:
            for i, row in enumerate(_parquet_rows(NCT_REPO, name, 10)):
                if row["label"] not in NCT_SKIP:
                    # the release has no patient IDs: blocks of neighbouring patches stay in one fold
                    yield f"{name[5:40]}-{i // 20}", split, {"carcinoma": int(row["label"] == NCT_TUMOUR)}, \
                        row["image"]["bytes"]
