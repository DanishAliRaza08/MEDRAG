"""Write image_reading.md from the metrics stored with the shipped heads (python docs/results/make_image_reading.py)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADS = HERE.parents[1] / "medrag" / "imaging" / "heads"

rows = []
for modality in ("xray", "fundus", "histopathology"):
    h = json.loads((HEADS / f"{modality}.json").read_text())
    for concept, m in h["metrics"].items():
        t = m["test"]
        rows.append(f"| {modality} | {concept} | {t['positives']}/{t['n']} | {m['cv_auroc']:.2f} | {t['auroc']:.2f} | "
                    f"{t['sensitivity']:.2f} | {t['specificity']:.2f} | {t['precision']:.2f} | "
                    f"{'yes' if m['shipped'] else '**no**'} |")
text = """# Specialist classifiers on held-out real images

Reproduce with `medrag train-heads`. Each head is scored on images it was not trained or tuned on; the splits are
described in [EVALUATION.md](../EVALUATION.md). A head is shipped only if its cross-validated AUROC on *training*
data is at least 0.70. The histopathology head was refitted once with a wider regularisation grid after its first test
score, because cross-validation had chosen the edge of the grid (test AUROC 0.785, then 0.789).

| Modality | Finding | Test positives/images | CV AUROC | Test AUROC | Sensitivity | Specificity | Precision | Shipped |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

## How to read this

* **Not assessed**: pulmonary nodule and pneumothorax. The heads could not separate them from other studies (there are
  only 40 pneumothorax training images), so the system does not guess, and every
  report summary names them. Pneumothorax is an emergency finding: never read a "normal" result as excluding it.
* **X-ray labels** come from the radiologists' reports through a rule-based labeller, and the collection mixes frontal
  and lateral views. Both limit the measurable accuracy.
* **Glaucoma** is camera-dependent: on normal APTOS images, which come from another source than the REFUGE training
  images, the head flags about 20% (7% on REFUGE itself). Validate it on local images before use.
* **Diabetic retinopathy** may be optimistic: the APTOS release has no patient identifiers, so two eyes of one patient
  can fall on both sides of the split, and all images come from one screening programme.
* **Carcinoma**: 25 test patients, high sensitivity but specificity near 0.5, so about half of the benign images are
  flagged. It suits "do not miss" screening, not confirmation.
"""
(HERE / "image_reading.md").write_text(text)
