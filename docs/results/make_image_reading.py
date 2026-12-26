"""Write image_reading.md from the metrics stored with the shipped heads (python docs/results/make_image_reading.py)."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADS = HERE.parents[1] / "medrag" / "imaging" / "heads"

rows, external = [], []
for modality in ("xray", "fundus", "histopathology"):
    h = json.loads((HEADS / f"{modality}.json").read_text())
    for concept, m in h["metrics"].items():
        t = m["test"]
        rows.append(f"| {modality} | {concept} | {t['positives']}/{t['n']} | {m['cv_auroc']:.2f} | {t['auroc']:.2f} | "
                    f"{t['sensitivity']:.2f} | {t['specificity']:.2f} | {t['precision']:.2f} | "
                    f"{'yes' if m['shipped'] else '**no**'} |")
        others = dict(m.get("external", {}))
        if concept == "tuberculosis":
            others["montgomery"] = t
        for name, e in others.items():
            external.append(f"| {concept} | {name} | {e['positives']}/{e['n']} | {e['auroc']:.2f} | "
                            f"{e['sensitivity']:.2f} | {e['specificity']:.2f} |")
text = """# Specialist classifiers on held-out real images

Reproduce with `medrag train-heads`. Each head is scored on images it was not trained or tuned on; the splits are
described in [EVALUATION.md](../EVALUATION.md). A head is shipped only if its cross-validated AUROC on *training*
data is at least 0.70 (for pneumothorax, nodule and tuberculosis also on a second hospital). The histopathology
head was refitted once with a wider regularisation grid after its first test score, because cross-validation had
chosen the edge of the grid (test AUROC 0.785, then 0.789).

| Modality | Finding | Test positives/images | CV AUROC | Test AUROC | Sensitivity | Specificity | Precision | Shipped |
|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

## Other collections

The same heads on collections from other sources. No image of these collections was used for training, except that RFMiD
supplied training images (from its separate training split) for diabetic retinopathy.

| Finding | Collection | Positives/images | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
""" + "\n".join(external) + """

## How to read this

* **Not assessed**: pneumothorax, pulmonary nodule and tuberculosis. Every X-ray report summary names them.
  Pneumothorax is an emergency finding: never read a "normal" result as excluding it.
  * Pneumothorax and nodule were trained again on NIH ChestX-ray14 (582 and 1,243 positive images). They stayed
    below the bar there, and were close to chance on IU X-ray. More images alone did not solve this; a network
    trained end to end on a GPU is the next step.
  * Tuberculosis looks excellent within one hospital (cross-validated AUROC 0.91 on Shenzhen) but finds only 26% of
    the cases in Montgomery. This is why a second hospital is part of the shipping rule for these three.
* **Diabetic retinopathy** was retrained with RFMiD images. The first version, trained on APTOS alone, flagged 53%
  of the RFMiD test images without retinopathy; now it is 9%. On IDRiD, which was never used for training,
  specificity rose from 0.34 to 0.87 while sensitivity fell from 0.97 to 0.79. The APTOS test images were scored
  twice (before and after).
* **Carcinoma heads are organ-specific.** The breast head flags 95% of normal colorectal tissue, so a colorectal
  head was added, and a router decides which one applies (97% of breast and 95% of colorectal test images are
  routed correctly). Other organs are not supported: do not use the system on them.
* **Breast carcinoma**: 25 test patients, high sensitivity but specificity near 0.5. It suits "do not miss"
  screening, not confirmation.
* **Age-related macular degeneration**: only 31 positive test images, all from the same source as the training
  images.
* **Glaucoma** is camera-dependent: on normal APTOS images the head flags about 20% (7% on REFUGE itself).
* **X-ray labels** come from the radiologists' reports through a rule-based labeller, and the collection mixes
  frontal and lateral views. Both limit the measurable accuracy.
"""
(HERE / "image_reading.md").write_text(text)
