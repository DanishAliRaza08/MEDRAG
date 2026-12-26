# Specialist classifiers on held-out real images

Reproduce with `medrag train-heads`. Each head is scored on images it was not trained or tuned on; the splits are
described in [EVALUATION.md](../EVALUATION.md). A head is shipped only if its cross-validated AUROC on *training*
data is at least 0.70. The histopathology head was refitted once with a wider regularisation grid after its first test
score, because cross-validation had chosen the edge of the grid (test AUROC 0.785, then 0.789).

| Modality | Finding | Test positives/images | CV AUROC | Test AUROC | Sensitivity | Specificity | Precision | Shipped |
|---|---|---|---|---|---|---|---|---|
| xray | atelectasis | 72/615 | 0.74 | 0.81 | 0.56 | 0.85 | 0.32 | yes |
| xray | cardiomegaly | 48/615 | 0.85 | 0.86 | 0.65 | 0.89 | 0.32 | yes |
| xray | consolidation | 44/615 | 0.75 | 0.75 | 0.36 | 0.91 | 0.24 | yes |
| xray | nodule | 28/615 | 0.61 | 0.62 | 0.21 | 0.82 | 0.05 | **no** |
| xray | pleural effusion | 26/615 | 0.82 | 0.89 | 0.50 | 0.97 | 0.43 | yes |
| xray | pneumothorax | 2/615 | 0.58 | 0.71 | 0.00 | 0.83 | 0.00 | **no** |
| fundus | diabetic retinopathy | 145/236 | 0.99 | 0.99 | 0.97 | 0.92 | 0.95 | yes |
| fundus | glaucoma | 40/400 | 0.94 | 0.91 | 0.70 | 0.93 | 0.52 | yes |
| histopathology | carcinoma | 1050/1354 | 0.82 | 0.79 | 0.90 | 0.49 | 0.86 | yes |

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
