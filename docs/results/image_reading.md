# Specialist classifiers on held-out real images

Reproduce with `medrag train-heads`. Each head is scored on images it was not trained or tuned on; the splits are
described in [EVALUATION.md](../EVALUATION.md). A head is shipped only if its cross-validated AUROC on *training*
data is at least 0.70 (for pneumothorax, nodule and tuberculosis also on a second hospital). The histopathology
head was refitted once with a wider regularisation grid after its first test score, because cross-validation had
chosen the edge of the grid (test AUROC 0.785, then 0.789).

| Modality | Finding | Test positives/images | CV AUROC | Test AUROC | Sensitivity | Specificity | Precision | Shipped |
|---|---|---|---|---|---|---|---|---|
| xray | atelectasis | 72/615 | 0.74 | 0.81 | 0.56 | 0.85 | 0.32 | yes |
| xray | cardiomegaly | 48/615 | 0.85 | 0.86 | 0.65 | 0.89 | 0.32 | yes |
| xray | consolidation | 44/615 | 0.75 | 0.75 | 0.36 | 0.91 | 0.24 | yes |
| xray | nodule | 294/2048 | 0.67 | 0.57 | 0.78 | 0.27 | 0.15 | **no** |
| xray | pleural effusion | 26/615 | 0.82 | 0.89 | 0.50 | 0.97 | 0.43 | yes |
| xray | pneumothorax | 295/2048 | 0.70 | 0.69 | 0.87 | 0.34 | 0.18 | **no** |
| xray | tuberculosis | 58/138 | 0.91 | 0.69 | 0.26 | 0.94 | 0.75 | **no** |
| fundus | diabetic retinopathy | 145/236 | 0.93 | 0.97 | 0.95 | 0.96 | 0.97 | yes |
| fundus | glaucoma | 40/400 | 0.94 | 0.91 | 0.70 | 0.93 | 0.52 | yes |
| fundus | age-related macular degeneration | 31/640 | 0.90 | 0.93 | 0.61 | 0.95 | 0.37 | yes |
| histopathology | carcinoma | 1050/1354 | 0.82 | 0.79 | 0.90 | 0.49 | 0.86 | yes |
| histopathology | colorectal carcinoma | 124/635 | 0.99 | 0.99 | 0.94 | 0.98 | 0.91 | yes |

## Other collections

The same heads on collections from other sources. No image of these collections was used for training, except that RFMiD
supplied training images (from its separate training split) for diabetic retinopathy.

| Finding | Collection | Positives/images | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| nodule | iu-xray-test | 28/615 | 0.57 | 0.61 | 0.47 |
| pneumothorax | iu-xray-test | 2/615 | 0.80 | 1.00 | 0.58 |
| tuberculosis | montgomery | 58/138 | 0.69 | 0.26 | 0.94 |
| diabetic retinopathy | rfmid-test | 124/640 | 0.87 | 0.70 | 0.91 |
| diabetic retinopathy | idrid | 348/516 | 0.90 | 0.79 | 0.87 |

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
