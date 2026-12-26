# Evaluation results

| File | What |
|---|---|
| `offline_synthetic.*` | Offline mode (deterministic stand-ins): retrieval on both gold sets + synthetic-image ablations. Harness check. |
| `offline_standin_iu_xray.*` | Offline heuristic "VLM" on 12 real IU X-rays: the baseline that real mode must beat. |
| `real_mode_v2_iu_xray.*` | **Real mode, current system**: specialist classifiers + Qwen2.5-VL-3B, claim-level self-correction, 20 real IU X-ray studies, all four variants. |
| [`image_reading.md`](image_reading.md) | Classifier accuracy per finding on held-out X-ray, fundus and histopathology images. |
| `vision_*.json` | Image reading alone on IU X-ray: VLM only vs classifiers (same 40 studies), and classifiers on all 150. |
| `real_mode_cpu_iu_xray.*` | First real-mode pilot (November, VLM only): BGE-M3, bge-reranker-v2-m3, Qwen2.5-VL-3B (CPU, built-in server), NLI verifier v2, 12 real IU X-ray studies, all four variants. |

Reproduce: see docs/EVALUATION.md. Per-case outputs (which quote the radiologists' reports) and the clinician review
sheet are written to `eval_results/` locally and are not committed.

## Reading the current real-mode results

| Same 12 pilot studies | Pilot (November) | Current system |
|---|---|---|
| Finding F1 | 0.11 | 0.50 |
| Ungrounded-claim rate | 0.28 | 0.06 |

* **Image reading** is where the gain comes from: on the same 40 studies F1 is 0.44 with the classifiers and 0.10 with
  the 3B language model alone, which reported an effusion on 30 of 40 films (28 wrongly). On all 150 studies the
  classifiers reach F1 0.44 and normal/abnormal accuracy 0.79; always answering "normal" would score 0.71.
* **Retrieval matters (RQ1)**: ungrounded rate 0.07 with retrieval and self-correction, 0.85 without retrieval.
* **Self-correction (RQ4) is not yet proven**: 0.07 (full) vs 0.10 (single pass) is a difference of a few claims in 20
  drafts. The direction agrees with the pilot, but the full-size GPU run is needed to test it.
* **What the ungrounded rate hides**: 25 of the 51 claims of the full system restate the image findings. Of the 26
  others, 22 (85%) are supported by their cited passage.
* **"Verified" means grounded, not correct**: 2 of the 18 verified drafts missed an abnormality that the radiologist
  reported. This is why clinician sign-off is mandatory.
* **Text-only** receives the same question for every study and therefore writes the same draft 20 times. Its figures
  describe one draft, not 20.
* Small sample, report-derived labels, 3B model on CPU: a technical evaluation, **not a clinical result**.

## Reading the first pilot (superseded)

* **Grounding (RQ1, RQ4)**: ungrounded-claim rate full 0.28 < single-pass 0.38 < no retrieval 1.00: retrieval grounds
  the drafts and the self-verification loop removes further unsupported claims.
* **Safety behaviour**: 10 of 12 full-system drafts ended as `needs_review` - the agent declines to vouch for drafts it
  cannot ground; the release gate (ungrounded <= 0.10) correctly fails this configuration.
* **Vision is the bottleneck**: finding F1 0.11; the 3B model at 256 image patches over-calls effusion/cardiomegaly on
  normal films (and produced identical drafts for different films). Text-only predicts "normal" for everything, which
  inflates its normal/abnormal accuracy on a mostly-normal sample; F1 on abnormal findings is the primary metric.
* **Report similarity** with the biomedical sentence encoder sits near 0.92 for any pair of chest X-ray texts and
  should only be used to compare variants, not as an absolute quality score.
* **Grounded is not the same as relevant**: an off-topic but faithfully cited sentence passes verification;
  clinician review (the review sheet) covers relevance.
* Pilot only: 12 studies, rule-based labels, CPU. The thesis run should use Qwen2.5-VL-7B on GPU and all 150 studies.
