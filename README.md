# MedRAG — Agentic Multimodal RAG for Evidence-Grounded Clinical Decision Support

MS thesis implementation of *“A Medical Agentic Multimodal Retrieval-Augmented Generation System for Evidence
Grounded Clinical Decision Support”* (Govt. College University, Faisalabad).

MedRAG drafts **cited, self-verified diagnostic reports** from a clinical image (chest radiograph, retinal fundus
photograph or histopathology slide) plus a clinical question, for a clinician to review. It is **decision
support**: the agent can at best produce a *verified draft*; only a credentialed human clinician can sign a
report off, and that rule is enforced in code beneath the API.

![Clinical workspace](docs/workspace.png)

## What is implemented

| Synopsis component | Where |
|---|---|
| Hybrid retrieval: dense (BGE-M3) + sparse (BM25) → reciprocal rank fusion → cross-encoder re-rank, metadata filters (modality, age band) | `medrag/retrieval/` |
| Sentence-boundary chunking (~500 tokens, overlap), synchronised dense + sparse indexes | `retrieval/chunking.py`, `retrieval/pipeline.py` |
| Image reading: trained specialist classifiers (chest X-ray, fundus, histopathology) fused with a vision-language model (Qwen2.5-VL); similar-case retrieval (BiomedCLIP) | `medrag/imaging/` |
| Agent as an explicit state machine: route → retrieve → inspect image → draft → verify, with a **bounded** self-correction loop (re-retrieve, then rewrite only the rejected claims) | `medrag/agent/` |
| De-identification at ingestion: metadata stripping, **burned-in pixel text masking**, HMAC patient pseudonyms, age bands, free-text PHI scrubbing, vector-payload allowlist | `medrag/deid/`, `retrieval/vector_store.py`, `service.py` |
| Enforced human sign-off state machine (agent/system/admin/viewer can never sign off) | `medrag/reports/lifecycle.py` |
| PDF reports with “DRAFT – NOT FOR CLINICAL USE” watermark until signed | `medrag/reports/document.py` |
| Relational DB + **append-only, hash-chained audit log**; object store; vector store (memory or Qdrant) | `medrag/storage/` |
| Secured REST API with role-based access control (clinician / admin / viewer), sign-in throttling, account management (`medrag user`) | `medrag/api/` |
| Clinical workspace web app (patients, studies, image viewer, assistant chat, draft report, sign-off, KB search, audit) | `medrag/web/` |
| Evaluation: Recall@K, MRR, latency mean/P95, ungrounded-claim (hallucination) rate, report similarity, ablations (no-retrieval, single-pass, text-only), release gates | `medrag/eval/` |
| **Real evidence**: 46 curated CC BY PubMed Central reviews and guidelines (with attribution), plus a PDF/TXT importer for licensed NICE/WHO/local guidelines | `data/knowledge_base_pmc/`, `medrag/kb/` |
| **Real images**: Indiana University chest X-rays with radiologist reports, a CheXpert-style labeller with negation, and clinical-efficacy scoring (precision/recall/F1 per finding) | `medrag/datasets.py`, `medrag/eval/runner.py` |
| **NLI verifier** (entailment/contradiction) for real mode; DICOM rendering and PS3.15 header de-identification | `agent/verifier.py`, `deid/dicom.py` |
| **Real mode without a GPU**: built-in OpenAI-compatible server for Qwen2.5-VL | `medrag/llm_server.py` |
| Offline mode (deterministic stand-ins, no GPU) and real mode (GPU-served models) | `medrag/config.py` |
| Automated tests, ruff-clean, GitHub Actions CI | `tests/`, `.github/workflows/ci.yml` |

## Quick start (offline mode — any laptop, no GPU)

Requires Python ≥ 3.10.

```bash
make install
```

```bash
make run
```

Open <http://localhost:8000> and sign in as `clinician / clinician123`. Then:

1. Register a patient (the hospital ID is stored only as an irreversible HMAC pseudonym).
2. Under **New study**, pick a synthetic sample (e.g. *xray: effusion*). Each sample has fake identifiers burned into
   its pixels and metadata. Click **Upload & de-identify** and watch them disappear.
3. Enter a clinical question and click **Analyse**. You get a structured draft with numbered citations, the
   self-verification result, retrieved evidence, similar prior cases and the full agent trace.
4. **Sign off** or **Reject** (a reason is required), then **Download PDF**.
5. Sign in as `admin / admin123` to view and verify the audit log hash chain and add guideline documents.
   `viewer / viewer123` is read-only.

Other commands:

```bash
make test
```

```bash
make eval        # retrieval + clinical evaluation with ablations -> eval_results/results.md
```

```bash
make demo        # end-to-end case in the terminal, writes a signed PDF to var/
```

```bash
make samples     # write the synthetic sample images to data/samples/
```

Without `make`: `python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]" && medrag serve`.

## Real mode on any machine (CPU, no GPU)

Install the model extras once, then start the model server and the app in two terminals:

```bash
pip install -e ".[real,llm,data]"
```

```bash
medrag llm-server --model Qwen/Qwen2.5-VL-3B-Instruct --port 8001
```

```bash
MEDRAG_MODE=real MEDRAG_LLM_URL=http://localhost:8001/v1 MEDRAG_LLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct medrag serve
```

The first start downloads the models (about 13 GB) and embeds the knowledge base. On a 4-core CPU, a study takes a
few minutes. Use GPU mode (below) for thesis-scale experiments.

`MEDRAG_VISION=specialist` reads images with the trained classifiers only (well under a second per image);
`MEDRAG_VISION=vlm` uses the language model only. The default, `fused`, combines them. The language-model server is
needed in all three cases, because it also writes the draft.

## Production settings

```bash
export MEDRAG_SEED_DEMO=0 MEDRAG_SECRET_KEY=$(openssl rand -hex 32) MEDRAG_PATIENT_SALT=$(openssl rand -hex 32)
```

```bash
medrag user add dr.khan --role clinician --name "Dr Khan"    # prompts for the password
```

Keep both secrets somewhere safe and reuse them: a new salt breaks the link between patients and their pseudonyms.
Without demo mode the app refuses to start with the default secrets.

## Real data and evaluation

```bash
medrag kb fetch-pmc            # (re)download the curated CC BY PubMed Central corpus
```

```bash
medrag kb import nice_ng138.pdf --title "NICE NG138 Pneumonia" --source "NICE, licensed" --modality xray
```

```bash
medrag data iu-xray --n 150    # real chest X-rays + radiologist reports into var/datasets/iu_xray
```

```bash
medrag train-heads             # optional: retrain and re-test the image classifiers (downloads about 8 GB)
```

```bash
MEDRAG_MODE=real MEDRAG_VISION=specialist medrag eval-vision    # image reading alone, all 150 studies, about a minute
```

```bash
MEDRAG_MODE=real MEDRAG_LLM_URL=http://localhost:8001/v1 medrag eval --real-xray var/datasets/iu_xray --n 20
```

The evaluation also writes `eval_results/clinician_review_sheet.csv` for clinicians to rate the drafts.

## Real mode (GPU)

```bash
cp .env.example .env    # set MEDRAG_MODE=real and uncomment the real-mode block
```

```bash
MEDRAG_EXTRAS=real docker compose --profile gpu up --build
```

This starts vLLM serving **Qwen2.5-VL-7B-Instruct** (an OpenAI-compatible endpoint on your own hardware, so
patient data never leaves the host), Qdrant, and MedRAG with BGE-M3 embeddings, the bge-reranker-v2-m3
cross-encoder, the BiomedCLIP image encoder and Tesseract OCR. Heavy ML libraries are imported lazily, so
the same code base still imports and tests on a CPU-only machine.

## Architecture

```
 Clinical workspace (web)  ──HTTPS/JSON──►  FastAPI + RBAC  ──►  MedRAGService
                                                                     │
          ┌───────────────┬──────────────────┬───────────────────────┼──────────────────────┐
          ▼               ▼                  ▼                       ▼                      ▼
   De-identification   SQLite (records +   Object store        Retrieval pipeline       Agent (state machine)
   (metadata, pixels,  append-only audit)  (de-identified      dense ⊕ sparse → RRF     route → retrieve → inspect
    text, pseudonyms)                       images)            → cross-encoder          → draft → verify ↺ (bounded)
                                                               (vector store + BM25)    VLM · generator · verifier
                                                                                        ──► verified draft only
   Report lifecycle: draft → verified | needs_review ──(human clinician only)──► signed_off | rejected
```

## Results so far

* Offline harness, retrieval on two gold sets, synthetic-image ablations and the real-mode pilot on real chest X-rays
  are in [docs/results/](docs/results/README.md).
* **Real mode, 20 real chest X-rays, CPU**: finding F1 **0.41**, ungrounded-claim rate **0.17**. The grounding release gate
  (0.10 or less) **fails**: four drafts about atelectasis contain claims that the knowledge base does not support. The
  retrieval gate passes.
* **Comparison of variants** (same studies, before the knowledge base grew from 31 to 46 articles): ungrounded rate 0.07 for
  the full system, 0.10 single-pass, 0.85 without retrieval. See [docs/results](docs/results/README.md).
* **Image reading** on all 150 real chest X-rays: F1 0.44, normal/abnormal accuracy 0.79 (always "normal": 0.71).
  Held-out test AUROC: diabetic retinopathy 0.97 (0.87 and 0.90 on two other
  collections), glaucoma 0.91, macular degeneration 0.93, breast carcinoma 0.79, colorectal carcinoma 0.99.
* All data sources, licences and remaining gaps: [docs/DATA.md](docs/DATA.md).
* These are small technical evaluations, not clinical results. "Verified" means that a draft is grounded in its sources,
  not that it is correct. The thesis run should use the 7B model on a GPU with all 150 studies.
* Slides: [docs/MedRAG_Process.pptx](docs/MedRAG_Process.pptx). Full file-by-file documentation:
  [docs/MedRAG_Project_Documentation.pdf](docs/MedRAG_Project_Documentation.pdf).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/EVALUATION.md](docs/EVALUATION.md) and
[docs/PLAN.md](docs/PLAN.md) (research questions and objectives mapped to code and remaining work).

## Important notes

* **Not a medical device.** For research and education only. No real patient data is included.
* `data/knowledge_base/` holds short **educational summaries written for development**. `data/knowledge_base_pmc/`
  holds real open-access review articles (CC BY, see its ATTRIBUTION.md). Add licensed NICE/WHO guidelines with
  `medrag kb import` or the admin screen.
* The IU X-ray images are downloaded on demand for evaluation and are never committed (research use only).
* Images produced by `medrag samples` and the workspace’s sample picker are **synthetic cartoons**. The offline
  “VLM” is a deterministic heuristic tuned to them. It exists so that the full control flow can be exercised and
  tested without a GPU. It is not a diagnostic model.
* Offline evaluation figures validate the harness only. They are **not clinical results** (see docs/EVALUATION.md).
* Change `MEDRAG_SECRET_KEY` and `MEDRAG_PATIENT_SALT`, and set `MEDRAG_SEED_DEMO=0`, outside of demos.
* The classifiers do **not** assess pneumothorax, pulmonary nodules or tuberculosis reliably, and every report says so. See
  [docs/results/image_reading.md](docs/results/image_reading.md) for the measured accuracy and limits of each one.
