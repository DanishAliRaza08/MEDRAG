# Data inventory

What MedRAG uses, where it comes from, and what is still missing. Images are downloaded to the Hugging Face cache or to
`var/` and are **never committed**; only trained coefficients and aggregate results are in the repository.

## Collected

| Data | Amount used | Used for | Licence or terms | Get it with |
|---|---|---|---|---|
| PubMed Central reviews and guidelines | 46 articles | knowledge base | CC BY (see `data/knowledge_base_pmc/ATTRIBUTION.md`) | `medrag kb fetch-pmc` |
| Sample corpus | 15 summaries | knowledge base, offline tests | written for this project | in the repository |
| Retrieval questions | 26 + 46 | retrieval evaluation | written for this project | in the repository |
| IU X-ray (Open-i) | 5,621 images; 150 studies with reports for evaluation | training, evaluation | public, NLM; cite Demner-Fushman 2016 | `medrag data iu-xray` |
| NIH ChestX-ray14 (subset) | 6,071 images | pneumothorax and nodule training, test | free use with attribution to the NIH Clinical Center; cite Wang 2017 | `medrag train-heads` |
| Shenzhen + Montgomery | 800 images | tuberculosis training, external test | public, NLM; cite Jaeger 2014 | `medrag train-heads` |
| APTOS 2019 (subset) | about 1,000 images | diabetic retinopathy | competition terms: check them before any use beyond research | `medrag train-heads` |
| REFUGE | 1,200 images | glaucoma | research use; cite Orlando 2020 | `medrag train-heads` |
| RFMiD (subset) | 1,197 images | macular degeneration, diabetic retinopathy | CC BY 4.0; cite Pachade 2021 | `medrag train-heads` |
| IDRiD | 516 images | external test only | CC BY 4.0; cite Porwal 2018 | `medrag train-heads` |
| BreaKHis (every second image) | breast tissue, split by patient | breast carcinoma | research use; cite Spanhol 2016 | `medrag train-heads` |
| NCT-CRC-HE / CRC-VAL-HE (subset) | 2,558 patches | colorectal carcinoma | CC BY 4.0; cite Kather 2018 | `medrag train-heads` |

The image collections are read from public mirrors on Hugging Face. Check the terms on the original dataset page, and
cite the original paper, before publishing.

## Missing: needs a person

| Data | Why it cannot be downloaded automatically | What to do |
|---|---|---|
| MIMIC-CXR | requires a named, trained user and a signed agreement | PhysioNet account, CITI course, data-use agreement |
| VinDr-CXR, PadChest, Messidor | require registration or an agreement | register with the owner if you need them |
| NICE and WHO guidelines | copyright; many are not open for redistribution | import licensed PDFs with `medrag kb import` |
| Clinician ratings of the drafts | human judgement | give clinicians the generated review sheet |
| Clinician check of the retrieval questions | human judgement | review `data/gold/retrieval_gold_pmc.json` |
| Local hospital images | patient data | ethics approval first |

Unofficial copies of MIMIC-CXR, VinDr-CXR and PadChest circulate on dataset sites. They were deliberately **not** used:
doing so would breach the owners' agreements and could invalidate ethics approval for a thesis.

## Gaps that more data did not close

* Pneumothorax, nodule and tuberculosis detection is still too unreliable to use ([results](results/image_reading.md)).
* Atelectasis on chest radiographs: no suitable CC BY review was found. This is why the grounding gate currently fails.
* Hypertensive retinopathy: no suitable CC BY clinical review was found in PubMed Central.
* Histopathology covers breast and colorectal tissue only.
