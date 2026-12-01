# HistoConceptBench — Transparency Note

## What is HistoConceptBench?

HistoConceptBench is a research benchmark for evaluating **histomorphological concept
prediction** of pathology models: does a model assign high activation scores to the
morphological concepts (e.g. "fibrosis", "mitoses", "necrosis") that are present in
histopathology image patches, and low activation scores to concepts that are not?

The benchmark annotations were generated using an LLM-assisted pipeline and were
not annotated by pathologists.

**Project paper:** *Evaluating and Improving Concept Prediction Models for
Histopathological Discovery.* **TODO:** Add the paper link when available.

The benchmark consists of:

- **Benchmark annotations**, hosted on
  [Hugging Face](https://huggingface.co/datasets/microsoft/HistoConceptBench): for four datasets
  (breast, lung, brain, renal) of TCGA patches from PathGen-1.6M, 200 positive and 200 negative
  patches per target concept group, a concept bank of 989 concepts organized into 605 groups of
  synonymous concepts, and pairs of biologically related concept groups. No images are
  distributed.
- **This code repository**, which provides
  - patch extraction from the publicly available TCGA whole-slide images,
  - a plugin interface to compute concept activation scores with any model, including an example for the
    PathGen-CLIP-L vision-language model, and
  - the evaluation: per target concept group, the concept prediction score (AUROC) of every
    concept for separating positive from negative samples, summarized into the metrics Target
    Concept AUROC, Number of Implausible Concepts, and Margin@10.

## Intended uses

HistoConceptBench is intended for **research use only** by computational pathology and
biomedical machine learning researchers, specifically for:

- Evaluating and comparing how well concept prediction models (e.g. vision-language models,
  sparse concept decompositions, or finetuned concept prediction heads) recognize
  histomorphological concepts.
- Studying failure modes of concept prediction, such as co-activation of implausible concepts,
  across tissues and concepts.

Users are expected to be domain experts capable of critically evaluating the results before
drawing scientific conclusions.

## Out-of-scope uses

- **Clinical decision support or diagnostic use.** Neither the benchmark nor results obtained
  with it establish the clinical validity or safety of a model. They must not be used to guide
  patient diagnosis, triage, or treatment.
- **Use as training data.** The annotations are designed as a held-out evaluation set. Training
  or tuning models on them, or on other data of the benchmark patients, invalidates the
  benchmark results.
- **Patient identification or population-level conclusions.** The benchmark is not designed for
  identifying patients, estimating disease prevalence, or drawing clinical conclusions about
  populations.
- **Non-pathology domains.** The concept bank and annotations are specific to histopathology.

- We do not recommend using HistoConceptBench in commercial or real-world applications without
  further testing and development. It is being released for research purposes.
- HistoConceptBench was not designed or evaluated for all possible downstream purposes.
  Developers should consider its inherent limitations as they select use cases, and evaluate
  and mitigate for accuracy, safety, and fairness concerns specific to each intended downstream use.
- Without further testing and development, HistoConceptBench should not be used in highly
  regulated domains where inaccurate outputs could suggest actions that lead to injury or
  negatively impact an individual's legal, financial, or life opportunities.
- We do not recommend using HistoConceptBench in the context of high-risk decision making
  (e.g., in law enforcement, legal, finance, or healthcare).

## How to get started

See the [README](README.md) for installation, data download, patch extraction, evaluating your
own model, and interpreting the results.

## Evaluation

The benchmark labels were generated automatically from the PathGen captions of the patches, by
an NLP pipeline, text-embedding matching with PathGen-CLIP-L, and LLM-based verification and
filtering (GPT-5.2), as described in the
[dataset card](https://huggingface.co/datasets/microsoft/HistoConceptBench).
The evaluation metrics are based on concept prediction scores
(AUROCs), which only depend on the ranking of a model's activation scores across patches.

### Model evaluation and results

The released code supports evaluation of user-supplied concept models and includes a
PathGen-CLIP-L integration. The dummy model is a deterministic software-testing aid, not a
scientific baseline or evidence of concept recognition.

This note does not report comparative model results. A model comparison should identify the
evaluated models and baselines, checkpoint versions, preprocessing, configuration, and any
training-data overlap, and report Target Concept AUROC, Number of Implausible Concepts, and
Margin@10 per tissue with the aggregation method stated. Results depend on the selected model
and evaluation configuration and do not establish clinical validity.

## Limitations

### Code

The released code was developed for research purposes and designed and tested with
English-language concept terminology. Use with other languages requires separate assessment.
The released patch-extraction and evaluation code does not call LLMs; the LLM-assisted
annotation pipeline ran separately during dataset creation. User-supplied model plugins
may have different behavior and should be assessed independently.

### Data

- **Label noise:** The labels are derived from automatically generated captions. Visible
  features may be missing from captions (so negatives are not proof of absence), and caption
  statements, concept matches, and LLM judgments can be wrong. Results should be interpreted as
  agreement with these labels, not with an expert ground truth.
- **Limited coverage:** The benchmark covers four tissue types from TCGA (with the brain dataset
  covering lower-grade gliomas only) and frequent, tissue-relevant concepts. Results may not
  transfer to other tissues, institutions, scanners, staining protocols, patient populations, or
  rare findings.
- **Training data overlap:** All benchmark patches and captions are part of PathGen-1.6M, and the
  images are public TCGA data. Models trained on PathGen-1.6M (such as PathGen-CLIP) or on TCGA
  may have seen the benchmark images, which can inflate their results.
- **Balanced sampling:** The 200/200 positive/negative sampling does not reflect real-world
  concept prevalence.
- **Concept prediction scores are proxies** for model behavior and do not constitute
  ground-truth explanations of biological mechanisms.
- **Demographic bias:** Demographic representativeness and subgroup performance have not
  been established. The use of de-identified source records does not establish that the
  benchmark is representative or free of demographic bias. Users should evaluate accuracy,
  safety, and fairness for their intended populations and use cases.

### De-identified records

The files include de-identified TCGA identifiers (patient, slide and file IDs) so users
can retrieve source images and exclude benchmark patients from training. Do not use these
identifiers, alone or combined with other data, to attempt to identify any individual.
These identifiers can link to upstream records; de-identification is not a guarantee
against re-identification.

## Best practices

- Report results per dataset (and, where relevant, per concept), together with the benchmark
  version and the aggregation method.
- Disclose whether a model was trained on PathGen-1.6M, TCGA, or other data that may overlap with
  the benchmark, and exclude the benchmark slides and patients from any training data.
- Do not treat caption-derived negatives as proof of visual absence; validate important
  findings with qualified experts.
- Obtain the TCGA images and PathGen data in compliance with their respective access conditions
  and data use policies.

Users are responsible for ensuring that their use of HistoConceptBench complies with
applicable data-protection requirements and organizational guidelines.

## LICENSE

Nothing disclosed here, including the Out-of-scope uses section, should be interpreted as or
deemed a restriction or modification to the license under which the code is released (MIT).

## Trademarks

This project may contain trademarks or logos for projects, products, or services.
Authorised use of Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks).
Use of Microsoft trademarks or logos in modified versions of this project must not
cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks
or logos is subject to those third parties' policies.

## Contact

This work was carried out by the Biomedical Imaging team at
[Microsoft Research](https://www.microsoft.com/en-us/research/). We welcome
feedback and collaboration. If you have suggestions, questions, or observe
unexpected behaviour, please open an issue on GitHub or contact us at
[BioMedicalImaging@microsoft.com](mailto:BioMedicalImaging@microsoft.com).

### Reporting issues and corrections

For suspected annotation errors, linkage problems, or unexpected benchmark behavior, include
the dataset and code versions, affected record or concept identifiers, reproduction steps,
and supporting evidence where available. Do not include patient information, credentials,
or restricted source data in public reports. Send potentially sensitive data-governance
concerns to the contact email above; report security vulnerabilities privately using
[SECURITY.md](SECURITY.md), not public GitHub issues.

Reports will be assessed to determine whether documentation, code, or annotation corrections
are warranted. Corrections that affect evaluation should identify the affected versions,
describe their impact, and be recorded with the corresponding code or Hugging Face dataset
update so users can distinguish results obtained before and after the change.
