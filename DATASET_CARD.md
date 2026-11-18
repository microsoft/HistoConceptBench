---
pretty_name: HistoConceptBench
license: mit
language:
  - en
task_categories:
  - image-classification
tags:
  - histopathology
  - computational-pathology
  - concept-prediction
  - multi-label-classification
  - annotations-only
  - benchmark
size_categories:
  - 100K<n<1M
configs:
  - config_name: breast
    data_files:
      - split: test
        path: benchmark_samples_breast.csv
    default: true
  - config_name: lung
    data_files:
      - split: test
        path: benchmark_samples_lung.csv
  - config_name: brain
    data_files:
      - split: test
        path: benchmark_samples_brain.csv
  - config_name: renal
    data_files:
      - split: test
        path: benchmark_samples_renal.csv
---

# Dataset Card for HistoConceptBench

**HistoConceptBench** is a benchmark for evaluating **histomorphological concept prediction**
of pathology models: does a model assign high activation scores to the concepts that are present
in histopathology patches, and low activation scores to concepts that are not? The benchmark covers four
datasets (**breast, lung, brain, renal**) of TCGA patches, built from
[PathGen-1.6M](https://huggingface.co/datasets/jamessyx/PathGen) and the histomorphological
concept bank of 989 concepts introduced by
[Lazard et al. (2026)](https://arxiv.org/abs/2609.02985).

This release contains **benchmark annotations only**: patch locations (TCGA slide identifiers
and coordinates) with concept labels, plus the concept bank and concept groups of concepts deemed equivalent.
**No images are distributed.** The patches are extracted by the user from the publicly available
TCGA whole-slide images with the provided
[extraction script](https://github.com/microsoft/HistoConceptBench/blob/main/src/histoconceptbench/extract_patches.py). The concept labels were generated
automatically by an LLM-assisted pipeline from PathGen captions and should be treated with
caution. No human expert annotation has been performed.

## Dataset Details

### Dataset Description

For every **target concept group** of a dataset, the benchmark contains 200 patches in which the
concept is labeled present (positive samples) and 200 patches in which it is labeled absent
(negative samples). A concept prediction model assigns an **activation score** to every concept
of the concept bank for every patch. For each concept, the AUROC of its activation scores for
separating the positive from the negative samples is its **concept prediction score**. The
concept prediction scores of the target concepts and of all other concepts of the concept bank
are summarized into the benchmark metrics. The evaluation code is available at
<https://github.com/microsoft/HistoConceptBench>.

- **Curated by:** Julius Hense (BIFOLD and TU Berlin; work done during an internship at Microsoft
  Research), Tristan Lazard (Microsoft Research), Kenza Bouzid (Microsoft Research)
- **Shared by:** Microsoft
- **Language(s):** English concept terminology.
- **License:** MIT (benchmark annotations; see [Licensing and Access](#licensing-and-access))
- **Release version and date:** **TODO:** Add the release version and date.
- **Annotation modality:** Tabular annotations and concept dictionaries; no image files.

### Dataset Sources

- **Code repository:** <https://github.com/microsoft/HistoConceptBench>
- **Source dataset:** [PathGen-1.6M](https://huggingface.co/datasets/jamessyx/PathGen)
  ([paper](https://arxiv.org/abs/2407.00203))
- **Source images:** The Cancer Genome Atlas (TCGA) diagnostic whole-slide images, available
  from the [NCI Genomic Data Commons (GDC)](https://portal.gdc.cancer.gov/)
- **Concept bank source:** [*Sparse concept attribution for histomorphological hypothesis
  generation from whole-slide classifiers*](https://arxiv.org/abs/2609.02985)
- **HistoConceptBench paper:** *Evaluating and Improving Concept Prediction Models for
  Histopathological Discovery* (NeurIPS 2026 Workshops AiDAR & XAI4Science). **TODO:** Add a link.

### Licensing and Access

The HistoConceptBench annotations are released under the **MIT License**. This license applies
to the released benchmark annotations and does not grant rights to the upstream images,
captions, or metadata.

The benchmark patches are a subset of the patches of PathGen-1.6M. At the time this card was
prepared, access to PathGen required accepting the source dataset's conditions: scientific
research use only, no commercial or clinical use, and citation of the PathGen-1.6M paper. Users
must review and comply with the current terms shown on the
[PathGen repository](https://huggingface.co/datasets/jamessyx/PathGen). The TCGA whole-slide
images are open-access data of the GDC and subject to the
[GDC data use policies](https://gdc.cancer.gov/access-data/data-access-policies).

## Uses

### Direct Use

Intended research uses include:

- Evaluating concept prediction models, e.g. zero-shot predictions of pathology vision-language
  models (VLMs).
- Comparing methods to obtain activation scores, e.g. image-text similarity of VLMs, sparse
  concept decompositions, ensembles, and finetuned concept prediction heads.
- Studying concept predictability and co-activation across tissues and concepts.

The reference evaluation code computes, per target concept group, the concept prediction score
(AUROC) of every concept in the concept bank and derives three metrics: the **Target Concept
AUROC** (highest concept prediction score of a correct concept), the **Number of Implausible
Concepts** (implausible concepts with a concept prediction score above 0.65), and the
**Margin@10** (Target Concept AUROC minus the mean concept prediction score of the 10
highest-scoring implausible concepts). Results should be reported per dataset, with the
aggregation method stated explicitly.

The released annotations are intended for **benchmark evaluation**. Training or tuning on them,
or on other data of the same patients, invalidates their use as a held-out benchmark (see
[Recommendations](#recommendations)).

### Out-of-Scope Use

HistoConceptBench is not intended for clinical diagnosis, treatment selection, patient
management, or other clinical decision-making. It does not establish clinical validity, safety,
or regulatory suitability of a model.

The labels should not be treated as exhaustive, expert-verified descriptions of everything
visible in a patch. The dataset is also not designed for patient identification, estimating
disease prevalence, or drawing population-level clinical conclusions.

## Dataset Structure

### Files

| File | Content |
| --- | --- |
| `benchmark_samples_{dataset}.csv` | Benchmark samples of one dataset (`breast`, `lung`, `brain`, `renal`), one row per (target concept group, patch). |
| `related_concepts_{dataset}.json` | Pairs of target concept groups of the dataset that are expected to almost always co-occur due to a biological connection according to an LLM; concepts of a related group count as *plausible* rather than *implausible* predictions for a target. |
| `concept_groups.json` | List of 605 concept groups, each a list of concepts from the concept bank deemed equivalent by an LLM; the list index is the `concept_group_idx` used in all other files. |
| `concept_bank_quilt1m_filtered_989.json` | The concept bank: list of 989 concept strings, each belonging to exactly one concept group. |

### Data Fields

Columns of `benchmark_samples_{dataset}.csv`:

| Column | Type | Meaning |
| --- | --- | --- |
| `target_concept_group_idx` | int | Concept group this row was sampled for (index into `concept_groups.json`). |
| `target_concept_group_label` | str | Readable label of the target concept group (its shortest concept). |
| `positive_sample` | bool (`True`/`False`) | Whether the patch is a positive (concept group labeled present) or negative sample for the target concept group. |
| `wsi_id` | str | TCGA slide file name without extension, e.g. `TCGA-SX-A71R-01Z-00-DX1.0B4C4C57-...`; the slide is `{wsi_id}.svs`. Matches the `wsi_id` field in PathGen. |
| `barcode` | str | TCGA slide barcode, e.g. `TCGA-SX-A71R-01Z-00-DX1`. |
| `position` | str | Top-left corner `[x, y]` of the 672 x 672 px patch in level-0 pixel coordinates, stored as a list of strings, e.g. `"['100960', '42816']"` (as in PathGen). |
| `file_id` | str | GDC file UUID of the slide, usable with the GDC Data Transfer Tool. |
| `project` | str | TCGA project, e.g. `TCGA-KIRP`. |
| `patient_id` | str | TCGA patient barcode, e.g. `TCGA-SX-A71R`. |
| `concept_groups_present_idx` | str | All concept groups labeled present in the patch, as a list of indices, e.g. `"[0, 19, 20, 82]"`. |

Entries of `related_concepts_{dataset}.json`: `concept_group_a_idx`, `concept_group_a_label`,
`concept_group_b_idx`, `concept_group_b_label` (the relation is symmetric). There are no missing
values in the released files.

### Data Instances

Example row of `benchmark_samples_renal.csv`:

```json
{
  "target_concept_group_idx": 0,
  "target_concept_group_label": "fibrosis",
  "positive_sample": true,
  "wsi_id": "TCGA-SX-A71R-01Z-00-DX1.0B4C4C57-1759-4416-85B3-EB52CD181AFA",
  "barcode": "TCGA-SX-A71R-01Z-00-DX1",
  "position": "['100960', '42816']",
  "file_id": "7073368c-7db6-437e-83ed-507e2e64181a",
  "project": "TCGA-KIRP",
  "patient_id": "TCGA-SX-A71R",
  "concept_groups_present_idx": "[0, 19, 20, 82]"
}
```

HistoConceptBench is multi-label: a patch can have several concept groups labeled present, and
the same patch can occur in several rows for different target concept groups, as a positive for
one and a negative for another.

**Label interpretation:**

- **Positive:** The caption-derived concept labels of the patch include at least one concept of
  the target concept group.
- **Negative:** The caption-derived concept labels include no concept of the target concept
  group. This is **not** proof that the concept is visually absent; captions can omit visible
  findings.

Note that in all cases, the labels can be wrong, since the captions or the extraction process may have been erroneous.

### Obtaining the Images

The patches are not distributed and must be extracted from the TCGA whole-slide images:

1. Download the slides (`.svs`) from the [GDC portal](https://portal.gdc.cancer.gov/), e.g. with
   the [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool) and
   the `file_id` column (`gdc-client download <file_id> ...`). The diagnostic slides are open
   access. All 882 slides together take about 820 GB.
2. Extract the patches with the patch extraction of the [code repository](https://github.com/microsoft/HistoConceptBench).
   Each patch is the 672 x 672 px region at `position` read at level 0 of the slide (the PathGen
   convention), saved as `{dataset}/{wsi_id}_{x}_{y}.png` (about 63 GB for all datasets).

The patches are identical to the corresponding PathGen-1.6M patches, which are identified by
the same `wsi_id` and `position`.

### Dataset Statistics

| Dataset | TCGA projects | Rows | Target concept groups | Unique patches | Slides (= patients) | Related concept-group pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Breast | BRCA | 24,800 | 62 | 20,536 | 274 | 53 |
| Lung | LUAD, LUSC | 36,000 | 90 | 26,950 | 251 | 100 |
| Brain | LGG | 15,200 | 38 | 10,246 | 99 | 14 |
| Renal | KIRC, KIRP, KICH | 35,200 | 88 | 26,145 | 258 | 110 |
| **Total** | | **111,200** | **278** | **83,877** | **882** | **277** |

- Every target concept group has exactly 200 positive and 200 negative rows.
- The 278 (dataset, target concept group) pairs cover 135 distinct concept groups.
- The concept bank contains 989 concepts in 605 concept groups (444 of them single concepts).
- Each slide belongs to a different patient; no patient occurs in more than one dataset.

Row counts must be distinguished from unique patch counts, since a patch can be sampled for
several target concept groups.

## Dataset Creation

### Curation Rationale

HistoConceptBench evaluates concept prediction on **contrastive sets** of positive and negative
patches instead of per-patch predictions. A model assigns an activation score to every concept
for every patch, and the benchmark measures how well these activation scores separate the
positives from the negatives (the concept prediction score, an AUROC). The positives and negatives may contain many different concepts, but the
key difference between them should be the target concept, which a good model should identify
among all concepts of the concept bank. We chose this design over judging the presence or absence
of concepts in individual patches for the following reasons:

- **No thresholds needed:** Per-patch evaluation requires binarizing activation scores, which is
  difficult for zero-shot models such as vision-language models. The AUROC only depends on the
  ranking of the scores across patches.
- **Subtle concepts:** A visually distinct concept may generally receive higher scores than a
  subtle one. Comparing sets reveals concepts whose scores differ *consistently* between
  positives and negatives, independent of their absolute magnitude.
- **Match to discovery settings:** Interpretability methods for slide-level models (e.g.,
  heatmaps, prototypes, sparse autoencoders) typically yield groups of relevant patches, which
  are then characterized by contrasting them with other patches.
- **Robustness to label noise:** The caption-derived labels are noisy, and negatives in
  particular can miss concepts that are present. Using contrastive datasets instead of individual patches for evaluation makes the benchmark more robust to label noise.

### Source Data

#### Data Collection and Processing

The benchmark is built from the PathGen-1.6M metadata (1,620,876
patch-caption pairs from 7,272 TCGA slides). We considered TCGA projects for four
datasets: renal (KIRC, KICH, KIRP), breast (BRCA), lung (LUAD, LUSC), and brain (LGG, GBM). The
brain dataset contains only TCGA-LGG slides, since PathGen-1.6M contains no TCGA-GBM slides.

A random patient-level split assigned 30% of the patients (2,182 of 7,272) to a test
set; all benchmark samples are drawn from the test patients only.

#### Who Are the Source Data Producers?

The images are TCGA diagnostic whole-slide images, produced by the TCGA Research Network. The
patches and captions are from PathGen-1.6M, whose captions were generated through multi-agent
collaboration of large multimodal models; see the
[PathGen dataset card](https://huggingface.co/datasets/jamessyx/PathGen) and paper for details.
PathGen and the TCGA data producers are distinct from the HistoConceptBench curators.

### Annotations

#### Annotation Process

The labels are **LLM-assisted, caption-derived labels**, and not direct expert annotations of
the images:

1. **Concept groups:** Concepts of the concept bank with approximately equivalent semantics
   (direct synonymy or near-perfect co-occurrence) were identified by an LLM (GPT-5.2) among
   candidate pairs with a high normalized PathGen-CLIP-L text-embedding similarity (> 0.5), and
   merged into connected components, resulting in 605 concept groups.
2. **Caption atomization:** Affirmed noun-phrase atoms were extracted from every PathGen caption
   (tokenization, lemmatization, part-of-speech tagging, noun-phrase chunking, removal of negated
   phrases such as "no evidence of ..."), followed by a lexical filter removing generic terms
   (e.g., "tissue", "diagnosis").
3. **Concept–caption matching:** Caption atoms and concepts were embedded with the PathGen-CLIP-L
   text encoder. Concept–atom pairs with a centered cosine similarity of at least 0.99 were
   accepted, pairs with a similarity in [0.8, 0.99) were verified by an LLM (GPT-5.2), and others
   were discarded. Matches were expanded to all concepts of the matched concept's group.
4. **Concept group labels:** A concept group was labeled present in a patch if any of its
   concepts was matched in the caption (20.3 concepts per caption on average).
5. **Concept selection:** For each dataset, concept groups with at least 200 positive test
   patches (338 candidates) were assessed by an LLM (GPT-5.2) for being plausible in the tissue
   and informative enough to show meaningful variation (rather than near-universal features such
   as "nucleus" or "stroma"); majority vote over three repeats. 278 concept groups were retained.
6. **Benchmark sampling:** For each retained (dataset, concept group) pair, 200 positive and 200
   negative patches were sampled without replacement from the test patches of the dataset.
7. **Plausibility labeling:** For each dataset, all pairs of its retained concept groups were
   assessed by an LLM (GPT-5.2) for whether the presence of one concept is expected to co-occur
   with the other in more than 80% of randomly sampled patches of the tissue due to a shared
   underlying biological or pathological process. This criterion is intentionally strict
   (near-deterministic co-occurrence). The confirmed pairs form
   `related_concepts_{dataset}.json`.

#### Who Are the Annotators?

The labels are produced by an automated NLP, embedding-matching, and LLM-assisted pipeline. An
LLM prompted to act as a pathologist is not a human pathologist annotator. The resulting labels
may be incorrect or incomplete and must be treated with caution.

#### Personal and Sensitive Information

No images, captions, or clinical data are included. The released identifiers (`wsi_id`,
`barcode`, `file_id`, `patient_id`) are the public identifiers of TCGA open-access data and
permit linkage to the corresponding TCGA slides and metadata.

## Bias, Risks, and Limitations

- **Caption-derived label noise:** Visible features may be omitted from captions, and caption
  statements or concept matches may be incorrect. Negative labels therefore carry particular
  uncertainty.
- **Automated annotation bias:** Text embeddings, language models, negation heuristics, and
  thresholds can introduce systematic errors. LLM agreement is not equivalent to
  independent expert agreement.
- **Concept-definition ambiguity:** Grouping synonyms with broader or narrower terms can obscure
  differences in specificity. Evaluation depends on the released group definitions.
- **Selection bias:** Tissue relevance filtering and the minimum of 200 positive patches favor
  frequent concepts over rare or difficult findings. Coverage is not exhaustive.
- **Limited generalizability:** Performance on the selected TCGA patches does not establish
  performance across other tissues, institutions, scanners, staining protocols, or patient
  populations. Demographic
  representativeness and subgroup performance have not been assessed.
- **Source overlap and contamination:** All benchmark patches and their captions are part of
  PathGen-1.6M. Models trained on PathGen-1.6M, such as PathGen-CLIP, have seen these patches
  and captions during training, and other foundation models may have seen TCGA images, the
  captions, or the concept bank. In addition, the text encoder of PathGen-CLIP-L was used in the
  concept labeling pipeline. This gives PathGen-CLIP-L and models pretrained on TCGA an unfair
  advantage. The patient-level split only separates the benchmark from the
  PathGen training patients of the curators' own experiments.
- **External data dependency:** Changes in the availability of the TCGA slides can affect
  reproducibility.

### Recommendations

Report per-dataset results, the dataset version, and the label provenance. State whether any
benchmark data or data of the benchmark patients was used for model development, and disclose
known or possible pretraining overlap, in particular with PathGen-1.6M.

Where relevant, account for shared patients and slides when estimating uncertainty. Do not infer
visual absence from caption-derived negatives without additional validation.

Use benchmark results to investigate model behavior, but do not make claims about clinical readiness. Broader
validation and qualified expert review are needed for clinical applications.

## Citation

**HistoConceptBench:** Julius Hense, Daniel Coelho de Castro, Shruthi Bannur, Farnoush Rezaei
Jafari, Daniel Shao, Eric Zimmermann, Kristen Severson, Drew Williamson, Stephanie Hyland,
Tristan Lazard, Kenza Bouzid. *Evaluating and Improving Concept Prediction Models for
Histopathological Discovery.* NeurIPS 2026 Workshops AiDAR & XAI4Science: Knowledge Discovery and Trust
through Interpretable Foundation Models, 2026. **TODO:** Add BibTeX and persistent identifier.

**Concept bank:**

```bibtex
@article{lazard2026sparse,
  title={Sparse concept attribution for histomorphological hypothesis generation from whole-slide classifiers},
  author={Lazard, Tristan and Bouzid, Kenza and Hense, Julius and Bannur, Shruthi and Coelho de Castro, Daniel and Shao, Daniel and Jena, Rajesh and Williamson, Drew and Hyland, Stephanie},
  journal={arXiv preprint arXiv:2609.02985},
  year={2026}
}
```

**PathGen-1.6M:**

```bibtex
@article{sun2024pathgen,
  title={PathGen-1.6M: 1.6 Million Pathology Image-text Pairs Generation through Multi-agent Collaboration},
  author={Sun, Yuxuan and Zhang, Yunlong and Si, Yixuan and Zhu, Chenglu and Shui, Zhongyi and Zhang, Kai and Li, Jingxiong and Lyu, Xingheng and Lin, Tao and Yang, Lin},
  journal={arXiv preprint arXiv:2407.00203},
  year={2024}
}
```

**TCGA:** The results shown here are in whole or part based upon data generated by the TCGA
Research Network: <https://www.cancer.gov/tcga>.

## Glossary

- **Concept bank:** The 989 histomorphological concepts the benchmark evaluates.
- **Concept group:** A set of concepts with approximately equivalent semantics, treated as one
  target. This does not assert strict interchangeability in every clinical context.
- **Target concept group:** The concept group a benchmark row was sampled for; its concepts are
  the **correct** concepts for this target.
- **Activation score:** The score a concept prediction model assigns to a concept for a patch;
  higher means stronger evidence for the presence of the concept.
- **Concept prediction score:** The AUROC of a concept's activation scores for separating the
  positive from the negative samples of a target concept group.
- **Related (plausible) concept group:** A concept group that is expected to almost always
  co-occur with the target concept group due to a biological connection, according to an LLM
  assessment. Its concepts are plausible predictions for the target.
- **Implausible concept:** Any concept that belongs neither to the target concept group nor to a
  related concept group.
- **Co-activation:** Implausible concepts receiving high concept prediction scores.

## Dataset Card Authors

Julius Hense, Tristan Lazard, Kenza Bouzid

## Dataset Card Contact

Kenza Bouzid (<kenza.bouzid@microsoft.com>) and Tristan Lazard (<t-tlazard@microsoft.com>), or
the issues of <https://github.com/microsoft/HistoConceptBench> for dataset questions, annotation
corrections, and access problems.
