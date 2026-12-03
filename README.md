# HistoConceptBench

HistoConceptBench is a benchmark for evaluating **histomorphological concept prediction** of
pathology models such as vision-language models.

The benchmark covers four datasets (**breast, lung, brain, renal**) of TCGA patches from
[PathGen-1.6M](https://huggingface.co/datasets/jamessyx/PathGen) and the concept bank of 989
histomorphological concepts introduced by [Lazard et al. (2026)](https://arxiv.org/abs/2609.02985),
organized into 605 concept groups. For every target
concept group, a dataset contains 200 patches in which the concept is labeled present (positive
samples) and 200 patches in which it is labeled absent (negative samples).

This repository contains the code to extract the benchmark patches and to evaluate a model on the
benchmark. The benchmark metadata is hosted on Hugging Face:
[microsoft/HistoConceptBench](https://huggingface.co/datasets/microsoft/HistoConceptBench).

## Getting started

### 1. Installation

Clone the repository and install the dependencies with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/microsoft/HistoConceptBench.git
cd HistoConceptBench
uv sync
```

The benchmark is run from the cloned repository (the configuration lives in `configs/`).

**Requirements:**

- Linux (the locked environment is resolved for Linux only) and Python 3.12 (installed by uv if
  needed).
- A GPU is recommended for evaluating real models; the dummy model runs on CPU.
- Disk space: the TCGA slides of all four datasets take about 820 GB (breast 280 GB, lung
  180 GB, brain 100 GB, renal 260 GB) and the extracted patches about 63 GB. The slides are only
  needed for patch extraction and can be deleted afterwards. Single datasets can be downloaded
  and extracted separately.

### 2. Download the benchmark metadata

Download the benchmark metadata from Hugging Face:

```bash
uv run hf download microsoft/HistoConceptBench --repo-type dataset --local-dir data/HistoConceptBench
```

The benchmark folder contains, per dataset, `benchmark_samples_{dataset}.csv` (patch locations,
target concept groups, and positive/negative labels) and `related_concepts_{dataset}.json`, plus
the shared `concept_groups.json` and the concept bank `concept_bank_quilt1m_filtered_989.json`.
No images are distributed.

### 3. Download the TCGA slides and extract the patches

The patches are extracted from the original TCGA whole-slide images:

1. Download the slides (`.svs`) referenced in the benchmark files from the
   [GDC portal](https://portal.gdc.cancer.gov/), e.g. with the
   [GDC Data Transfer Tool](https://gdc.cancer.gov/access-data/gdc-data-transfer-tool)
   (`gdc-client download <file_id> ...`) and the `file_id` column of the benchmark files. The
   diagnostic slides are open access.
2. Extract the patches:

```bash
uv run python -m histoconceptbench.extract_patches \
    benchmark_dir=data/HistoConceptBench \
    slide_dir=/path/to/tcga_slides \
    patches_dir=data/benchmark_patches
```

This writes 672 x 672 px patches (OpenSlide level 0, as in PathGen) to
`data/benchmark_patches/{dataset}/{wsi_id}_{x}_{y}.png`. Slides are looked up as
`{slide_dir}/{file_id}/{wsi_id}.svs` (the layout of `gdc-client`) or `{slide_dir}/{wsi_id}.svs`;
slides not found there are searched recursively by file name, which can be slow for large folders.
Slides are processed in parallel (`num_workers`, default: all available CPUs). Add e.g.
`'datasets=[brain]'` to extract only some datasets; already extracted patches are skipped, so
interrupted runs can be resumed. Settings are in
[`configs/extract_patches.yaml`](configs/extract_patches.yaml).

### 4. Run the benchmark

Once metadata and patches are in place, run the benchmark with a dummy model to check the setup
(`patches_dir` is the folder the patches were extracted to):

```bash
uv run python -m histoconceptbench \
    benchmark_dir=data/HistoConceptBench \
    patches_dir=data/benchmark_patches \
    output_dir=results/dummy \
    'datasets=[brain]'
```

To evaluate the included [PathGen-CLIP-L](https://huggingface.co/jamessyx/PathGen-CLIP-L) model
(downloaded from Hugging Face on first use), replace the configured models:

```bash
uv run python -m histoconceptbench \
    benchmark_dir=data/HistoConceptBench \
    patches_dir=data/benchmark_patches \
    output_dir=results/pathgen_clip_l \
    '~models.dummy' \
    '+models.pathgen_clip_l._target_=histoconceptbench.concept_models.pathgen_clip.PathGenCLIPConceptModel'
```

All settings (datasets, models, metric parameters, `num_workers`, `save_embeddings`, ...) are
defined in [`configs/benchmark.yaml`](configs/benchmark.yaml) and can be changed there or
overridden on the command line ([Hydra](https://hydra.cc/) syntax).

## Evaluating your own model

A model is evaluated through a small plugin class that turns it into a **concept prediction
model**: it computes an **activation score** for every (patch, concept) pair for all concepts in
the concept bank, where higher means stronger evidence for the presence of the concept. Since the
benchmark is AUROC-based, only the ranking of activation scores across patches matters, not their
scale.

1. Create a new file in [`src/histoconceptbench/concept_models/`](src/histoconceptbench/concept_models/)
   and subclass `ConceptModel` (see [`base.py`](src/histoconceptbench/concept_models/base.py) for the
   interface and [`pathgen_clip.py`](src/histoconceptbench/concept_models/pathgen_clip.py) for a
   complete example):

```python
import torch
from .base import ConceptModel, ConceptOutput


class MyConceptModel(ConceptModel):
    def setup(self, concept_bank: list[str], device: str) -> None:
        # Called once: load the model and encode the concept bank (e.g. text embeddings).
        ...

    def preprocess(self, image):
        # Per-patch transform (672 x 672 RGB PIL image -> tensor); runs in DataLoader workers.
        ...

    @torch.no_grad()
    def compute_activations(self, batch, return_embeddings: bool = False) -> ConceptOutput:
        # Return (batch_size, len(concept_bank)) activation scores; optionally the patch embeddings.
        ...
```

2. Register it under `models` in [`configs/benchmark.yaml`](configs/benchmark.yaml); all keys
   besides `_target_` are passed to the constructor:

```yaml
models:
  my_model:
    _target_: histoconceptbench.concept_models.my_model.MyConceptModel
    batch_size: 64
```

3. Run the benchmark as above. Concepts your model cannot score can be returned as `NaN`; they are
   treated as not predicted. With `save_embeddings=true`, the patch embeddings returned by your
   model are saved as well.

## Results and interpretation

For every target concept group, the benchmark computes the **concept prediction score** of every
concept in the concept bank: the AUROC of the concept's activation scores for separating the
target's positive from its negative samples. Relative to a target, each concept is either a
**correct concept** (in the target concept group), a **plausible concept** (in a group that is
expected to almost always co-occur with the target due to a biological connection, as listed in
`related_concepts_{dataset}.json`), or an **implausible concept** (all others).

Results are written to `output_dir`:

- `{dataset}/summary_auroc_{model}.csv`: one row per target concept group with the three
  benchmark metrics
  - `target_concept_auroc` (**Target Concept AUROC**, higher is better): highest concept
    prediction score of any correct concept (`best_target_concept`), i.e. how well the model
    recognizes the target concept "in isolation";
  - `num_implausible_concepts_65` (**Number of Implausible Concepts**, lower is better): number
    of implausible concepts with a concept prediction score above 0.65, i.e. the co-activation
    noise level of the model's predictions;
  - `margin_at_10` (**Margin@10**, higher is better): Target Concept AUROC minus the mean concept
    prediction score of the 10 highest-scoring implausible concepts, i.e. how well a correct
    concept can be recovered when using the full concept bank;
  - and additionally `target_concept_auroc_rank` (lower is better), the rank of the best correct
    concept among all concepts, and context columns: sample counts and the numbers of correct
    (`n_target_concepts`) and plausible concepts.
- `{dataset}/auroc_matrix_{model}.npz`: the full (target concept groups x concepts) matrix of
  concept prediction scores with the target/plausible masks, for further analysis.
- `summary_overall.csv`: mean and median of each metric per model and dataset.

The AUROC threshold (`min_auroc_threshold`) and the `k` values of `margin_at_{k}`
(`margin_ks`) can be changed in the configuration.

## Repository structure

```
src/histoconceptbench/                   — benchmark package (python -m histoconceptbench)
src/histoconceptbench/concept_models/    — model plugins (base class, dummy, PathGen-CLIP-L)
src/histoconceptbench/extract_patches.py — patch extraction (python -m histoconceptbench.extract_patches)
configs/benchmark.yaml                   — benchmark configuration
configs/extract_patches.yaml             — patch extraction configuration
```

## Development

The quickstart above only needs uv. For development, the repository additionally uses:

- [mise](https://mise.jdx.dev/) to install pinned versions of the development tools (`uv`,
  [`just`](https://just.systems/), [`lefthook`](https://lefthook.dev/)) as declared in
  `mise.toml`;
- `just` as a task runner for the commands in the [`Justfile`](Justfile), e.g. `just check` (format
  check, lint, and type check, as in CI), `just format`, `just lint`, `just types`;
- `lefthook` to install git hooks (`lefthook.yaml`): pre-commit checks (including the ruff
  formatter and linter, and a check that `uv.lock` is up to date) and a `uv sync` after checkouts.

To set up the development environment (the activation command below is for Bash; use `zsh`
instead for Zsh):

```bash
make mise   # install mise and the tools from mise.toml
eval "$("$HOME/.local/bin/mise" activate bash)"
just env    # install the tools, the git hooks, and the project dependencies
```

Note that `mise.toml` sets `UV_PROJECT_ENVIRONMENT`, so within a mise-activated shell the virtual
environment is created in `~/.cache/uv/venvs/HistoConceptBench/.venv` instead of `.venv` in the
repository. Without mise, `uv` uses `.venv` as usual.

## Citation

If you use HistoConceptBench, please cite:

> Julius Hense, Daniel Coelho de Castro, Shruthi Bannur, Farnoush Rezaei Jafari, Daniel Shao,
> Eric Zimmermann, Kristen Severson, Drew Williamson, Stephanie Hyland, Tristan Lazard, Kenza
> Bouzid. [*Evaluating and Improving Concept Prediction Models for Histopathological Discovery*](https://arxiv.org/abs/2612.02224).
> NeurIPS 2026 Workshop XAI4Science: Knowledge Discovery and Trust through Interpretable
> NeurIPS 2026 Workshop AIDaR: AI Data Readiness for Scientific Discovery
> Foundation Models, 2026.

```bibtex
@article{hense2026evaluating,
  title={Evaluating and Improving Concept Prediction Models for Histopathological Discovery},
  author={Hense, Julius and Coelho de Castro, Daniel and Bannur, Shruthi and Rezaei Jafari, Farnoush and Shao, Daniel and Zimmermann, Eric and Severson, Kristen and Williamson, Drew and Hyland, Stephanie and Lazard, Tristan and Bouzid, Kenza},
  journal={arXiv preprint arXiv:2612.02224},
  year={2026},
  doi={10.48550/arXiv.2612.02224},
  url={https://arxiv.org/abs/2612.02224}
}
```

The benchmark uses the histomorphological concept bank introduced in:

```bibtex
@article{lazard2026sparse,
  title={Sparse concept attribution for histomorphological hypothesis generation from whole-slide classifiers},
  author={Lazard, Tristan and Bouzid, Kenza and Hense, Julius and Bannur, Shruthi and Coelho de Castro, Daniel and Shao, Daniel and Jena, Rajesh and Williamson, Drew and Hyland, Stephanie},
  journal={arXiv preprint arXiv:2609.02985},
  year={2026}
}
```

The benchmark patches are taken from PathGen-1.6M; please also cite:

```bibtex
@article{sun2024pathgen,
  title={Pathgen-1.6 m: 1.6 million pathology image-text pairs generation through multi-agent collaboration},
  author={Sun, Yuxuan and Zhang, Yunlong and Si, Yixuan and Zhu, Chenglu and Shui, Zhongyi and Zhang, Kai and Li, Jingxiong and Lyu, Xingheng and Lin, Tao and Yang, Lin},
  journal={arXiv preprint arXiv:2407.00203},
  year={2024}
}
```

The benchmark images are TCGA whole-slide images: the results shown here are in whole or part
based upon data generated by the TCGA Research Network: <https://www.cancer.gov/tcga>.

## Contributing

This project welcomes contributions and suggestions. All contributions are subject to
[Microsoft's Contributor License Agreement (CLA)](https://cla.opensource.microsoft.com/),
declaring that you have the right to, and actually do, grant us the rights to use your
contribution. See [CONTRIBUTING.md](CONTRIBUTING.md) for reporting issues, development checks,
and submitting pull requests.

When you submit a pull request, a CLA bot will automatically determine whether you need to provide a CLA and decorate the PR appropriately. Simply follow the instructions provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/). For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Security

Do not report security vulnerabilities through public GitHub issues. Follow the
[security reporting instructions](SECURITY.md) to contact the
[Microsoft Security Response Center](https://msrc.microsoft.com/create-report).

## License

The code is released under the [MIT License](LICENSE.TXT). Third-party dependencies and
external data and models have their own terms; see [NOTICE](NOTICE) and the
[dataset documentation on Hugging Face](https://huggingface.co/datasets/microsoft/HistoConceptBench).

## Trademarks

This project may contain trademarks or logos for projects, products, or services.
Authorized use of Microsoft trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks).
Use of Microsoft trademarks or logos in modified versions of this project must not
cause confusion or imply Microsoft sponsorship. Any use of third-party trademarks
or logos is subject to those third parties' policies.

## Privacy & Cookies

The benchmark code does not implement telemetry collection or send benchmark data to
Microsoft. See [PRIVACY](PRIVACY) for local logging, external downloads, and instructions
to disable Hugging Face telemetry.

For information about Microsoft's privacy practices, see [Privacy & Cookies](https://go.microsoft.com/fwlink/?LinkId=521839).
