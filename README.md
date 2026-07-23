# Small Language Models for Materials Science Knowledge Graph Extraction

This repository contains the corrected and reproducible workflow for comparing small local language models in materials-science knowledge-graph extraction. The study evaluates how **model scale** and **prompt design** affect triple-level agreement with a fixed large-model-derived reference across metal-organic frameworks (MOFs), covalent organic frameworks (COFs), and hydrogen-bonded organic frameworks (HOFs).

## Study scope

The final experiment compares four Ollama models:

- `gemma3:270m`
- `qwen3:0.6b`
- `smollm2:1.7b`
- `qwen3:1.7b`

Each model is evaluated with two zero-shot prompt styles:

- **Naive:** direct extraction instruction
- **Engineered:** schema-guided extraction instruction

The frozen evaluation set contains **120 abstracts**:

- 40 MOF abstracts
- 40 COF abstracts
- 40 HOF abstracts

This gives:

```text
120 samples × 4 models × 2 prompt styles = 960 inference runs
```

## Important interpretation

The reference triples were derived from a **Qwen2-72B-based pipeline** and are not independent human-annotated ground truth. The primary scores therefore measure **semantic agreement with the frozen pseudo-reference**, not absolute extraction truth.

Ollama schema-constrained decoding was used to produce structured output. JSON validity should not be interpreted as unconstrained instruction-following ability.

## Evaluation protocol

The corrected evaluation uses:

- `sentence-transformers/all-MiniLM-L6-v2` embeddings
- cosine similarity between predicted and reference triples
- one-to-one Hungarian matching
- primary semantic threshold: `0.75`
- sensitivity thresholds: `0.70`, `0.80`, and `0.85`
- 5,000 bootstrap resamples for 95% confidence intervals
- paired Wilcoxon signed-rank tests
- Holm correction for multiple prompt-style comparisons
- a secondary conservative same-sentence evidence audit

Primary filtering removes only malformed, garbage, or exact-duplicate triples. Evidence-supported triples are reported as a separate conservative audit and are not substituted for the primary score.

## Final primary results

Mean whole-triple F1 at semantic threshold 0.75:

| Model | Prompt | Mean F1 | 95% bootstrap CI |
|---|---|---:|---:|
| Gemma3-270M | Naive | 0.095 | 0.074–0.117 |
| Gemma3-270M | Engineered | 0.105 | 0.084–0.127 |
| Qwen3-0.6B | Naive | 0.101 | 0.076–0.128 |
| Qwen3-0.6B | Engineered | 0.273 | 0.239–0.307 |
| SmolLM2-1.7B | Naive | 0.132 | 0.104–0.162 |
| SmolLM2-1.7B | Engineered | 0.121 | 0.094–0.148 |
| Qwen3-1.7B | Naive | 0.251 | 0.217–0.289 |
| Qwen3-1.7B | Engineered | 0.276 | 0.241–0.312 |

The clearest prompt effect occurs for **Qwen3-0.6B**:

```text
Mean F1 gain: +0.172
95% CI: 0.133 to 0.211
Holm-adjusted p-value: 2.04 × 10^-11
```

The engineered Qwen3-0.6B result approaches the engineered Qwen3-1.7B result, indicating that prompt engineering can partly compensate for model scale in this setting. The effect is model-dependent and should not be generalized to all small language models.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── RUN_PAPER1_FULL_PIPELINE_ONE_CELL.py
├── Paper1_Full_Corrected_Colab.ipynb
├── scripts/
│   └── generate_publication_figures.py
├── data/
│   ├── README.md
│   └── evaluation_manifests/
├── results/
│   ├── tables/
│   ├── complete_records/
│   ├── figures/
│   │   ├── generated/
│   │   └── publication/
│   └── environment/
└── docs/
```

`results/tables/` contains every final CSV used for reporting. `results/figures/publication/` contains the revised manuscript-ready PNG and PDF figures, while `results/figures/generated/` preserves the figures produced automatically by the final experimental run.

## Recommended execution environment

The full 960-run experiment is designed for **Google Colab with an NVIDIA T4 GPU**. CPU execution is intentionally not recommended because it would take substantially longer and would make runtime comparisons inconsistent with the reported experiment.

### Run in Google Colab

1. Open `Paper1_Full_Corrected_Colab.ipynb` in Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the single pipeline cell.
4. The workflow will:
   - mount Google Drive;
   - install/check Python packages and Ollama;
   - pull the four local models;
   - download the KG-FM source archives;
   - build or reload the frozen 120-sample dataset;
   - execute 960 model–prompt runs;
   - score all outputs;
   - generate CSV tables, figures, hashes, and environment logs.

The default Drive output directory is:

```text
/content/drive/MyDrive/Paper1_KG_Colab_NewRun/results_smooth_corrected
```

## Installation notes

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

Ollama is an external system dependency and is installed by the Colab workflow. For local Linux execution, install Ollama separately and ensure the following model tags are available:

```bash
ollama pull gemma3:270m
ollama pull qwen3:0.6b
ollama pull smollm2:1.7b
ollama pull qwen3:1.7b
```

## Reproducibility identifiers

```text
Dataset SHA-256:
54d277e6458db30df4785ed6c900620931af9d0158ced928e2d8a092a5772aae

Experiment SHA-256:
17d50ed6eeaf127e69bbb87a458677b01d7522c7f261625791df0146964d567c
```

Reported random seeds include material-specific sampling seeds `42`, `43`, and `44`, and bootstrap seed `20260719`.

## Data source

The pipeline downloads the MOF, COF, and HOF abstract/reference archives from the public KG-FM repository:

- https://github.com/MontageBai/KGFM

Review and follow the upstream dataset and repository licenses before redistributing the complete raw corpus.

## Main output files

The most important result files are:

- `bootstrap_ci.csv`: model–prompt F1 means and bootstrap confidence intervals
- `paired_prompt_comparison.csv`: paired prompt effects, confidence intervals, and corrected p-values
- `material_stratified_scores.csv`: MOF/COF/HOF-specific scores
- `quality_summary.csv`: structured-output success, retention, zero-output rates, and timing
- `scores_per_sample.csv`: sample-level evaluation metrics
- `all_results.json`: complete extraction records
- `final_dataset_signature.json`: dataset integrity metadata
- `experiment_signature.json`: experiment configuration integrity metadata


