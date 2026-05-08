# Explainable Machine Learning for Student Performance Prediction

This project implements a Gated Recurrent Unit (GRU) model to predict student success early in a foundational Data Structures and Algorithms course. The system combines two explainable-AI methods — Gradient SHAP and Diverse Counterfactual Explanations (DiCE) — to identify the assessments that most influence course-level outcomes, supporting timely educational intervention. Model selection uses Gompertz curves fitted to per-prefix accuracy trajectories. This repository is a demonstration.

## Workflow at a glance

![Six-step workflow: Data Analysis, Training, Evaluation, Operating-point selection (4a Anchor-prefix selection from training-AUC saturation, 4b Threshold selection at the anchor prefix on the validation set), Generating Explanations, Post-explanation Analysis](docs/workflow.svg)

The six numbered steps below correspond to the boxes in the diagram. Step 4 implements the article's anchor-prefix-then-threshold operating-point selection (Sections 2.2.3–2.2.4): the anchor prefix is read off the training-AUC saturation point (Step 4a), and the decision threshold is then chosen at that anchor prefix on the validation set under a specificity-floor rule (Step 4b). Step 6 reads the SHAP and DiCE outputs produced in Step 5 and computes feature-agreement / rank-correlation / rank-agreement metrics within and across the two explanation methods.

## Important Notes

- **Synthesized data — important.** The original course data is protected and is not redistributed. The data shipped in this repository is synthesized and **does not preserve the statistical characteristics of the original data** — feature distributions, inter-feature correlations, class balance, and the relationship between features and student outcomes are all different. The data exists solely to allow the code to run end-to-end as a demonstration.

  **Do not** use results computed on the synthesized data to draw conclusions about model performance, feature importance, or student behaviour. Numbers produced here will not match the article and should not be cited.
- **No model checkpoints ship with this repository.** Users train their own model with Step 2 of the workflow before running evaluation (Step 3), operating-point selection (Step 4), or explanation generation (Step 5). Numbers from such a run will not match those reported in the article — the article was trained on protected data that is not redistributable — but the procedure is identical.
- **Pre-computed explanations are shipped.** The `explanations/shap/_2025_02_06_23_58_49.992344/` and `explanations/cf/_2025_02_06_23_58_49.992344/` folders contain SHAP and DiCE outputs generated from the real-data model. They are sufficient on their own for the post-explanation analysis in Step 6 (which reads JSON/CSV files of importance scores, not the model itself). The corresponding model checkpoint is not redistributable, so explanations cannot be regenerated against it; the shipped files are the canonical record.

## Library Acknowledgments

This project uses two key explainable AI libraries:

**SHAP (SHapley Additive exPlanations)**

- GitHub: <https://github.com/shap/shap>
- Reference: Scott Lundberg and Su-In Lee. "A Unified Approach to Interpreting Model Predictions." Nov. 25, 2017. doi: 10.48550/arXiv.1705.07874. arXiv: 1705.07874 [cs]. url: <http://arxiv.org/abs/1705.07874>

**DiCE (Diverse Counterfactual Explanations)**

- GitHub: <https://github.com/interpretml/DiCE>
- Reference: Ramaravind K. Mothilal, Amit Sharma, and Chenhao Tan. "Explaining machine learning classifiers through diverse counterfactual explanations". In: Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency. FAT* '20. New York, NY, USA: Association for Computing Machinery, Jan. 27, 2020, pp. 607–617. isbn: 978-1-4503-6936-7. doi: 10.1145/3351095.3372850. url: <https://dl.acm.org/doi/10.1145/3351095.3372850>

## Requirements

```bash
pip install -r requirements.txt
```

Python 3.x with PyTorch, scikit-learn, pandas, numpy, scipy, matplotlib, plotly, kaleido, shap, dice-ml, statsmodels, pingouin, and wandb. The project does not use GPU acceleration. `wandb` and `kaleido` must be installed even if unused; `requirements.txt` pins NumPy and Pandas to versions compatible with DiCE 0.11.

## Directory Structure

```
student_performance/
├── config.py                          # Global settings (paths, seed, defaults, API keys)
├── hyperparameters.py                 # Hyperparameter definitions
├── rnncell.py                         # Custom RNN cell
├── rnn_torch.py                       # CLI: train, eval, explain_shap, explain_cf
├── base_experiment.py                 # Base experiment class
├── experiment.py                      # Main experiment class
├── load_data.py                       # Data loading
├── mydatasets.py                      # Dataset management
├── preprocessing.py                   # Preprocessing & feature engineering
├── explain.py                         # SHAP utilities and plotting
├── utils.py                           # General utilities
├── eval_metrics_by_prefix_fail_positive.py  # Per-prefix metrics, AUC/saturation, threshold selection
├── test_thresholded_rnn.py            # Unit tests for ThresholdedRNN wrapper
├── __init__.py
├── requirements.txt
│
├── data_analysis/
│   ├── __init__.py
│   ├── analysis_anova.py              # Mixed-effects ANOVA across semesters
│   └── analysis_vif_ci.py             # Variance Inflation Factor & Condition Index
│
├── result_analysis/
│   ├── __init__.py
│   ├── config.py                      # local config used by the result-analysis scripts
│   ├── parse_shap_output.py           # Aggregate raw SHAP CSVs
│   ├── parse_cf_output.py             # Aggregate raw counterfactual outputs
│   ├── ranks_shap.py                  # Build SHAP feature-rank tables
│   ├── ranks_cf.py                    # Build counterfactual feature-rank tables
│   ├── num_features_to_global_imp_rank.py   # Rank-change analysis across prefixes
│   ├── plot_feature_importance.py     # Interactive Plotly rank plots
│   ├── compute_disagreement.py        # FA / RA / RC across and within methods
│   └── images/                        # Disagreement plots written here
│
├── data/                              # Synthesized datasets (CSV/XLSX/PKL)
├── models/rnn/<TIMESTAMP>/            # Trained model checkpoints (model_*.pth) — populated by Step 2 training
├── explanations/
│   ├── shap/<TIMESTAMP>/              # SHAP outputs and aggregated rankings; ships with _2025_02_06_23_58_49.992344
│   │   ├── output/                    # parse_shap_output.py results
│   │   └── ranks/                     # ranks_shap.py results
│   └── cf/<TIMESTAMP>/                # Counterfactual outputs and rankings; ships with _2025_02_06_23_58_49.992344
│       ├── output/                    # parse_cf_output.py results
│       └── ranks/                     # ranks_cf.py results
├── images/                            # General plot outputs
├── logs/                              # Training and experiment logs
└── analysis_output/                   # ANOVA, VIF, and eval_metrics_by_prefix_fail_positive outputs
```

Each experiment run is identified by a timestamp; explanations and post-analysis scripts use the timestamp to locate the matching model.

## Core Components

### `rnn_torch.py`

The primary command-line interface for training, evaluation, and explanation generation. A single positional argument selects the mode:

| Mode | Purpose |
|------|---------|
| `train` | Train the GRU (optionally with W&B logging) |
| `eval` | Evaluate a saved checkpoint. Default threshold is 0.5; this default is set by `_default_pred_threshold` in `base_experiment.py` and can be modified there. To evaluate at a different threshold without editing the source — and to find the anchor prefix or select a threshold — use `eval_metrics_by_prefix_fail_positive.py`. |
| `explain_shap` | Generate Gradient SHAP explanations |
| `explain_cf` | Generate DiCE counterfactual explanations |

**Flags**

`--model_timestamp` — *str, required for `eval`, `explain_shap`, `explain_cf`*

:   Timestamp of the saved model directory under `models/rnn/`.

`--prefix_length` — *int, default `5`, applies to `explain_shap`, `explain_cf`*

:   Length of the input prefix to explain (1 … 42).

`--pred_threshold` — *float, default `0.5`, applies to `explain_cf` only*

:   Decision threshold used when generating counterfactuals. Other modes ignore this flag.

`--sample_size_shap` — *int, default from `config.py`, applies to `explain_shap`*

:   Monte Carlo samples per Shapley estimate. Larger values give more precise attributions at higher cost.

`--sample_size_cf` — *int, default from `config.py`, applies to `explain_cf`*

:   Number of counterfactuals DiCE generates per student.

`--test_size_limit` — *int, applies to `explain_shap`, `explain_cf`*

:   Restricts explanation to the first N students in the test set. For example, `--test_size_limit 2` shortens an `explain_cf` run from ~90 min to a few minutes. Debug-only; do not use for paper-quality results.

`--use_wandb` — *flag, applies to `train`*

:   Enable Weights & Biases logging.

`--wandb_api_key` — *str, applies to `train` (with `--use_wandb`)*

:   API key. Falls back to the `WANDB_API_KEY` environment variable or `API_KEY` in `config.py` if omitted.

`--wandb_project` — *str, default `rnn_torch_experiment`, applies to `train` (with `--use_wandb`)*

:   Weights & Biases project name.

Run `python rnn_torch.py --help` for the canonical descriptions. See the Experiment Workflow below for example invocations.

### `eval_metrics_by_prefix_fail_positive.py`

A multi-purpose evaluation script that supports the article's full operating-point selection workflow: anchor-prefix selection from training-AUC saturation, decision-threshold selection at the anchor prefix, and per-prefix evaluation at any chosen threshold. The "fail-positive" suffix records the convention that at-risk students (Fail, label 0) are treated as the positive class for precision, recall, and F1; specificity then measures correct identification of non-at-risk students (Pass, label 1).

**Reported metrics:** accuracy, precision, recall, specificity, F1, ROC-AUC.

The script has five plotting modes, each activated by its own `--plot_*` flag and configured by a small group of related options. The five modes can be invoked together in a single run.

#### Common flags (all modes)

`--model_timestamp` — *str, required*

:   Timestamp of the saved model directory under `models/rnn/`.

`--dataset` — *string, default `test`*

:   Which split(s) to evaluate. Accepts `train`, `valid`, `test`, `all`, or a comma-separated list (e.g. `train,valid,test`).

`--threshold` — *float, default `0.5`*

:   Decision threshold for binary predictions in the per-prefix metrics CSV. The AUC and threshold-selection modes do not use this flag (AUC is threshold-agnostic; threshold selection produces its own threshold).

`--prefix_lengths` — *space-separated ints, default = every available length*

:   Subset of prefix lengths used by the per-prefix metrics CSV and accuracy/metric plots. The AUC, spec-vs-recall, and threshold-selection modes have their own prefix flags.

`--years`, `--feature_group`, `--folder_path_models` — *str, defaults `2021-2022`, `all`, `models/`*

:   Forwarded to the data loader and model finder; usually left at defaults.

`--output_csv` — *str, default `analysis_output/eval_metrics_<TIMESTAMP>.csv`*

:   Output CSV path for the per-prefix metrics table.

`--image_formats` — *one or more of `html`, `png`, `svg`, `pdf`, `eps`; default = all five*

:   Output formats produced for each saved plot.

`--title_font_size`, `--axis_label_font_size`, `--tick_font_size`, `--legend_font_size` — *int*

:   Publication-ready font sizes (in pixels). Defaults are tuned for ~200 DPI single-column journal figures.

`--legend_position` — *preset name, default `bottom-inbound`*

:   Legend placement preset. Accepts `bottom-inbound`, `bottom-outbound`, `upper-right-inbound`, `upper-right-outbound`, etc.

`--no_titles` — *flag, default off*

:   Suppress in-figure titles. Recommended for manuscript figures, where the caption describes the figure.

#### Mode 1: Per-prefix metrics line chart

Activate with `--save_plot`. Produces a CSV (always) plus a single line chart with all six metrics across the requested prefix lengths at the chosen threshold. Uses only the common flags above.

#### Mode 2: Accuracy curve with Gompertz fit

`--plot_accuracy_curve` — *flag, default off*

:   Generate an accuracy curve at the chosen threshold, with a Gompertz fit overlay.

`--no_gompertz_fit` — *flag*

:   Disable the Gompertz overlay (fit is on by default).

`--raw_data_style` — *choice of `scatter` / `lines` / `both`, default `lines`*

:   How to render the raw accuracy data on the curve plot.

#### Mode 3: Single metric across thresholds

`--plot_metric_curve` — *one of `accuracy`, `precision`, `recall`, `specificity`, `f1`, `roc_auc`*

:   Plot one metric across prefix lengths at multiple thresholds (one line per threshold). Useful for threshold tuning.

`--thresholds` — *comma-separated floats, required when `--plot_metric_curve` is set*

:   Thresholds to compare, e.g. `0.5,0.55,0.6,0.65,0.7`.

#### Mode 4: Anchor-prefix selection from AUC saturation

`--plot_auc_by_prefix` — *flag, default off*

:   Compute ROC-AUC at every prefix length on each requested source and plot one line per source. AUC is threshold-independent, so this answers "how soon does the model's ranking ability stabilise?" without confounding from threshold choice. The smallest prefix at which a curve first reaches `--auc_saturation_fraction × max(AUC on that curve)` is marked with a star, defining the anchor prefix used in the next step.

`--auc_sources` — *one or more of `train`, `valid`, `train_valid`, `test`; default = follows `--dataset`*

:   Which AUC curves to draw. Pick `train` to reproduce the article's anchor-prefix figure.

`--auc_prefixes` — *space-separated ints, default = every prefix*

:   Restrict to a subset of prefixes if you want a sparser chart.

`--auc_saturation_fraction` — *float, default `0.95`*

:   Fraction of peak AUC that defines saturation. Set to `0.99` to reproduce the article's anchor-prefix definition. Set to `0` to suppress the saturation marker entirely.

`--compute-saturation-for` — *one of `training`, `validation`, `train_valid`, `test`, `all`; default `all`*

:   Restrict the saturation marker to a chosen curve. Pass `training` to match the article.

#### Mode 5: Threshold selection at a chosen prefix

`--plot_threshold_selection` — *flag, default off*

:   Sweep thresholds on a chosen source dataset, apply a selection rule, then evaluate the picked threshold on the test set. Produces one CSV and one specificity-vs-recall plot per source. The picked threshold is marked on the curve. This reproduces the article's Figure 4(b).

`--selection_sources` — *one or more of `train`, `valid`, `train_valid`; default `train_valid`*

:   Where to perform threshold selection. The article uses `valid`.

`--selection_rule` — *one of `youden`, `cost_weighted`, `target_based`; default `cost_weighted`*

:   How to pick a threshold from the swept curve. `youden` maximises `recall + specificity − 1`; `cost_weighted` maximises `w · specificity + (1 − w) · recall`; `target_based` enforces a hard floor on one metric and maximises the other. The article uses `target_based` with a specificity floor.

`--selection_weight` — *float, default `0.5`*

:   The weight `w` for `cost_weighted`. `0.5` is equivalent to Youden's J; `> 0.5` favours specificity.

`--selection_target_metric` / `--selection_target_value` — *`spec` or `recall`; float, default `0.85`*

:   For `target_based`: which metric carries the floor and what value it must clear. Pass `--selection_target_metric spec --selection_target_value 0.80` to reproduce the article's specificity-floor rule.

`--selection_prefixes` — *space-separated ints, default `3 5 8 10 15 20 30 max`*

:   Prefix lengths at which to perform threshold selection. Pass `--selection_prefixes 24` to select at the article's anchor prefix only.

#### Mode 6 (auxiliary): Specificity-vs-recall trade-off

`--plot_spec_vs_recall` — *flag, default off*

:   Sweep thresholds and plot specificity vs recall, one curve per prefix length. Diagnostic view of the trade-off frontier; useful when choosing `--selection_rule` parameters.

`--spec_recall_prefixes` — *space-separated ints, default `3 5 8 10 15 20 30 42`*

:   Prefix lengths to display on the spec-vs-recall plot.

Outputs are written to `analysis_output/` as CSV plus the image formats selected by `--image_formats`. See Step 4 of the Experiment Workflow below for example invocations.

### Other scripts

- **`test_thresholded_rnn.py`** — unit tests for the `ThresholdedRNN` wrapper that lets DiCE operate at thresholds other than 0.5. Run with `pytest test_thresholded_rnn.py`.

## Experiment Workflow

Each script supports `--help`. The recommended order is:

1. Data Analysis
2. Training
3. Evaluation
4. Operating-point selection
   - 4a. Anchor-prefix selection from training-AUC saturation
   - 4b. Decision-threshold selection at the anchor prefix
5. Generating Explanations
6. Post-explanation Analysis

### 1. Data Analysis

```bash
python data_analysis/analysis_anova.py
python data_analysis/analysis_vif_ci.py
```

### 2. Training

```bash
python rnn_torch.py train
# With W&B
python rnn_torch.py train --use_wandb --wandb_api_key YOUR_KEY --wandb_project YOUR_PROJECT
```

### 3. Evaluation

Substitute `<YOUR_TIMESTAMP>` below with the timestamp of the model directory created by Step 2.

```bash
# Quick evaluation at the default 0.5 threshold
python rnn_torch.py eval --model_timestamp <YOUR_TIMESTAMP>
```

`rnn_torch.py eval` always uses the default 0.5 threshold (set by `_default_pred_threshold` in `base_experiment.py`). For the article's operating point — anchor prefix plus the article-reported τ = 0.793 — use Step 4.

### 4. Operating-point selection

The article (Sections 2.2.3–2.2.4) selects the model's operating point in two consecutive steps. **First**, the anchor prefix is identified as the smallest prefix at which the training-set AUC reaches 99% of its peak; this is the earliest prefix at which the model's ranking ability is essentially saturated, and it defines the point in the semester at which downstream decisions are anchored. **Second**, the decision threshold is selected at that anchor prefix on the validation set, using a specificity-floor rule (≥ 0.80) that maximises recall for Fail subject to the floor. Both steps are performed by `eval_metrics_by_prefix_fail_positive.py`; see its Core Components subsection for the full flag list.

#### 4a. Anchor-prefix selection

Plot the training-AUC trajectory across prefix lengths and mark the saturation point at the article's 99% definition:

```bash
python eval_metrics_by_prefix_fail_positive.py \
    --model_timestamp <YOUR_TIMESTAMP> \
    --plot_auc_by_prefix \
    --auc_sources train valid test \
    --auc_saturation_fraction 0.99 \
    --compute-saturation-for training
```

Read the anchor prefix from the star on the training curve (the article reports x = 24 on its real-data model; your value will differ when training on the synthesized data shipped here). The script's default `--auc_saturation_fraction 0.95` is more permissive than the article and yields an earlier prefix; pass `0.99` to apply the article's saturation criterion.

#### 4b. Threshold selection at the anchor prefix

With the anchor prefix from Step 4a fixed (substitute it for `<ANCHOR>` below), sweep thresholds on the validation set and pick the one that maximises recall for Fail subject to a specificity floor of 0.80:

```bash
python eval_metrics_by_prefix_fail_positive.py \
    --model_timestamp <YOUR_TIMESTAMP> \
    --plot_threshold_selection \
    --selection_sources valid \
    --selection_prefixes <ANCHOR> \
    --selection_rule target_based \
    --selection_target_metric spec \
    --selection_target_value 0.80
```

This produces the specificity-vs-recall plot at the anchor prefix with the chosen threshold marked (the article reports τ = 0.793 on its real-data model). With the operating point now fixed (substitute it for `<TAU>`), evaluate the test-set metrics:

```bash
python eval_metrics_by_prefix_fail_positive.py \
    --model_timestamp <YOUR_TIMESTAMP> \
    --dataset test --threshold <TAU> --save_plot
```

Outputs from both substeps are written to `analysis_output/` (CSV plus PNG/SVG/EPS/PDF/HTML for plots).

### 5. Generating Explanations

```bash
python rnn_torch.py explain_shap --model_timestamp <YOUR_TIMESTAMP> --prefix_length 5
python rnn_torch.py explain_cf  --model_timestamp <YOUR_TIMESTAMP> --prefix_length 5 --pred_threshold <TAU>
```

`explain_cf` is computationally expensive on the full test set; pass `--test_size_limit 2` for a fast smoke test.

> **Note on the shipped explanations.** The folders `explanations/shap/_2025_02_06_23_58_49.992344/` and `explanations/cf/_2025_02_06_23_58_49.992344/` ship with the repository and were generated from the article's real-data model, which is not redistributable. The matching model checkpoint is therefore not available, so these explanations cannot be regenerated by Step 5. They serve as the canonical input for Step 6 (Post-explanation Analysis); leave them untouched. Step 5 produces explanations under whatever `<YOUR_TIMESTAMP>` corresponds to the model you trained in Step 2, in a separate folder.

### 6. Post-explanation Analysis

The default `--timestamp` for every script below is `_2025_02_06_23_58_49.992344`. Convention: `--flag_for_shap` selects the SHAP branch; omitting it selects the counterfactual branch. Run in this order:

```bash
# 6.1 Parse SHAP outputs (independent)
python result_analysis/parse_shap_output.py --timestamp YOUR_TIMESTAMP

# 6.2 Parse counterfactual outputs (independent)
python result_analysis/parse_cf_output.py --timestamp YOUR_TIMESTAMP

# 6.3 Build feature-importance rankings
python result_analysis/ranks_shap.py --timestamp YOUR_TIMESTAMP            # requires 6.1
python result_analysis/ranks_cf.py   --timestamp YOUR_TIMESTAMP            # requires 6.2

# 6.4 Interactive Plotly rank plots
python result_analysis/plot_feature_importance.py --timestamp YOUR_TIMESTAMP --k 3                  # CF,   requires 6.3 (cf)
python result_analysis/plot_feature_importance.py --flag_for_shap --timestamp YOUR_TIMESTAMP --k 3  # SHAP, requires 6.3 (shap)

# 6.5 Rank-change analysis across prefix lengths
python result_analysis/num_features_to_global_imp_rank.py --timestamp YOUR_TIMESTAMP                 # CF,   requires 6.3 (cf)
python result_analysis/num_features_to_global_imp_rank.py --flag_for_shap --timestamp YOUR_TIMESTAMP # SHAP, requires 6.3 (shap)

# 6.6 Agreement metrics (FA / RA / RC); all require 6.5

# Intra-method stability (default — population-vs-prefix within one method)
python result_analysis/compute_disagreement.py --timestamp YOUR_TIMESTAMP                            # CF
python result_analysis/compute_disagreement.py --flag_for_shap --timestamp YOUR_TIMESTAMP            # SHAP

# Cross-method comparison (Gradient SHAP vs DiCE)
python result_analysis/compute_disagreement.py --timestamp YOUR_TIMESTAMP --flag_for_cross_compare

# Individual-vs-population comparison
python result_analysis/compute_disagreement.py --flag_for_intra_compare --timestamp YOUR_TIMESTAMP                  # CF
python result_analysis/compute_disagreement.py --flag_for_shap --flag_for_intra_compare --timestamp YOUR_TIMESTAMP  # SHAP
```

## Environment Variables

API keys can be set in `config.py` or via the environment:

```bash
# PowerShell
$env:WANDB_API_KEY="YOUR_API_KEY"; python rnn_torch.py train --use_wandb
# Command Prompt
set WANDB_API_KEY=YOUR_API_KEY && python rnn_torch.py train --use_wandb
# bash
WANDB_API_KEY=YOUR_API_KEY python rnn_torch.py train --use_wandb
```

## Model Configuration

Architecture and training settings are defined in `hyperparameters.py`. For a multi-layer network, every hidden layer must have the same number of neurons (e.g. `[12, 12]` for a two-hidden-layer network with 12 neurons each). All hyperparameters in the file are tunable.

## Output Structure

- `models/rnn/<TIMESTAMP>/` — trained model checkpoints
- `explanations/shap/<TIMESTAMP>/` — SHAP outputs (raw, parsed, ranked)
- `explanations/cf/<TIMESTAMP>/` — counterfactual outputs (raw, parsed, ranked)
- `images/` — top-level plots from training and evaluation
- `result_analysis/images/` — disagreement plots (FA/RA/RC, scatter plots, etc.)
- `analysis_output/` — ANOVA, VIF, CI, and `eval_metrics_by_prefix_fail_positive` outputs
- `logs/` — training and experiment logs
