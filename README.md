# Phase-Specific Heart Murmur Detection Using a Graph Attention Network-Transformer

Course project for AI651: Deep Learning for Space, Time, Graph (LUMS, Fall 2026).

## Aim

Does explicitly modelling the relationships between the phases of a heartbeat (S1, systole, S2, diastole) improve murmur detection and temporal localisation, compared with treating heart sounds as an ordinary time series?

The system has two stages. A CNN-BiLSTM first labels the heart phases. Each heartbeat then becomes a graph of six phase nodes, and a graph attention network (GAT) with a Transformer across beats predicts whether the recording has a murmur and where in the beat it lies.

## Dataset

CirCor DigiScope Phonocardiogram Dataset, version 1.0.3 (public part: 3,163 recordings from 942 patients).

- PhysioNet: https://doi.org/10.13026/tshs-mw03
- Kaggle copy used in our runs: https://www.kaggle.com/datasets/bjoernjostein/the-circor-digiscope-phonocardiogram-dataset-v2

The recordings are not included in this repository.

## Notebooks and run order

Run the notebooks on Kaggle in this order. Attach the listed inputs before each run (**Add Input**, then choose the dataset or the output of the earlier notebook).

| Step | Notebook | What it does | Inputs to attach | GPU | Our run time |
|---|---|---|---|---|---|
| 1 | `06b - Baselines - CNN-BiLSTM and Transformer` | Makes the 5 folds, trains the segmenters, runs baselines A1 to C1, G1 and the label check N0 | CirCor | yes | 2 h 16 min |
| 2 | `08 - Main model - Phase graph GAT-Transformer` | Trains GRAPH6_MIL and GRAPH6_TIMING, runs the logistic regression, the energy rule, and the recording length and noise tests | CirCor, 06b | yes | 3 h 28 min |
| 3 | `09 - Ablation - Fixed windows instead of phases` | Same model on fixed time windows, without heart phases (WINDOW6_GAT) | CirCor, 06b, 08 | yes | 1 h 41 min |
| 4 | `10 - Ablation - Graph components and features` | Changes one part of the graph model at a time (7 tests) | CirCor, 06b, 08 | yes | 43 min |
| 5 | `11 - Baseline - Frame Transformer without phases` | Transformer on short sound frames, without phases or graph (FRAME6_MIL) | CirCor, 06b, 08 | yes | 4 h 3 min |
| 6 | `12 - Report - Final result tables` | Builds the final tables from the saved predictions, trains nothing | outputs of 06b, 08, 09, 10, 11 | no | 5 min |

Steps 3, 4 and 5 do not depend on each other. The notebooks find their inputs by file name, so the Kaggle notebook titles do not matter. Notebooks 08 to 12 write their shared code to `murmur_lib.py` themselves.

## Evaluation

All models use the same five folds. Linked patient records stay in the same fold, and thresholds and early stopping use the validation fold only. The 95% intervals come from 1,000 bootstrap samples of patient groups. A difference is called clear only when its interval excludes zero.

## Main results

**Murmur detection** (2,890 recordings, pooled test predictions of five folds)

| Model | Uses phases | AUROC [95% interval] | AUPRC | AUROC minus A1 |
|---|---|---|---|---|
| FRAME6_MIL: Transformer on 40 ms frames | no | 0.878 [0.845, 0.906] | 0.754 | -0.061 [-0.083, -0.039] |
| C1: Transformer on 100 ms frames | no | 0.886 [0.851, 0.915] | 0.779 | -0.053 [-0.076, -0.031] |
| B3: A1 without phase labels | segments only | 0.907 [0.879, 0.930] | 0.809 | -0.032 [-0.048, -0.017] |
| LR_RATIO6: logistic regression | yes | 0.912 [0.885, 0.934] | 0.831 | -0.027 [-0.042, -0.013] |
| WINDOW6_GAT: graph on fixed windows | no | 0.913 [0.889, 0.934] | 0.824 | -0.026 [-0.047, -0.007] |
| B5: A1 without attention | yes | 0.924 [0.898, 0.945] | 0.848 | -0.015 [-0.024, -0.007] |
| G1: gradient boosting | yes | 0.930 [0.907, 0.950] | 0.856 | -0.009 [-0.023, +0.005] |
| A1: Transformer on phase segments | yes | 0.939 [0.914, 0.959] | 0.880 | reference |
| **GRAPH6_MIL: phase graph** | yes | 0.942 [0.920, 0.958] | 0.881 | +0.003 [-0.010, +0.015] |
| **GRAPH6_TIMING: phase graph + timing labels** | yes | 0.939 [0.918, 0.957] | 0.880 | +0.000 [-0.012, +0.012] |

**Murmur timing: early, mid or holosystolic** (495 recordings)

| Method | Trained with timing labels | Balanced accuracy |
|---|---|---|
| Always answer holosystolic | no | 0.333 |
| WINDOW6_GAT | no | 0.329 |
| GRAPH6_MIL | no | 0.337 |
| FRAME6_MIL | no | 0.395 |
| Energy rule | no | 0.423 |
| GRAPH6_TIMING | yes | 0.492 |

**What we found**

- Phase information helps: the phase graph beats the same model on fixed windows by 0.029 AUROC [0.012, 0.050].
- The graph gives no clear gain over a Transformer that already receives the phases (A1). Removing every graph edge changes AUROC by only -0.0004 [-0.0046, +0.0039].
- The graph localises murmurs usefully only when timing labels are used in training, and it never identifies mid-systolic murmurs.

Training again can move the scores slightly. Two runs of the baseline notebook gave A1 an AUROC of 0.932 and 0.939. The numbers here come from the saved files in this repository.

## Results folder

`results/` has one subfolder per notebook, with the same name as the notebook.

| Files | Content |
|---|---|
| `oof_*.csv` | Murmur predictions for each recording |
| `loc_*.csv` | Murmur timing output for each recording |
| `results_*.json` | All scores printed by notebooks 08 to 11 |
| `summary_*.csv`, `stratified_*.csv`, `fold*/` | Baseline tables, subgroup results and per-fold files (06b) |
| `split.csv` | The five folds |
| `table_*.csv` | Final tables (12) |

Trained models and cached signals are not included because of their size. Running the notebooks creates them again.

## Use of AI tools

Claude (Anthropic) was used to generate code for the experiments, to format the result tables and to make the architecture figures. It was also used to check and write text in the report, to edit the explanatory text in these notebooks, and to write this README. All reported numbers come from the outputs of our own experiment runs.
