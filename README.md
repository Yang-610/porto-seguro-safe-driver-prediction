# Porto Seguro Safe Driver Prediction

An independent, end-to-end reconstruction of the Kaggle Porto Seguro insurance-claim task. The project focuses on leak-free validation, controlled feature ablation and heterogeneous model blending rather than leaderboard chasing.

## Result

| Milestone | Normalized Gini |
| --- | ---: |
| Single LightGBM baseline | 0.28423 |
| Tuned LightGBM, 6 seeds × 5 folds | 0.28906 |
| 16-model heterogeneous ensemble, nested OOF estimate | **0.29000** |
| Submitted file, private leaderboard | **0.29007** |
| Submitted file, public leaderboard | 0.28417 |

The out-of-fold estimate differed from the actual private score by **0.00007**.

The competition closed in 2017. This submission was scored as a **late submission** and did not enter the historical ranking. No rank, medal or award is claimed.

## What the project contains

- `src/porto_features.py`: data audit, missing-sentinel handling and ten switchable feature blocks.
- `src/validate_features.py` and `src/validate_linear.py`: controlled feature ablations.
- `src/tune_lgbm.py` and `src/tune_booster.py`: hyperparameter search.
- `src/train_baseline.py`, `train_variants.py`, `train_hetero.py` and `train_nn.py`: base-model training across LightGBM, XGBoost, CatBoost, ExtraTrees, logistic regression and a PyTorch MLP.
- `src/stack_models.py` and `blend_submissions.py`: nested validation of blending strategies and submission generation.
- `reports/preprocessing_report.md`: concise technical report.
- `reports/preprocessing_report_full.md`: extended ablation and experiment record.
- `reports/*.json`: compact result artifacts for baselines, validation, neural models, blending and the final submission.

## Key findings

- Removing 20 synthetic `ps_calc_*` noise columns raised the baseline OOF Gini from 0.28062 to 0.28423.
- Nine engineered feature blocks were tested in a 337-column library. For boosted trees, their effect stayed within ±0.003 Gini, inside fold noise, so the final tree representation kept 40 columns.
- Out-of-fold target encoding lifted logistic regression from 0.23543 to 0.25564, so non-tree models used a separate 62-column representation.
- Sixteen base models were trained across four broad model families. Nested validation compared:
  - best single model: 0.28906;
  - equal-weight average: 0.28925;
  - logistic-regression stacker: 0.28996;
  - weighted greedy rank blend: **0.29000**.
- The final blend concentrated on tuned LightGBM, tuned CatBoost, one-hot LightGBM, a PyTorch MLP using target encoding, and XGBoost.
- Weak but decorrelated members earned zero weight. Model diversity was useful only when paired with sufficient individual strength.

## Reproducing the workflow

The raw competition data is not redistributed here. Download the Porto Seguro Safe Driver Prediction files from Kaggle and place them in:

```text
porto-seguro-safe-driver-prediction/
  train.csv
  test.csv
  sample_submission.csv
```

Install the dependencies in a fresh Python environment:

```bash
python -m pip install -r requirements.txt
```

Core commands:

```bash
python src/porto_features.py
python src/porto_features.py --all-blocks
python src/train_baseline.py --model lgbm --folds 5 --seeds 42,7,2024,11,23,55 --estimators 3000 --params-json reports/lgbm_tuning.json --tag tuned
python src/train_hetero.py --model both --folds 5
python src/train_nn.py --folds 5 --epochs 40 --with-te
python src/stack_models.py --write --name stacked
```

The scripts and result reports document the completed workflow and its outcomes. Large intermediate prediction arrays and raw competition data are intentionally omitted from this public release.

## Scope and limitations

- The task uses anonymised, low-signal tabular data with a 3.64% positive rate.
- The metric is Normalized Gini, equal to `2 × ROC-AUC - 1`.
- The project is an independent reconstruction and ablation study, not an official prize-winning solution.
- The winning denoising-autoencoder representation was not reproduced in full on the original local hardware.
