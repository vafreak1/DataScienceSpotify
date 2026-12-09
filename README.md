# DataScienceSpotify – Music Hits

Course project for the Kaggle competition **music-hits-2026**: predict the probability that a song is a hit (`music_hit`).
The metric is **ROC-AUC**.
We really wanted to see whether a transformer could beat one of the traditional winning models here. But no :/ 

## Notebooks

Run them in order. Each one builds on the output of the one before.

| Notebook | What it does |
| --- | --- |
| `01_eda.ipynb` | Explores the data |
| `02_validation_split.ipynb` | Makes a fixed 80/20 validation split plus 5 CV folds and computes single-feature baselines |
| `03_feature_engineering.ipynb` | Builds the features, including missing flags and out-of-fold target encoding |
| `04_logistic_regression.ipynb` | Logistic regression |
| `05_random_forest.ipynb` | Random forest |
| `06_gradient_boosting.ipynb` | Gradient boosting (HistGradientBoosting) |
| `07_ft_transformer.ipynb` | FT-Transformer for tabular data |
| `08_ensemble.ipynb` | Compares and combines the models (no ensemble beats the best single model) |
| `09_final_model.ipynb` | Final model: CatBoost, validated on the 20 % split, then retrained on 100 % to write the submission |

Shared code lives in `features.py` (feature building) and `utils.py` (loading data, baseline check, saving predictions).

## Data

`train.csv`, `test.csv` and `sample_submission.csv` come from Kaggle and sit in the project root.

## Results

Everything the notebooks produce is saved in `results/`:

- `splits.csv`: which songs are in the validation set and which CV fold each one belongs to
- `baseline_scores.csv`: validation AUC of every single feature (the score to beat)
- `predictions/`: validation and test predictions for each model
- `submission.csv`: the final Kaggle submission

### Single models

All models are trained on the same 80 % dev part and scored on the same 20 % validation set (70,011 songs), so the numbers are directly comparable.

| Model | Notebook | Validation AUC | vs. baseline |
| --- | --- | --- | --- |
| Best single feature (`artist_followers`) | 02 | 0.8747 | – |
| Logistic regression | 04 | 0.9597 | +0.085 |
| Random forest | 05 | 0.9663 | +0.092 |
| FT-Transformer | 07 | 0.9678 | +0.093 |
| Gradient boosting (HistGradientBoosting) | 06 | 0.9706 | +0.096 |
| **CatBoost (final model)** | 09 | **0.9712** | **+0.097** |

### Ensembles

| Ensemble | Validation AUC | vs. best model in it |
| --- | --- | --- |
| Rank average of all 4 models (04–07) | 0.9691 | −0.0015 |
| Rank average of HistGB + FT-Transformer | 0.9702 | −0.0004 |
| Stacking (logistic regression on the 4 models) | 0.9705 | −0.0001 |
| Rank average 25/75 of CatBoost + HistGB (teammate's Kaggle blend) | 0.9712 | −0.0001 |
| Rank average 50/50 of CatBoost + HistGB | 0.9715 | +0.0002 |

### Interpretation

- **Every model clearly beats the baseline.** Artist popularity alone already gives 0.875, but the models add about +0.09 AUC.
  Most of that comes from the target encodings: the hit rate of the artist, label, album and song (see the permutation importance in notebook 06).
- **Tree boosting is the best model type for this data.** Both boosting models (HistGB, CatBoost) beat the Random Forest,
  logistic regression and the FT-Transformer (this answers our quetion from the top, unfortunately). The neural network gets close, but it needs much more tuning and training time.
- **CatBoost vs. HistGB.** CatBoost is slightly better (+0.0006). The gap is small, but a bootstrap check (resampling the validation songs 300 times)
  gives a 95 % interval of +0.0001 to +0.0011, so it is probably real. CatBoost builds simpler "symmetric" trees, which overfit less:
  its score was still rising at 2000 trees, so the final model uses 3000.
- **Ensembles don't help.** All models rank the songs very similarly (Spearman correlation 0.89–0.97), because they rely on the same strong features.
  So averaging them has little to correct. Our rule was to use an ensemble only if it beats the best single model by more than 0.001.
  None does, so we keep the simpler single model.
- **Final submission.** CatBoost with the same settings, retrained on 100 % of `train.csv` (notebook 09).
  More data gives better target encodings, so the Kaggle score should be at or slightly above the validation AUC.
  For reference: a teammate's earlier submission (a 25/75 CatBoost + HistGB blend, also trained on 100 %) scored **0.973** on Kaggle.
- **Song key.** All models use a "song key" (artist + cleaned title) that links re-releases of the same song; see the EDA section *Re-released songs*.
  It added +0.0008 AUC to gradient boosting on each of the 5 CV folds, small but something. 

## AI use

We use AI to understand concepts and to help revise code and explanations.
