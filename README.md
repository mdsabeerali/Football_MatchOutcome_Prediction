# Premier League Match Outcome Prediction

Classifies Premier League match results (**Win / Draw / Loss**) from match statistics such as expected goals, possession and shots, using a Random Forest classifier. The project also identifies which stats matter most for the result.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

---

## Dataset

`matches-2.csv`: **1,389 team-match records** across **23 Premier League teams** from the **2021 and 2022 seasons**. It has 28 columns, including venue, opponent, formation, xG, xGA, possession, shots, shots on target, average shot distance, free kicks and penalties.

Result split: 548 losses, 526 wins and 315 draws.

## Approach

1. **Cleaning:** dropped identifiers, free-text fields and goal columns (`gf`, `ga`), because goals would give away the result directly
2. **Feature engineering:** extracted the match month and day of week from the date
3. **EDA:** result counts by venue, formation and day, and a correlation heatmap of the numeric stats
4. **Encoding:** label-encoded venue, formation, opponent, team and day
5. **Model:** Random Forest (100 trees) with a 70/30 train/test split

## Results

| Metric | Score |
|---|---|
| Accuracy | **64.0%** |
| Precision (macro) | 56.6% |
| Recall (macro) | 56.2% |
| F1 (macro) | 53.5% |

For context, always guessing the most common result (Loss) would score about 39%.

**Most important features:** xGA (expected goals against), xG, shots on target, possession and average shot distance. Chance quality matters more than chance volume.

## Limitations and next steps

- The features are stats from the **same match**, so the model explains *why* a result happened rather than forecasting it beforehand. A true pre-match model would use **rolling averages of each team's previous matches**.
- **Draws are the hardest class.** This is common in football prediction and is what pulls down the macro F1 score.
- Next steps: rolling-form features, comparison with XGBoost and logistic regression, and time-based train/test splits.

## Run

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
jupyter notebook "Main_project copy.ipynb"
```
