# NBA shot make probability

A model that predicts the chance an NBA shot goes in, using player tracking
features like shot location, shot type, defender distance and shooter speed.
I built it in fall 2026.

## How it works

There are two CatBoost models.

1. **Shot difficulty.** The first model predicts a make probability for every
   shot without knowing who took it. This is what an average shooter would hit
   on that shot.
2. **Shooter effects.** For each shooter I compare actual makes to that
   expectation, separately at the rim, in the mid-range and from three. Small
   samples get pulled toward average by dividing by shots + k instead of shots.
   k is how many shots it takes before a shooter's number is half skill and
   half luck, worked out from how well the effects repeat across two seasons.
   It came out around 170 at the rim, 220 in the mid-range and 350 from three.
3. **Final model.** The second model uses the shot features plus those three
   shooter numbers to make the prediction.

The test data was a season the model never saw, so validation trains on one
season and scores on the other, then swaps.

## Results

Log-loss on a held-out season (lower is better):

| Model | Log-loss |
| --- | --- |
| Guess the average make rate | 0.6896 |
| Shot features only | 0.6265 |
| Full model with shooter effects | 0.6253 |

Distance, distance from the three-point line and shot type matter most. The
writeup goes through the features, a breakdown of single predictions, where
the model is miscalibrated and what I'd try next.

![SHAP summary](shap_summary.png)

## Files

- `shot_model.ipynb` is the full notebook, from data exploration through the final model and diagnostics
- `writeup.pdf` is the project writeup

## Running it

The data was provided for the project and isn't mine to share, so it's not in
this repo. The notebook expects `training.csv.gz`, `testing.csv.gz` and
`submission.csv` in the same folder. It needs pandas, numpy, catboost and
scikit-learn, plus shap, matplotlib and ipywidgets for the analysis at the end.
