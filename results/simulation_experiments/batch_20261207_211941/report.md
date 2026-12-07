# Simulation experiment batch_20261207_211941

This report quotes `experiment_summary.json`, `experiment_statistics.json`, and the consolidated CSV files in this folder. It does not replace the held-out test-set RMSE, MAE, MAPE, or R² reports.

## Experiment configuration

- Experiment id: batch_20261207_211941
- Status: completed
- Requested timestamps: 2017-06-15T10:00, 2017-06-20T10:00, 2017-06-25T10:00
- Successful runs: 3
- Failed runs: 0
- Model: Spatial_GRU
- Features: 53
- Lookback: 168
- Supported lags: [1, 2, 3, 24, 168]
- Relationship method: lagged_pearson
- Dataset range: 2015-11-01 00:00:00 to 2017-06-30 23:00:00

## Run status

- 2017-06-15T10:00: success (ok)
- 2017-06-20T10:00: success (ok)
- 2017-06-25T10:00: success (ok)

## Prediction error summary

Overall MAE and RMSE use the same formulas as `ml/evaluation/metrics.py` on the finite predicted and historical values in this folder. They describe only those junction-hours. They are not the project's held-out RMSE, MAE, MAPE, or R², and they do not establish model generalization.

- Finite junction-hours: 12
- Overall MAE: 1.916189591
- Overall RMSE: 2.55694684

Mean signed error is predicted traffic minus historical traffic, averaged inside one junction. A positive value means the prediction is higher than the historical count on average in this experiment.

- Junction 1: MAE 2.063756307, RMSE 2.528986801, mean signed error 1.24934896, observations 3.
- Junction 2: MAE 1.24250094, RMSE 1.950789555, mean signed error -1.24250094, observations 3.
- Junction 3: MAE 3.458193143, RMSE 3.887370721, mean signed error -3.458193143, observations 3.
- Junction 4: MAE 0.9003079737, RMSE 0.9159166588, mean signed error -0.1420205437, observations 3.

- Largest absolute error in this experiment: junction 3 at 2017-06-20T10:00:00, prediction error -5.969139099, absolute error 5.969139099.

Per-hour prediction error, quoted from `junction_results.csv`:

- 2017-06-15T10:00:00 junction 1: prediction error 0.849861145.
- 2017-06-15T10:00:00 junction 2: prediction error -0.26288414.
- 2017-06-15T10:00:00 junction 3: prediction error -2.216495514.
- 2017-06-15T10:00:00 junction 4: prediction error -0.7629642487.
- 2017-06-20T10:00:00 junction 1: prediction error 4.119796753.
- 2017-06-20T10:00:00 junction 2: prediction error -3.36721611.
- 2017-06-20T10:00:00 junction 3: prediction error -5.969139099.
- 2017-06-20T10:00:00 junction 4: prediction error -0.8005285263.
- 2017-06-25T10:00:00 junction 1: prediction error -1.221611023.
- 2017-06-25T10:00:00 junction 2: prediction error -0.09740257263.
- 2017-06-25T10:00:00 junction 3: prediction error -2.188944817.
- 2017-06-25T10:00:00 junction 4: prediction error 1.137431145.

## Per-junction summary

- 2017-06-15T10:00:00 junction 1: predicted 90.84986115, historical 90, prediction error 0.849861145, absolute error 0.849861145, influence index 38.8101523, valid sources 3.
- 2017-06-15T10:00:00 junction 2: predicted 28.73711586, historical 29, prediction error -0.26288414, absolute error 0.26288414, influence index 84.69896808, valid sources 3.
- 2017-06-15T10:00:00 junction 3: predicted 20.78350449, historical 23, prediction error -2.216495514, absolute error 2.216495514, influence index 78.88872213, valid sources 3.
- 2017-06-15T10:00:00 junction 4: predicted 10.23703575, historical 11, prediction error -0.7629642487, absolute error 0.7629642487, influence index 85.67653766, valid sources 3.
- 2017-06-20T10:00:00 junction 1: predicted 96.11979675, historical 92, prediction error 4.119796753, absolute error 4.119796753, influence index 31.50232425, valid sources 3.
- 2017-06-20T10:00:00 junction 2: predicted 27.63278389, historical 31, prediction error -3.36721611, absolute error 3.36721611, influence index 86.43779991, valid sources 3.
- 2017-06-20T10:00:00 junction 3: predicted 22.0308609, historical 28, prediction error -5.969139099, absolute error 5.969139099, influence index 65.26609371, valid sources 3.
- 2017-06-20T10:00:00 junction 4: predicted 7.199471474, historical 8, prediction error -0.8005285263, absolute error 0.8005285263, influence index 69.0006433, valid sources 3.
- 2017-06-25T10:00:00 junction 1: predicted 50.77838898, historical 52, prediction error -1.221611023, absolute error 1.221611023, influence index 20.49598404, valid sources 3.
- 2017-06-25T10:00:00 junction 2: predicted 12.90259743, historical 13, prediction error -0.09740257263, absolute error 0.09740257263, influence index 52.84163975, valid sources 3.
- 2017-06-25T10:00:00 junction 3: predicted 14.81105518, historical 17, prediction error -2.188944817, absolute error 2.188944817, influence index 34.83770698, valid sources 3.
- 2017-06-25T10:00:00 junction 4: predicted 6.137431145, historical 5, prediction error 1.137431145, absolute error 1.137431145, influence index 48.84742481, valid sources 3.

## Relationship analysis

Relationship strength is the absolute Pearson correlation. A missing pair is not a correlation of zero. These edges are lagged statistical associations, not physical roads and not causal effects.

### Relationship strength summary

Relationship count per timestamp:

- 2017-06-15T10:00:00: 12 relationships.
- 2017-06-20T10:00:00: 12 relationships.
- 2017-06-25T10:00:00: 12 relationships.

- Mean relationship strength: 0.6371257234
- Standard deviation of relationship strength: 0.1307867015
- The standard deviation is the population standard deviation (ddof=0) of the observed strengths. Missing relationships are excluded and are not entered as zero.

### Lag distribution

- 1 h: 29 selections (80.55555556%).
- 24 h: 7 selections (19.44444444%).

### Relationship stability

- Relationship lag-change count: 4
- Directed pairs whose observed selected lag stayed the same: 8
- Lag unchanged means every observed selected lag for that directed pair is the same. Lag changed means those observed lags differ. A timestamp with no row for the pair is an absence, not a lag change and not a correlation of zero.
- These timestamps do not establish long-term relationship stability.

- Selected lag changed for 1 -> 3: 2017-06-15T10:00:00 lag 24, 2017-06-20T10:00:00 lag 1, 2017-06-25T10:00:00 lag 1.
- Selected lag changed for 1 -> 4: 2017-06-15T10:00:00 lag 24, 2017-06-20T10:00:00 lag 1, 2017-06-25T10:00:00 lag 24.
- Selected lag changed for 2 -> 4: 2017-06-15T10:00:00 lag 1, 2017-06-20T10:00:00 lag 24, 2017-06-25T10:00:00 lag 24.
- Selected lag changed for 3 -> 4: 2017-06-15T10:00:00 lag 24, 2017-06-20T10:00:00 lag 24, 2017-06-25T10:00:00 lag 1.

Exported relationships, quoted from `relationship_results.csv`:

- 2017-06-15T10:00:00 1 -> 2: r=0.9307755476, |r|=0.9307755476, lag 1 h.
- 2017-06-15T10:00:00 1 -> 3: r=0.6345345159, |r|=0.6345345159, lag 24 h.
- 2017-06-15T10:00:00 1 -> 4: r=0.6494973578, |r|=0.6494973578, lag 24 h.
- 2017-06-15T10:00:00 2 -> 1: r=0.854604107, |r|=0.854604107, lag 1 h.
- 2017-06-15T10:00:00 2 -> 3: r=0.5848774323, |r|=0.5848774323, lag 1 h.
- 2017-06-15T10:00:00 2 -> 4: r=0.5736623177, |r|=0.5736623177, lag 1 h.
- 2017-06-15T10:00:00 3 -> 1: r=0.6156764659, |r|=0.6156764659, lag 1 h.
- 2017-06-15T10:00:00 3 -> 2: r=0.655356828, |r|=0.655356828, lag 1 h.
- 2017-06-15T10:00:00 3 -> 4: r=0.4529896352, |r|=0.4529896352, lag 24 h.
- 2017-06-15T10:00:00 4 -> 1: r=0.6328521806, |r|=0.6328521806, lag 1 h.
- 2017-06-15T10:00:00 4 -> 2: r=0.5997849501, |r|=0.5997849501, lag 1 h.
- 2017-06-15T10:00:00 4 -> 3: r=0.5436787814, |r|=0.5436787814, lag 1 h.
- 2017-06-20T10:00:00 1 -> 2: r=0.9533429748, |r|=0.9533429748, lag 1 h.
- 2017-06-20T10:00:00 1 -> 3: r=0.6587921948, |r|=0.6587921948, lag 1 h.
- 2017-06-20T10:00:00 1 -> 4: r=0.5795779795, |r|=0.5795779795, lag 1 h.
- 2017-06-20T10:00:00 2 -> 1: r=0.8459175389, |r|=0.8459175389, lag 1 h.
- 2017-06-20T10:00:00 2 -> 3: r=0.6151520311, |r|=0.6151520311, lag 1 h.
- 2017-06-20T10:00:00 2 -> 4: r=0.5053352414, |r|=0.5053352414, lag 24 h.
- 2017-06-20T10:00:00 3 -> 1: r=0.677481239, |r|=0.677481239, lag 1 h.
- 2017-06-20T10:00:00 3 -> 2: r=0.6964107154, |r|=0.6964107154, lag 1 h.
- 2017-06-20T10:00:00 3 -> 4: r=0.4523466139, |r|=0.4523466139, lag 24 h.
- 2017-06-20T10:00:00 4 -> 1: r=0.5796712226, |r|=0.5796712226, lag 1 h.
- 2017-06-20T10:00:00 4 -> 2: r=0.568232477, |r|=0.568232477, lag 1 h.
- 2017-06-20T10:00:00 4 -> 3: r=0.4559388499, |r|=0.4559388499, lag 1 h.
- 2017-06-25T10:00:00 1 -> 2: r=0.9541434797, |r|=0.9541434797, lag 1 h.
- 2017-06-25T10:00:00 1 -> 3: r=0.5917662441, |r|=0.5917662441, lag 1 h.
- 2017-06-25T10:00:00 1 -> 4: r=0.6176388915, |r|=0.6176388915, lag 24 h.
- 2017-06-25T10:00:00 2 -> 1: r=0.8320737706, |r|=0.8320737706, lag 1 h.
- 2017-06-25T10:00:00 2 -> 3: r=0.4872754941, |r|=0.4872754941, lag 1 h.
- 2017-06-25T10:00:00 2 -> 4: r=0.5843095058, |r|=0.5843095058, lag 24 h.
- 2017-06-25T10:00:00 3 -> 1: r=0.605717081, |r|=0.605717081, lag 1 h.
- 2017-06-25T10:00:00 3 -> 2: r=0.5781344334, |r|=0.5781344334, lag 1 h.
- 2017-06-25T10:00:00 3 -> 4: r=0.6602460578, |r|=0.6602460578, lag 1 h.
- 2017-06-25T10:00:00 4 -> 1: r=0.5781417519, |r|=0.5781417519, lag 1 h.
- 2017-06-25T10:00:00 4 -> 2: r=0.5572631678, |r|=0.5572631678, lag 1 h.
- 2017-06-25T10:00:00 4 -> 3: r=0.5733269671, |r|=0.5733269671, lag 1 h.

## Influence analysis

The influence index is sum(absolute correlation × source traffic at T − lag). It is not a vehicle count.

- 2017-06-15T10:00:00 junction 1: influence index 38.8101523, valid sources 3.
- 2017-06-15T10:00:00 junction 2: influence index 84.69896808, valid sources 3.
- 2017-06-15T10:00:00 junction 3: influence index 78.88872213, valid sources 3.
- 2017-06-15T10:00:00 junction 4: influence index 85.67653766, valid sources 3.
- 2017-06-20T10:00:00 junction 1: influence index 31.50232425, valid sources 3.
- 2017-06-20T10:00:00 junction 2: influence index 86.43779991, valid sources 3.
- 2017-06-20T10:00:00 junction 3: influence index 65.26609371, valid sources 3.
- 2017-06-20T10:00:00 junction 4: influence index 69.0006433, valid sources 3.
- 2017-06-25T10:00:00 junction 1: influence index 20.49598404, valid sources 3.
- 2017-06-25T10:00:00 junction 2: influence index 52.84163975, valid sources 3.
- 2017-06-25T10:00:00 junction 3: influence index 34.83770698, valid sources 3.
- 2017-06-25T10:00:00 junction 4: influence index 48.84742481, valid sources 3.

## Important findings

- Across 12 finite junction-hours, descriptive MAE is 1.916189591 and descriptive RMSE is 2.55694684.
- The largest absolute error is junction 3 at 2017-06-20T10:00:00 (absolute error 5.9691391).
- Mean relationship strength is 0.6371257234. Missing pairs are excluded from that mean and are not counted as zero.
- 4 directed pair(s) changed selected lag among the timestamps where that pair was observed.
- Pearson correlation is not causation. The edges are lagged statistical associations, not physical roads.
- These findings describe only the timestamps in this experiment. They do not establish long-term relationship stability or model generalization.

## Visualization references

- `plots/historical_vs_predicted.png`
- `plots/influence_over_time.png`
- `plots/network_2017-06-15_10-00.png`
- `plots/network_2017-06-20_10-00.png`
- `plots/network_2017-06-25_10-00.png`
- `plots/prediction_error_trend.png`
- `plots/relationship_stability.png`
- `plots/relationship_strength_heatmap.png`
- `plots/relationship_strength_over_time.png`
- `plots/selected_lag_distribution.png`

## Limitations

- Pearson correlation is not causation. Discovered edges are not verified physical roads.
- A pair that is absent at a timestamp is omitted. It is not stored or plotted as correlation zero.
- Failed timestamps are listed in run status and are not given invented traffic, influence, or correlation values.
- Per-hour prediction error in this folder is not the project's held-out RMSE, MAE, MAPE, or R².
- Descriptive MAE and RMSE in this report summarize only the exported junction-hours. They are not the held-out test-set metrics and do not establish model generalization.
- A handful of timestamps does not establish long-term relationship stability.

## Reproducibility

From the repository root, with the project virtual environment:

```powershell
$env:KERAS_BACKEND="torch"
.\.venv\Scripts\python.exe -m ml.simulation.cli batch --datetimes "2017-06-15T10:00" "2017-06-20T10:00" "2017-06-25T10:00"
```

That command creates a new `results/simulation_experiments/batch_YYYYMMDD_HHMMSS/` directory. It does not overwrite an existing experiment directory.
