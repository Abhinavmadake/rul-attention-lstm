# Attention-based LSTM for Remaining Useful Life

A reproduction and evaluation of:

Z. Chen, M. Wu, R. Zhao, F. Guretno, R. Yan, X. Li, "Machine Remaining Useful Life Prediction via an Attention-Based Deep Learning Approach," IEEE Trans. Ind. Electron., vol. 68, no. 3, pp. 2521-2531, 2021. DOI 10.1109/TIE.2020.2972443.

The question: do attention and handcrafted feature fusion improve RUL prediction over a plain LSTM, in a fair comparison?

## Main findings

- **Fusion:** lowers RMSE on all four subsets at the paper's dropout of 0.5, for 360 extra parameters.
- **Attention:** no consistent gain. It clearly beat the plain LSTM only on FD004, and was not reliably better than a same-size model without attention.
- **Dropout changes the story:** at 0.2, the value in the authors' code, the plain LSTM catches up and the paper's ordering of models does not hold.
- **Per-condition normalization** helped more than any architecture change: FD004 RMSE fell from 28.32 to 25.01 for the full model.
- **Closeness to the paper:** results are similar in size on FD001 and FD004. Which test labels the paper used could not be determined.

The full write-up is in `docs/report.md`, and the slides are in `presentation/`.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The device is selected automatically: CUDA, then Apple MPS, then CPU. For this small model CPU was faster than MPS on an Apple M2, so pass `--set train.device=cpu` on a Mac.

## Data

```bash
python -m src.download
```

This downloads C-MAPSS into `data/raw/cmapss/` from NASA's dataset bucket, linked from the NASA Prognostics Center of Excellence data repository:

`https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip`

Raw data is gitignored. PHM 2008, the paper's other dataset, is not currently downloadable from NASA, its evaluation link is unavailable, and its test labels were never published, so it is not included.

## Reproduction

Train and evaluate one model on one subset, with all five seeds:

```bash
python -m src.train --subset FD001 --model lstm_attention_fusion
```

Models: `lstm_last`, `lstm_flatten`, `lstm_attention`, `lstm_fusion`, `lstm_attention_fusion`, `cnn_lstm`. Each run saves its config, per-epoch log, best checkpoint, predictions and metrics in `results/runs/<tag>/<subset>/<model>/seed<seed>/`.

Everything else:

```bash
pytest tests                       # unit tests
python -m src.train --overfit-check  # each model must overfit a tiny batch
python -m src.sweep --tag main     # all subsets, models and seeds, in parallel
python -m src.report               # all tables, written to results/metrics/ and into the docs
python -m src.plots                # all figures, written to results/figures/
```

Sensitivity runs:

```bash
python -m src.sweep --subsets FD001 FD004 --models lstm_last lstm_attention lstm_fusion lstm_attention_fusion --tag dropout02 --set train.device=cpu model.dropout=0.2
python -m src.sweep --subsets FD001 --models lstm_last lstm_attention_fusion --tag cap125 --set train.device=cpu data.rul_cap.FD001=125
python -m src.sweep --subsets FD004 --models lstm_last lstm_attention_fusion --tag cap125 --set train.device=cpu data.rul_cap.FD004=125
python -m src.sweep --subsets FD002 FD004 --models lstm_last lstm_attention_fusion --tag percondition --set train.device=cpu data.normalization=per_condition_minmax
python -m src.sweep --subsets FD002 --models lstm_last lstm_attention_fusion --tag capalt --set train.device=cpu data.rul_cap.FD002=150
python -m src.sweep --subsets FD003 --models lstm_last lstm_attention_fusion --tag capalt --set train.device=cpu data.rul_cap.FD003=130
```

`notebooks/demo.ipynb` shows the whole story from saved results and checkpoints, with no retraining. It needs the raw data for the checkpoint check.

## Results

Mean ± standard deviation over seeds 42 to 46, on the official test sets. Generated from saved files by `python -m src.report`.

### Official labels (`RUL_FD00x.txt` as given)

<!-- table:results_official -->
| model                 | FD001 RMSE   | FD001 Score   | FD001 MAE    | FD002 RMSE    | FD002 Score       | FD002 MAE     | FD003 RMSE   | FD003 Score   | FD003 MAE    | FD004 RMSE   | FD004 Score     | FD004 MAE    |
|:----------------------|:-------------|:--------------|:-------------|:--------------|:------------------|:--------------|:-------------|:--------------|:-------------|:-------------|:----------------|:-------------|
| lstm_last             | 15.87 ± 0.61 | 371.9 ± 21.8  | 13.09 ± 0.65 | 31.44 ± 0.71  | 27867.6 ± 11311.0 | 22.72 ± 0.74  | 16.18 ± 1.03 | 424.6 ± 56.5  | 13.28 ± 1.22 | 30.07 ± 0.71 | 8446.9 ± 1128.8 | 24.72 ± 0.80 |
| lstm_flatten          | 16.59 ± 0.78 | 438.9 ± 45.2  | 13.58 ± 0.74 | 31.24 ± 0.93  | 29998.1 ± 15384.8 | 22.61 ± 1.20  | 17.05 ± 1.67 | 444.7 ± 89.0  | 14.33 ± 1.69 | 29.52 ± 1.32 | 8874.4 ± 1160.4 | 23.69 ± 1.66 |
| lstm_attention        | 15.70 ± 0.29 | 378.7 ± 40.7  | 12.78 ± 0.56 | 35.72 ± 10.11 | 46173.5 ± 43724.6 | 26.94 ± 10.30 | 16.10 ± 1.06 | 446.7 ± 82.3  | 13.04 ± 1.33 | 28.96 ± 1.16 | 6802.0 ± 1077.4 | 23.53 ± 0.97 |
| lstm_fusion           | 15.02 ± 0.29 | 358.2 ± 18.4  | 11.83 ± 0.35 | 29.80 ± 0.77  | 18007.0 ± 6439.3  | 20.35 ± 0.62  | 15.00 ± 0.34 | 397.7 ± 44.5  | 11.64 ± 0.41 | 28.73 ± 0.40 | 8000.7 ± 910.1  | 22.82 ± 0.31 |
| lstm_attention_fusion | 15.28 ± 0.62 | 371.1 ± 37.5  | 11.88 ± 0.81 | 30.19 ± 0.46  | 23022.3 ± 8120.8  | 21.05 ± 0.60  | 14.76 ± 0.62 | 381.6 ± 46.4  | 11.49 ± 0.71 | 28.32 ± 1.27 | 7422.0 ± 1569.2 | 22.94 ± 1.39 |
| cnn_lstm              | 15.58 ± 0.76 | 357.2 ± 34.2  | 12.84 ± 0.87 | 31.33 ± 0.68  | 25187.0 ± 8181.7  | 22.61 ± 0.39  | 16.62 ± 0.78 | 678.1 ± 158.8 | 13.32 ± 0.89 | 30.10 ± 0.63 | 8023.9 ± 738.7  | 24.89 ± 0.67 |
<!-- /table -->

### Capped labels (clipped to the training cap, as in the authors' code)

<!-- table:results_capped -->
| model                 | FD001 RMSE   | FD001 Score   | FD001 MAE    | FD002 RMSE    | FD002 Score       | FD002 MAE     | FD003 RMSE   | FD003 Score   | FD003 MAE    | FD004 RMSE   | FD004 Score    | FD004 MAE    |
|:----------------------|:-------------|:--------------|:-------------|:--------------|:------------------|:--------------|:-------------|:--------------|:-------------|:-------------|:---------------|:-------------|
| lstm_last             | 14.97 ± 0.62 | 340.8 ± 21.1  | 12.49 ± 0.65 | 18.39 ± 0.78  | 1455.5 ± 224.7    | 15.23 ± 0.74  | 14.20 ± 1.11 | 366.1 ± 54.3  | 11.72 ± 1.22 | 25.57 ± 0.77 | 5140.6 ± 804.1 | 21.43 ± 0.80 |
| lstm_flatten          | 15.68 ± 0.81 | 399.2 ± 52.5  | 12.98 ± 0.74 | 18.11 ± 1.13  | 1438.5 ± 277.6    | 15.12 ± 1.20  | 15.21 ± 1.67 | 385.6 ± 80.1  | 12.77 ± 1.69 | 24.72 ± 1.52 | 4710.3 ± 725.1 | 20.41 ± 1.66 |
| lstm_attention        | 14.81 ± 0.35 | 349.0 ± 44.1  | 12.18 ± 0.56 | 23.04 ± 11.43 | 13360.0 ± 26812.4 | 19.44 ± 10.30 | 14.20 ± 1.17 | 391.9 ± 80.1  | 11.48 ± 1.33 | 24.41 ± 1.16 | 4193.1 ± 659.9 | 20.25 ± 0.97 |
| lstm_fusion           | 14.14 ± 0.32 | 320.9 ± 20.4  | 11.23 ± 0.35 | 16.44 ± 0.67  | 1122.5 ± 93.6     | 12.90 ± 0.65  | 13.18 ± 0.47 | 350.7 ± 48.2  | 10.11 ± 0.42 | 24.32 ± 0.39 | 5003.6 ± 713.8 | 19.54 ± 0.31 |
| lstm_attention_fusion | 14.44 ± 0.64 | 336.5 ± 42.1  | 11.28 ± 0.82 | 17.17 ± 0.35  | 1267.9 ± 151.5    | 13.62 ± 0.60  | 12.95 ± 0.63 | 335.7 ± 46.1  | 9.97 ± 0.69  | 24.02 ± 1.17 | 4600.1 ± 864.7 | 19.66 ± 1.39 |
| cnn_lstm              | 14.64 ± 0.82 | 325.9 ± 35.0  | 12.24 ± 0.87 | 18.41 ± 0.30  | 1525.1 ± 97.8     | 15.11 ± 0.39  | 14.65 ± 0.85 | 615.6 ± 165.0 | 11.76 ± 0.89 | 25.73 ± 0.58 | 5369.5 ± 809.0 | 21.60 ± 0.67 |
<!-- /table -->

### Ablation, official labels

<!-- table:ablation_official -->
| model                 | FD001 RMSE   | FD001 Score   | FD001 MAE    | FD002 RMSE    | FD002 Score       | FD002 MAE     | FD003 RMSE   | FD003 Score   | FD003 MAE    | FD004 RMSE   | FD004 Score     | FD004 MAE    |
|:----------------------|:-------------|:--------------|:-------------|:--------------|:------------------|:--------------|:-------------|:--------------|:-------------|:-------------|:----------------|:-------------|
| lstm_last             | 15.87 ± 0.61 | 371.9 ± 21.8  | 13.09 ± 0.65 | 31.44 ± 0.71  | 27867.6 ± 11311.0 | 22.72 ± 0.74  | 16.18 ± 1.03 | 424.6 ± 56.5  | 13.28 ± 1.22 | 30.07 ± 0.71 | 8446.9 ± 1128.8 | 24.72 ± 0.80 |
| lstm_attention        | 15.70 ± 0.29 | 378.7 ± 40.7  | 12.78 ± 0.56 | 35.72 ± 10.11 | 46173.5 ± 43724.6 | 26.94 ± 10.30 | 16.10 ± 1.06 | 446.7 ± 82.3  | 13.04 ± 1.33 | 28.96 ± 1.16 | 6802.0 ± 1077.4 | 23.53 ± 0.97 |
| lstm_attention_fusion | 15.28 ± 0.62 | 371.1 ± 37.5  | 11.88 ± 0.81 | 30.19 ± 0.46  | 23022.3 ± 8120.8  | 21.05 ± 0.60  | 14.76 ± 0.62 | 381.6 ± 46.4  | 11.49 ± 0.71 | 28.32 ± 1.27 | 7422.0 ± 1569.2 | 22.94 ± 1.39 |
<!-- /table -->

Paired changes per seed are in `results/metrics/ablation_deltas_official_labels.md`, and the capped versions are alongside.

### Results against the paper

<!-- table:paper -->
| subset   | model                 |   paper RMSE | this work RMSE, capped labels   |   gap (capped) | this work RMSE, official labels   |   gap (official) |   paper Score | this work Score, capped labels   | this work Score, official labels   | source                                         |
|:---------|:----------------------|-------------:|:--------------------------------|---------------:|:----------------------------------|-----------------:|--------------:|:---------------------------------|:-----------------------------------|:-----------------------------------------------|
| FD001    | lstm_last             |        15.43 | 14.97 ± 0.62                    |          -0.46 | 15.87 ± 0.61                      |             0.44 |        410.6  | 340.8 ± 21.1                     | 371.9 ± 21.8                       | Table IV, Ori-LSTM                             |
| FD001    | lstm_attention        |        15.27 | 14.81 ± 0.35                    |          -0.46 | 15.70 ± 0.29                      |             0.43 |        362.92 | 349.0 ± 44.1                     | 378.7 ± 40.7                       | Table IV, LSTM-Attention                       |
| FD001    | lstm_fusion           |        14.81 | 14.14 ± 0.32                    |          -0.67 | 15.02 ± 0.29                      |             0.21 |        360.72 | 320.9 ± 20.4                     | 358.2 ± 18.4                       | Table IV, LSTM+HF                              |
| FD001    | lstm_attention_fusion |        14.54 | 14.44 ± 0.64                    |          -0.1  | 15.28 ± 0.62                      |             0.74 |        322.44 | 336.5 ± 42.1                     | 371.1 ± 37.5                       | Table IV, Proposed (Table V prints RMSE 14.53) |
| FD002    | lstm_attention_fusion |        21.37 | 17.17 ± 0.35                    |          -4.2  | 30.19 ± 0.46                      |             8.82 |       3077    | 1267.9 ± 151.5                   | 23022.3 ± 8120.8                   | Authors' code README, not in the paper         |
| FD003    | lstm_attention_fusion |        13.24 | 12.95 ± 0.63                    |          -0.29 | 14.76 ± 0.62                      |             1.52 |        367    | 335.7 ± 46.1                     | 381.6 ± 46.4                       | Authors' code README, not in the paper         |
| FD004    | lstm_last             |        29.12 | 25.57 ± 0.77                    |          -3.55 | 30.07 ± 0.71                      |             0.95 |      12551.4  | 5140.6 ± 804.1                   | 8446.9 ± 1128.8                    | Table IV, Ori-LSTM                             |
| FD004    | lstm_attention        |        28.04 | 24.41 ± 1.16                    |          -3.63 | 28.96 ± 1.16                      |             0.92 |       7850.4  | 4193.1 ± 659.9                   | 6802.0 ± 1077.4                    | Table IV, LSTM-Attention                       |
| FD004    | lstm_fusion           |        27.66 | 24.32 ± 0.39                    |          -3.34 | 28.73 ± 0.40                      |             1.07 |       7812.37 | 5003.6 ± 713.8                   | 8000.7 ± 910.1                     | Table IV, LSTM+HF                              |
| FD004    | lstm_attention_fusion |        27.08 | 24.02 ± 1.17                    |          -3.06 | 28.32 ± 1.27                      |             1.24 |       5649.14 | 4600.1 ± 864.7                   | 7422.0 ± 1569.2                    | Table IV, Proposed                             |
<!-- /table -->

The reasons for the gaps are discussed in `docs/report.md`, section 9.

### Parameter counts

<!-- table:parameters -->
| model                 |   parameters |   FD001 seeds |   FD002 seeds |   FD003 seeds |   FD004 seeds |
|:----------------------|-------------:|--------------:|--------------:|--------------:|--------------:|
| lstm_last             |        16871 |             5 |             5 |             5 |             5 |
| lstm_flatten          |        89371 |             5 |             5 |             5 |             5 |
| lstm_attention        |        90301 |             5 |             5 |             5 |             5 |
| lstm_fusion           |        17231 |             5 |             5 |             5 |             5 |
| lstm_attention_fusion |        90661 |             5 |             5 |             5 |             5 |
| cnn_lstm              |        21535 |             5 |             5 |             5 |             5 |
<!-- /table -->

One `lstm_attention` run on FD002 (seed 42) collapsed to a constant prediction. It is kept in all tables and detailed in `results/metrics/collapsed_runs.md`.

## Deviations from the paper

Full list in `docs/assumptions.md`. The main ones:

- Trained on 80% of engines with early stopping, rather than 100% for a fixed number of epochs.
- Five seeds rather than ten.
- Primary metrics use official test labels. The authors' code clips them, so both are reported.
- Dropout 0.5 follows the paper's text. The authors' code uses 0.2, which is reported as a sensitivity.
- RUL caps of 130 and 150 and the batch size of 100 come from the authors' code, because the paper gives no values.
- Short test engines are left padded rather than spline resampled.
- PHM 2008 was not evaluated.
- `lstm_flatten` and `lstm_fusion` were added, to control for capacity and to match the paper's LSTM+HF row.
- FD004 main runs used a Colab T4 and the other subsets used a Mac CPU. See `docs/assumptions.md`.

## Layout

```
configs/    default.yaml, paper_results.yaml, sensitivity.yaml
data/       raw data, gitignored
docs/       report.md, assumptions.md
notebooks/  demo.ipynb
presentation/  slides as PPTX, PDF and HTML
results/    metrics/, figures/, runs/
src/        data, features, models, train, evaluate, plots, report, sweep, download
tests/      test_pipeline.py
```
