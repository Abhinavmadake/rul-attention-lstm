# Attention-Based LSTM for Remaining Useful Life Prediction: A Reproduction Study

Deep Learning Lab mini project.

Reproduced paper: Z. Chen, M. Wu, R. Zhao, F. Guretno, R. Yan, X. Li, "Machine Remaining Useful Life Prediction via an Attention-Based Deep Learning Approach," IEEE Trans. Ind. Electron., vol. 68, no. 3, pp. 2521-2531, 2021. DOI 10.1109/TIE.2020.2972443.

## Abstract

This project reproduces an attention-based LSTM for Remaining Useful Life (RUL) prediction and tests, on NASA C-MAPSS, whether attention and handcrafted feature fusion improve on a plain LSTM. Six models were trained with five seeds on all four subsets, with a validation split by engine and no use of the test set for selection. At the paper's dropout of 0.5, fusion lowered RMSE on all four subsets, while attention gave no consistent gain. At dropout 0.2, the value in the authors' code, the plain LSTM caught up and the paper's ordering of models did not hold. Per-condition normalization, which the paper does not use, improved results more than any architecture change.

## 1. Problem

Remaining Useful Life (RUL) is the number of operating cycles a machine has left before it fails. If you can estimate it, you can schedule maintenance just before it is needed. Fixing too early wastes healthy parts. Fixing too late risks a failure in service, which for a jet engine is the expensive and dangerous case.

The task here is regression: from a recent stretch of sensor readings, output one number, the cycles left.

## 2. The dataset

C-MAPSS is NASA's simulated turbofan engine dataset. It is simulated, not from real engines. Each row is one engine at one cycle, with 26 columns: engine id, cycle, 3 operational settings, 21 sensors.

| Subset | Operating conditions | Fault modes | Difficulty |
|---|---|---|---|
| FD001 | 1 | 1 | Easiest |
| FD002 | 6 | 1 | Harder |
| FD003 | 1 | 2 | Moderate |
| FD004 | 6 | 2 | Hardest |

![Sensor trends](../results/figures/sensor_trends_FD001.png)

Training engines run until failure, so every cycle's RUL is known. Test engines stop at some point before failure, and `RUL_FD00x.txt` gives the true RUL at each engine's last recorded cycle.

The paper uses FD001, FD004 and PHM 2008. All four C-MAPSS subsets are run here. PHM 2008 is not currently downloadable from NASA, its evaluation link is unavailable, and its true test labels were never published, so it is not in this project.

## 3. Preprocessing

1. **Parsing.** Files are space separated with trailing spaces. A whitespace separator handles this, and a check confirms 26 columns.
2. **Labels.** RUL at a cycle is `last_cycle - current_cycle`, then capped.
3. **Train and validation split.** 20% of engines go to validation, split by engine and never by row. If windows from one engine were on both sides, the model could recognise that engine, and validation would look better than it should. The same split is used for every model and seed.
4. **Sensor removal.** Sensors 1, 5, 6, 10, 16, 18, 19 are removed, as in the paper. On FD001 a data check finds exactly these seven near-constant. On FD002 and FD004 only 16 and 19 are, because the others move with the operating condition. The paper's claim that all seven are always constant is therefore only true of the simple subsets. Its list is kept so that the inputs match.
5. **Operating settings are inputs.** The paper treats them as signals, giving 3 + 14 = 17 channels.
6. **Normalization.** Min-max scaling, fit on training engines only, then applied to validation and test. Fitting on test data would leak information about the test distribution.
7. **Windows.** Length 30, stride 1, built separately for each engine so that no window crosses from one engine to another. The label is the RUL at the window's last cycle. The counts match the paper exactly: 17 731 for FD001 and 54 028 for FD004.
8. **Test windows.** One per engine, its last 30 cycles. Six FD002 engines and eleven FD004 engines have fewer than 30 cycles, so they are left padded by repeating the first cycle. The authors stretch them with a spline instead. That difference is listed in the deviations.
9. **Target scaling.** The network learns RUL divided by the cap, so targets sit between 0 and 1. Predictions are multiplied back before computing metrics.

## 4. Why the RUL is capped

A brand-new engine and one that has run for 50 cycles look almost the same in the sensors, because no damage shows yet. An uncapped linear label asks the model to tell them apart, which the data cannot support, so it would mostly learn noise. Capping says: while healthy, the label is a constant, and it only starts to fall when degradation can be seen.

The value of the cap is a modelling choice, and it matters. The paper does not state it. The authors' code uses 130 for FD001 and 150 for FD004, and those are used here. For FD002 and FD003 there is no published value, so the common default of 125 is used.

A cap has a side effect. The model cannot predict much above the cap, so engines with a true RUL above it are always predicted too low. This is visible in the scatter plots, and it is why capped and uncapped test labels give different results.

## 5. Motivation for attention

An LSTM reads the 30 cycles in order and produces a hidden vector at each step. A standard regressor uses only the final vector. In principle that vector can carry the whole history. In practice the memory is limited and the earlier steps are compressed, so an early but useful pattern can fade.

That is the paper's argument. It is a hypothesis to test, not a fact, and the ablation below tests it.

## 6. Attention with tensor shapes

Take a batch of B windows. T = 30 time steps, F = 17 input channels, D = 50 hidden units.

| Step | Operation | Shape |
|---|---|---|
| Input | window X | (B, 30, 17) |
| LSTM | all hidden states H | (B, 30, 50) |
| Transpose | each hidden unit's series over time, the paper's h_i | (B, 50, 30) |
| Eq. (3) | scores s = W^T h_i + b, W is 30 by 30, shared by all units | (B, 50, 30) |
| Eq. (4) | softmax over the 30 time steps | (B, 50, 30) |
| Transpose back | attention A | (B, 30, 50) |
| Eq. (5) | O = H multiplied element by element with A | (B, 30, 50) |
| Flatten | | (B, 1500) |
| FC layers | 1500 to 50 to 10 | (B, 10) |

For each hidden unit, the 30 weights sum to 1, so a unit spreads one unit of attention across time. Different units can spread it differently, which is why the paper says it weighs both features and time steps. The weights depend on the input, so they change from engine to engine.

Two properties matter when interpreting this design:

- **It is a gate, not a pooling step.** Classic attention sums the weighted states into one vector. Here the weighted states stay separate and are flattened. The dense layer after it has its own weight for every position, so it can undo a weight or amplify it.
- **"Features" means hidden units, not sensors.** The attention map cannot tell you that sensor 11 mattered. It runs after the LSTM has mixed all the inputs.

Eq. (4) in the paper is ambiguous by itself, because its sum runs over the feature index. The authors' code makes clear that the softmax runs over time steps.

## 7. Feature fusion

For each window and each of the 17 channels, two numbers are computed from that window alone: the mean, which gives the level, and the slope of a straight-line fit, which gives the trend. That makes 34 values. They are z-scored with statistics from training windows.

These go through one dense layer of 10 units. The learned branch also ends in 10 units. The two are concatenated into 20 values, dropout is applied, and one linear layer gives the prediction. Everything is trained end to end.

The idea is that the slope gives the network a direct summary of trend, which the LSTM would otherwise have to discover by itself.

## 8. Evaluation metrics

With d = predicted - true:

- Early prediction, d < 0: exp(-d/13) - 1
- Late prediction, d >= 0: exp(d/10) - 1

Predicting too late means believing the engine has more life than it does, which can lead to failure in service. So late errors grow faster, because the divisor is smaller. For a 20-cycle error, late costs exp(2) - 1 = 6.39 and early costs exp(20/13) - 1 = 3.66.

Because the score is exponential and summed, one bad engine can dominate it. It also grows with the number of engines, so FD004 and FD001 scores are not comparable. RMSE treats early and late the same. Reporting both tells you more than either alone.

## 9. Results

Everything below is the mean ± standard deviation over five seeds on the official test sets. *Official labels* are the values in `RUL_FD00x.txt`. *Capped labels* clip those values to the training cap, as the authors' code does. Tables are generated from saved run files.

**Official labels**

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

**Capped labels**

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

**Paired change against a baseline, same seed, official labels. Negative is better.**

<!-- table:deltas_official -->
| subset   | comparison                                 | meaning                                    | RMSE change   | seeds better (RMSE)   | Score change       | seeds better (Score)   |
|:---------|:-------------------------------------------|:-------------------------------------------|:--------------|:----------------------|:-------------------|:-----------------------|
| FD001    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -0.17 ± 0.63  | 3/5                   | 6.8 ± 26.4         | 2/5                    |
| FD001    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | 0.72 ± 1.14   | 1/5                   | 67.1 ± 62.5        | 1/5                    |
| FD001    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -0.89 ± 0.98  | 4/5                   | -60.3 ± 84.6       | 4/5                    |
| FD001    | lstm_fusion minus lstm_last                | fusion alone                               | -0.85 ± 0.57  | 4/5                   | -13.7 ± 23.5       | 4/5                    |
| FD001    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -0.42 ± 0.87  | 3/5                   | -7.6 ± 61.2        | 2/5                    |
| FD001    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -0.59 ± 0.67  | 3/5                   | -0.8 ± 42.4        | 3/5                    |
| FD002    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | 4.28 ± 10.67  | 3/5                   | 18305.9 ± 50938.9  | 2/5                    |
| FD002    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | -0.21 ± 1.00  | 3/5                   | 2130.4 ± 11847.0   | 3/5                    |
| FD002    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | 4.48 ± 10.22  | 2/5                   | 16175.5 ± 47869.9  | 2/5                    |
| FD002    | lstm_fusion minus lstm_last                | fusion alone                               | -1.65 ± 1.20  | 5/5                   | -9860.6 ± 13953.1  | 3/5                    |
| FD002    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -5.53 ± 9.83  | 5/5                   | -23151.2 ± 49405.1 | 2/5                    |
| FD002    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.26 ± 1.09  | 4/5                   | -4845.3 ± 10336.0  | 3/5                    |
| FD003    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -0.08 ± 1.56  | 3/5                   | 22.1 ± 114.0       | 2/5                    |
| FD003    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | 0.87 ± 1.32   | 1/5                   | 20.1 ± 85.8        | 3/5                    |
| FD003    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -0.95 ± 2.31  | 3/5                   | 2.0 ± 127.7        | 2/5                    |
| FD003    | lstm_fusion minus lstm_last                | fusion alone                               | -1.19 ± 1.13  | 4/5                   | -26.9 ± 49.4       | 4/5                    |
| FD003    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -1.34 ± 1.39  | 4/5                   | -65.1 ± 109.0      | 3/5                    |
| FD003    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.42 ± 0.82  | 5/5                   | -42.9 ± 63.4       | 3/5                    |
| FD004    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -1.12 ± 0.78  | 5/5                   | -1644.9 ± 1783.2   | 5/5                    |
| FD004    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | -0.56 ± 1.39  | 3/5                   | 427.5 ± 827.3      | 1/5                    |
| FD004    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -0.56 ± 2.09  | 2/5                   | -2072.4 ± 2024.5   | 5/5                    |
| FD004    | lstm_fusion minus lstm_last                | fusion alone                               | -1.35 ± 0.70  | 5/5                   | -446.2 ± 1059.5    | 3/5                    |
| FD004    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -0.64 ± 1.76  | 3/5                   | 620.0 ± 2487.8     | 2/5                    |
| FD004    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.75 ± 1.26  | 5/5                   | -1024.9 ± 1091.2   | 5/5                    |
<!-- /table -->

**Does handcrafted feature fusion help? Probably yes for RMSE at the paper's dropout.** `lstm_fusion` beats `lstm_last` on RMSE on all four subsets: by 0.85, 1.65, 1.19 and 1.35, on 4/5, 5/5, 4/5 and 5/5 seeds. It adds only 360 parameters. The score improves on average too, but less reliably, on 4/5, 3/5, 4/5 and 3/5 seeds.

**Does attention help? Not consistently.** The fair test is `lstm_attention` against `lstm_flatten`, which have nearly the same parameter count. On official labels the RMSE change is -0.89 on FD001 (4/5 seeds), +4.48 on FD002 (2/5), -0.95 on FD003 (3/5) and -0.56 on FD004 (2/5). The FD002 figure is dominated by one collapsed run, described below. Against `lstm_last`, attention gives a clear gain only on FD004, at -1.12 RMSE on 5/5 seeds. Its FD001 and FD003 changes of -0.17 and -0.08 are far smaller than the seed noise.

**Does the full model beat a plain LSTM? Yes on average at dropout 0.5, by 0.59 to 1.75 RMSE on all subsets.** It wins on 3/5, 4/5, 5/5 and 5/5 seeds. It is not always the best model: `lstm_fusion` has lower RMSE on FD001 and FD002, with about one fifth of the parameters.

**That conclusion depends on dropout.** This is the most important caveat. The paper says 0.5 and the authors' code uses 0.2, so both were run. At 0.2 the plain LSTM improves the most: from 15.87 to 14.94 on FD001 and from 30.07 to 27.63 on FD004. The gap to the full model disappears. On FD001 at 0.2 the order is `lstm_fusion` 14.71, `lstm_last` 14.94, `lstm_attention_fusion` 15.12, `lstm_attention` 15.39. On FD004 it is `lstm_attention` 27.02, `lstm_last` 27.63, `lstm_fusion` 27.80, `lstm_attention_fusion` 27.84. So much of the benefit seen at 0.5 may be the extra branch compensating for heavy dropout on a small network, and the paper's ordering does not survive at the dropout its own code uses.

**A preprocessing choice mattered more than any model change.** Normalizing per operating condition, a common practice that the paper does not use, took the full model on FD004 from 28.32 to 25.01 RMSE and from 7422.0 to 4154.4 score. On FD002 it went from 30.19 to 27.32. That RMSE gain of 3.31 on FD004 is larger than any architecture gain here.

**Comparison with the paper.** The paper reports FD001 and FD004. FD002 and FD003 values come from the authors' code README.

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

Likely reasons for the gaps, in estimated order of importance. Only the second and third were tested directly.

1. **Label type is unclear.** The published code clips test labels, but Fig. 12 shows unclipped ones. The evidence is mixed. Capped labels fit better on FD001 (gap -0.10 for the proposed model) and FD003 (-0.29). On FD002, capped labels with cap 150 give 22.17, near the authors' 21.37, and a score of 2740.8 against 3077. FD004 points the other way: official labels are about 1 RMSE from the paper for all four models, while capped labels are about 3 RMSE away. The FD004 paper score of 5649.14 sits between the capped 4600.1 and official 7422.0 here. The label type used in the paper cannot be determined.
2. **Dropout.** At the code's 0.2, FD004 official RMSE moves to 27.84 for the full model and 27.02 for `lstm_attention`, against the paper's 27.08 and 28.04. See the sensitivity table.
3. **RUL cap.** No cap is published for FD002 or FD003. With the default 125, FD002 is far from the authors' figure on both label types, and 79.6% of its squared error comes from the 22.0% of engines above the cap. Cap 150 lowers official RMSE from 30.19 to 27.87, so the cap explains part of the gap but not all of it.
4. **Less training data.** This work trains on 80% of engines, with early stopping. The authors use all of them for a fixed number of epochs.
5. **Fewer repeats and a different framework.** Five seeds rather than ten, PyTorch rather than Keras 2.2.2, and left padding rather than spline resampling.

The FD001 and FD004 results here are close to the paper in size. At dropout 0.5 the order of the four models matches the paper exactly on FD004, and the top two swap on FD001. At dropout 0.2 that order no longer holds on either subset.

**Differences between the paper and the authors' code**

| Item | Paper | Authors' code |
|---|---|---|
| Dropout | 0.5 (Sec. III-C2) | 0.2 |
| RUL cap | Not stated | 130 for FD001, 150 for FD004 |
| Test labels | Fig. 12 plots values above the code's caps | Clipped to the cap |
| Model selection | Cross validation on training data (Sec. IV-D) | No validation split, test metrics printed each epoch, last epoch reported |

The paper also says the seven removed sensors are always constant (Sec. IV-A). On FD002 and FD004 only sensors 16 and 19 have two or fewer distinct values in the training engines.

**Sensitivity runs.** These are labelled side experiments. None of them replaces a main result, and none was used to choose anything.

<!-- table:sensitivity -->
| variant      | description                                                                                                          | subset   | model                 |   cap | RMSE official   | Score official   | RMSE capped   | Score capped    | main RMSE official   | main RMSE capped   |
|:-------------|:---------------------------------------------------------------------------------------------------------------------|:---------|:----------------------|------:|:----------------|:-----------------|:--------------|:----------------|:---------------------|:-------------------|
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD001    | lstm_attention        |   130 | 15.39 ± 0.31    | 393.5 ± 48.4     | 14.55 ± 0.26  | 364.4 ± 52.5    | 15.70 ± 0.29         | 14.81 ± 0.35       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD001    | lstm_attention_fusion |   130 | 15.12 ± 0.65    | 391.1 ± 53.3     | 14.41 ± 0.71  | 366.9 ± 54.4    | 15.28 ± 0.62         | 14.44 ± 0.64       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD001    | lstm_fusion           |   130 | 14.71 ± 0.34    | 361.6 ± 15.8     | 13.88 ± 0.30  | 323.6 ± 11.0    | 15.02 ± 0.29         | 14.14 ± 0.32       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD001    | lstm_last             |   130 | 14.94 ± 0.38    | 353.2 ± 24.5     | 14.06 ± 0.38  | 321.5 ± 22.3    | 15.87 ± 0.61         | 14.97 ± 0.62       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD004    | lstm_attention        |   150 | 27.02 ± 0.78    | 7674.9 ± 1712.0  | 22.73 ± 0.87  | 4554.5 ± 1137.6 | 28.96 ± 1.16         | 24.41 ± 1.16       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD004    | lstm_attention_fusion |   150 | 27.84 ± 0.81    | 7295.9 ± 835.8   | 23.71 ± 0.77  | 4710.4 ± 476.8  | 28.32 ± 1.27         | 24.02 ± 1.17       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD004    | lstm_fusion           |   150 | 27.80 ± 0.62    | 9121.0 ± 1239.3  | 23.54 ± 0.61  | 5038.0 ± 945.2  | 28.73 ± 0.40         | 24.32 ± 0.39       |
| dropout02    | Dropout 0.2, the value in the authors' code, instead of the paper's 0.5                                              | FD004    | lstm_last             |   150 | 27.63 ± 0.79    | 8124.0 ± 1587.2  | 23.28 ± 0.98  | 5293.0 ± 1514.2 | 30.07 ± 0.71         | 25.57 ± 0.77       |
| cap125       | RUL cap 125, a common default, instead of the authors' 130 and 150                                                   | FD001    | lstm_attention_fusion |   125 | 14.98 ± 0.34    | 336.2 ± 21.4     | 13.59 ± 0.40  | 291.8 ± 22.6    | 15.28 ± 0.62         | 14.44 ± 0.64       |
| cap125       | RUL cap 125, a common default, instead of the authors' 130 and 150                                                   | FD001    | lstm_last             |   125 | 15.62 ± 0.45    | 354.5 ± 17.7     | 14.12 ± 0.46  | 309.5 ± 18.9    | 15.87 ± 0.61         | 14.97 ± 0.62       |
| cap125       | RUL cap 125, a common default, instead of the authors' 130 and 150                                                   | FD004    | lstm_attention_fusion |   125 | 30.88 ± 0.58    | 9091.8 ± 825.0   | 18.47 ± 0.66  | 1581.4 ± 113.2  | 28.32 ± 1.27         | 24.02 ± 1.17       |
| cap125       | RUL cap 125, a common default, instead of the authors' 130 and 150                                                   | FD004    | lstm_last             |   125 | 32.32 ± 0.83    | 9977.9 ± 2069.0  | 20.28 ± 0.75  | 2093.1 ± 418.4  | 30.07 ± 0.71         | 25.57 ± 0.77       |
| percondition | Min-max per operating condition, a common practice, instead of global min-max                                        | FD002    | lstm_attention_fusion |   125 | 27.32 ± 0.42    | 8499.3 ± 371.1   | 14.28 ± 0.33  | 840.5 ± 39.4    | 30.19 ± 0.46         | 17.17 ± 0.35       |
| percondition | Min-max per operating condition, a common practice, instead of global min-max                                        | FD002    | lstm_last             |   125 | 28.47 ± 0.93    | 9885.3 ± 1277.7  | 15.50 ± 1.05  | 1003.5 ± 205.7  | 31.44 ± 0.71         | 18.39 ± 0.78       |
| percondition | Min-max per operating condition, a common practice, instead of global min-max                                        | FD004    | lstm_attention_fusion |   150 | 25.01 ± 0.33    | 4154.4 ± 340.2   | 20.63 ± 0.25  | 2607.5 ± 250.7  | 28.32 ± 1.27         | 24.02 ± 1.17       |
| percondition | Min-max per operating condition, a common practice, instead of global min-max                                        | FD004    | lstm_last             |   150 | 27.56 ± 0.95    | 5176.2 ± 366.6   | 23.17 ± 1.33  | 3114.4 ± 483.3  | 30.07 ± 0.71         | 25.57 ± 0.77       |
| capalt       | RUL cap 150 on FD002 and 130 on FD003, borrowed from the authors' FD004 and FD001 values, instead of the default 125 | FD002    | lstm_attention_fusion |   150 | 27.87 ± 0.59    | 14642.8 ± 3870.7 | 22.17 ± 0.54  | 2740.8 ± 177.7  | 30.19 ± 0.46         | 17.17 ± 0.35       |
| capalt       | RUL cap 150 on FD002 and 130 on FD003, borrowed from the authors' FD004 and FD001 values, instead of the default 125 | FD002    | lstm_last             |   150 | 29.59 ± 0.63    | 20897.3 ± 7151.2 | 23.73 ± 0.68  | 3181.0 ± 422.0  | 31.44 ± 0.71         | 18.39 ± 0.78       |
| capalt       | RUL cap 150 on FD002 and 130 on FD003, borrowed from the authors' FD004 and FD001 values, instead of the default 125 | FD003    | lstm_attention_fusion |   130 | 15.09 ± 0.77    | 459.3 ± 68.0     | 14.15 ± 0.76  | 435.0 ± 67.6    | 14.76 ± 0.62         | 12.95 ± 0.63       |
| capalt       | RUL cap 150 on FD002 and 130 on FD003, borrowed from the authors' FD004 and FD001 values, instead of the default 125 | FD003    | lstm_last             |   130 | 16.35 ± 1.12    | 493.3 ± 147.0    | 15.25 ± 1.22  | 459.8 ± 148.7   | 16.18 ± 1.03         | 14.20 ± 1.11       |
<!-- /table -->

The `cap125` rows show why capped-label numbers cannot be compared across different caps. On FD004, cap 125 makes the capped RMSE look much better (18.47 against 24.02) while the official RMSE gets worse (30.88 against 28.32). The easier target hides a worse model of long-lived engines.

**Share of error from engines above the cap**

<!-- table:cap_share -->
| subset   |   cap |   highest true RUL | engines above cap   | share of squared error from those engines   |
|:---------|------:|-------------------:|:--------------------|:--------------------------------------------|
| FD001    |   130 |                145 | 8.0%                | 23.7%                                       |
| FD002    |   125 |                194 | 22.0%               | 79.6%                                       |
| FD003    |   125 |                145 | 15.0%               | 32.1%                                       |
| FD004    |   150 |                195 | 16.9%               | 45.9%                                       |
<!-- /table -->

**One collapsed run.** Across the 120 main runs, one failed to train:

<!-- table:collapsed -->
| subset   | model          |   seed |   prediction std |   val RMSE |   test RMSE official | all seeds RMSE official   | other seeds RMSE official   | other seeds Score official   | other seeds RMSE capped   |
|:---------|:---------------|-------:|-----------------:|-----------:|---------------------:|:--------------------------|:----------------------------|:-----------------------------|:--------------------------|
| FD002    | lstm_attention |     42 |                0 |      41.76 |                53.79 | 35.72 ± 10.11             | 31.20 ± 0.51                | 26772.1 ± 6300.1             | 17.93 ± 0.84              |
<!-- /table -->

It predicts the same RUL for every engine. A likely cause is dead ReLU units under heavy dropout, though this was not confirmed. Its validation RMSE of 41.76 reveals it without touching the test set. It stays in every table, which is why that cell has such a large standard deviation. Treat `lstm_attention` on FD002 with this in mind.

![FD004 predicted against true RUL](../results/figures/scatter_FD004.png)

![FD001 predictions over engine life](../results/figures/full_life_FD001.png)

**Predictions and errors.** Scatter plots show predictions flattening near the cap. Between 50.7% and 62.0% of the full model's predictions are late, depending on the subset, so it does not lean safely towards early predictions.

![FD004 attention map](../results/figures/attention_FD004.png)

**Attention maps.** On FD001 the mean weight is 0.0473 on the newest five steps and 0.0358 on the oldest five. On FD004 it is 0.0648 and 0.0345. The newest ten steps hold 37.9% to 45.4% of the weight, against 33.3% if it were uniform. That agrees with Fig. 9 of the paper. It suggests the model favours recent cycles, but does not prove they cause the prediction, because the dense layer after attention can rescale any position, and because attention did not reliably improve accuracy. The columns are hidden units, so this says nothing about particular sensors.

## 10. Limitations

- **Five seeds, one split.** Standard deviations reflect initialization and batch order, not the choice of validation engines. Many differences are smaller than the seed noise, and seed counts are reported rather than significance tests.
- **Simulated data.** C-MAPSS is simulated, so nothing here shows performance on real engines.
- **The paper's model was not tuned for this setup.** Dropout 0.5 follows the paper's text. It may suit `lstm_last` badly, as the dropout sensitivity suggests.
- **Capacity is not matched** between `lstm_last` and the attention models. `lstm_flatten` is the control for that.
- **Mixed hardware.** FD004 main runs used a Colab T4 and the other subsets used a Mac CPU. The Colab session disconnected, so FD004 sensitivity runs finished on the Mac, and that `dropout02` group spans both.
- **Partial sensitivity coverage.** Dropout 0.2 was run on FD001 and FD004 only, and the other sensitivities on two models only.
- **PHM 2008 is missing,** so Table VI was not reproduced.
- **Cap dependence.** Engines above the cap are always predicted too low, and on FD002 they produce most of the squared error.
- **Attention is not an explanation.** See the discussion of attention maps above.

## 11. Conclusion

Handcrafted feature fusion lowered RMSE on all four subsets at the paper's dropout, for very few extra parameters. Attention did not give a consistent gain, and it was not reliably better than a model of the same size without attention. The advantage of the full model over a plain LSTM depended on dropout. Per-condition normalization had the largest effect of anything tested.

Deviations from the paper and every assumption are listed in `assumptions.md`.

## References

1. Z. Chen et al., "Machine Remaining Useful Life Prediction via an Attention-Based Deep Learning Approach," IEEE Trans. Ind. Electron., vol. 68, no. 3, pp. 2521-2531, 2021.
2. A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation," Proc. Int. Conf. Prognostics and Health Management, 2008.
3. Authors' code: github.com/ZhenghuaNTU/RUL-prediction-using-attention-based-deep-learning-approach
4. NASA Prognostics Center of Excellence Data Set Repository, Turbofan Engine Degradation Simulation Data Set.
