| subset   | comparison                                 | meaning                                    | RMSE change   | seeds better (RMSE)   | Score change       | seeds better (Score)   |
|:---------|:-------------------------------------------|:-------------------------------------------|:--------------|:----------------------|:-------------------|:-----------------------|
| FD001    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -0.16 ± 0.63  | 4/5                   | 8.2 ± 30.3         | 2/5                    |
| FD001    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | 0.71 ± 1.19   | 1/5                   | 58.4 ± 69.1        | 1/5                    |
| FD001    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -0.87 ± 1.10  | 4/5                   | -50.2 ± 94.7       | 4/5                    |
| FD001    | lstm_fusion minus lstm_last                | fusion alone                               | -0.83 ± 0.61  | 4/5                   | -19.9 ± 24.1       | 4/5                    |
| FD001    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -0.37 ± 0.92  | 3/5                   | -12.4 ± 64.5       | 3/5                    |
| FD001    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -0.53 ± 0.67  | 4/5                   | -4.3 ± 48.4        | 3/5                    |
| FD002    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | 4.65 ± 12.04  | 3/5                   | 11904.6 ± 26871.9  | 2/5                    |
| FD002    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | -0.28 ± 1.28  | 2/5                   | -17.0 ± 372.9      | 3/5                    |
| FD002    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | 4.93 ± 11.42  | 1/5                   | 11921.5 ± 26714.3  | 1/5                    |
| FD002    | lstm_fusion minus lstm_last                | fusion alone                               | -1.95 ± 1.36  | 5/5                   | -332.9 ± 308.1     | 5/5                    |
| FD002    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -5.87 ± 11.17 | 5/5                   | -12092.1 ± 26806.4 | 3/5                    |
| FD002    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.22 ± 1.02  | 4/5                   | -187.5 ± 252.6     | 4/5                    |
| FD003    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -0.00 ± 1.77  | 3/5                   | 25.8 ± 113.2       | 2/5                    |
| FD003    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | 1.00 ± 1.33   | 1/5                   | 19.5 ± 81.5        | 3/5                    |
| FD003    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -1.01 ± 2.40  | 3/5                   | 6.3 ± 117.3        | 2/5                    |
| FD003    | lstm_fusion minus lstm_last                | fusion alone                               | -1.02 ± 1.19  | 4/5                   | -15.3 ± 48.8       | 2/5                    |
| FD003    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -1.25 ± 1.49  | 4/5                   | -56.2 ± 105.9      | 3/5                    |
| FD003    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.26 ± 1.02  | 5/5                   | -30.4 ± 65.8       | 3/5                    |
| FD004    | lstm_attention minus lstm_last             | attention + all time steps vs last step    | -1.16 ± 0.95  | 5/5                   | -947.5 ± 1404.0    | 3/5                    |
| FD004    | lstm_flatten minus lstm_last               | all time steps, no attention, vs last step | -0.85 ± 1.44  | 4/5                   | -430.2 ± 443.3     | 5/5                    |
| FD004    | lstm_attention minus lstm_flatten          | attention alone, capacity matched          | -0.32 ± 2.28  | 2/5                   | -517.3 ± 1326.1    | 3/5                    |
| FD004    | lstm_fusion minus lstm_last                | fusion alone                               | -1.25 ± 0.73  | 5/5                   | -137.0 ± 894.8     | 4/5                    |
| FD004    | lstm_attention_fusion minus lstm_attention | fusion on top of attention                 | -0.39 ± 1.79  | 3/5                   | 407.0 ± 1428.0     | 3/5                    |
| FD004    | lstm_attention_fusion minus lstm_last      | full model vs plain LSTM                   | -1.55 ± 1.22  | 5/5                   | -540.5 ± 784.2     | 3/5                    |
