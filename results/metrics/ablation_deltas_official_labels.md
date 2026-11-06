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
