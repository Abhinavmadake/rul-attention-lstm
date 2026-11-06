# Assumptions and deviations

## How conflicts were resolved

1. The evaluation protocol always applies: no test leakage, split by engine, early stopping on validation, five seeds.
2. Then the paper's text.
3. Then the authors' code, which the paper cites in footnote 1 as the source of the proposed approach.
4. Then common defaults for this dataset, or a choice made here.

## Values not in the paper

| Item | Value used | Where it comes from | Note |
|---|---|---|---|
| RUL cap, FD001 | 130 | Authors' code | Used instead of the common default of 125 because the code is the only record of the paper's value. Sensitivity: `cap125` |
| RUL cap, FD004 | 150 | Authors' code | As above |
| RUL cap, FD002 and FD003 | 125 | Common default | The authors publish no value for these subsets. Sensitivity: `capalt`, 150 and 130 |
| Batch size | 100 | Authors' code | |
| Target scaling | RUL / cap during training, multiplied back for metrics | Authors' code | |
| Input scaling | Min-max, global, on the 3 settings and 14 sensors | Authors' code | Fit on the training units only |
| Handcrafted features | Mean and slope for all 17 input channels, 34 values, then z-scored | Authors' code | Scaler fit on training windows only |
| Attention softmax axis | Over the 30 time steps, separately per hidden unit | Authors' code, consistent with Fig. 9 | Eq. (4) alone is ambiguous |
| Score function Phi | Linear, followed by the softmax of Eq. (4) | Authors' code | |
| W in Eq. (3) | One 30 by 30 matrix plus bias, shared by all hidden units | Authors' code | |
| Merge to FC | Flatten 30 by 50 to 1500 | Authors' code | |
| Activations | ReLU in FC layers | Authors' code | |
| Dropout positions | After FC1, and after the concatenation | Authors' code, Fig. 4 | |
| Weight initialization | Xavier for dense and input weights, orthogonal for recurrent weights, forget gate bias 1 | Keras defaults in the authors' stack | PyTorch's defaults differ |
| Gradient clipping | Global norm 1.0 | Evaluation protocol, value chosen here | Not used in the paper or code |
| Maximum epochs | 100 | Chosen here | Upper limit only |
| Early stopping patience | 15 epochs | Chosen here | Fixed before any test evaluation |
| Validation split | 20% of engines, one fixed split per subset (split seed 42) | Evaluation protocol | All models and all seeds share it, so reported std covers initialization and batch order, not the choice of split |
| Short test engines | Left pad by repeating the first observed cycle | Method chosen here | Affects 6 FD002 and 11 FD004 test engines, listed in `results/metrics/preprocessing_*.json` |
| `cnn_lstm` | Conv1d with 32 filters, kernel 3, ReLU, then the same LSTM and head | Chosen here | Context baseline only, not the paper's CNN |

## Deviations from the paper and the authors' code

Each item is labelled **Deviation** because it differs from what the authors did.

| # | Deviation | Reason | Likely effect |
|---|---|---|---|
| D1 | Train on 80% of training engines. The authors use 100% | Early stopping needs a held-out validation set | Less data, likely a slightly worse test result |
| D2 | Early stopping with best checkpoint. The code runs a fixed 32 or 30 epochs | Evaluation protocol | Different stopping point |
| D3 | Five seeds. The paper uses ten | Evaluation protocol | Wider uncertainty on the mean |
| D4 | Dropout 0.5 follows the paper's text. **The authors' code uses 0.2** | The paper and code disagree, and the paper's text takes priority | Sensitivity: `dropout02` |
| D5 | Primary metrics use the official uncapped test labels. **The code clips them to the cap** | These are the official labels. Fig. 12 also shows uncapped labels | Capped-label metrics are reported too, because they may be the fairer comparison |
| D6 | Left padding of short test engines. The code uses spline resampling | Method chosen here | Affects few engines, FD002 and FD004 only |
| D7 | Scaler is fit on 80% of engines, not on all training rows | No test or validation leakage | Very small |
| D8 | PyTorch LSTM with sigmoid gates. Keras 2.2.2 defaults to hard sigmoid on the recurrent gate | Chosen framework. Eq. (2) in the paper says sigmoid | Small |
| D9 | Gradient clipping added | Evaluation protocol | Rarely active with targets in 0 to 1 |
| D10 | PHM 2008 not evaluated | See below | No result for Table VI |
| D11 | Two extra models: `lstm_flatten` and `lstm_fusion` | See below | Adds information, removes nothing |

## Common defaults not used because the paper differs

- **Sensors:** a common default is a data-driven near-zero variance rule. The paper fixes the list at 1, 5, 6, 10, 16, 18, 19, so that list is used on all subsets. A data-driven check (at most two distinct values in the training units) is still logged per subset. On FD001 it finds the same seven sensors. On FD002 and FD004 it finds only 16 and 19, so the paper's statement that all seven are always constant does not hold there.
- **Operating conditions:** a common default is clustering and per-condition normalization. The paper treats the operating settings as input signals (Sec. IV-A) and the code scales globally, so that is the main setup. Per-condition normalization is implemented and run as the sensitivity `percondition`.
- **Subsets:** the paper evaluates FD001 and FD004. FD002 and FD003 are run for completeness, and the only reference values come from the authors' README.

## Capacity

A fair ablation needs comparable capacity across `lstm_last`, `lstm_attention` and `lstm_attention_fusion`. The paper's design makes that impossible: `lstm_last` feeds 50 values to the first FC layer, and the attention models feed 1500, so they have about five times the parameters. Changing either would no longer be the paper's model. Instead:

- The three models stay as the paper defines them, and parameter counts are reported.
- `lstm_flatten` is added as a control: all 30 time steps flattened with no attention. Its size is within about 1% of `lstm_attention`, so `lstm_attention` vs `lstm_flatten` isolates attention itself.
- `lstm_fusion` is added because it is the paper's LSTM+HF row in Table IV.

## Dataset availability

- **C-MAPSS:** downloaded from NASA's PHM dataset bucket, linked from the NASA Prognostics Center of Excellence data repository.
- **PHM 2008:** not available. NASA's repository page says the data is not currently available for direct download and that the evaluation link is unavailable. True test labels were never released, so Table VI cannot be reproduced even with the data.

## Device

`train.device: auto` picks CUDA, then MPS, then CPU. On the Apple M2 used here, CPU was about 1.7 times faster than MPS for this small model (1.1 s and 1.8 s per FD001 epoch), so Mac runs pass `train.device=cpu`.

Runs were split between two machines. All main runs for a subset ran on one machine, so model comparisons within a subset are like for like.

| Machine | Runs | Software |
|---|---|---|
| Apple M2, CPU, four parallel workers | FD001, FD002 and FD003 main and sensitivity runs. FD004 sensitivity runs listed below | Python 3.12, PyTorch 2.15.0 |
| Google Colab, Tesla T4, two parallel workers | All 30 FD004 main runs. FD004 `dropout02` for `lstm_last` and `lstm_attention` | Python 3.13, PyTorch 2.11.0 with CUDA 13.0 |

The Colab runtime disconnected partway through the FD004 sensitivity runs. Finished runs were recovered from a Google Drive backup. The remaining FD004 runs were completed on the Mac: `dropout02` for `lstm_fusion` and `lstm_attention_fusion`, and all of `cap125` and `percondition`.

As a result, FD004 sensitivity results are compared with main runs from a different device, and the FD004 `dropout02` group itself spans two devices. Weight initialization is the same for a given seed, but dropout masks and floating-point details differ, so this acts like extra seed noise rather than a systematic shift. A T4 checkpoint reloaded on the Mac gave the same test RMSE to four decimal places.

The device for each run is saved in its `metrics.json`. `requirements.txt` pins the Mac environment. Colab used its preinstalled packages.
