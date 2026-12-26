# MASTER · Cross-sectional stock return prediction

How does the training objective affect the ranking of stocks? This PyTorch experiment compares standardized mean squared error with direct optimization of the daily information coefficient (IC). A second comparison changes the temperature of the market gate while keeping the loss fixed.

[中文](README.zh-CN.md)

**Scope.** This is a public, CPU-sized adaptation of an S&P 500 research workflow. The example generates a synthetic panel with changing index membership and a known conditional signal. All numbers below describe that simulation. No WRDS data, trained weights or historical performance claims are included.

## Run locally

Use Python 3.11 in a fresh virtual environment. The experiment runs offline once PyTorch is installed.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python experiment.py --seed 17 --epochs 2
```

## Experiment design

The simulation contains 32 firms, of which 28 are eligible each day. Four firms leave and four enter at session 55. The sign of the first market variable determines which of two firm features contributes to the next return. Six firm features and two market variables are available at each step.

Each batch is one full cross section. The market gate weights feature channels, temporal attention aggregates eight observations per firm, and cross-stock attention relates firms within that date. A temporal readout produces one score per eligible firm.

| Fold | Training signals | Last training label | Test signals | Last test label |
| --- | --- | --- | --- | --- |
| 1 | 7–54 | 55 | 56–73 | 74 |
| 2 | 25–72 | 73 | 74–91 | 92 |
| 3 | 43–90 | 91 | 92–109 | 110 |

Sessions are zero-indexed. The model starts from scratch each fold. For a signal at *t*, the input window ends at *t*, membership is fixed at *t*, and the label is the return ending at *t + 1*. One signal date is omitted before each test block so every training outcome is observable before testing begins.

## Example run · synthetic data

| Scoring rule | Gate temperature | Mean IC | Mean rank IC |
| --- | ---: | ---: | ---: |
| First feature alone | — | 0.3490 | 0.3335 |
| MASTER · MSE | 5 | 0.3604 | 0.3592 |
| MASTER · negative IC | 5 | 0.3695 | 0.3777 |
| MASTER · negative IC | 1 | 0.3689 | 0.3650 |

Each cell averages 54 daily cross-sectional correlations. IC uses Pearson correlation and rank IC uses averaged ranks for ties. A constant vector scores zero by convention. Reference run on PyTorch 2.6.0, CPU. Small numerical differences are possible across platforms.

The simulation deliberately embeds a strong signal. One seed and three short folds cannot establish a preferred loss for real equities. There is no trading rule or cost model.

## Adapting the experiment

Construct a [Panel](experiment.py) with floating-point feature, market and return tensors and a Boolean membership mask. Keep the firm axis stable over time. Supply returns **ending** on the indexed session. Handle exits and delistings explicitly before fitting. The sampler rejects missing values for eligible observations. Any fitted preprocessing must use the training period only.

[Tests](test_experiment.py) cover split boundaries, future perturbations, tied ranks and permutation of the stock axis.

## Attribution

The [model layers](master.py) are adapted from the authors’ MASTER implementation, distributed under the [upstream MIT license](LICENSE.master). The standalone panel simulator, chronological evaluation and tests are specific to this release.

Tong Li, Zhaoyang Liu, Yanyan Shen, Xue Wang, Haokun Chen and Sen Huang. [MASTER: Market-Guided Stock Transformer for Stock Price Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/27767). AAAI 2024, 38(1), 162–170.
