# Weekly cross section: SDAX and FTSE 250

Results of `patterndecoder/weekly_cross_section.py`, computed with the manually started workflow "Walk-forward evaluation" (tickers `SYNTH-PANEL`, `SDAX-PANEL` and `FTSE250-PANEL`, overrides `{"target_days": 5}`) on 29 November 2026. The study asks whether the models rank the stocks of a panel by their excess return over the next five trading days, and whether a portfolio rebalanced once a week covers its costs. Its design was committed in the docstring of `patterndecoder/weekly_cross_section.py` before the first run:

- **Target:** each stock's excess log return over the next five trading days (the sum of its daily log returns minus the panel's mean log return), forecast after every close.
- **Inputs, models and training** as in the daily study (`results/cross_section.md`): the 30 days before the forecast with excess return, panel return, relative volume and range; one model for all stocks; SDAX with all 13 models, FTSE 250 with the nine models of the confirmation.
- **Panels:** the SDAX (63 stocks) and FTSE 250 (203 stocks) panels of the daily study, 5 February 2021 to 5 February 2026, not extended back in time because the universes are lists of 2020 and 2023.
- **Walk-forward:** the five test windows of the daily study (August 2023 to February 2026, about 125 non-overlapping weeks), ten seeds, forecasts averaged over the seeds; targets summed within the training, validation and test days, so no target reaches into the next part.
- **Benchmarks:** zero; Reversal, the median (LAD) regression on the excess return of the previous five days (weekly reversal); Linear, the LAD regression on all inputs.
- **Main measure:** the IC, the Spearman rank correlation between forecasts and five-day excess returns across the stocks of a day, tested with Newey-West on all days (overlapping weeks, at least four lags) and on every fifth day of each window (non-overlapping weeks); a result counts only if p < 0.05 in both.
- **Hypotheses** (one-sided, confirmed only if they hold on both panels): H1, PatternDecoderNoConvBlock has a positive IC; H2, its IC is higher than that of the regression benchmark with the higher validation IC. Secondary: PatternDecoderNoConvBlock and the PatternDecoder against the other neural model with the highest validation IC.
- **Portfolio:** on every fifth day of each window, buy the fifth of the stocks with the highest forecasts and sell the fifth with the lowest short, equal weights, held five days; costs of 5 basis points per unit of turnover; annualized with 252 / 5 weeks. Robustness: the same for the four other starting days.

Columns: **IC** of the seed ensemble, pooled over the windows; **p** two-sided Newey-West p-values on all days / on non-overlapping weeks (the hypothesis lines give one-sided p-values); **vs Linear, vs Reversal** the difference in IC from each benchmark; **net % a year**, **Sharpe** (after costs) and **break-even bp** (cost per unit of turnover at which the gross return is used up) for the portfolio rebalanced from the first day of each window; the last column gives the net return for each of the five possible starting days. The full results are in `weekly_cross_section.csv` and, per window, `weekly_cross_section_windows.csv`.

## Positive control (synthetic panel, two seeds)

Test windows: 2023-08-08 to 2024-01-31; 2024-02-07 to 2024-07-31; 2024-08-07 to 2025-01-30; 2025-02-06 to 2025-07-31; 2025-08-07 to 2026-01-30. 2 seeds, 633 test days (130 non-overlapping weeks), 40.0 stocks per day. IC: Spearman rank correlation between the seed-averaged forecasts and the excess returns; p: Newey-West test on all days (at least 4 lags) / on every 5th day. Portfolio: rebalanced on every 5th day from the first day of each window and held 5 days, costs 5 bp per unit of turnover; net_all_starts: net return a year for each of the possible starting days.

| Model | IC | p (all days / weeks) | vs Linear | p | vs Reversal | p | net % a year | Sharpe | break-even bp | net % a year, five start days |
|---|---|---|---|---|---|---|---|---|---|---|
| Oracle | 0.0377 | < 0.001 / 0.086 | +0.0192 | 0.004 / 0.327 | +0.0072 | 0.439 / 0.960 | 0.91 | 0.08 | 5.57 | 0.91 to 20.97 |
| Reversal | 0.0305 | 0.008 / 0.106 | +0.0120 | 0.186 / 0.472 | +0.0000 | - / - | 4.87 | 0.39 | 8.05 | 4.26 to 6.12 |
| PatternDecoderNoConvBlock | 0.0273 | < 0.001 / 0.696 | +0.0088 | 0.276 / 0.663 | -0.0032 | 0.750 / 0.290 | -5.65 | -0.47 | 1.33 | -5.65 to 7.37 |
| PatternDecoderNoLstmBlock | 0.0255 | < 0.001 / 0.671 | +0.0070 | 0.331 / 0.646 | -0.0050 | 0.629 / 0.264 | -8.52 | -0.82 | -0.42 | -10.64 to 14.29 |
| PatternDecoderBlockNoCrossAttention | 0.0230 | 0.005 / 0.097 | +0.0045 | 0.571 / 0.394 | -0.0075 | 0.447 / 0.930 | 4.18 | 0.34 | 7.74 | -10.79 to 5.28 |
| PatternDecoder_Conv | 0.0220 | 0.005 / 0.769 | +0.0034 | 0.656 / 0.633 | -0.0086 | 0.345 / 0.176 | -6.15 | -0.58 | 1.03 | -8.92 to 10.07 |
| Transformer | 0.0214 | 0.005 / 0.362 | +0.0028 | 0.698 / 0.945 | -0.0092 | 0.330 / 0.505 | 3.15 | 0.3 | 7.09 | -3.49 to 7.93 |
| PatternDecoder_Autocorr | 0.0211 | 0.017 / 0.282 | +0.0026 | 0.745 / 0.929 | -0.0094 | 0.174 / 0.327 | -4.23 | -0.41 | 2.38 | -7.22 to 8.86 |
| Transformer_Conv | 0.0205 | 0.012 / 0.780 | +0.0020 | 0.811 / 0.577 | -0.0100 | 0.281 / 0.226 | -6.28 | -0.55 | 0.94 | -6.28 to 11.47 |
| DecoderOnlyTransformer_Conv | 0.0200 | 0.021 / 0.694 | +0.0015 | 0.869 / 0.273 | -0.0105 | 0.364 / 0.109 | -9.7 | -1.0 | -1.66 | -9.7 to 1.48 |
| DecoderOnlyTransformer | 0.0195 | 0.035 / 0.528 | +0.0010 | 0.917 / 0.868 | -0.0110 | 0.304 / 0.321 | -2.3 | -0.2 | 3.29 | -2.3 to 15.05 |
| Autoformer | 0.0192 | 0.026 / 0.354 | +0.0007 | 0.934 / 0.936 | -0.0113 | 0.145 / 0.424 | -3.24 | -0.28 | 3.01 | -6.19 to 8.98 |
| Linear | 0.0185 | 0.033 / 0.428 | +0.0000 | - / - | -0.0120 | 0.186 / 0.472 | -4.23 | -0.38 | 2.22 | -10.94 to 5.42 |
| Transformer_Logsparse | 0.0181 | 0.015 / 0.741 | -0.0004 | 0.958 / 0.569 | -0.0124 | 0.193 / 0.240 | 0.05 | 0.0 | 5.03 | -6.61 to 6.93 |
| PatternDecoder | 0.0154 | 0.095 / 0.524 | -0.0032 | 0.695 / 0.906 | -0.0152 | 0.160 / 0.410 | -11.47 | -0.93 | -2.54 | -11.47 to 4.39 |
| Informer | 0.0138 | 0.074 / 0.711 | -0.0047 | 0.568 / 0.610 | -0.0167 | 0.115 / 0.200 | -8.72 | -0.83 | -0.71 | -8.72 to 2.88 |

Regression benchmark for H2 (higher mean validation IC): Reversal
Comparison model (highest mean validation IC of the others): Informer
- H1: PatternDecoderNoConvBlock IC +0.0273 on all days (one-sided p = 0.000), +0.0054 on non-overlapping weeks (p = 0.348): does not hold on this panel
- H2: PatternDecoderNoConvBlock minus Reversal -0.0032 on all days (one-sided p = 0.625), -0.0196 on non-overlapping weeks (p = 0.855): does not hold on this panel
- secondary: PatternDecoder minus Informer +0.0016 on all days (one-sided p = 0.428), +0.0059 on non-overlapping weeks (p = 0.327): does not hold on this panel
- secondary: PatternDecoderNoConvBlock minus Informer +0.0135 on all days (one-sided p = 0.023), +0.0008 on non-overlapping weeks (p = 0.470): does not hold on this panel

The pipeline finds the planted signal: the oracle's IC of 0.038 matches the five-day reversal built into the panel (about 0.04), and the weekly reversal rule reaches 81 % of it. The models reach 37 % to 72 % of the oracle's IC (PatternDecoderNoConvBlock the most), less than at the daily horizon (up to 97 %), because each five-day target adds four days of noise. With only 40 stocks, the test on non-overlapping weeks has little power: even the oracle has p = 0.086 there (one-sided 0.043). The SDAX and FTSE 250 panels hold 63 and 203 stocks. The design was not changed.

## SDAX

Test windows: 2023-08-02 to 2024-01-25; 2024-02-01 to 2024-07-25; 2024-08-01 to 2025-01-28; 2025-02-04 to 2025-07-29; 2025-08-05 to 2026-01-30. 10 seeds, 618 test days (125 non-overlapping weeks), 60.4 stocks per day. IC: Spearman rank correlation between the seed-averaged forecasts and the excess returns; p: Newey-West test on all days (at least 4 lags) / on every 5th day. Portfolio: rebalanced on every 5th day from the first day of each window and held 5 days, costs 5 bp per unit of turnover; net_all_starts: net return a year for each of the possible starting days.

| Model | IC | p (all days / weeks) | vs Linear | p | vs Reversal | p | net % a year | Sharpe | break-even bp | net % a year, five start days |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer_Conv | 0.0373 | < 0.001 / 0.001 | +0.0180 | 0.038 / 0.019 | +0.0418 | 0.002 / 0.016 | 15.55 | 1.02 | 18.17 | 13.73 to 24.26 |
| PatternDecoder_Conv | 0.0322 | < 0.001 / 0.021 | +0.0130 | 0.197 / 0.180 | +0.0367 | 0.002 / 0.042 | 12.3 | 0.76 | 14.58 | -0.44 to 16.64 |
| PatternDecoderNoConvBlock | 0.0306 | 0.001 / 0.025 | +0.0114 | 0.175 / 0.093 | +0.0351 | 0.010 / 0.079 | 6.05 | 0.36 | 10.0 | 1.55 to 9.88 |
| DecoderOnlyTransformer | 0.0266 | 0.018 / 0.054 | +0.0074 | 0.460 / 0.153 | +0.0311 | 0.061 / 0.211 | 1.02 | 0.06 | 6.08 | 1.02 to 7.18 |
| PatternDecoder | 0.0257 | 0.003 / 0.304 | +0.0064 | 0.465 / 0.671 | +0.0302 | 0.016 / 0.354 | 1.73 | 0.11 | 6.28 | -11.53 to 11.47 |
| DecoderOnlyTransformer_Conv | 0.0239 | 0.027 / 0.359 | +0.0046 | 0.666 / 0.701 | +0.0284 | 0.067 / 0.447 | 11.68 | 0.7 | 17.23 | -0.01 to 13.71 |
| PatternDecoderBlockNoCrossAttention | 0.0230 | 0.028 / 0.043 | +0.0038 | 0.640 / 0.144 | +0.0276 | 0.075 / 0.154 | -14.96 | -0.91 | -8.07 | -15.67 to 3.76 |
| Transformer | 0.0230 | 0.006 / 0.011 | +0.0037 | 0.693 / 0.138 | +0.0275 | 0.034 / 0.099 | 10.97 | 0.78 | 13.49 | -5.99 to 10.97 |
| PatternDecoder_Autocorr | 0.0224 | 0.012 / 0.209 | +0.0032 | 0.736 / 0.469 | +0.0269 | 0.059 / 0.313 | -4.4 | -0.25 | 2.08 | -11.1 to 6.79 |
| Informer | 0.0207 | 0.026 / 0.172 | +0.0014 | 0.891 / 0.495 | +0.0252 | 0.049 / 0.249 | 4.92 | 0.29 | 9.08 | -7.31 to 12.36 |
| Linear | 0.0192 | 0.050 / 0.516 | +0.0000 | - / - | +0.0238 | 0.114 / 0.620 | -4.9 | -0.28 | 1.41 | -8.55 to 4.09 |
| Transformer_Logsparse | 0.0156 | 0.025 / 0.056 | -0.0037 | 0.676 / 0.195 | +0.0201 | 0.084 / 0.149 | 0.84 | 0.05 | 5.54 | -20.39 to 4.52 |
| Autoformer | 0.0132 | 0.082 / 0.333 | -0.0060 | 0.537 / 0.675 | +0.0177 | 0.207 / 0.448 | 6.22 | 0.36 | 9.0 | -10.94 to 6.22 |
| PatternDecoderNoLstmBlock | 0.0122 | 0.069 / 0.346 | -0.0071 | 0.465 / 0.757 | +0.0167 | 0.120 / 0.368 | -4.79 | -0.28 | 1.88 | -25.81 to 2.12 |
| Reversal | -0.0045 | 0.685 / 0.878 | -0.0238 | 0.114 / 0.620 | +0.0000 | - / - | -8.68 | -0.43 | -0.6 | -26.49 to -8.68 |

Regression benchmark for H2 (higher mean validation IC): Reversal
Comparison model (highest mean validation IC of the others): DecoderOnlyTransformer_Conv
- H1: PatternDecoderNoConvBlock IC +0.0306 on all days (one-sided p = 0.001), +0.0280 on non-overlapping weeks (p = 0.012): holds on this panel
- H2: PatternDecoderNoConvBlock minus Reversal +0.0351 on all days (one-sided p = 0.005), +0.0303 on non-overlapping weeks (p = 0.039): holds on this panel
- secondary: PatternDecoder minus DecoderOnlyTransformer_Conv +0.0018 on all days (one-sided p = 0.415), +0.0009 on non-overlapping weeks (p = 0.478): does not hold on this panel
- secondary: PatternDecoderNoConvBlock minus DecoderOnlyTransformer_Conv +0.0067 on all days (one-sided p = 0.193), +0.0150 on non-overlapping weeks (p = 0.104): does not hold on this panel

PatternDecoderNoConvBlock has a positive IC in all five test windows (0.017 to 0.061). The regression benchmark chosen on the validation data, the weekly reversal rule, has no IC in the test windows (-0.005); against Linear, the lead of PatternDecoderNoConvBlock (+0.011) is not significant (one-sided p = 0.088 on all days, 0.047 on non-overlapping weeks). Transformer_Conv has the highest IC (0.037) and is the only model ahead of both benchmarks in both tests.

## FTSE 250

Test windows: 2023-08-10 to 2024-02-01; 2024-02-08 to 2024-08-01; 2024-08-08 to 2025-01-30; 2025-02-06 to 2025-07-31; 2025-08-07 to 2026-01-30. 10 seeds, 611 test days (125 non-overlapping weeks), 202.7 stocks per day. IC: Spearman rank correlation between the seed-averaged forecasts and the excess returns; p: Newey-West test on all days (at least 4 lags) / on every 5th day. Portfolio: rebalanced on every 5th day from the first day of each window and held 5 days, costs 5 bp per unit of turnover; net_all_starts: net return a year for each of the possible starting days.

| Model | IC | p (all days / weeks) | vs Linear | p | vs Reversal | p | net % a year | Sharpe | break-even bp | net % a year, five start days |
|---|---|---|---|---|---|---|---|---|---|---|
| Transformer | 0.0411 | < 0.001 / < 0.001 | +0.0189 | < 0.001 / 0.021 | +0.0342 | < 0.001 / 0.013 | 15.41 | 1.85 | 21.3 | 9.99 to 20.33 |
| DecoderOnlyTransformer_Conv | 0.0407 | < 0.001 / < 0.001 | +0.0184 | 0.005 / 0.052 | +0.0337 | 0.003 / 0.019 | 15.53 | 1.61 | 28.44 | 15.51 to 19.25 |
| PatternDecoderNoConvBlock | 0.0404 | < 0.001 / < 0.001 | +0.0182 | < 0.001 / 0.010 | +0.0335 | < 0.001 / 0.007 | 14.8 | 1.72 | 16.89 | 7.63 to 14.99 |
| DecoderOnlyTransformer | 0.0396 | < 0.001 / < 0.001 | +0.0174 | 0.010 / 0.022 | +0.0327 | 0.004 / 0.012 | 17.24 | 1.86 | 28.95 | 15.81 to 18.32 |
| PatternDecoder | 0.0385 | < 0.001 / < 0.001 | +0.0163 | < 0.001 / 0.012 | +0.0316 | 0.001 / 0.005 | 9.77 | 1.11 | 13.51 | 7.25 to 12.46 |
| Informer | 0.0363 | < 0.001 / < 0.001 | +0.0141 | 0.014 / 0.006 | +0.0294 | 0.002 / 0.004 | 18.84 | 2.39 | 23.65 | 9.73 to 18.84 |
| Transformer_Conv | 0.0353 | < 0.001 / < 0.001 | +0.0130 | 0.028 / 0.160 | +0.0283 | 0.005 / 0.036 | 13.33 | 1.67 | 21.06 | 8.68 to 14.06 |
| Transformer_Logsparse | 0.0308 | < 0.001 / 0.004 | +0.0086 | 0.114 / 0.410 | +0.0239 | < 0.001 / 0.041 | 3.18 | 0.37 | 7.16 | -0.16 to 8.13 |
| Autoformer | 0.0260 | < 0.001 / < 0.001 | +0.0038 | 0.440 / 0.089 | +0.0191 | 0.008 / 0.002 | 6.92 | 0.89 | 9.7 | 1.51 to 6.98 |
| Linear | 0.0222 | 0.010 / 0.007 | +0.0000 | - / - | +0.0153 | 0.089 / 0.178 | 6.29 | 0.7 | 9.96 | -1.04 to 6.29 |
| Reversal | 0.0069 | 0.352 / 0.385 | -0.0153 | 0.089 / 0.178 | +0.0000 | - / - | -7.11 | -0.73 | 0.35 | -8.37 to -1.72 |

Regression benchmark for H2 (higher mean validation IC): Linear
Comparison model (highest mean validation IC of the others): DecoderOnlyTransformer_Conv
- H1: PatternDecoderNoConvBlock IC +0.0404 on all days (one-sided p = 0.000), +0.0440 on non-overlapping weeks (p = 0.000): holds on this panel
- H2: PatternDecoderNoConvBlock minus Linear +0.0182 on all days (one-sided p = 0.000), +0.0196 on non-overlapping weeks (p = 0.005): holds on this panel
- secondary: PatternDecoder minus DecoderOnlyTransformer_Conv -0.0021 on all days (one-sided p = 0.679), +0.0027 on non-overlapping weeks (p = 0.310): does not hold on this panel
- secondary: PatternDecoderNoConvBlock minus DecoderOnlyTransformer_Conv -0.0002 on all days (one-sided p = 0.521), +0.0040 on non-overlapping weeks (p = 0.272): does not hold on this panel

PatternDecoderNoConvBlock has a positive IC in all five test windows (0.031 to 0.046), and the models are ahead of Linear in 41 of the 45 model-windows. The regression benchmark chosen on the validation data is Linear here.

## Findings

1. **Both pre-registered hypotheses are confirmed.** PatternDecoderNoConvBlock ranks the stocks by their five-day excess return on both panels (H1: IC 0.031 on the SDAX, 0.040 on the FTSE 250, one-sided p <= 0.012 in all four tests), and better than the regression benchmark chosen on validation (H2: +0.035 against Reversal on the SDAX, +0.018 against Linear on the FTSE 250, one-sided p <= 0.039 in all four tests).
2. **H2 is weaker on the SDAX than it looks.** There the validation data chose the weekly reversal rule, which has no IC in the test windows. Against Linear, the lead of +0.011 is not significant on all days. On the FTSE 250, the lead against Linear is clear (+0.018, one-sided p < 0.001 and 0.005).
3. **The advantage belongs to the neural models in general, not to the PatternDecoder.** Neither PatternDecoderNoConvBlock nor the PatternDecoder beats the best other neural model on validation (DecoderOnlyTransformer_Conv on both panels; all one-sided p >= 0.10). On the FTSE 250, all nine neural models have an IC between 0.026 and 0.041, against 0.022 for Linear; Transformer, DecoderOnlyTransformer and PatternDecoderNoConvBlock are about equal.
4. **The simple weekly reversal rule does not work on real stocks.** Its IC is -0.005 on the SDAX and 0.007 on the FTSE 250, although it reached 81 % of the oracle on the synthetic panel. The models' signal is not last week's reversal; Linear on the same inputs reaches a half to two thirds of the IC of PatternDecoderNoConvBlock.
5. **Trading once a week raises the cost the signal can bear two- to fourfold.** For PatternDecoderNoConvBlock, the break-even cost per unit of turnover rises from 4.4 basis points (daily trading) to 10.0 on the SDAX and from 3.9 to 16.9 on the FTSE 250; its IC changes little (0.040 daily and 0.031 weekly on the SDAX, 0.041 and 0.040 on the FTSE 250), but five-day returns differ more between stocks. After costs of 5 basis points, the weekly portfolio earns 14.8 % a year on the FTSE 250 (Sharpe ratio 1.7; 7.6 % to 15.0 % for the five starting days) and about 6 % on the SDAX (Sharpe ratio 0.4; 1.6 % to 9.9 %), where daily trading lost 8.2 % and 4.6 % a year. The best models reach break-even costs of 18 (SDAX) and 29 (FTSE 250) basis points, but they are picked after the fact.
6. **Whether the strategy would pay in practice remains open.** Break-even costs of 10 to 30 basis points are not clearly above the real trading costs of mid and small caps. Borrowing fees for the short side and price impact are not included; the test period covers two and a half years; and 8 SDAX and 47 FTSE 250 companies of the index lists have no data on Yahoo Finance, mostly firms taken over or delisted, which may flatter a strategy that buys recent losers.

## Reproduce

```bash
gh workflow run walk-forward.yml -f ticker='SYNTH-PANEL' -f overrides='{"target_days": 5}' -f seeds='[1, 2]'
gh workflow run walk-forward.yml -f ticker='SDAX-PANEL' -f overrides='{"target_days": 5}'
gh workflow run walk-forward.yml -f ticker='FTSE250-PANEL' -f overrides='{"target_days": 5}'
# or locally, per seed and test window (with target_days: 5 and the panel as ticker in config/config.yaml):
python -m patterndecoder.weekly_cross_section run --seed 1 --test-start 0.5 --out wxs/seed1_0.5.csv
python -m patterndecoder.weekly_cross_section summarize wxs/*.csv --out weekly_cross_section_summary.csv
```
