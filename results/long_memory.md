# Long memory: a PatternDecoder whose LSTM reads a year

Results of `patterndecoder/long_memory.py`, computed with the manually started workflow "Walk-forward evaluation" (overrides `{"study": "long_memory"}`) on 1 and 2 December 2026. The one part of the PatternDecoder that the other models lack is the LSTM whose states its cross-attention reads. In all earlier studies that LSTM read the same 30 days as the attention, and without it the model did about as well (`model_tuning.md`). This study gives the LSTM a year of history and asks whether the PatternDecoder then beats the other models where a long history should matter: the next-day trading volume of single stocks, which jumps around company reports and index reviews that recur every three or six months, far outside a 30-day window. Its design was committed in the docstring of the module before the first run:

- **Data:** the SDAX and FTSE 250 panels of `cross_section.md` (5 February 2021 to 5 February 2026; about 62 and 202 stocks per test day). Target: each stock's log volume of the next day.
- **Inputs:** each day's log volume and the calendar of the following trading day; RevIN with the mean and standard deviation of the last 30 days, for all models. All models are trained and tested on the same stock-days, those with a complete year (260 trading days) of inputs.
- **Models:** the PatternDecoder, the Transformer and the decoder-only Transformer, each with a memory of 30 days or a year (`models/long_memory/`). The decoder reads the last 30 days; its cross-attention reads, over the memory, an LSTM (PatternDecoder), an attention encoder (Transformer) or the embedding itself (decoder-only Transformer). One model for all stocks of a panel, with the same settings for all six: one encoder and one decoder layer, d_model 64, feed-forward width 256, 4 heads, dropout 0.3, learning rate 1e-3, dense token embedding, batch size 128.
- **Benchmarks** (least absolute deviations on all training stock-days together): persistence; HAR-X (the previous day's log volume, its means over 5 and 22 days and dummies for weekday, third Friday and quarterly expiry, as in `volume.md`); HAR-X long, the linear model with the same year, which adds the means over 63 and 252 days and over the five days around 63, 126 and 252 days back.
- **Evaluation:** the five walk-forward test windows (August 2023 to February 2026), ten seeds, forecasts averaged over the seeds; MAE in log volume over all stock-days; Diebold-Mariano tests on the daily mean absolute errors (Newey-West).
- **H1:** on both panels, the PatternDecoder with a year has a lower test MAE than the other neural model with the lowest mean validation MAE (one-sided p < 0.05). **H2:** on both panels, it has a lower test MAE than the one of HAR-X and HAR-X long with the lower mean validation MAE. Reported without a hypothesis: the year against 30 days for each architecture, and the errors on spike days (log volume at least twice its mean over the 20 days before).
- **Positive control,** run before the panels: a synthetic panel of 40 stocks (`ticker: SYNTH-EVENT-PANEL`, two seeds) whose log volume is a level plus an AR(1) plus a spike of 1 every 63 trading days that halves each day. A memory of 30 days cannot see the previous spike, a year can; the oracle knows the schedule.

## The hypotheses

| Panel | H1: reference, chosen on validation | MAE difference | One-sided p | H2: reference, chosen on validation | MAE difference | One-sided p |
|---|---|---|---|---|---|---|
| SDAX | Transformer, year | +0.0003 | 0.797 | HAR-X long | +0.0031 | 0.999 |
| FTSE 250 | DecoderOnlyTransformer, year | -0.0005 | 0.081 | HAR-X long | +0.0003 | 0.584 |

## The year against 30 days

Change of the test MAE with a year of memory instead of 30 days (two-sided p < 0.001 throughout); for the linear models HAR-X long against HAR-X.

| Data set | PatternDecoder | Transformer | DecoderOnlyTransformer | Linear |
|---|---|---|---|---|
| Synthetic event panel | -1.33 % | -0.81 % | -1.32 % | -1.08 % |
| SDAX | -0.47 % | -0.83 % | -0.52 % | -0.51 % |
| FTSE 250 | -0.58 % | -0.59 % | -0.45 % | -0.98 % |

## Positive control: synthetic event panel

Test MAE of the seed ensembles over the five windows (653 test days, 40 stocks); the share of the oracle's gain is the share of the oracle's MAE reduction over HAR-X that a model reaches.

| Model | MAE | vs HAR-X | p vs HAR-X | Windows better than HAR-X | MAE on spike days | MAE on other days | Share of the oracle's gain |
|---|---|---|---|---|---|---|---|
| oracle | 0.1591 | -11.80 % | < 0.001 | 5 of 5 | 0.208 | 0.1562 | 100.0 % |
| HAR-X long | 0.1784 | -1.08 % | < 0.001 | 5 of 5 | 0.437 | 0.1632 | 9.1 % |
| Transformer, year | 0.1793 | -0.57 % | 0.002 | 5 of 5 | 0.438 | 0.1641 | 4.8 % |
| PatternDecoder, year | 0.1794 | -0.53 % | 0.007 | 4 of 5 | 0.436 | 0.1643 | 4.5 % |
| DecoderOnlyTransformer, year | 0.1795 | -0.51 % | 0.004 | 4 of 5 | 0.435 | 0.1643 | 4.3 % |
| HAR-X | 0.1804 |  |  |  | 0.442 | 0.1649 | 0.0 % |
| Transformer, 30 days | 0.1808 | +0.24 % | 0.151 | 1 of 5 | 0.440 | 0.1655 | -2.0 % |
| PatternDecoder, 30 days | 0.1818 | +0.81 % | < 0.001 | 1 of 5 | 0.443 | 0.1664 | -6.9 % |
| DecoderOnlyTransformer, 30 days | 0.1819 | +0.82 % | < 0.001 | 0 of 5 | 0.436 | 0.1668 | -7.0 % |
| persistence | 0.1845 | +2.28 % | < 0.001 | 0 of 5 | 0.414 | 0.1709 | -19.3 % |

All three architectures use the year (each beats its 30-day version, p < 0.001), but they reach only 4 to 5 % of the oracle's gain, half of what HAR-X long reaches. On spike days their errors are as large as those of HAR-X, more than twice the oracle's: none of them learns to anticipate the spikes. The PatternDecoder with a year is not better than the Transformer with a year (+0.0001, one-sided p = 0.62).

## SDAX

638 test days; 14 % of the stock-days are spike days.

| Model | MAE | vs HAR-X | p vs HAR-X | Windows better than HAR-X | MAE on spike days | MAE on other days |
|---|---|---|---|---|---|---|
| HAR-X long | 0.4869 | -0.51 % | < 0.001 | 5 of 5 | 1.058 | 0.3956 |
| HAR-X | 0.4894 |  |  |  | 1.059 | 0.3985 |
| Transformer, year | 0.4896 | +0.04 % | 0.817 | 3 of 5 | 1.056 | 0.3991 |
| PatternDecoder, year | 0.4900 | +0.11 % | 0.557 | 3 of 5 | 1.061 | 0.3987 |
| DecoderOnlyTransformer, year | 0.4910 | +0.33 % | 0.060 | 2 of 5 | 1.066 | 0.3992 |
| PatternDecoder, 30 days | 0.4923 | +0.58 % | 0.003 | 1 of 5 | 1.068 | 0.4003 |
| DecoderOnlyTransformer, 30 days | 0.4936 | +0.86 % | < 0.001 | 0 of 5 | 1.069 | 0.4018 |
| Transformer, 30 days | 0.4937 | +0.87 % | < 0.001 | 0 of 5 | 1.067 | 0.4022 |
| persistence | 0.6012 | +22.84 % | < 0.001 | 0 of 5 | 1.022 | 0.5340 |

Test MAE per window (start of the test window as a share of the data):

| Model | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| HAR-X long | 0.4721 | 0.4751 | 0.4936 | 0.4983 | 0.4952 |
| HAR-X | 0.4746 | 0.4778 | 0.4958 | 0.5001 | 0.4985 |
| Transformer, year | 0.4789 | 0.4812 | 0.4931 | 0.4977 | 0.4970 |
| PatternDecoder, year | 0.4783 | 0.4811 | 0.4954 | 0.4978 | 0.4970 |
| DecoderOnlyTransformer, year | 0.4777 | 0.4831 | 0.4956 | 0.4991 | 0.4995 |
| PatternDecoder, 30 days | 0.4788 | 0.4814 | 0.5007 | 0.4993 | 0.5008 |
| DecoderOnlyTransformer, 30 days | 0.4814 | 0.4844 | 0.4982 | 0.5006 | 0.5033 |
| Transformer, 30 days | 0.4808 | 0.4865 | 0.4978 | 0.5016 | 0.5015 |
| persistence | 0.5880 | 0.5918 | 0.6019 | 0.6060 | 0.6181 |

## FTSE 250

631 test days; about 12.5 % of the stock-days are spike days.

| Model | MAE | vs HAR-X | p vs HAR-X | Windows better than HAR-X | MAE on spike days | MAE on other days |
|---|---|---|---|---|---|---|
| HAR-X long | 0.4386 | -0.98 % | < 0.001 | 5 of 5 | 1.057 | 0.3507 |
| PatternDecoder, year | 0.4389 | -0.92 % | 0.009 | 5 of 5 | 1.074 | 0.3485 |
| DecoderOnlyTransformer, year | 0.4394 | -0.80 % | 0.025 | 5 of 5 | 1.067 | 0.3502 |
| Transformer, year | 0.4403 | -0.60 % | 0.066 | 5 of 5 | 1.083 | 0.3489 |
| DecoderOnlyTransformer, 30 days | 0.4414 | -0.35 % | 0.323 | 5 of 5 | 1.077 | 0.3510 |
| PatternDecoder, 30 days | 0.4415 | -0.34 % | 0.328 | 4 of 5 | 1.085 | 0.3498 |
| Transformer, 30 days | 0.4429 | -0.02 % | 0.961 | 3 of 5 | 1.086 | 0.3514 |
| HAR-X | 0.4430 |  |  |  | 1.068 | 0.3540 |
| persistence | 0.5486 | +23.84 % | < 0.001 | 0 of 5 | 0.977 | 0.4876 |

Test MAE per window:

| Model | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| HAR-X long | 0.4476 | 0.4217 | 0.4467 | 0.4299 | 0.4473 |
| PatternDecoder, year | 0.4459 | 0.4204 | 0.4480 | 0.4334 | 0.4468 |
| DecoderOnlyTransformer, year | 0.4452 | 0.4219 | 0.4500 | 0.4322 | 0.4478 |
| Transformer, year | 0.4478 | 0.4222 | 0.4505 | 0.4325 | 0.4486 |
| DecoderOnlyTransformer, 30 days | 0.4481 | 0.4225 | 0.4516 | 0.4332 | 0.4518 |
| PatternDecoder, 30 days | 0.4446 | 0.4247 | 0.4510 | 0.4347 | 0.4523 |
| Transformer, 30 days | 0.4500 | 0.4249 | 0.4536 | 0.4341 | 0.4520 |
| HAR-X | 0.4514 | 0.4252 | 0.4517 | 0.4340 | 0.4526 |
| persistence | 0.5623 | 0.5379 | 0.5475 | 0.5408 | 0.5543 |

## Findings

1. **H1 is not confirmed.** The PatternDecoder with a year of memory does not beat the other neural model chosen on validation: on the SDAX it is slightly worse than the Transformer with a year (MAE +0.0003, one-sided p = 0.797), on the FTSE 250 slightly better than the decoder-only Transformer with a year (-0.0005, p = 0.081). H2 is not confirmed either: HAR-X long, the linear model with the same year, is at least as good on both panels (p = 0.999 and 0.584).
2. **A year of memory helps every architecture.** On both panels and on the synthetic panel, each architecture forecasts better with a year than with 30 days (MAE 0.45 % to 1.33 % lower, p < 0.001 throughout), about as much as the linear model gains from the same year (HAR-X long against HAR-X: 0.51 % to 1.08 %).
3. **The LSTM is not the better memory.** With the same year, the attention encoder (SDAX) or the embedded memory itself (FTSE 250) does about as well as the LSTM; the differences between the three memories are smaller than the gain from the year, and on the synthetic panel all three reach 4 to 5 % of the oracle's gain.
4. **The neural models only catch up with the linear model.** HAR-X long is the best forecast on both panels and, after the oracle, on the synthetic panel. On the FTSE 250 the year versions beat plain HAR-X (by 0.6 % to 0.9 %; PatternDecoder p = 0.009), and the PatternDecoder with a year comes within 0.07 % of HAR-X long: it has the lowest MAE of all models on the days without a spike (0.3485 against 0.3507) but larger errors on spike days (1.074 against 1.057). On the SDAX the year versions only match HAR-X.
5. **No model anticipates the spikes.** On spike days all models but persistence miss by 1.06 to 1.09 in log volume on both panels; on the synthetic panel, where the oracle more than halves that error, the models with a year are barely better than HAR-X (0.435 to 0.438 against 0.442). With the MAE loss a spike only pays off when its timing is almost certain, and the models do not learn the timing from a few hundred examples.
6. **What follows:** a year of history makes the PatternDecoder better, but no more than the other architectures and no more than a linear model with the same year: the gain comes from the information in the year, not from the recurrent memory. Across the studies of this repository the PatternDecoder remains a competitive Transformer, not a better one.

`long_memory.csv` holds the pooled results of the three data sets, `long_memory_windows.csv` the results per window.

## Reproduce

```bash
# positive control, then the panels
gh workflow run walk-forward.yml -f ticker='SYNTH-EVENT-PANEL' -f overrides='{"study": "long_memory"}' -f seeds='[1, 2]' -f windows='[0.5, 0.6, 0.7, 0.8, 0.9]'
gh workflow run walk-forward.yml -f ticker='SDAX-PANEL' -f overrides='{"study": "long_memory"}' -f seeds='[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]' -f windows='[0.5, 0.6, 0.7, 0.8, 0.9]'
gh workflow run walk-forward.yml -f ticker='FTSE250-PANEL' -f overrides='{"study": "long_memory"}' -f seeds='[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]' -f windows='[0.5, 0.6, 0.7, 0.8, 0.9]'
```
