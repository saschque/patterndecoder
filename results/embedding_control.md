# Embedding control: the PatternDecoder or its dense token embedding?

Results of `patterndecoder/embedding_control.py`, computed with the manually started workflow "Walk-forward evaluation" (overrides with `"study": "embedding_control"`) on 30 November 2026. PatternDecoderNoConvBlock was the only model that led repeatedly: in trading volume with RevIN (`revin.md`) and in the daily cross section (`cross_section.md`). It differs from the other models in two ways: like every PatternDecoder, an LSTM over the inputs takes the place of the encoder; unlike every other model, it embeds each day by a dense projection instead of a convolution over neighbouring days. The study separates the two. Its design was committed in the docstring of the module before the first run:

- **Control models:** TransformerNoConvBlock and DecoderOnlyTransformerNoConvBlock, the Transformer and the decoder-only Transformer with the dense token embedding of PatternDecoderNoConvBlock (`models/controls/`). With the Transformer, the decoder-only Transformer and the PatternDecoder each in both versions, embedding and architecture vary independently.
- **Trading volume with RevIN** as in `revin.md` (`{"series": "log_volume", "input_scale": 1, "revin": true}`), the 13 models and the two controls, ten new seeds (11 to 20), the five walk-forward windows: on two new markets, the first two of the candidates Nasdaq-100, Nikkei 225, FTSE 100 and CAC 40 with a reported volume on at least 99 % of the trading days, and on the DAX and the S&P 500 again.
- **Daily cross section** as in `cross_section.md` on the SDAX and FTSE 250 panels, with the six models of the 3 x 2 design and the new seeds.
- **H1 (replication):** on both new markets, PatternDecoderNoConvBlock has a lower MAE than the best of the seven non-PatternDecoder models of the earlier studies, chosen on the validation MAE.
- **H2 (architecture, not embedding):** on both new markets, PatternDecoderNoConvBlock has a lower MAE than the better of the two controls, chosen on the validation MAE.
- One-sided Diebold-Mariano tests of the pooled seed-ensemble forecasts at p < 0.05; secondary: H2 on the DAX, the S&P 500 and (with the IC) the two panels, and the effect of the dense embedding for each architecture (two-sided tests).

**Choice of the markets.** The data job reported volume on 100 % of the days for the Nasdaq-100 and the Nikkei 225, 99.9 % for the FTSE 100 and 97.1 % for the CAC 40. By the rule, the Nasdaq-100 and the Nikkei 225 were used, and the runs of the other two were stopped before any model was trained. One FTSE 250 job failed while installing the dependencies (a runner problem) and was re-run with the same seed and window.

## The hypotheses

| Market | H1: against the best original model | H2: against the better control |
|---|---|---|
| Nasdaq-100 | Transformer_Conv: -2.34 %, p = 0.033 (holds) | TransformerNoConvBlock: -0.02 %, p = 0.468 |
| Nikkei 225 | Transformer_Conv: +2.28 %, p = 0.960 | TransformerNoConvBlock: -0.01 %, p = 0.494 |
| DAX (secondary) | Transformer_Conv: -1.25 %, p = 0.129 | TransformerNoConvBlock: -0.30 %, p = 0.241 |
| S&P 500 (secondary) | DecoderOnlyTransformer_Conv: -2.91 %, p = 0.008 | TransformerNoConvBlock: -0.27 %, p = 0.241 |
| SDAX (secondary, IC) | - | TransformerNoConvBlock: +0.0052, p = 0.053 |
| FTSE 250 (secondary, IC) | - | TransformerNoConvBlock: -0.0011, p = 0.746 |

Difference in MAE (negative: PatternDecoderNoConvBlock better) or in IC (positive: better), with the reference chosen on the validation data and one-sided p-values.

## The effect of the dense embedding

| Data | Transformer | Decoder-only Transformer | PatternDecoder |
|---|---|---|---|
| Volume Nasdaq-100 (MAE) | -2.20 % (p = 0.076) | -1.88 % (0.118) | -1.57 % (0.183) |
| Volume Nikkei 225 (MAE) | +1.60 % (0.102) | +1.18 % (0.309) | +0.64 % (0.582) |
| Volume DAX (MAE) | -0.62 % (0.568) | -1.77 % (0.095) | -1.56 % (0.135) |
| Volume S&P 500 (MAE) | -2.22 % (0.042) | -2.32 % (0.026) | -2.44 % (0.023) |
| Cross section SDAX (IC) | +0.0028 (0.580) | +0.0245 (0.001) | +0.0149 (0.002) |
| Cross section FTSE 250 (IC) | +0.0151 (< 0.001) | +0.0119 (0.022) | +0.0070 (0.006) |

Dense minus convolutional embedding, two-sided p-values.

## Trading volume

MAE of the seed ensembles against HAR-X, pooled over the five test windows (rank among the 16 forecasts in brackets; persistence, EWMA and HAR are left out):

| Model | Nasdaq-100 | Nikkei 225 | DAX | S&P 500 |
|---|---|---|---|---|
| PatternDecoderNoConvBlock | -2.48 % (1) | +3.04 % (10) | +9.12 % (2) | +0.65 % (2) |
| HARX | +0.00 % (12) | +0.00 % (1) | +0.00 % (1) | +0.00 % (1) |
| PatternDecoder_Conv | -1.00 % (6) | +1.89 % (4) | +10.09 % (5) | +3.06 % (5) |
| TransformerNoConvBlock | -2.46 % (2) | +3.05 % (11) | +9.45 % (4) | +0.92 % (4) |
| DecoderOnlyTransformerNoConvBlock | -2.42 % (3) | +3.49 % (13) | +9.45 % (3) | +0.80 % (3) |
| Transformer | -0.27 % (10) | +1.43 % (3) | +10.13 % (6) | +3.21 % (8) |
| DecoderOnlyTransformer_Conv | -1.06 % (5) | +2.23 % (5) | +10.54 % (8) | +3.67 % (10) |
| PatternDecoder | -0.92 % (7) | +2.39 % (7) | +10.86 % (9) | +3.17 % (6) |
| Transformer_Conv | -0.14 % (11) | +0.75 % (2) | +10.50 % (7) | +4.04 % (11) |
| DecoderOnlyTransformer | -0.56 % (9) | +2.28 % (6) | +11.42 % (12) | +3.19 % (7) |
| Transformer_Logsparse | -1.09 % (4) | +2.75 % (8) | +11.30 % (11) | +4.43 % (12) |
| PatternDecoderNoLstmBlock | -0.71 % (8) | +2.80 % (9) | +11.00 % (10) | +3.37 % (9) |
| PatternDecoderBlockNoCrossAttention | +0.73 % (13) | +3.21 % (12) | +11.74 % (14) | +6.05 % (13) |
| Informer | +1.18 % (14) | +3.63 % (14) | +11.64 % (13) | +6.97 % (14) |
| Autoformer | +3.51 % (15) | +6.20 % (16) | +15.21 % (15) | +11.31 % (15) |
| PatternDecoder_Autocorr | +3.75 % (16) | +6.00 % (15) | +15.51 % (16) | +11.61 % (16) |

## Daily cross section

IC of the seed ensembles, pooled over the five test windows (benchmarks Reversal and Linear as in `cross_section.md`):

| Model | IC SDAX | IC FTSE 250 |
|---|---|---|
| PatternDecoderNoConvBlock | 0.0404 | 0.0427 |
| DecoderOnlyTransformerNoConvBlock | 0.0386 | 0.0401 |
| TransformerNoConvBlock | 0.0352 | 0.0438 |
| Reversal | 0.0338 | 0.0361 |
| Transformer | 0.0324 | 0.0287 |
| Linear | 0.0275 | 0.0286 |
| PatternDecoder | 0.0254 | 0.0357 |
| DecoderOnlyTransformer | 0.0141 | 0.0282 |

## Findings

1. **H1 is not confirmed.** PatternDecoderNoConvBlock beats the best original model on the Nasdaq-100 (-2.3 %, p = 0.033) and, as before, on the S&P 500, but not on the Nikkei 225 (+2.3 %), where HAR-X and the Transformer with convolutional attention lead.
2. **H2 is not confirmed, and there is no sign of a PatternDecoder advantage.** On every data set, PatternDecoderNoConvBlock and the Transformer with the same dense embedding are within 0.3 % in MAE and 0.006 in IC; on the FTSE 250 the Transformer is slightly ahead.
3. **The earlier lead came from the dense token embedding.** It helps all three architectures in the daily cross section (IC +0.003 to +0.025, five of six differences significant) and in volume on three of four markets (MAE -0.6 % to -2.4 %, significant for all three architectures on the S&P 500), but not on the Nikkei 225 (+0.6 % to +1.6 %, not significant). On the Nasdaq-100, the DAX and the S&P 500 the three models with the dense embedding take the first three places among the neural models.
4. **This also explains the confirmation in the cross section.** PatternDecoderNoConvBlock beat the Transformer with the convolutional embedding (`cross_section.md`); against the Transformer with the same dense embedding it does not.
5. **HAR-X remains the forecast to beat for volume.** It is best on the DAX, the Nikkei 225 and the S&P 500; the models with the dense embedding are 0.7 % to 0.9 % behind it on the S&P 500 and 2.4 % ahead on the Nasdaq-100, neither significant.
6. **What can be claimed:** not that the PatternDecoder beats other Transformers, but a design finding: the convolutional token embedding of the Informer code base, which all other models here use, works worse than embedding each day by itself, across architectures, in the cross section and in most volume markets.

## Reproduce

```bash
gh workflow run walk-forward.yml -f ticker='^NDX' -f overrides='{"series": "log_volume", "input_scale": 1, "revin": true, "study": "embedding_control"}' -f seeds='[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]'
# the same for ^N225, ^GDAXI and ^GSPC; the cross section:
gh workflow run walk-forward.yml -f ticker='SDAX-PANEL' -f overrides='{"study": "embedding_control"}' -f seeds='[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]'
gh workflow run walk-forward.yml -f ticker='FTSE250-PANEL' -f overrides='{"study": "embedding_control"}' -f seeds='[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]'
```

`embedding_control.csv` holds the pooled results of all six data sets (column `market`).
