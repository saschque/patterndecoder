# Summary: is the PatternDecoder better than other Transformers?

This repository compares the PatternDecoder, a Transformer decoder whose cross-attention reads the states of an LSTM, with the Transformer, the decoder-only Transformer, Informer, Autoformer and their variants. Fourteen studies looked for a setting in which the PatternDecoder forecasts better than the other models: daily and weekly returns, volatility, trading volume, the cross section of German and UK stocks, synthetic series with known patterns, the ETT benchmarks of long forecasts and 100 series of electricity consumption and road traffic. Every comparison used walk-forward test windows or the standard splits, several seeds and benchmarks. The confirmatory runs of the positive control and the daily cross section, and every study from the weekly horizon on, had their hypotheses and tests fixed before the first run, and most hypotheses had to hold on a second data set. This page collects the results of all studies.

## The answer

In one setting, yes. In long univariate forecasts with segment tokens, the PatternDecoder whose LSTM reads segments of 24 hours (PatternDecoderSeg) beats the Transformer with the same segments. On the ETT benchmarks this lead was small and not consistent (10 of 16 tasks, -1.1 %); a confirmation designed before its runs found it on 76 of 100 new series of electricity consumption and road traffic (59 were needed; one-sided sign test p < 0.0001; MSE 5.9 % lower), clearly on Traffic (47 of 50 series) and narrowly on Electricity (29 of 50). PatternDecoderSeg also beats SegRNN, an RNN over the same segments without attention, on 80 of the 100 series. Both models read the same segment tokens, so this lead comes from the architecture. In the same setting, however, a linear model is far better than every neural model: it has the lowest MSE in 382 of the 400 series and horizons, and the MSE of PatternDecoderSeg is 21 % higher.

Everywhere else, the PatternDecoder is a competitive Transformer, often near the top, but not a better one. Of the seven earlier pre-registered hypotheses that a PatternDecoder variant forecasts better than the other neural models, two held. On a synthetic series with a recurring pattern, the PatternDecoder learned the largest share of the pattern, with new seeds, but by a very small margin (21 % of the oracle's advantage against 20 % for the decoder-only Transformer) and without a significance test. In the daily cross section of the FTSE 250, the variant with a dense token embedding beat the Transformer (one-sided p = 0.024); the embedding control then showed that this lead comes from the dense embedding, which gives the Transformer the same lead. Over the 37 pre-registered comparisons of these studies with the best other neural model, the smallest one-sided p-value is 0.005; corrected for the number of comparisons it is 0.19 (see below).

## The studies

| Study | Data | Question | Design fixed before the runs | Result for the PatternDecoder |
|---|---|---|---|---|
| Seeds and layers (`seed_layer_study.md`) | DAX daily returns | Does the PatternDecoder win over seeds and layer counts? | No | All 13 models are close to the zero forecast; the PatternDecoder is last (-0.11 % in MAE), its variants without LSTM, convolution or cross-attention slightly ahead. |
| Walk-forward (`walk_forward.md`) | DAX and S&P 500 daily returns | Skill over five test windows? | No | No model has skill beyond the drift; the PatternDecoder is 10th of 13 on the S&P 500. |
| Positive control (`positive_control.md`) | Synthetic AR, pattern and cycle series | Can the models learn a known signal? | Confirmation on the pattern series | Only with the last step as readout; the variant without convolution learns most of the AR signal (up to 76 % of the oracle's advantage); on the pattern series the PatternDecoder learns the largest share, confirmed with new seeds by a very small margin (21 % against 20 %). |
| Volatility (`volatility.md`) | DAX and S&P 500 | A persistent, predictable target | No | HAR is best; every neural model is significantly worse; the PatternDecoder ranks 7th and 9th. |
| Trading volume (`volume.md`) | DAX and S&P 500 | Calendar patterns and persistence | No | HAR-X is best; every model is significantly worse; the PatternDecoder ranks 5th and 8th. |
| RevIN (`revin.md`) | Volume and volatility | Instance normalization | No | RevIN improves all models; the variant with a dense embedding is the best model for volume, 1.0 % behind HAR-X on the S&P 500. |
| Daily cross section (`cross_section.md`) | DAX, SDAX, FTSE 250 panels | Ranking stocks by their next-day return | Confirmation on the FTSE 250 | No signal on the DAX; on the SDAX the five best models are PatternDecoder variants; on the FTSE 250 the dense-embedding variant beats the Transformer (p = 0.024), the PatternDecoder itself ranks 6th. |
| Weekly horizon (`weekly.md`) | DAX five-day returns | Is a week more predictable? | Yes | No model beats the benchmarks. |
| Weekly cross section (`weekly_cross_section.md`) | SDAX, FTSE 250 | Five-day ranking, weekly portfolio | Yes | The dense-embedding variant ranks stocks (H1) and beats the regression benchmark (H2), but not the best other neural model (all p >= 0.10). |
| Embedding control (`embedding_control.md`) | Volume on four markets, both panels | PatternDecoder or its embedding? | Yes | The lead comes from the dense embedding; with the same embedding the Transformer is as good. |
| Per-model tuning (`model_tuning.md`) | Both panels, volume | Every model tuned on validation | Yes | Tuning narrows the gaps; the PatternDecoder does not beat the best other model. |
| Long memory (`long_memory.md`) | Volume of single stocks, both panels | The LSTM reads a year | Yes | A year helps every architecture about equally; the linear model with the same year is best. |
| ETT benchmark (`ett_benchmark.md`) | ETTh1, ETTh2, ETTm1, ETTm2 | Long forecasts, segment tokens | Yes | With segments the PatternDecoder is slightly ahead of the Transformer (10 of 16 tasks, -1.1 %), but not consistently; the linear model is best in 12 of 16 tasks. |
| Segment confirmation (`segment_confirmation.md`) | 50 series each of Electricity and Traffic | Does the segment lead hold on new data? | Yes | Confirmed: PatternDecoderSeg beats the Transformer with the same segments on 76 of 100 series (-5.9 %) and SegRNN on 80; the linear model is best in 382 of 400 series and horizons. |

## The pre-registered hypotheses

| Study | Hypothesis | Result | Held |
|---|---|---|---|
| Positive control | With new seeds, the PatternDecoder has the highest oracle share of the 13 models on the pattern series | 21 % against 20 % for the decoder-only Transformer (no significance test) | Yes, by a very small margin |
| Daily cross section | On the FTSE 250, the dense-embedding variant has a higher IC than the model chosen on validation | +0.005 against the Transformer, one-sided p = 0.024 | Yes, explained later by the embedding |
| Weekly horizon | A model beats one of the benchmarks (zero, median, last week) by the pre-registered criterion | No model, in either period (from 1990 and from 2021) | No |
| Weekly cross section | H1: the dense-embedding variant has a positive IC on both panels | IC 0.031 and 0.040, p <= 0.012 | Yes |
| | H2: it beats the regression benchmark chosen on validation on both panels | p <= 0.039 (weak on the SDAX) | Yes |
| | Secondary: a PatternDecoder variant beats the best other neural model | all one-sided p >= 0.10 | No |
| Embedding control | H1: the dense-embedding variant beats the best original non-PatternDecoder model on two new markets | Nasdaq-100 p = 0.033, Nikkei 225 p = 0.960 | No |
| | H2: it beats the better control with the same embedding on both | p = 0.468 and 0.494 | No |
| Per-model tuning | H1: the PatternDecoder variant chosen on validation beats the other model chosen on validation on both panels | p = 0.610 and 0.168 | No |
| Long memory | H1: the PatternDecoder with a year beats the other neural model chosen on validation on both panels | p = 0.797 and 0.081 | No |
| | H2: it beats the linear model with the same year on both | p = 0.999 and 0.584 | No |
| ETT benchmark | H1: the PatternDecoder variant chosen on validation beats the other neural model chosen on validation in at least 13 of 16 tasks | 9 of 16 | No |
| | H2: it beats the linear model in at least 13 of 16 tasks | 4 of 16 | No |
| Segment confirmation | H1: PatternDecoderSeg beats the Transformer with the same segments on at least 59 of 100 new series | 76 of 100 (Electricity 29 of 50, Traffic 47 of 50), sign test p < 0.0001 | Yes |
| | H2: it beats SegRNN, an RNN over the same segments, on at least 59 of the 100 series | 80 of 100, p < 0.0001 (SegRNN with the study's small settings) | Yes |

## A combined test

The studies before the segment confirmation tested 37 pre-registered comparisons of a PatternDecoder variant with the best other neural model, chosen on validation: 9 as primary hypotheses (the daily cross section, the embedding control on the two new markets for H1 and H2, the per-model tuning and the long memory on both panels) and 28 as secondary tests (the weekly cross section, the embedding control on the other markets and panels, the tuning for volume, and the 16 ETT tasks). The tests share data and are not independent, so the combined test is the smallest one-sided p-value corrected by Bonferroni, which is valid under any dependence:

- over all 37 comparisons, the smallest p-value is 0.005 (ETTh2, 192 steps); corrected, 0.19;
- over the 9 primary comparisons, the smallest is 0.024 (FTSE 250 daily cross section); corrected, 0.22.

Neither is significant. (The hypothesis of the positive control is a ranking without a p-value and is not part of this test.) Five of the 37 p-values are below 0.05, where 1.9 would be expected by chance. Three of these five compare the dense-embedding variant with models that lack its embedding (the FTSE 250 cross section, the Nasdaq-100 and the S&P 500 in the embedding control); with the same embedding, none of the six tests of the embedding control is below 0.05. The other two are ETT tasks (ETTh1 at 96 steps and ETTh2 at 192 steps).

The segment confirmation adds two primary comparisons, with fixed models instead of the model chosen on validation: one-sided sign-test p-values of 9.1e-8 for H1 (the Transformer with the same segments) and 5.6e-10 for H2 (SegRNN). With them, the smallest of the 39 p-values, corrected by Bonferroni, is 2.2e-8 (H1 alone: 3.5e-6), and the combined test is significant; it rests on the segment setting alone. Against the other neural model chosen on validation in each series and horizon, as in the earlier studies, PatternDecoderSeg wins on 71 of the 100 series (sign test p = 1.6e-5; not pre-registered).

## What made a difference

The choices around the architectures moved the results far more than the architectures themselves:

- **The readout.** With the mean over all steps, the models hardly learned the signals of the synthetic series; with the last step, most learned the AR signal (`positive_control.md`).
- **RevIN.** For volume on the S&P 500, it narrowed the gap of the neural models to HAR-X from 52 % to 83 % to 1 % to 11 % (`revin.md`).
- **The token embedding.** A dense instead of a convolutional embedding gave the only repeated lead of a PatternDecoder variant, and the same lead to the Transformer (`embedding_control.md`).
- **Settings per model.** Tuning improved every model for volume and 16 of 22 on the panels and narrowed the gaps between the architectures (`model_tuning.md`).
- **Segments.** On the ETT data, reading segments of 24 steps lowered the MSE of the PatternDecoder by 14.8 % and of the Transformer by 12.2 % on average, more than ten times the difference between the two (`ett_benchmark.md`). With segments, the PatternDecoder's LSTM then made a difference of its own: 5.9 % against the Transformer with the same segments on 100 new series (`segment_confirmation.md`).
- **Linear benchmarks.** Where there was a strong signal, HAR, HAR-X or a linear model was the best forecast or about as good as the best neural model: for volatility and volume, for the volume of single stocks with a year of history, in 12 of the 16 ETT tasks, and in 382 of the 400 series and horizons of the segment confirmation.

## Conclusion

Across returns, volatility, volume and the cross section of stocks, the PatternDecoder is a competitive Transformer but not a better one: the LSTM that distinguishes it adds little over an attention encoder or the embedding itself, whether it reads 30 days or a year. Where it reads the segments of a long series, it does add something: in long univariate forecasts with segment tokens, the PatternDecoder beats the Transformer with the same tokens and an RNN over the segments, as pre-registered and on new data, by about 6 % in MSE, clearly on road traffic and narrowly on electricity. That is the use case of the architecture that this repository was looking for, with the limit that a linear model is still better than all the neural models there, as in the literature. The results come with the limits of the setup: daily data from Yahoo Finance (with survivorship in the stock panels), small models trained on CPUs (for the long forecasts, one model per series and at most 10 epochs), one set of settings per study (tuned per model in one of them), and test periods of a few years.
