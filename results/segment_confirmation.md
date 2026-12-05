# Segment confirmation: the PatternDecoder's segment lead on new data

Results of `patterndecoder/segment_confirmation.py`, computed with GitHub Actions on 3 December 2026 (workflow runs 47064610470 for Electricity, 47064634718 for Traffic and 47096895824 for both together). With one token per segment of 24 steps instead of one per step, the PatternDecoder (PatternDecoderSeg: its LSTM reads the segments, its decoder the segment embeddings) had a lower MSE than the Transformer with the same segment tokens (TransformerSeg) in 10 of the 16 tasks of the ETT benchmarks of long forecasts (ETTh1, ETTh2, ETTm1 and ETTm2 at four horizons; -1.1 % on average), a comparison found among several and reported without a hypothesis. That could have been chance. This study tests the lead on new data, with 100 series instead of four data sets, and adds SegRNN, a GRU over the same segments without attention, to ask whether the PatternDecoder's attention adds anything to a recurrent model over segments. Its design was committed in the docstring of the module before the first run (commit de27939 of the development branch `analysis/segment-confirmation`); the code of this repository is a standalone version of that code, and a run with it gives the same results (see the replication below):

- **Data:** two hourly data sets of Lai et al. (2018) that are standard benchmarks of long forecasts besides ETT: Electricity, the consumption of 321 clients from 2012 to 2014 (26,304 hours), and Traffic, the occupancy of 862 road sensors in the San Francisco Bay Area (17,544 hours). The standard splits of Autoformer (70 % of the hours for training, 10 % for validation, 20 % for testing), each series standardized with its training part.
- **Series:** 50 per data set, drawn at random with a fixed seed among the series whose longest run of equal values lasts at most a week (316 of the 321 and 860 of the 862 series); each series is forecast on its own, with one model per series.
- **Task:** from the last 336 hours, the next 96, 192, 336 or 720 hours, for every window of the test part; MSE and MAE on the standardized scale.
- **Models:** PatternDecoderSeg (`patterndecoder/patterndecoder.py`), TransformerSeg (`patterndecoder/transformer.py`) and SegRNN (Lin et al. 2023, `patterndecoder/segrnn.py`) in the paper's variant that forecasts the segments of the horizon in parallel (model files in `models/segments/`); all three with segments of 24 hours and the same settings (one encoder and one decoder layer, d_model 64, feed-forward width 256, 4 heads, dropout 0.3, learning rate 5e-4, batch size 128, MSE loss, RevIN, last-step readout, at most 10 epochs with early stopping). Benchmarks: the linear model with the ridge penalty chosen on validation, the last day repeated, the last value repeated.
- **Runs:** three seeds per data set and horizon; a model's MSE on a series and horizon is the mean over its seeds.
- **Criterion:** a model wins a series against another if the geometric mean over the four horizons of the ratio of their MSEs is below 1.
- **H1 (primary):** PatternDecoderSeg wins against TransformerSeg on at least 59 of the 100 series (one-sided sign test at 5 %; if a series is won with the probability 0.625 of the ETT benchmarks, the test finds that with a probability of 80 %). **H2:** the same against SegRNN. The series of a data set share their hours, so the p-values are approximate.

All 24 jobs (two data sets, four horizons and three seeds; each job trained the three models on the 50 series of its data set) ran without failure, and a run with the horizon 0 summarized both runs together; every model has three seeds on every series and horizon.

## The hypotheses

Both hold.

| Hypothesis | Series won | Electricity | Traffic | Geometric mean of the MSE ratio | Sign test p | Wilcoxon p |
|---|---|---|---|---|---|---|
| H1: PatternDecoderSeg against TransformerSeg | 76 of 100 | 29 of 50 | 47 of 50 | -5.9 % | < 0.0001 | < 0.0001 |
| H2: PatternDecoderSeg against SegRNN | 80 of 100 | 34 of 50 | 46 of 50 | -7.9 % | < 0.0001 | < 0.0001 |

59 of the 100 series were needed; the p-values are one-sided (the first model better). The sign test p-values are 9.1e-08 for H1 and 5.6e-10 for H2.

## All pairs over the series

| Comparison | Series won | Electricity | Traffic | Geometric mean of the MSE ratio | Median | Sign test p | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| PatternDecoderSeg against TransformerSeg | 76 of 100 | 29 of 50 | 47 of 50 | -5.9 % | -2.1 % | < 0.0001 | < 0.0001 |
| PatternDecoderSeg against SegRNN | 80 of 100 | 34 of 50 | 46 of 50 | -7.9 % | -5.8 % | < 0.0001 | < 0.0001 |
| TransformerSeg against SegRNN | 73 of 100 | 32 of 50 | 41 of 50 | -2.1 % | -3.6 % | < 0.0001 | < 0.0001 |
| PatternDecoderSeg against Linear (least squares) | 3 of 100 | 2 of 50 | 1 of 50 | +21.3 % | +19.4 % | 1.0000 | 1.0000 |
| TransformerSeg against Linear (least squares) | 4 of 100 | 3 of 50 | 1 of 50 | +28.9 % | +24.9 % | 1.0000 | 1.0000 |
| SegRNN against Linear (least squares) | 4 of 100 | 3 of 50 | 1 of 50 | +31.7 % | +27.5 % | 1.0000 | 1.0000 |

The ratios compare the first model's MSE with the second's (below 0 %: the first model is better); the geometric mean and the median are over the 100 series, each the geometric mean over the four horizons.

Mean rank over the 400 series and horizons (1 = lowest MSE): Linear (least squares) 1.12, PatternDecoderSeg 2.46, TransformerSeg 2.99, SegRNN 3.54, Last day repeated 4.94, Last value repeated 5.96. The linear model has the lowest MSE in 382 of the 400, SegRNN in 8, TransformerSeg in 6, PatternDecoderSeg in 3 and the last day repeated in 1.

## Series won per data set and horizon

Number of the 50 series on which the first model has the lower MSE, with the geometric mean of the MSE ratio in brackets:

| Comparison | Electricity 96 | Electricity 192 | Electricity 336 | Electricity 720 | Traffic 96 | Traffic 192 | Traffic 336 | Traffic 720 |
|---|---|---|---|---|---|---|---|---|
| PatternDecoderSeg against TransformerSeg | 33 (-5.9 %) | 26 (-4.1 %) | 26 (-3.5 %) | 26 (-3.8 %) | 45 (-9.3 %) | 48 (-7.0 %) | 47 (-6.2 %) | 47 (-7.2 %) |
| PatternDecoderSeg against SegRNN | 35 (-3.5 %) | 38 (-2.7 %) | 34 (-1.3 %) | 31 (-0.8 %) | 47 (-11.9 %) | 47 (-14.0 %) | 45 (-13.5 %) | 41 (-13.9 %) |
| TransformerSeg against SegRNN | 36 (+2.6 %) | 37 (+1.4 %) | 37 (+2.3 %) | 28 (+3.2 %) | 37 (-2.8 %) | 44 (-7.5 %) | 43 (-7.8 %) | 38 (-7.2 %) |
| PatternDecoderSeg against Linear (least squares) | 1 (+16.7 %) | 1 (+16.3 %) | 2 (+16.1 %) | 6 (+10.1 %) | 0 (+29.6 %) | 1 (+28.0 %) | 1 (+28.5 %) | 1 (+26.7 %) |
| TransformerSeg against Linear (least squares) | 1 (+24.0 %) | 1 (+21.2 %) | 3 (+20.3 %) | 6 (+14.6 %) | 0 (+42.9 %) | 1 (+37.7 %) | 1 (+37.0 %) | 1 (+36.5 %) |
| SegRNN against Linear (least squares) | 1 (+20.9 %) | 2 (+19.6 %) | 3 (+17.6 %) | 5 (+11.0 %) | 0 (+47.0 %) | 0 (+48.9 %) | 1 (+48.5 %) | 1 (+47.2 %) |

## Mean MSE (MAE) over the 50 series

### Electricity

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Linear (least squares) | 0.1542 (0.2349) | 0.1765 (0.2505) | 0.1977 (0.2688) | 0.2485 (0.3066) |
| PatternDecoderSeg | 0.1843 (0.2637) | 0.2093 (0.2807) | 0.2366 (0.3009) | 0.2672 (0.3336) |
| SegRNN | 0.1886 (0.2721) | 0.2109 (0.2885) | 0.2327 (0.3057) | 0.2735 (0.3385) |
| TransformerSeg | 0.2080 (0.2783) | 0.2248 (0.2907) | 0.2485 (0.3101) | 0.2860 (0.3446) |
| Last day repeated | 0.3657 (0.3320) | 0.3468 (0.3299) | 0.3735 (0.3496) | 0.4243 (0.3847) |
| Last value repeated | 1.5916 (0.9286) | 1.6036 (0.9352) | 1.6299 (0.9472) | 1.6682 (0.9653) |

### Traffic

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Linear (least squares) | 0.3234 (0.2751) | 0.3507 (0.2843) | 0.3748 (0.2935) | 0.4214 (0.3158) |
| PatternDecoderSeg | 0.4175 (0.3520) | 0.4315 (0.3554) | 0.4588 (0.3665) | 0.5014 (0.3856) |
| TransformerSeg | 0.4570 (0.3679) | 0.4595 (0.3664) | 0.4840 (0.3760) | 0.5323 (0.3985) |
| SegRNN | 0.4687 (0.3736) | 0.4926 (0.3816) | 0.5175 (0.3896) | 0.5630 (0.4082) |
| Last day repeated | 0.9016 (0.4705) | 0.8130 (0.4354) | 0.8671 (0.4541) | 0.9266 (0.4749) |
| Last value repeated | 2.2897 (1.0621) | 2.3198 (1.0700) | 2.3604 (1.0793) | 2.4123 (1.0869) |

## Checks not fixed in the design

- **Each seed alone.** With the MSE of a single seed, PatternDecoderSeg wins against TransformerSeg on 75, 71 and 80 of the 100 series (seeds 1, 2 and 3; -5.7 % to -6.1 %) and against SegRNN on 81, 81 and 78. It is below TransformerSeg with all three seeds in 246 of the 400 series and horizons and with none in 54.
- **Each data set alone.** On Traffic, PatternDecoderSeg wins against TransformerSeg on 47 of 50 series (sign test p < 0.0001); on Electricity on 29 of 50 (p = 0.16, Wilcoxon p = 0.067), with a median ratio of -0.4 % against a geometric mean of -4.3 %: there a minority of series with large gains carries the lead. Against SegRNN it wins 34 of 50 series on Electricity (p = 0.008) and 46 of 50 on Traffic.
- **The other model chosen on validation.** Against the other neural model with the lower validation MSE in each series and horizon (TransformerSeg in 294 of the 400, SegRNN in 106), PatternDecoderSeg wins on 71 of the 100 series (Electricity 25, Traffic 46; -3.4 %). PatternDecoderSeg itself has the lowest validation MSE of the three neural models in 254 of the 400 series and horizons.

## Findings

1. **H1 is confirmed.** On new data, PatternDecoderSeg has a lower MSE than the Transformer with the same segment tokens on 76 of the 100 series (59 were needed; one-sided sign test p < 0.0001), by 5.9 % on average, more than the 1.1 % of the ETT benchmarks. The lead holds with each seed alone (71 to 80 of 100 series) and at every horizon on Traffic (45 to 48 of 50 series). On Electricity it is narrow: 29 of 50 series, not significant on its own (p = 0.16), with a median ratio of -0.4 %.
2. **H2 is confirmed, with two caveats.** PatternDecoderSeg beats SegRNN on 80 of the 100 series (-7.9 %): a recurrent memory over the segments that the decoder reads with attention is better than a recurrent model over the same segments without attention. The two models differ in more than the attention (an LSTM instead of a GRU, the readout of the last token instead of SegRNN's parallel decoding), so this is not an ablation of the attention alone. And SegRNN ran with the shared settings of the study (d_model 64, at most 10 epochs), much smaller than in its paper, and was the weakest neural model here (TransformerSeg beats it on 73 of 100 series): the PatternDecoder is better under the same small budget, which does not mean that it beats SegRNN as tuned by its authors.
3. **The linear model is far better than all three.** It has the lowest MSE in 382 of the 400 series and horizons (mean rank 1.12) and beats PatternDecoderSeg on 97 of the 100 series; the MSE of PatternDecoderSeg is 21 % higher on average (10 % to 17 % on Electricity, 27 % to 30 % on Traffic, depending on the horizon). Zeng et al. (2023) found the same for linear models against Transformers. The neural models here are small and trained on one series each for at most 10 epochs; the literature usually trains one model on all series of a data set.
4. **What follows:** in univariate long forecasts with segment tokens, the PatternDecoder's LSTM over the segments, read by the decoder's cross-attention, is better than an attention encoder over the same segments, as pre-registered and on new data. Both models read the same segment tokens, so the lead comes from the architecture. It is a lead among the neural models, not over the linear model, and it is clear on Traffic and narrow on Electricity.

The series of the study (column numbers of the data files, counting from 0):

- Electricity: 0, 1, 2, 4, 6, 8, 9, 11, 20, 24, 26, 38, 48, 52, 72, 79, 81, 83, 91, 115, 124, 131, 139, 142, 148, 156, 161, 164, 165, 166, 171, 172, 180, 181, 196, 197, 206, 208, 212, 218, 227, 228, 230, 237, 254, 255, 257, 262, 271, 276
- Traffic: 2, 4, 7, 13, 18, 24, 28, 33, 61, 68, 75, 106, 143, 147, 220, 222, 231, 251, 255, 330, 344, 360, 409, 415, 416, 451, 459, 464, 465, 500, 518, 523, 530, 534, 556, 559, 575, 603, 613, 642, 667, 679, 690, 712, 717, 729, 752, 778, 802, 858

`segment_confirmation.csv` holds the MSE, MAE and validation MSE (means over the seeds) of every model, series and horizon; `segment_confirmation_series.csv` the mean over the horizons of the log ratio of the MSEs per series for each pair.

## Replication with this code

The code of this repository is a standalone version of the code of the original runs. It was run again on 5 December 2026 with the workflow "Segment confirmation" (runs 47503351827 for Electricity, 47503367010 for Traffic and 47520975748 for both together). Of the 7,200 losses of the runs (24 jobs, each with 50 series and six models), 7,047 are identical to those of the original runs. The others belong to the neural models (SegRNN 125, TransformerSeg 15, PatternDecoderSeg 13) and differ by at most 2.4 %, because training with TensorFlow on the CPUs of different runner machines is not reproducible to the last bit. The means over the seeds differ by at most 0.8 %, no series changes its winner, and the model with the lowest MSE is the same in all 400 series and horizons: PatternDecoderSeg wins against TransformerSeg on 76 of the 100 series (-5.9 %) and against SegRNN on 80 (-7.9 %), as in the original runs.

## Reproduce

With the workflow "Segment confirmation" (`.github/workflows/segment-confirmation.yml`), one run per data set:

```bash
for data in Electricity Traffic; do
  gh workflow run segment-confirmation.yml -f data_set=$data -f seeds='[1, 2, 3]' -f horizons='[96, 192, 336, 720]'
done
# both data sets together: horizon 0 trains nothing and only summarizes the listed runs
gh workflow run segment-confirmation.yml -f data_set=Traffic -f seeds='[0]' -f horizons='[0]' -f extra_runs='[<run IDs>]'
```

Or locally, one job at a time (each takes one to two and a half hours on four CPU cores):

```bash
python -m patterndecoder.segment_confirmation data --data-set Traffic
python -m patterndecoder.segment_confirmation run --data-set Traffic --horizon 96 --seed 1 --out traffic_s1_h96.csv
python -m patterndecoder.segment_confirmation summarize *.csv --out summary.csv
```
