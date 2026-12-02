# ETT benchmark: the PatternDecoder on the standard benchmarks of long forecasts

Results of `patterndecoder/ett_benchmark.py`, computed with the manually started workflow "Walk-forward evaluation" (overrides `{"study": "ett_benchmark"}`) on 2 December 2026. Informer and Autoformer were developed on the ETT data, the standard benchmarks for forecasts over many steps. There self-attention is at a disadvantage: it loses temporal order (Zeng et al. 2023), a linear model beats the Transformer models, and an RNN that reads segments instead of single steps (SegRNN, Lin et al. 2023) beats the best of them. The PatternDecoder is the only model of this repository with a recurrent memory, so this study asks whether it is better than the other Transformers there. Its design was committed in the docstring of the module before the first run:

- **Data:** the four ETT data sets (ETTh1 and ETTh2 hourly, ETTm1 and ETTm2 every 15 minutes; two transformer stations; Zhou et al. 2021, CC BY 4.0), univariate: the oil temperature. The standard splits of 12, 4 and 4 months, standardized with the training part.
- **Task:** from the last 336 steps, the next 96, 192, 336 or 720 steps, for every window of the test part; MSE and MAE on the standardized scale.
- **Models:** PatternDecoder, Transformer, DecoderOnlyTransformer, Informer and Autoformer with one token per step, and with one token per segment of 24 steps (as in SegRNN and PatchTST) PatternDecoderSeg, whose LSTM reads the 14 segments, and TransformerSeg as its control. The same settings for all seven: one encoder and one decoder layer, d_model 64, dropout 0.3, learning rate 5e-4, batch size 128, MSE loss, RevIN, at most 10 epochs with early stopping.
- **Benchmarks:** a linear model (least squares from the 336 inputs to the forecasts, both minus the last input, with a ridge penalty chosen on validation; it contains DLinear and NLinear), the last day repeated and the last value repeated.
- **Runs:** five seeds per data set and horizon; a model's MSE is the mean over its seeds.
- **H1:** in at least 13 of the 16 tasks (four data sets times four horizons), the PatternDecoder variant with the lower validation MSE has a lower test MSE than the other neural model with the lowest validation MSE. **H2:** the same against the linear model. (13 of 16 would occur by chance with a probability of 1.1 % if the tasks were independent; they are not, so this is a criterion of consistency.) Diebold-Mariano tests per task (Newey-West with as many lags as steps) are reported as well.

**Implementation note.** At 336 steps the auto-correlation of Autoformer aggregates 67 shifted copies of its values; with forecasts in batches of 512, about 15 of the 80 jobs ran out of memory or into the six-hour limit. From commit e0781c2 on, forecasts use batches of 128 and the memory is freed between the models; the design is unchanged. The failed jobs were run again with the same seeds, and each data set was summarized by a run that combines the result files of the first run and the reruns (for each data set, horizon and seed the most complete file). On ETTm2, Autoformer has four seeds at 336 steps and two at 720, because jobs also reached the six-hour limit after the reruns while training it; all other models have five seeds in every task.

## The hypotheses

H1: the PatternDecoder variant wins 9 of 16 tasks; H2: 4 of 16. Both need 13 of 16, so neither is confirmed.

| Data set | Horizon | PatternDecoder variant | Its MSE | Other model | Its MSE | One-sided p | Linear MSE | One-sided p |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | PatternDecoderSeg | 0.0545 | DecoderOnlyTransformer | 0.0578 (win) | 0.048 | 0.0528 | 0.766 |
| ETTh1 | 192 | PatternDecoderSeg | 0.0684 | Transformer | 0.0698 (win) | 0.357 | 0.0686 (win) | 0.474 |
| ETTh1 | 336 | PatternDecoderSeg | 0.0762 | DecoderOnlyTransformer | 0.0738 | 0.798 | 0.0802 (win) | 0.243 |
| ETTh1 | 720 | PatternDecoder | 0.0852 | DecoderOnlyTransformer | 0.0832 | 0.636 | 0.0795 | 0.833 |
| ETTh2 | 96 | PatternDecoderSeg | 0.1325 | TransformerSeg | 0.1324 | 0.505 | 0.1295 | 0.822 |
| ETTh2 | 192 | PatternDecoderSeg | 0.1629 | TransformerSeg | 0.1667 (win) | 0.005 | 0.1694 (win) | 0.076 |
| ETTh2 | 336 | PatternDecoderSeg | 0.1810 | TransformerSeg | 0.1833 (win) | 0.307 | 0.1948 (win) | 0.031 |
| ETTh2 | 720 | PatternDecoderSeg | 0.2314 | TransformerSeg | 0.2336 (win) | 0.383 | 0.2240 | 0.914 |
| ETTm1 | 96 | PatternDecoderSeg | 0.0292 | TransformerSeg | 0.0291 | 0.692 | 0.0259 | 1.000 |
| ETTm1 | 192 | PatternDecoderSeg | 0.0430 | TransformerSeg | 0.0426 | 0.719 | 0.0384 | 1.000 |
| ETTm1 | 336 | PatternDecoderSeg | 0.0554 | Transformer | 0.0555 (win) | 0.498 | 0.0513 | 0.998 |
| ETTm1 | 720 | PatternDecoderSeg | 0.0750 | TransformerSeg | 0.0763 (win) | 0.112 | 0.0719 | 0.928 |
| ETTm2 | 96 | PatternDecoderSeg | 0.0855 | TransformerSeg | 0.0820 | 0.935 | 0.0625 | 1.000 |
| ETTm2 | 192 | PatternDecoderSeg | 0.1195 | TransformerSeg | 0.1193 | 0.519 | 0.0898 | 1.000 |
| ETTm2 | 336 | PatternDecoderSeg | 0.1462 | TransformerSeg | 0.1550 (win) | 0.061 | 0.1161 | 1.000 |
| ETTm2 | 720 | PatternDecoderSeg | 0.1993 | TransformerSeg | 0.2143 (win) | 0.090 | 0.1697 | 0.988 |

"(win)" marks the tasks where the PatternDecoder variant has the lower test MSE; the p-values are one-sided (PatternDecoder variant better).

## Segments and memories

Pairs over the 16 tasks (MSE of the first model relative to the second):

| Comparison | Lower MSE in | Mean difference | Range |
|---|---|---|---|
| PatternDecoderSeg against TransformerSeg | 10 of 16 | -1.10 % | -7.01 % to +4.22 % |
| PatternDecoder against Transformer | 5 of 16 | +1.78 % | -5.19 % to +19.22 % |
| PatternDecoderSeg against PatternDecoder | 16 of 16 | -14.79 % | -35.03 % to -0.36 % |
| TransformerSeg against Transformer | 12 of 16 | -12.21 % | -40.14 % to +2.08 % |

Mean rank over the 16 tasks (1 = lowest MSE): Linear (least squares) 1.69, PatternDecoderSeg 2.81, TransformerSeg 3.38, DecoderOnlyTransformer 5.00, Autoformer 5.38, Transformer 5.44, PatternDecoder 6.88, Last day repeated 7.12, Informer 7.62, Last value repeated 9.69.

## MSE (MAE) per data set and horizon

### ETTh1

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Linear (least squares) | 0.0528 (0.1767) | 0.0686 (0.2035) | 0.0802 (0.2250) | 0.0795 (0.2250) |
| PatternDecoderSeg | 0.0545 (0.1788) | 0.0684 (0.2024) | 0.0762 (0.2184) | 0.0840 (0.2287) |
| DecoderOnlyTransformer | 0.0578 (0.1847) | 0.0692 (0.2060) | 0.0738 (0.2157) | 0.0832 (0.2287) |
| TransformerSeg | 0.0554 (0.1806) | 0.0696 (0.2051) | 0.0755 (0.2176) | 0.0848 (0.2302) |
| Transformer | 0.0589 (0.1866) | 0.0698 (0.2075) | 0.0743 (0.2165) | 0.0831 (0.2286) |
| Autoformer | 0.0577 (0.1831) | 0.0709 (0.2064) | 0.0765 (0.2188) | 0.0830 (0.2287) |
| PatternDecoder | 0.0586 (0.1857) | 0.0712 (0.2072) | 0.0764 (0.2189) | 0.0852 (0.2312) |
| Informer | 0.0590 (0.1859) | 0.0761 (0.2139) | 0.0813 (0.2242) | 0.0929 (0.2410) |
| Last day repeated | 0.0715 (0.2105) | 0.0916 (0.2368) | 0.1108 (0.2634) | 0.1252 (0.2796) |
| Last value repeated | 0.0693 (0.2033) | 0.0920 (0.2357) | 0.1133 (0.2652) | 0.1292 (0.2834) |

### ETTh2

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| PatternDecoderSeg | 0.1325 (0.2855) | 0.1629 (0.3219) | 0.1810 (0.3452) | 0.2314 (0.3891) |
| TransformerSeg | 0.1324 (0.2858) | 0.1667 (0.3262) | 0.1833 (0.3469) | 0.2336 (0.3929) |
| Linear (least squares) | 0.1295 (0.2788) | 0.1694 (0.3252) | 0.1948 (0.3566) | 0.2240 (0.3812) |
| Last day repeated | 0.1546 (0.3032) | 0.2018 (0.3508) | 0.2606 (0.4043) | 0.3020 (0.4409) |
| Transformer | 0.2025 (0.3588) | 0.2309 (0.3909) | 0.2401 (0.4026) | 0.2617 (0.4170) |
| DecoderOnlyTransformer | 0.2054 (0.3628) | 0.2295 (0.3900) | 0.2449 (0.4069) | 0.2747 (0.4274) |
| Autoformer | 0.2049 (0.3624) | 0.2331 (0.3947) | 0.2436 (0.4065) | 0.2928 (0.4423) |
| PatternDecoder | 0.2039 (0.3615) | 0.2343 (0.3950) | 0.2452 (0.4076) | 0.3120 (0.4526) |
| Informer | 0.2171 (0.3720) | 0.2470 (0.4027) | 0.2731 (0.4274) | 0.2715 (0.4214) |
| Last value repeated | 0.2955 (0.4232) | 0.3374 (0.4623) | 0.3899 (0.5023) | 0.4366 (0.5315) |

### ETTm1

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Linear (least squares) | 0.0259 (0.1212) | 0.0384 (0.1487) | 0.0513 (0.1719) | 0.0719 (0.2058) |
| Autoformer | 0.0298 (0.1304) | 0.0420 (0.1559) | 0.0545 (0.1782) | 0.0760 (0.2128) |
| PatternDecoderSeg | 0.0292 (0.1290) | 0.0430 (0.1594) | 0.0554 (0.1811) | 0.0750 (0.2104) |
| DecoderOnlyTransformer | 0.0296 (0.1296) | 0.0418 (0.1550) | 0.0546 (0.1766) | 0.0771 (0.2124) |
| TransformerSeg | 0.0291 (0.1287) | 0.0426 (0.1587) | 0.0562 (0.1819) | 0.0763 (0.2121) |
| Transformer | 0.0293 (0.1285) | 0.0423 (0.1561) | 0.0555 (0.1787) | 0.0802 (0.2182) |
| PatternDecoder | 0.0301 (0.1306) | 0.0432 (0.1582) | 0.0576 (0.1841) | 0.0784 (0.2165) |
| Informer | 0.0308 (0.1335) | 0.0473 (0.1664) | 0.0601 (0.1851) | 0.0832 (0.2211) |
| Last value repeated | 0.0333 (0.1365) | 0.0494 (0.1694) | 0.0652 (0.1964) | 0.0892 (0.2315) |
| Last day repeated | 0.0460 (0.1666) | 0.0578 (0.1883) | 0.0691 (0.2070) | 0.0897 (0.2340) |

### ETTm2

| Model | 96 | 192 | 336 | 720 |
|---|---|---|---|---|
| Linear (least squares) | 0.0625 (0.1817) | 0.0898 (0.2232) | 0.1161 (0.2574) | 0.1697 (0.3178) |
| PatternDecoderSeg | 0.0855 (0.2169) | 0.1195 (0.2594) | 0.1462 (0.2923) | 0.1993 (0.3488) |
| Last day repeated | 0.0946 (0.2311) | 0.1226 (0.2660) | 0.1479 (0.2959) | 0.1961 (0.3451) |
| TransformerSeg | 0.0820 (0.2091) | 0.1193 (0.2595) | 0.1550 (0.3025) | 0.2143 (0.3660) |
| Informer | 0.1193 (0.2610) | 0.1520 (0.2955) | 0.1840 (0.3319) | 0.2390 (0.3874) |
| PatternDecoder | 0.1299 (0.2710) | 0.1559 (0.3013) | 0.1856 (0.3345) | 0.2374 (0.3871) |
| Autoformer | 0.1424 (0.2867) | 0.1615 (0.3090) | 0.1812 (0.3303) | 0.2246 (0.3754) |
| DecoderOnlyTransformer | 0.1389 (0.2825) | 0.1606 (0.3076) | 0.1834 (0.3319) | 0.2287 (0.3791) |
| Transformer | 0.1370 (0.2804) | 0.1607 (0.3080) | 0.1870 (0.3360) | 0.2356 (0.3845) |
| Last value repeated | 0.2277 (0.3537) | 0.2574 (0.3872) | 0.2870 (0.4142) | 0.3322 (0.4571) |

## Findings

1. **H1 is not confirmed.** The PatternDecoder variant chosen on validation (PatternDecoderSeg in 15 of the 16 tasks) has a lower test MSE than the other neural model chosen on validation in 9 of the 16 tasks; the design needed 13. In the per-task tests it is significantly better in two tasks (ETTh1 at 96 steps, one-sided p = 0.048; ETTh2 at 192 steps, p = 0.005) and significantly worse in none.
2. **H2 is not confirmed.** The PatternDecoder variant beats the linear model in 4 of the 16 tasks (ETTh1 and ETTh2 at 192 and 336 steps), significantly only on ETTh2 at 336 steps (p = 0.031); on ETTm1 and ETTm2 it is significantly worse in 7 of the 8 tasks.
3. **The segments make the difference, not the PatternDecoder.** Reading segments of 24 steps instead of single steps lowers the MSE of the PatternDecoder in all 16 tasks (by 14.8 % on average) and that of the Transformer in 12 (by 12.2 %). With one token per step, the PatternDecoder, whose LSTM then runs over 336 steps, has the second-worst mean rank of the neural models (6.88) and loses to the Transformer in 11 of the 16 tasks.
4. **With segments, the LSTM memory is slightly ahead.** PatternDecoderSeg beats TransformerSeg in 10 of the 16 tasks (MSE -1.1 % on average, from -7.0 % to +4.2 %), is the best neural model in 8 of the 16 tasks and has the best mean rank of the neural models (2.81 against 3.38 for TransformerSeg). This is the clearest edge of a PatternDecoder variant in this repository, but it is small and not consistent enough for the pre-registered criterion.
5. **The linear model is the best forecast.** It has the lowest MSE in 12 of the 16 tasks (mean rank 1.69), as Zeng et al. found; the neural models beat it only on ETTh1 and ETTh2 at 192 and 336 steps, and on ETTm2 the best of them is 17 % to 33 % worse. Informer is the weakest neural model (mean rank 7.62), on average ranked even behind the repeated last day (7.12).
6. **What follows:** on the benchmarks where Transformers are known to be weak, the PatternDecoder's recurrent memory helps once it reads segments, by about 1 % against the Transformer with the same segments, while the segments themselves bring more than ten times as much. Across the studies of this repository, the PatternDecoder remains a competitive Transformer, not a better one.

`ett_benchmark.csv` holds the MSE, MAE, validation MSE and seed spread of every model and task, `ett_benchmark_tasks.csv` the tests of H1 and H2 per task.

## Reproduce

```bash
for data in ETTh1 ETTh2 ETTm1 ETTm2; do
  gh workflow run walk-forward.yml -f ticker=$data -f overrides='{"study": "ett_benchmark"}' -f seeds='[1, 2, 3, 4, 5]' -f windows='[96, 192, 336, 720]'
done
# a summary of several runs: horizon 0 trains nothing and only summarizes the listed runs
gh workflow run walk-forward.yml -f ticker=ETTm1 -f overrides='{"study": "ett_benchmark"}' -f seeds='[0]' -f windows='[0]' -f extra_runs='[<run IDs>]'
```
