# Per-model tuning: the PatternDecoder against tuned Transformers

Results of `patterndecoder/model_tuning.py`, computed with the manually started workflow "Walk-forward evaluation" (overrides with `"study": "model_tuning"` and `"stage": "search"` or `"evaluate"`) on 1 December 2026. The earlier studies used one set of hyperparameters for every model, chosen on the validation data of the DAX daily returns, where nothing is predictable. This study gives every model its own settings, chosen on validation data where there is a signal, and asks whether the PatternDecoder then beats the other Transformers. Its design was committed in the docstring of the module before the first run:

- **Data:** the daily cross section on the SDAX and FTSE 250 panels (as in `cross_section.md`) and trading volume with RevIN on the S&P 500 and the Nasdaq-100 (as in `embedding_control.md`); the models of the earlier runs (13, and nine on the FTSE 250).
- **Search:** 25 settings for every model, the default of `config/config.yaml` and 24 combinations drawn once with a fixed seed from 1 to 3 encoder layers, 1 or 2 decoder layers, d_model 16, 32 or 64, a feed-forward width of 2 or 4 times d_model, 2 or 4 heads, dropout 0.1 or 0.3, learning rate 1e-4, 3e-4 or 1e-3, and the convolutional or dense token embedding; two seeds each, trained only on the days before the first test window, scored on their last 20 %. Each model gets the setting with the best mean validation score (lowest MAE for volume, highest IC for the panels). The chosen settings (`model_tuning_configs.json`) were committed before the evaluation runs.
- **Evaluation:** every model with its own settings, ten new seeds (21 to 30), the five walk-forward windows.
- **H1:** on both panels, the PatternDecoder variant with the best mean validation IC has a higher test IC than the other model with the best mean validation IC (one-sided Newey-West test, p < 0.05). Secondary: the same comparison for volume (Diebold-Mariano, MAE); the gain from tuning against the earlier runs with the default settings (descriptive, other seeds).

## The search

Every model was trained with all 25 settings and both seeds (650 trainings per data set, 450 on the FTSE 250); the default settings were never the best on validation. The chosen settings improve the validation score of every model: the MAE by 6.0 % to 13.5 % on the S&P 500 and by 2.1 % to 8.8 % on the Nasdaq-100, the IC by 0.003 to 0.034 on the SDAX and by 0.006 to 0.025 on the FTSE 250.

The tasks call for different settings. For volume, almost all models choose larger networks and faster learning (d_model 64 in 20 of 26 choices, learning rate 1e-3 in 22); on the panels small networks with little dropout (d_model 16 in 15 of 22 choices, dropout 0.1 in 17). The dense token embedding is chosen in 13 of 20 choices on the panels (PatternDecoderNoConvBlock always has it) but only in 7 of 24 for volume.

On the Nasdaq-100, two settings of DecoderOnlyTransformer_Conv tied on validation; they differ only in the number of encoder layers, which a decoder-only model does not have, so both give the same model. The committed setting (three encoder layers) was picked by the order of the rows; the search now breaks ties by the lower setting index, which would have picked two encoder layers.

## The hypothesis

| Data set | PatternDecoder variant (best on validation) | Other model (best on validation) | Difference | One-sided p |
|---|---|---|---|---|
| SDAX cross section | PatternDecoderNoLstmBlock | Transformer | IC -0.0009 | 0.610 |
| FTSE 250 cross section | PatternDecoderNoConvBlock | Transformer | IC +0.0014 | 0.168 |
| S&P 500 volume (secondary) | PatternDecoderNoConvBlock | DecoderOnlyTransformer | MAE -1.3 % | 0.080 |
| Nasdaq-100 volume (secondary) | PatternDecoderNoConvBlock | DecoderOnlyTransformer | MAE -0.5 % | 0.358 |

## Results with tuned and default settings

Test results of the seed ensembles, pooled over the five windows, with the earlier runs with the default settings for comparison (other seeds: 11 to 20 for volume, `embedding_control.md`; 1 to 10 for the panels, `cross_section.md`). Settings: encoder/decoder layers, d_model, feed-forward width, heads, dropout, learning rate, token embedding.

### S&P 500 volume (MAE)

| Model | MAE tuned | MAE default | change | settings |
|---|---|---|---|---|
| HARX | 0.094841 | 0.094841 | +0.00 % | - |
| PatternDecoder | 0.095175 | 0.097847 | -2.73 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| PatternDecoderNoConvBlock | 0.095351 | 0.095460 | -0.11 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, dense (fixed) |
| PatternDecoderNoLstmBlock | 0.095738 | 0.098042 | -2.35 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| PatternDecoder_Conv | 0.095826 | 0.097742 | -1.96 % | 3/2 layers, d 32, FFN 64, 2 heads, dropout 0.1, lr 0.001, dense |
| Transformer_Logsparse | 0.096253 | 0.099043 | -2.82 % | 3/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, dense |
| Transformer | 0.096439 | 0.097889 | -1.48 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| DecoderOnlyTransformer | 0.096623 | 0.097865 | -1.27 % | 3/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, dense |
| Transformer_Conv | 0.096705 | 0.098672 | -1.99 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| Informer | 0.097112 | 0.101449 | -4.28 % | 2/1 layers, d 64, FFN 128, 2 heads, dropout 0.3, lr 0.001, dense |
| DecoderOnlyTransformer_Conv | 0.097358 | 0.098325 | -0.98 % | 3/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.0003, conv |
| PatternDecoderBlockNoCrossAttention | 0.097790 | 0.100583 | -2.78 % | 1/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, conv |
| PatternDecoder_Autocorr | 0.101955 | 0.105848 | -3.68 % | 3/1 layers, d 16, FFN 64, 4 heads, dropout 0.1, lr 0.001, conv |
| Autoformer | 0.102614 | 0.105570 | -2.80 % | 1/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, conv |

### Nasdaq-100 volume (MAE)

| Model | MAE tuned | MAE default | change | settings |
|---|---|---|---|---|
| PatternDecoderNoConvBlock | 0.103785 | 0.104404 | -0.59 % | 3/1 layers, d 16, FFN 64, 4 heads, dropout 0.1, lr 0.001, dense (fixed) |
| PatternDecoder | 0.103951 | 0.106075 | -2.00 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| DecoderOnlyTransformer_Conv | 0.104194 | 0.105926 | -1.64 % | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| DecoderOnlyTransformer | 0.104257 | 0.106465 | -2.07 % | 3/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.0003, conv |
| Transformer | 0.104277 | 0.106776 | -2.34 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| PatternDecoderNoLstmBlock | 0.104432 | 0.106304 | -1.76 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| Transformer_Logsparse | 0.104450 | 0.105896 | -1.37 % | 3/1 layers, d 32, FFN 64, 2 heads, dropout 0.1, lr 0.001, conv |
| PatternDecoder_Conv | 0.104467 | 0.105994 | -1.44 % | 3/1 layers, d 64, FFN 128, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoderBlockNoCrossAttention | 0.105348 | 0.107844 | -2.31 % | 1/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, conv |
| Informer | 0.105352 | 0.108322 | -2.74 % | 3/1 layers, d 64, FFN 256, 2 heads, dropout 0.3, lr 0.001, dense |
| Transformer_Conv | 0.105660 | 0.106909 | -1.17 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| HARX | 0.107063 | 0.107063 | +0.00 % | - |
| PatternDecoder_Autocorr | 0.107714 | 0.111082 | -3.03 % | 1/1 layers, d 64, FFN 256, 4 heads, dropout 0.3, lr 0.001, conv |
| Autoformer | 0.108614 | 0.110825 | -1.99 % | 3/1 layers, d 32, FFN 64, 2 heads, dropout 0.1, lr 0.001, conv |

### SDAX cross section (IC)

| Model | IC tuned | IC default | change | settings |
|---|---|---|---|---|
| PatternDecoder_Conv | 0.0423 | 0.0328 | +0.0095 | 1/1 layers, d 32, FFN 128, 4 heads, dropout 0.1, lr 0.0001, conv |
| PatternDecoder | 0.0395 | 0.0346 | +0.0049 | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoderNoConvBlock | 0.0395 | 0.0398 | -0.0002 | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense (fixed) |
| Transformer | 0.0385 | 0.0282 | +0.0103 | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoderNoLstmBlock | 0.0376 | 0.0324 | +0.0052 | 3/1 layers, d 64, FFN 128, 2 heads, dropout 0.1, lr 0.0001, dense |
| Informer | 0.0364 | 0.0307 | +0.0057 | 3/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoder_Autocorr | 0.0361 | 0.0324 | +0.0037 | 1/1 layers, d 16, FFN 32, 4 heads, dropout 0.3, lr 0.001, conv |
| Transformer_Conv | 0.0349 | 0.0298 | +0.0050 | 3/1 layers, d 64, FFN 128, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoderBlockNoCrossAttention | 0.0346 | 0.0225 | +0.0121 | 3/2 layers, d 16, FFN 32, 4 heads, dropout 0.1, lr 0.0003, dense |
| Reversal | 0.0338 | 0.0338 | -0.0000 | - |
| Autoformer | 0.0313 | 0.0246 | +0.0067 | 3/1 layers, d 16, FFN 64, 4 heads, dropout 0.1, lr 0.001, conv |
| Linear | 0.0274 | 0.0276 | -0.0002 | - |
| Transformer_Logsparse | 0.0238 | 0.0296 | -0.0058 | 3/2 layers, d 64, FFN 128, 4 heads, dropout 0.1, lr 0.001, dense |
| DecoderOnlyTransformer | 0.0165 | 0.0222 | -0.0057 | 3/1 layers, d 16, FFN 64, 4 heads, dropout 0.1, lr 0.001, conv |
| DecoderOnlyTransformer_Conv | 0.0079 | 0.0221 | -0.0142 | 1/2 layers, d 16, FFN 32, 2 heads, dropout 0.3, lr 0.0001, dense |

### FTSE 250 cross section (IC)

| Model | IC tuned | IC default | change | settings |
|---|---|---|---|---|
| PatternDecoderNoConvBlock | 0.0447 | 0.0405 | +0.0042 | 2/1 layers, d 16, FFN 32, 4 heads, dropout 0.3, lr 0.0003, dense (fixed) |
| Transformer | 0.0433 | 0.0357 | +0.0076 | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| PatternDecoder | 0.0414 | 0.0343 | +0.0071 | 1/1 layers, d 32, FFN 128, 4 heads, dropout 0.1, lr 0.0001, conv |
| Transformer_Conv | 0.0407 | 0.0346 | +0.0061 | 1/1 layers, d 32, FFN 64, 4 heads, dropout 0.3, lr 0.0001, dense |
| Transformer_Logsparse | 0.0398 | 0.0322 | +0.0076 | 2/1 layers, d 16, FFN 32, 4 heads, dropout 0.1, lr 0.0001, dense |
| DecoderOnlyTransformer_Conv | 0.0382 | 0.0231 | +0.0152 | 2/1 layers, d 16, FFN 64, 2 heads, dropout 0.1, lr 0.0001, dense |
| Informer | 0.0372 | 0.0360 | +0.0013 | 1/1 layers, d 32, FFN 128, 4 heads, dropout 0.1, lr 0.0001, conv |
| Reversal | 0.0362 | 0.0362 | +0.0000 | - |
| Linear | 0.0287 | 0.0286 | +0.0000 | - |
| DecoderOnlyTransformer | 0.0255 | 0.0318 | -0.0063 | 2/1 layers, d 16, FFN 32, 4 heads, dropout 0.3, lr 0.0003, conv |
| Autoformer | 0.0250 | 0.0254 | -0.0004 | 3/2 layers, d 16, FFN 32, 4 heads, dropout 0.1, lr 0.0003, dense |

## Findings

1. **H1 is not confirmed.** With every model tuned, the PatternDecoder variant chosen on validation does not beat the other model chosen on validation on either panel (SDAX: IC -0.0009, p = 0.610; FTSE 250: +0.0014, p = 0.168), nor for volume (p = 0.080 and 0.358).
2. **Tuning helps, most of all the models the default settings suited worst.** For volume every model improves (MAE -0.1 % to -4.3 %); on the panels 16 of 22 models improve (IC +0.001 to +0.015), PatternDecoderNoConvBlock on the SDAX and the Autoformer on the FTSE 250 stay about the same, and four get worse. The Transformer gains 0.010 in IC on the SDAX and 0.008 on the FTSE 250, PatternDecoderNoConvBlock, whose default settings already suited it, 0.000 and 0.004. Tuning narrows the gaps between the architectures.
3. **The PatternDecoder variants stay near the top, but only by small, not significant margins.** After tuning they take the first four places among the neural models for volume on the S&P 500 and the first two on the Nasdaq-100, and they lead on both panels (PatternDecoder_Conv on the SDAX, PatternDecoderNoConvBlock on the FTSE 250); the Transformer follows within 0.004 in IC.
4. **Choosing on one validation period is noisy.** Four model-panel pairs did worse on the test data with their tuned settings, most of all the decoder-only Transformer with convolutional attention on the SDAX (IC 0.022 to 0.008), whose validation score had risen from 0.010 to 0.029.
5. **HAR-X remains hard to beat for volume:** on the S&P 500 it is still the best forecast; on the Nasdaq-100, eleven tuned models are ahead of it, by up to 3.1 %, none significantly.
6. **What follows:** even with settings tuned for each model, the PatternDecoder is a competitive Transformer, not a better one. Tuning matters as much as the architecture: the defaults tuned on the DAX returns were too small for volume and held some models back on the panels.

`model_tuning.csv` holds the tuned and default results with the chosen settings, `model_tuning_configs.json` the settings used in the evaluation.

## Reproduce

```bash
# search: the seed input numbers the model, the window input the group of five settings
gh workflow run walk-forward.yml -f ticker='SDAX-PANEL' -f overrides='{"study": "model_tuning", "stage": "search"}' -f seeds='[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]' -f windows='[1, 2, 3, 4, 5]'
# evaluation with the committed settings
gh workflow run walk-forward.yml -f ticker='SDAX-PANEL' -f overrides='{"study": "model_tuning", "stage": "evaluate"}' -f seeds='[21, 22, 23, 24, 25, 26, 27, 28, 29, 30]'
# likewise FTSE250-PANEL (seeds [1..9] in the search) and ^GSPC, ^NDX with "series": "log_volume", "input_scale": 1, "revin": true
```
