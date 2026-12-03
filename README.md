# Transformer-Based Architectures for Temporal Forecasting: A Study on Financial Time Series Data
![Build Status](https://github.com/saschque/patterndecoder/actions/workflows/pylint.yml/badge.svg)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://shields.io/)

This study examines the effectiveness of Transformer-based models for short-term financial time series forecasting, specifically focusing on one-day-ahead prediction using log returns derived from daily closing prices of the DAX40 index. Various Transformer architectures are evaluated for their predictive performance, including the standard Transformer with multiple attention mechanisms (full, convolutional, LogSparse), specialized variants (Informer, Autoformer), and the newly introduced PatternDecoder architecture, a hybrid decoder-only Transformer. Additionally, baseline models (Naïve, Conv1D-LSTM) are analyzed to provide performance benchmarks. The models are evaluated using MAE and RMSE across 30-day input windows for single-step forecasting.  

Averaged over ten training seeds, with the same depth for all models (chosen on a validation set), all Transformer-type models - the PatternDecoder included - are slightly better than the zero-return (random-walk) baseline, by 0.1 % to 0.3 % in MAE. The PatternDecoder is among the best, but the differences between the models are within seed noise, and a constant forecast of the median return is about as good as the best models. This is consistent with the noise-dominated nature of one-day-ahead returns and with simple baseline models remaining highly relevant in this domain. The input also contains **calendar features** (sine/cosine encodings of day of week, day of month and month); their effect was not tested separately.

## Introduction

Time series forecasting is a critical task in financial analysis, enabling traders, investors, and financial institutions to make informed decisions based on predicted market movements. Traditional statistical methods, including naïve approaches, have limitations in capturing complex non-linear patterns and short-term dependencies in financial data. Deep learning approaches, particularly transformer-based architectures, offer promising alternatives due to their ability to model sequential data effectively.

## Model Architectures

### Transformer

The **Transformer** model, initially introduced in *[Attention is All You Need](https://arxiv.org/abs/1706.03762)*, leverages self-attention mechanisms to capture short-term dependencies and complex patterns in sequential data. Unlike recurrent neural networks, transformers process the entire sequence simultaneously, allowing them to capture relationships between any positions in the sequence regardless of their distance. Key components include:

- **Multi-Head Attention**: Allows the model to jointly attend to information from different representation subspaces
- **Positional Encoding**: Provides position information since transformers lack inherent sequential processing
- **Feed-Forward Networks**: Process the attention output through non-linear transformations

In this study, the Transformer is evaluated with full, convolutional, and LogSparse attention mechanisms.

### Time Series Transformer

The **Time Series Transformer**, as proposed in *[Enhancing the Locality and Breaking the Memory Bottleneck of Transformer on Time Series Forecasting](https://arxiv.org/abs/1907.00235)*, enhances the standard transformer architecture by addressing challenges specific to time series data:

- **Convolutional Self-Attention**: Incorporates local pattern recognition capabilities using convolutional operations
- **LogSparse Attention**: Reduces memory complexity from $O(L^2)$ to $O(L(\log L)^2)$ by using a logarithmic sampling strategy
- **Memory Efficiency**: Enables processing of longer sequences with limited computational resources

### Informer

The **Informer** architecture, introduced in *[Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436)*, improves transformer efficiency for long sequence time-series forecasting through:

- **ProbSparse Attention**: Reduces computational complexity to $O(L(\log L))$ by letting only the most informative queries attend fully
- **Distilling Mechanism**: Progressively halves the sequence length at each layer through convolutional operations
- **Direct Multi-step Forecasting** (original paper): Predicts the entire output sequence in one forward pass; not used here, as this study forecasts one step ahead ($h=1$)

### Autoformer

The **Autoformer**, as presented in *[Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008)*, introduces components for time series modeling:

- **Series Decomposition**: Separates time series into trend and seasonal components using moving average filters
- **Auto-Correlation Mechanism**: Replaces self-attention with an auto-correlation mechanism that captures lag-based periodicities
- **Progressive Decomposition**: Applies the decomposition block repeatedly inside the encoder and decoder layers; the decoder accumulates the trend components extracted at each layer

### Decoder-Only Transformer
**Decoder-only transformers** are neural network architectures composed exclusively of stacked decoder blocks, each containing masked self-attention and feed-forward layers, optimized for autoregressive tasks such as time series prediction. This architecture underpins models like GPT and PatternDecoder, enabling efficient autoregressive forecasting through residual connections and layer normalization. (see *[Q. Chen (2025)](https://arxiv.org/html/2504.16361v1)* )

### PatternDecoder
A decoder-only transformer model specifically designed for immediate-term financial time series forecasting. The PatternDecoder architecture addresses the specific requirements of short-sequence financial forecasting and is evaluated with full, convolutional, and Auto-Correlation attention mechanisms. Additional calendar features (cyclical day-of-week, day-of-month and month encodings) are included as inputs; whether they help was not tested.

### Baseline Models
For the study, **Naïve** (zero return, i.e. a random walk for the price), **Moving Average** and **Conv1D-LSTM** models are used as baselines to evaluate forecast quality. These models provide reference points for assessing whether Transformer-based models deliver meaningful improvements in short-term financial forecasting.

## Installation

To run the code in this repository, clone the repository and install the package and its dependencies:

```bash
git clone https://github.com/saschque/patterndecoder.git
cd patterndecoder
python setup.py install
# or
# make init
```

## Dataset

The study uses historical daily closing prices of the DAX40 index spanning from February 5, 2021, to February 5, 2026, providing 1,275 trading days of information. The data is preprocessed by:
1. Converting prices to daily log returns using $r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$, which makes the series approximately stationary in the mean (the ADF and KPSS tests agree; the variance is not constant)

2. Using a $30$-day input window ($L=w=30$) for 1-day ahead ($h=1$) prediction

3. Splitting chronologically into training ($70\%$) and testing ($30\%$) sets, yielding $892$ training and $383$ test observations

4. Adding cyclical calendar features (sine/cosine of day of week, day of month and month) via utils.py as further inputs, so that each input step has 7 features. The return inputs are multiplied by `input_scale` in `config/config.yaml` (100, that is, percent returns; the targets stay log returns)

The price data are not included in the repository. On first use, `get_stock_data` (`patterndecoder/data.py`) downloads the daily DAX index data (`^GDAXI`, 5 February 2021 to 5 February 2026) from Yahoo Finance with yfinance and caches them in `data/`. A checksum in `config/config.yaml` (`data_checksum`) issues a warning if the downloaded closing prices differ from the data used for the published results, for example after a revision by the data provider.
You may also use a custom dataset. Make sure to align your dataset with the preprocessing methods used in this project. 


## Usage

1. Clone the repository and install the package along with its dependencies:
```bash
git clone https://github.com/saschque/patterndecoder.git
cd patterndecoder
python setup.py install
# or
# make init
```

2. Run the Jupyter notebook to train and evaluate the given models:
```bash
jupyter notebook patterndecoder_evaluation_study.ipynb
```

3. To train a specific model (e.g., Transformer with full attention), first you need a model "models/transformer.yaml" like this:
```yaml
name: Transformer
architecture: patterndecoder.transformer.TransformerBlock
attention: patterndecoder.attention.MultiHeadAttention
```
4. Load the configuration, create the model, and train it in Python:

```python
from patterndecoder.utils import load_config, load_model, compile_and_train
import tensorflow as tf

# Clear any previous Keras session
tf.keras.backend.clear_session()

# Load parameters from config.yaml
params = load_config("config/config.yaml")

# Load and instantiate the model from the YAML config
transformer_model = load_model(params, "models/transformer.yaml")

# Compile and train the model
transformer_history, transformer_model = compile_and_train(transformer_model, train_data)

```

## Evaluation

Models are trained with MAE loss and the AdamW optimizer (learning rate $1\times10^{-4}$), with early stopping on a validation set (the last 20 % of the training period) and a fixed seed; loss, learning rate, dropout and model size were chosen by a validation search (`patterndecoder/tuning.py`). The inputs are in percent and the output layer reads the last time step (`input_scale: 100`, `readout: last`), both chosen on the validation MAE: with the earlier mean over all time steps, the models could hardly learn even simple signals in synthetic series (`results/positive_control.md`). Models are evaluated using MAE and RMSE on training and test sets. In a study over ten seeds and 1-3 encoder and decoder layers (`patterndecoder/study.py`, results in `results/seed_layer_study.md`), one layer pair (2 encoder, 1 decoder) was chosen for all models on the validation set. With it, all 13 Transformer-type models have a mean test MAE below the zero-return baseline (0.007584), from 0.007541 (DecoderOnlyTransformer_Conv) to 0.007576 (PatternDecoder), and few models can be told apart across seeds. A constant median forecast reaches 0.007559, and in the notebook's run Diebold-Mariano tests find no model significantly different from the zero or the median forecast, so the result shows no forecasting skill beyond the drift of the period. See the notebook's "Discussion of Results" for details and limitations.

**Summary of all studies:** `results/summary.md` collects the fourteen studies, every pre-registered hypothesis with its outcome and a combined test over all comparisons of a PatternDecoder variant with the best other neural model. In short, the PatternDecoder is a competitive Transformer, and better than the Transformer in one setting confirmed on new data: long univariate forecasts with segment tokens (`results/segment_confirmation.md`), where a linear model is still better than both.

A walk-forward evaluation (`patterndecoder/robustness.py`, results in `results/walk_forward.md`) retrains all models for ten seeds on five consecutive test windows that cover the second half of the data (August 2023 to February 2026), for the DAX and the S&P 500. It confirms this picture. On the DAX, the seed-averaged forecasts of all models are slightly but not significantly better than the zero forecast, and none differs significantly from the median forecast; on the S&P 500, 9 of the 13 models are significantly worse than the median forecast. The evaluation runs as the manually started workflow "Walk-forward evaluation" (inputs: a ticker or one of the synthetic series `SYNTH-AR`, `SYNTH-MOTIF` and `SYNTH-CYCLE`, and config values to change as JSON, for example `{"input_scale": 100}`) or locally:

```bash
mkdir -p wf
python -m patterndecoder.robustness run --seed 1 --test-start 0.7 --out wf/seed1_0.7.csv
python -m patterndecoder.robustness summarize wf/*.csv --out wf_summary.csv
```

Three further experiments use the same evaluation. On synthetic series with a known signal (`patterndecoder/synthetic.py`, results in `results/positive_control.md`), the models learn an autoregressive signal and a recurring pattern only with the last-step readout; the PatternDecoder learns the most of the recurring pattern, in an exploratory and a confirmatory run, but only narrowly. In volatility forecasting (`patterndecoder/volatility.py`, results in `results/volatility.md`), whose design was fixed before any model was trained on it, the HAR model is better than every neural model on the DAX and the S&P 500; the best of them are the Autoformer and the PatternDecoder variant with auto-correlation. In trading volume (`patterndecoder/volume.py`, results in `results/volume.md`), which has real calendar patterns, a HAR model with weekday and expiry-day dummies is better than every neural model on both markets. Giving the models the calendar of the target day narrows the gap only slightly; they pull their forecasts towards the level of the training data instead of following the current level. Reversible instance normalization of each input window (`patterndecoder/revin.py`, results in `results/revin.md`) fixes much of this: it improves every model in both use cases, and for volume on the S&P 500 the best model, a PatternDecoder variant, is 1 % behind HAR-X instead of 52 %; for volatility on the DAX, all models come within 3 % of HAR. No model beats the linear benchmarks, and the small lead of the PatternDecoder variants on volume is still to be confirmed.

A cross-section study (`patterndecoder/cross_section.py`, results in `results/cross_section.md`), also designed before any run, asks which of the DAX stocks does best the next day: one model for all stocks ranks the 39 stocks of the DAX of 20 March 2023 that have data by their next-day return relative to the panel mean, and its information coefficient (the daily rank correlation between forecasts and outcomes) is tested over 638 days with about 38 stocks each, which can detect much weaker signals than a single series. On a synthetic panel with a known reversal, every model finds the signal, with 66 % to 97 % of the oracle's information coefficient (PatternDecoderNoConvBlock the most). On the DAX stocks, no model has a significantly positive information coefficient (all lie between -0.019 and +0.003), the PatternDecoder does not differ significantly from the comparison model, and daily long-short portfolios built from the forecasts lose money after costs. On the small caps of the SDAX (63 of the 71 companies of the September 2020 review have data), every model finds a signal (0.022 to 0.040, all significant), largely short-term reversal, and the five best models are PatternDecoder variants: PatternDecoderNoConvBlock is significantly better than the linear model, the reversal rule and the comparison model chosen on the validation set (p = 0.043, 0.086 after correcting for the two pre-specified comparisons). The signal does not pay for daily trading, which would break even at costs of at most 5 basis points per unit of turnover. A pre-specified confirmation on an independent market, the UK mid caps of the FTSE 250 (203 of the 250 companies of the April 2023 list have data), succeeds: PatternDecoderNoConvBlock again has the highest information coefficient (0.041) and beats the comparison model chosen on the validation set, the Transformer, in the one-sided test (p = 0.024), while the PatternDecoder itself does not. The study runs in the workflow "Walk-forward evaluation" with the ticker `DAX-PANEL`, `SDAX-PANEL`, `FTSE250-PANEL` or `SYNTH-PANEL`.

A study of the weekly horizon (`patterndecoder/weekly.py`, results in `results/weekly.md`), also designed before any run, forecasts the DAX return over the next five trading days from the daily returns of the last 30, 60 or 120 days (the length chosen per test window and model on the validation set), on the DAX from 1990 (910 non-overlapping test weeks from 2008 to 2026) and on the period of the paper. No model beats the zero forecast, the median five-day return or a median regression on the previous week's return by the pre-specified criterion (lower MAE and p < 0.05 both on all days and on non-overlapping weeks). From 1990, all models are about 1 % better than the zero forecast, significantly only on all days, and the constant median does the same: the advantage is the upward drift, and against the median the models lie between -0.02 % and +0.11 % (all p >= 0.56). The PatternDecoder ranks 3rd of the 13 models (+0.02 % against the median). The study runs in the workflow "Walk-forward evaluation" with overrides such as `{"start": "1990-01-01", "target_days": 5}`.

The same horizon across stocks (`patterndecoder/weekly_cross_section.py`, results in `results/weekly_cross_section.md`), with a design and two one-sided hypotheses fixed before any run, ranks the SDAX and FTSE 250 stocks by their excess return over the next five trading days. Both hypotheses are confirmed on both panels: PatternDecoderNoConvBlock has a positive information coefficient (0.031 and 0.040) and a higher one than the regression benchmark chosen on the validation set (on the SDAX the weekly reversal rule, which has no skill in the test windows; against Linear its lead there is not significant). The advantage belongs to the neural models in general: neither PatternDecoder variant beats the best other neural model. Trading once a week raises the break-even cost of PatternDecoderNoConvBlock to 10 (SDAX) and 17 (FTSE 250) basis points per unit of turnover, from about 4 for daily trading; after costs of 5 basis points its weekly portfolio earns about 6 % and 15 % a year, before borrowing fees and with some survivorship in the data.

A control study (`patterndecoder/embedding_control.py`, results in `results/embedding_control.md`), also designed before its runs, asks whether the repeated lead of PatternDecoderNoConvBlock comes from the PatternDecoder or from its dense token embedding, with two control models, the Transformer and the decoder-only Transformer with the same embedding (`models/controls/`). With new seeds, PatternDecoderNoConvBlock beats the best original model in trading volume on the Nasdaq-100 but not on the Nikkei 225, and on no data set does it beat the Transformer with the same embedding (within 0.3 % in MAE and 0.006 in IC). The lead came from the embedding: embedding each day by a dense projection instead of the convolution of the Informer code base improves all three architectures in the daily cross section and, except on the Nikkei 225, in trading volume.

A tuning study (`patterndecoder/model_tuning.py`, results in `results/model_tuning.md`), also designed before its runs, gives every model its own hyperparameters, chosen from 25 settings (layers, width, heads, dropout, learning rate, token embedding) on the validation data before the first test window, for the SDAX and FTSE 250 panels and for trading volume on the S&P 500 and the Nasdaq-100. Tuning improves every model for volume (test MAE -0.1 % to -4.3 %) and 16 of 22 on the panels, most of all those the shared settings suited worst, which narrows the gaps between the architectures. The PatternDecoder variants stay near the top, but the variant chosen on validation does not beat the other model chosen on validation on either panel (one-sided p = 0.61 and 0.17) or for volume (0.08 and 0.36).

A long-memory study (`patterndecoder/long_memory.py`, results in `results/long_memory.md`), also designed before its runs, gives the PatternDecoder's LSTM a year of history (260 trading days) while its decoder reads the last 30 days, and compares it with the Transformer and the decoder-only Transformer with the same year (`models/long_memory/`), the three models with 30 days, HAR-X and HAR-X long, the linear model with the same year, in forecasting each stock's next-day trading volume in the SDAX and FTSE 250 panels. A year of memory improves every architecture on both panels (MAE 0.45 % to 0.83 % lower, p < 0.001), about as much as it improves the linear model, but the PatternDecoder with a year does not beat the other neural model chosen on validation (one-sided p = 0.80 on the SDAX and 0.081 on the FTSE 250), and HAR-X long remains the best forecast on both panels.

An ETT benchmark study (`patterndecoder/ett_benchmark.py`, results in `results/ett_benchmark.md`), also designed before its runs, tests the PatternDecoder where Informer and Autoformer were developed and where self-attention is known to be weak: the four ETT data sets (univariate oil temperature, standard splits), 336 input steps and horizons of 96 to 720 steps, with a PatternDecoder whose LSTM reads segments of 24 steps and a Transformer with the same segments as its control (`models/benchmarks/`). The PatternDecoder variant chosen on validation beats the other neural model chosen on validation in 9 of the 16 tasks (13 were needed) and the linear model in 4. Segments lower the MSE of the PatternDecoder in all 16 tasks (by 14.8 % on average) and of the Transformer in 12 (by 12.2 %); with segments the PatternDecoder is slightly ahead of the Transformer (10 of 16 tasks, -1.1 %), while the linear model remains the best forecast in 12 of the 16 tasks. The workflow's optional `extra_runs` input lets a summary include the result files of earlier runs, so that failed jobs can be run again on their own.

A segment confirmation study (`patterndecoder/segment_confirmation.py`, results in `results/segment_confirmation.md`), also designed before its runs, tests the lead of the PatternDecoder with segments on data that no earlier study used: 50 series each of Electricity and Traffic (Lai et al. 2018; hourly, standard splits), each forecast on its own from 336 hours over horizons of 96 to 720 hours, with SegRNN, a GRU over the same segments without attention (`patterndecoder/segrnn.py`), as a second control. PatternDecoderSeg beats the Transformer with the same segments on 76 of the 100 series (59 were needed; one-sided sign test p < 0.0001; MSE 5.9 % lower) and SegRNN on 80 of 100. The lead is clear on Traffic (47 of 50 series) and narrow on Electricity (29 of 50), and the linear model is still the best forecast in 382 of the 400 series and horizons.

## Project Structure

- `setup.py`: Setup file to create the Python project package `patterndecoder`
- `config/`: Contains configuration files, e.g., `config.yaml`
- `data/`: Local cache for the downloaded market data (DAX40, not part of the repository)
- `docs/`: Supporting documentation
- `models/`: Model configurations and pre-trained weights
- `patterndecoder/`: Core Python modules  
  - `attention.py`: Implementation of various attention mechanisms  
  - `embedding.py`: Implementation of embedding mechanisms  
  - `transformer.py`: Base Transformer implementation  
  - `informer.py`: Informer model implementation  
  - `autoformer.py`: Autoformer model implementation  
  - `patterndecoder.py`: PatternDecoder model implementation  
  - `data.py`: Download and caching of the market data from Yahoo Finance
  - `utils.py`: Data processing, feature engineering (includes calendaric features), training and evaluation functions
  - `training.py`: Random seeds, the chronological validation split and targets over several days
  - `tuning.py`: Hyperparameter search on the validation set
  - `study.py`: Seed and layer study over all models
  - `robustness.py`: Walk-forward evaluation over several test windows, for any ticker
  - `synthetic.py`: Synthetic return series with known patterns and oracle forecasts, used as positive controls
  - `volatility.py`: Volatility forecasting as a second use case: Parkinson volatility, persistence, EWMA and HAR benchmarks
  - `volume.py`: Trading volume as a third use case: centred log volume and a HAR model with calendar dummies (HAR-X)
  - `revin.py`: Reversible instance normalization of each window's series input (`revin: true`)
  - `panel.py`: Panels of the DAX, SDAX and FTSE 250 stocks (or a synthetic panel), their features and the cross-sectional measures
  - `cross_section.py`: Cross-section study: ranking the stocks of a panel by their next-day excess return
  - `weekly.py`: Weekly horizon: forecasts of the DAX return over the next five trading days (`target_days: 5`)
  - `weekly_cross_section.py`: Weekly cross section: ranking the stocks of a panel by their excess return over the next five trading days
  - `embedding_control.py`: Control study: the PatternDecoder or its dense token embedding? (control models in `models/controls/`)
  - `model_tuning.py`: Per-model tuning: hyperparameters chosen for each model on validation data, then the walk-forward evaluation
  - `long_memory.py`: Long-memory study: the PatternDecoder's LSTM reads a year of history (models in `models/long_memory/`)
  - `ett_benchmark.py`: ETT benchmark study: the standard long-horizon benchmarks, with segment tokens (models in `models/benchmarks/`)
  - `segment_confirmation.py`: Segment confirmation: the segment lead of the PatternDecoder on 100 series of Electricity and Traffic
  - `segrnn.py`: SegRNN, a GRU over segments without attention, the second control of the segment confirmation
  - `experiments.py`: Helpers shared by the tuning, study and walk-forward scripts
  - `evaluation.py`: Median baseline, Newey-West and Diebold-Mariano tests and forecast diagnostics
- `tests/`: Smoke tests for the models, the training pipeline, the evaluation and the walk-forward evaluation (`python -m pytest tests`)
- `results/`: The summary of all studies (`summary.md`); results of the seed and layer study (`seed_layer_study.md`, `seed_layer_study.csv`; earlier setup: `seed_layer_study_mean_readout.csv`), the walk-forward evaluation (`walk_forward.md`, `walk_forward.csv`, `walk_forward_windows.csv`), the positive control (`positive_control.md`, `positive_control.csv`), the volatility use case (`volatility.md`, `volatility.csv`, `volatility_windows.csv`), the volume use case (`volume.md`, `volume.csv`, `volume_windows.csv`) reversible instance normalization in both (`revin.md`; its runs are part of the volatility and volume CSVs) the cross-section study (`cross_section.md`, `cross_section.csv`, `cross_section_windows.csv`) the weekly horizon (`weekly.md`, `weekly.csv`, `weekly_windows.csv`) the weekly cross section (`weekly_cross_section.md`, `weekly_cross_section.csv`, `weekly_cross_section_windows.csv`) the embedding control (`embedding_control.md`, `embedding_control.csv`), the per-model tuning (`model_tuning.md`, `model_tuning.csv`, `model_tuning_configs.json`) the long-memory study (`long_memory.md`, `long_memory.csv`, `long_memory_windows.csv`), the ETT benchmark (`ett_benchmark.md`, `ett_benchmark.csv`, `ett_benchmark_tasks.csv`) and the segment confirmation (`segment_confirmation.md`, `segment_confirmation.csv`, `segment_confirmation_series.csv`)
- `.github/workflows/`: Pylint and tests on every push, plus manually started workflows that run the whole notebook ("Notebook full run", with or without retraining), the hyperparameter search, the seed and layer study and the walk-forward evaluation on GitHub Actions
- `patterndecoder_evaluation_study.ipynb`: Main Jupyter notebook for model evaluation and analysis

## License

This project is licensed under the Apache-2.0 license - see the `LICENSE` file for details.
