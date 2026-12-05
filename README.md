# Transformer-Based Architectures for Temporal Forecasting: A Study on Financial and Long-Horizon Time Series
![Build Status](https://github.com/saschque/patterndecoder/actions/workflows/pylint.yml/badge.svg)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://shields.io/)

The main study examines the effectiveness of Transformer-based models for short-term financial time series forecasting, specifically focusing on one-day-ahead prediction using log returns derived from daily closing prices of the DAX40 index. Various Transformer architectures are evaluated for their predictive performance, including the standard Transformer with multiple attention mechanisms (full, convolutional, LogSparse), specialized variants (Informer, Autoformer), and the newly introduced PatternDecoder architecture, a hybrid decoder-only Transformer. Additionally, baseline models (Naïve, Conv1D-LSTM) are analyzed to provide performance benchmarks. The models are evaluated using MAE and RMSE across 30-day input windows for single-step forecasting.  

Averaged over ten training seeds, with the same depth for all models (chosen on a validation set), all Transformer-type models - the PatternDecoder included - are slightly better than the zero-return (random-walk) baseline, by 0.1 % to 0.3 % in MAE. The PatternDecoder is among the best, but the differences between the models are within seed noise, and a constant forecast of the median return is about as good as the best models. This is consistent with the noise-dominated nature of one-day-ahead returns and with simple baseline models remaining highly relevant in this domain. The input also contains **calendar features** (sine/cosine encodings of day of week, day of month and month); their effect was not tested separately.

A second, pre-registered study, the [segment confirmation](#segment-confirmation-study), tests the PatternDecoder on long horizons. With one token per segment of 24 hours, it forecasts the next 96 to 720 hours of electricity consumption and road traffic better than the Transformer with the same tokens on 76 of 100 series (one-sided sign test p < 0.0001; MSE 5.9 % lower), and better than SegRNN, a recurrent model over the same segments without attention, on 80 of 100. A linear model remains better than all neural models there.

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
- **Direct Multi-step Forecasting** (original paper): Predicts the entire output sequence in one forward pass; not used here, as the main study forecasts one step ahead ($h=1$)

### Autoformer

The **Autoformer**, as presented in *[Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008)*, introduces components for time series modeling:

- **Series Decomposition**: Separates time series into trend and seasonal components using moving average filters
- **Auto-Correlation Mechanism**: Replaces self-attention with an auto-correlation mechanism that captures lag-based periodicities
- **Progressive Decomposition**: Applies the decomposition block repeatedly inside the encoder and decoder layers; the decoder accumulates the trend components extracted at each layer

### Decoder-Only Transformer
**Decoder-only transformers** are neural network architectures composed exclusively of stacked decoder blocks, each containing masked self-attention and feed-forward layers, optimized for autoregressive tasks such as time series prediction. This architecture underpins models like GPT and PatternDecoder, enabling efficient autoregressive forecasting through residual connections and layer normalization. (see *[Q. Chen (2025)](https://arxiv.org/html/2504.16361v1)* )

### PatternDecoder
A decoder-only transformer model designed for immediate-term financial time series forecasting. An LSTM reads the input window; its states, added to the token embeddings and normalized, form the memory that the decoder reads with cross-attention, while the decoder's masked self-attention runs over the token embeddings. In the main study it is evaluated with full, convolutional, and Auto-Correlation attention mechanisms, with additional calendar features (cyclical day-of-week, day-of-month and month encodings) as inputs; whether they help was not tested.

With segment tokens (**PatternDecoderSeg**, `patterndecoder/patterndecoder.py`), the window is cut into segments of 24 steps: the decoder reads one embedded token per segment, and the LSTM takes one step per segment, as the RNN of SegRNN. Its control in the segment confirmation is **TransformerSeg** (`patterndecoder/transformer.py`), the Transformer with the same segment tokens; both wrap the model in reversible instance normalization (RevIN, `patterndecoder/revin.py`), which normalizes each window by its own mean and standard deviation.

### Baseline Models
For the main study, **Naïve** (zero return, i.e. a random walk for the price), **Moving Average** and **Conv1D-LSTM** models are used as baselines to evaluate forecast quality. These models provide reference points for assessing whether Transformer-based models deliver meaningful improvements in short-term financial forecasting. The segment confirmation compares with SegRNN (`patterndecoder/segrnn.py`), a GRU over the same segments without attention, a linear model (least squares from the window to the horizon, with a ridge penalty chosen on the validation set), and the last day and the last value repeated.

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

4. Adding cyclical calendar features (sine/cosine of day of week, day of month and month) via utils.py as further inputs, so that each input step has 7 features

The price data are not included in the repository. On first use, `get_stock_data` (`patterndecoder/data.py`) downloads the daily DAX index data (`^GDAXI`, 5 February 2021 to 5 February 2026) from Yahoo Finance with yfinance and caches them in `data/`. A checksum in `config/config.yaml` (`data_checksum`) issues a warning if the downloaded closing prices differ from the data used for the published results, for example after a revision by the data provider.
You may also use a custom dataset. Make sure to align your dataset with the preprocessing methods used in this project. 

The segment confirmation uses the hourly Electricity (321 clients, 2012 to 2014) and Traffic (862 road sensors) data sets of Lai et al. (2018). `get_ltsf_data` (`patterndecoder/data.py`) downloads them from the repository of that paper and caches them in `data/`; the study checks them against the checksums of the data used for its published results.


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

5. To run the segment confirmation locally, one data set, horizon and seed at a time (each job takes one to two and a half hours on four CPU cores; on GitHub Actions, the workflow "Segment confirmation" runs all of them):
```bash
python -m patterndecoder.segment_confirmation data --data-set Traffic
python -m patterndecoder.segment_confirmation run --data-set Traffic --horizon 96 --seed 1 --out traffic_s1_h96.csv
python -m patterndecoder.segment_confirmation summarize *.csv --out summary.csv
```

## Evaluation

In the main study, models are trained with MAE loss and the AdamW optimizer (learning rate $1\times10^{-4}$), with early stopping on a validation set (the last 20 % of the training period) and a fixed seed; loss, learning rate, dropout and model size were chosen by a validation search (`patterndecoder/tuning.py`). Models are evaluated using MAE and RMSE on training and test sets. In a study over ten seeds and 1-3 encoder and decoder layers (`patterndecoder/study.py`, results in `results/seed_layer_study.md`), one layer pair (2 encoder, 1 decoder) was chosen for all models on the validation set. With it, all 13 Transformer-type models have a mean test MAE below the zero-return baseline (0.007584); the PatternDecoder reaches 0.007561, second behind PatternDecoderNoLstmBlock (0.007559), and no two models can be told apart across seeds. A constant median forecast reaches 0.007559, and in the notebook's run Diebold-Mariano tests find no model significantly different from the zero or the median forecast, so the result shows no forecasting skill beyond the drift of the period. See the notebook's "Discussion of Results" for details and limitations.

## Segment Confirmation Study

`patterndecoder/segment_confirmation.py` (results in `results/segment_confirmation.md`) tests, with a design fixed before its runs, whether the PatternDecoder with segment tokens forecasts long horizons better than the Transformer with the same tokens. PatternDecoderSeg reads one token per segment of 24 hours, and its LSTM takes one step per segment; TransformerSeg reads the same tokens with an attention encoder; SegRNN (`patterndecoder/segrnn.py`) is a GRU over the same segments without attention. On 50 series each of Electricity and Traffic (Lai et al. 2018; hourly, standard splits), each forecast on its own from 336 hours over horizons of 96 to 720 hours with three seeds, PatternDecoderSeg beats TransformerSeg on 76 of the 100 series (59 were needed; one-sided sign test p < 0.0001; MSE 5.9 % lower) and SegRNN on 80 of 100. The lead is clear on Traffic (47 of 50 series) and narrow on Electricity (29 of 50), and a linear model is still the best forecast in 382 of the 400 series and horizons. The workflow "Segment confirmation" runs the study on GitHub Actions.

## Project Structure

- `setup.py`: Setup file to create the Python project package `patterndecoder`
- `config/`: Contains configuration files, e.g., `config.yaml`
- `data/`: Local cache for the downloaded data (DAX40, Electricity, Traffic; not part of the repository)
- `docs/`: Supporting documentation
- `models/`: Model configurations and pre-trained weights; `models/segments/`: the models of the segment confirmation
- `patterndecoder/`: Core Python modules  
  - `attention.py`: Implementation of various attention mechanisms  
  - `embedding.py`: Implementation of embedding mechanisms  
  - `transformer.py`: Base Transformer implementation  
  - `informer.py`: Informer model implementation  
  - `autoformer.py`: Autoformer model implementation  
  - `patterndecoder.py`: PatternDecoder model implementation  
  - `data.py`: Download and caching of the market data from Yahoo Finance and of the Electricity and Traffic data sets
  - `utils.py`: Data processing, feature engineering (includes calendaric features), training and evaluation functions
  - `training.py`: Random seeds and the chronological validation split
  - `tuning.py`: Hyperparameter search on the validation set
  - `study.py`: Seed and layer study over all models
  - `experiments.py`: Helpers shared by the tuning and study scripts
  - `revin.py`: Reversible instance normalization of each window's series input (`revin: true`)
  - `segrnn.py`: SegRNN, a GRU over segments without attention
  - `segment_confirmation.py`: Segment confirmation study: segment tokens on 100 series of Electricity and Traffic
  - `evaluation.py`: Median baseline, Diebold-Mariano test and forecast diagnostics
- `tests/`: Smoke tests for the models, the training pipeline, the evaluation and the segment confirmation (`python -m pytest tests`)
- `results/`: Results of the seed and layer study (`seed_layer_study.csv`, `seed_layer_study.md`) and of the segment confirmation (`segment_confirmation.md`, `segment_confirmation.csv`, `segment_confirmation_series.csv`)
- `.github/workflows/`: Pylint and tests on every push, plus manually started workflows that run the whole notebook ("Notebook full run", with or without retraining), the hyperparameter search, the seed and layer study and the segment confirmation on GitHub Actions
- `patterndecoder_evaluation_study.ipynb`: Main Jupyter notebook for model evaluation and analysis

## License

This project is licensed under the Apache-2.0 license - see the `LICENSE` file for details.
