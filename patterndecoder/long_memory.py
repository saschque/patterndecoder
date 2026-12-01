"""
Long memory: a PatternDecoder whose LSTM reads a year of history.

The one part of the PatternDecoder that the other models lack is the LSTM whose
states its cross-attention reads, and in all earlier studies that LSTM read the
same 30 days as the attention; without it the model does about as well
(results/model_tuning.md). The strength of a recurrent network is to summarize
a long history cheaply, so this study gives the LSTM a year of history while
the decoder still reads the last 30 days, and tests it where a long history
should matter: the trading volume of single stocks. Volume rises sharply around
company reports, which recur every three months (SDAX companies publish
quarterly statements) or often every six months (FTSE 250), and around index
reviews; the previous report lies far outside the 30 days the models have seen
so far and the 22 days of HAR-X. The design was fixed before any run:

- Data: the SDAX and FTSE 250 panels of the cross-section study
  (patterndecoder/panel.py, 5 February 2021 to 5 February 2026). Target: each
  stock's log trading volume of the next day. Days without volume are no
  targets; as inputs they take the previous day's value, for at most
  FILL_DAYS days in a row.
- Inputs: for each stock and day its log volume and the calendar of the
  following trading day (sine and cosine of weekday, day of month and month,
  and the dummies for the third Friday and the quarterly expiry, as
  calendar_inputs with ``calendar: next`` and ``expiry_features: true``), so
  that the last row carries the calendar of the target day. The stock's
  identity is not an input. RevIN normalizes the log volume of each window by
  the mean and standard deviation of its last RECENT_DAYS days, for all models.
- Samples: all models are trained and tested on the same stock-days, those with
  a complete year (LONG_DAYS = 260 trading days) of inputs before them; the
  models with a memory of RECENT_DAYS = 30 days get the last 30 days of the
  same windows. One model for all stocks of a panel.
- Models: three architectures, each with a memory of 30 days or of a year.
  The PatternDecoder's cross-attention reads an LSTM over its memory plus the
  embedding, the Transformer's an attention encoder over its memory, and the
  DecoderOnlyTransformer's the embedded memory itself; the decoder reads the
  last 30 days. With 30 days these are the models of models/*.yaml; the year
  versions are in models/long_memory/ (PatternDecoderLong, TransformerLong,
  DecoderOnlyTransformerLong).
- Settings, the same for all six: the setting chosen most often for volume in
  results/model_tuning.md (one encoder and one decoder layer, d_model 64,
  feed-forward width 256, 4 heads, dropout 0.3, learning rate 1e-3), but with
  the dense token embedding: the convolutional one pads circularly and would
  mix the row of the last day with the first row of the window, 30 or 260 days
  earlier. MAE loss, last-step readout, batch size 128, and the training of
  the cross-section study (quarter passes, at most 10 passes, early stopping
  after 2 passes without a lower validation MAE).
- Benchmarks, fitted by least absolute deviations on all stock-days of the
  training data together: persistence (the previous day's log volume); HAR-X,
  the HAR regressors (the previous day's log volume and its means over 5 and
  22 days) with dummies for the target day's weekday, third Friday and
  quarterly expiry, as in patterndecoder/volume.py; and HAR-X long, the linear
  model with the same year of history, which adds the means over 63 and 252
  days and over the five days around 63, 126 and 252 days before the target
  day (a quarter, half a year and a year back). For the synthetic panel, the
  oracle.
- Evaluation: the five walk-forward test windows (August 2023 to February
  2026) with ten seeds (1 to 10), forecasts averaged over the seeds; MAE in
  log volume over all stock-days, and Diebold-Mariano tests on the daily mean
  absolute errors over the stocks (Newey-West).
- Hypotheses, each on both panels:
  H1 (primary): PatternDecoderLong has a lower test MAE than the one of the
  five other neural models with the lowest mean validation MAE (one-sided
  p < 0.05 on the SDAX and on the FTSE 250).
  H2: PatternDecoderLong has a lower test MAE than the one of HAR-X and HAR-X
  long with the lower mean validation MAE (one-sided p < 0.05 on both panels).
  Reported without a hypothesis: for each architecture the year against 30
  days, and the MAE on spike days (log volume at least log 2 above its mean
  over the 20 days before) and on the other days.
- Positive control, run before the panels: the same evaluation with two seeds
  on the synthetic event panel (``ticker: SYNTH-EVENT-PANEL``, see
  patterndecoder/panel.py): 40 stocks whose log volume has a spike every 63
  trading days. A memory of 30 days cannot see the previous spike, a year can.
  Reported: the share of the oracle's MAE reduction over HAR-X that each
  model reaches.

The study runs in the workflow "Walk-forward evaluation" with the overrides
``{"study": "long_memory"}`` and the ticker SDAX-PANEL, FTSE250-PANEL or
SYNTH-EVENT-PANEL.

Usage:
    python -m patterndecoder.long_memory run --seed 1 --test-start 0.5 --out run.csv
    python -m patterndecoder.long_memory summarize run*.csv --out summary.csv
"""

import math
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from statsmodels.regression.quantile_regression import QuantReg

from patterndecoder import cross_section
from patterndecoder.cross_section import ic_test
from patterndecoder.embedding_control import one_sided, verdict
from patterndecoder.experiments import build_model, publish_summary, walk_forward_main
from patterndecoder.panel import load_panel, split_rows
from patterndecoder.utils import calendar_inputs, fit_model, load_config
from patterndecoder.volume import calendar_dummies

LONG_DAYS = 260
RECENT_DAYS = 30
FILL_DAYS = 5
N_FEATURES = 9
SPIKE_DAYS = 20
SPIKE_LEVEL = math.log(2)
HAR_DAYS = (1, 5, 22)
LONG_MEANS = (63, 252)
SEASONAL_LAGS = (63, 126, 252)
SEASONAL_WIDTH = 5
SETTINGS = {
    "n_layers_enc": 1,
    "n_layers_dec": 1,
    "d_model": 64,
    "units": 256,
    "n_heads": 4,
    "dropout": 0.3,
    "learning_rate": 1.0e-3,
    "token_embedding": "dense",
    "readout": "last",
    "revin": True,
    "revin_days": RECENT_DAYS,
    "recent_days": RECENT_DAYS,
    "input_scale": 1,
    "batch_size": 128,
    "n_features": N_FEATURES,
    "target_days": 1,
}
# Model definitions and the days of memory they read, the year versions first
MODELS = (
    ("models/long_memory/patterndecoder_long.yaml", LONG_DAYS),
    ("models/long_memory/transformer_long.yaml", LONG_DAYS),
    ("models/long_memory/decoderonly_long.yaml", LONG_DAYS),
    ("models/patterndecoder.yaml", RECENT_DAYS),
    ("models/transformer.yaml", RECENT_DAYS),
    ("models/decoderonly.yaml", RECENT_DAYS),
)
LONG_MODEL = "PatternDecoderLong"
NEURAL = (
    "PatternDecoderLong", "TransformerLong", "DecoderOnlyTransformerLong",
    "PatternDecoder", "Transformer", "DecoderOnlyTransformer",
)
LINEAR = ("HARX", "HARXLong")
REFERENCE = "HARX"
PAIRS = (
    ("PatternDecoderLong", "PatternDecoder"),
    ("TransformerLong", "Transformer"),
    ("DecoderOnlyTransformerLong", "DecoderOnlyTransformer"),
)
FIELDS = [
    "model", "seed", "test_start", "date", "ticker", "actual", "prediction", "val_mae", "spike",
]
EPOCHS_PER_PASS = cross_section.EPOCHS_PER_PASS
PASSES = cross_section.PASSES
PATIENCE_PASSES = cross_section.PATIENCE_PASSES


def volume_panel(panel):
    """
    Log volume, inputs and targets of a panel.

    Returns:
        dict: ``dates`` and ``tickers``; ``log_volume`` (days x stocks): the
        log volume, gaps of at most FILL_DAYS days filled with the previous
        day's value; ``features`` (days x stocks x N_FEATURES): that log volume
        and the calendar of the following trading day; ``target`` (days x
        stocks): the log volume of the day, NaN on days without volume;
        ``spike``: whether the target is at least SPIKE_LEVEL above the mean of
        the filled log volume over the SPIKE_DAYS days before; ``oracle`` for
        the synthetic panel, its expectation of the target.
    """
    volume = panel.pivot(index="Date", columns="Ticker", values="Volume").sort_index()
    target = np.log(volume.where(volume > 0))
    filled = target.ffill(limit=FILL_DAYS)
    calendar = calendar_inputs(target.index, "next", expiry=True).to_numpy(dtype="float32")
    shape = (*target.shape, calendar.shape[1])
    features = np.concatenate(
        [filled.to_numpy(dtype="float32")[..., None], np.broadcast_to(calendar[:, None], shape)],
        axis=-1,
    )
    level = filled.rolling(SPIKE_DAYS).mean().shift(1)
    data = {
        "dates": target.index,
        "tickers": list(target.columns),
        "log_volume": filled.to_numpy(dtype=float),
        "features": features,
        "target": target.to_numpy(dtype=float),
        "spike": ((target - level) >= SPIKE_LEVEL).to_numpy(),
    }
    if "Oracle" in panel:
        oracle = panel.pivot(index="Date", columns="Ticker", values="Oracle")
        data["oracle"] = oracle.reindex(index=target.index, columns=target.columns).to_numpy(
            dtype=float
        )
    return data


def sample_set(data, rows, days=LONG_DAYS):
    """
    Keys (row of the target day, column of the stock) and targets of the
    stock-days among ``rows`` with a target and complete inputs on the ``days``
    days before.
    """
    finite = np.isfinite(data["features"][..., 0])
    counts = np.vstack([np.zeros((1, finite.shape[1]), dtype=int), np.cumsum(finite, axis=0)])
    rows = np.asarray(rows)
    complete = counts[rows] - counts[rows - days] == days
    picked, stocks = np.nonzero(complete & np.isfinite(data["target"][rows]))
    keys = np.column_stack([rows[picked], stocks])
    return keys, data["target"][keys[:, 0], keys[:, 1]].astype("float32")


def window_batches(features, sample, days, batch, seed=None):
    """
    Batched dataset of (windows, targets) for a sample (keys, targets): each
    key's inputs on the ``days`` days before its target day, cut from
    ``features`` (days x stocks x features) as the batches are drawn; with a
    seed shuffled and repeated.
    """
    keys, targets = sample
    stocks_first = tf.constant(np.ascontiguousarray(np.transpose(features, (1, 0, 2))))
    offsets = tf.range(-days, 0, dtype=tf.int32)
    data = tf.data.Dataset.from_tensor_slices((keys.astype("int32"), targets[:, None]))
    if seed is not None:
        data = data.shuffle(len(targets), seed=seed, reshuffle_each_iteration=True).repeat()

    def cut(batch_keys, batch_targets):
        rows = batch_keys[:, :1] + offsets[None, :]
        stocks = tf.broadcast_to(batch_keys[:, 1:], tf.shape(rows))
        return tf.gather_nd(stocks_first, tf.stack([stocks, rows], axis=-1)), batch_targets

    return data.batch(batch).map(cut, num_parallel_calls=tf.data.AUTOTUNE).prefetch(
        tf.data.AUTOTUNE
    )


def har_regressors(log_volume, extended=False):
    """
    Regressors of HAR-X (days x stocks x regressors) for the target day of each
    row: the means of the log volume over the 1, 5 and 22 days before; with
    ``extended`` (HAR-X long) also over the 63 and 252 days before and over the
    SEASONAL_WIDTH days around 63, 126 and 252 days before.
    """
    frame = pd.DataFrame(log_volume)
    days = HAR_DAYS + (LONG_MEANS if extended else ())
    columns = [frame.rolling(length).mean().shift(1) for length in days]
    if extended:
        around = frame.rolling(SEASONAL_WIDTH).mean()
        columns += [around.shift(lag - SEASONAL_WIDTH // 2) for lag in SEASONAL_LAGS]
    return np.stack([column.to_numpy() for column in columns], axis=-1)


def linear_design(regressors, dummies, keys):
    """A constant, the regressors of the keys' stock-days and the dummies of their days."""
    return np.column_stack(
        [np.ones(len(keys)), regressors[keys[:, 0], keys[:, 1]], dummies[keys[:, 0]]]
    )


def lad_coefficients(design, targets):
    """Coefficients of the least-absolute-deviations regression."""
    return QuantReg(targets.astype(float), design).fit(q=0.5).params


def benchmark_forecasts(sets, data):
    """
    Validation and test forecasts of persistence, HAR-X, HAR-X long and, for
    the synthetic panel, the oracle. The linear models are fitted on the
    training stock-days before the validation set (for the validation
    forecasts) or before the test window (for the test forecasts).
    """
    dummies = calendar_dummies(data["dates"]).to_numpy()
    training = tuple(np.concatenate([sets["fit"][i], sets["val"][i]]) for i in range(2))
    forecasts = {
        "Persistence": {
            part: data["log_volume"][sets[part][0][:, 0] - 1, sets[part][0][:, 1]]
            for part in ("val", "test")
        }
    }
    for name, extended in zip(LINEAR, (False, True)):
        regressors = har_regressors(data["log_volume"], extended)
        designs = {
            part: linear_design(regressors, dummies, keys)
            for part, keys in (("fit", sets["fit"][0]), ("val", sets["val"][0]),
                               ("training", training[0]), ("test", sets["test"][0]))
        }
        forecasts[name] = {
            "val": designs["val"] @ lad_coefficients(designs["fit"], sets["fit"][1]),
            "test": designs["test"] @ lad_coefficients(designs["training"], training[1]),
        }
    if "oracle" in data:
        forecasts["Oracle"] = {
            part: data["oracle"][sets[part][0][:, 0], sets[part][0][:, 1]]
            for part in ("val", "test")
        }
    return forecasts


def train(model, features, sets, days, params):
    """
    Trains a model on the fit samples with early stopping on the validation
    samples, as cross_section.train; returns its validation and test forecasts.
    """
    batch = int(params["batch_size"])
    passes = {"epochs": EPOCHS_PER_PASS * PASSES, "patience": EPOCHS_PER_PASS * PATIENCE_PASSES}
    fit_batches = window_batches(features, sets["fit"], days, batch, seed=int(params["seed"]))
    steps = math.ceil(len(sets["fit"][1]) / batch / EPOCHS_PER_PASS)
    val_batches = window_batches(features, sets["val"], days, batch)
    _, model = fit_model(model, fit_batches, val_batches, {**params, **passes}, steps)
    forecasts = {}
    for part in ("val", "test"):
        batches = window_batches(features, sets[part], days, 4 * batch)
        forecasts[part] = model.predict(batches, verbose=0)[:, 0]
    return forecasts


def trained_forecasts(params, data, sets, workdir):
    """Yields the name and the forecasts of each model of MODELS, with its days of memory."""
    for model_yaml, days in MODELS:
        model, config_path = build_model(dict(params, window_size=days), model_yaml, workdir)
        forecasts = train(model, data["features"], sets, days, load_config(config_path))
        yield load_config(model_yaml)["name"], forecasts


def forecast_rows(name, forecasts, sets, data, run_id):
    """
    One model's test forecasts per stock-day, with its validation MAE and the
    spike days; ``run_id`` is (seed, test_start).
    """
    keys, actuals = sets["test"]
    table = pd.DataFrame(
        {
            "ticker": np.asarray(data["tickers"])[keys[:, 1]],
            "date": data["dates"][keys[:, 0]].strftime("%Y-%m-%d"),
            "actual": np.round(actuals.astype(float), 6),
            "prediction": np.round(np.asarray(forecasts["test"], dtype=float), 6),
            "spike": data["spike"][keys[:, 0], keys[:, 1]].astype(int),
        }
    )
    validation_mae = float(np.mean(np.abs(sets["val"][1] - forecasts["val"])))
    table = table.assign(
        model=name, seed=run_id[0], test_start=run_id[1], val_mae=round(validation_mae, 7)
    )
    return table[FIELDS]


def write_tables(out_path, tables):
    """Writes forecast tables one by one, so that finished models survive an aborted job."""
    pd.DataFrame(columns=FIELDS).to_csv(out_path, index=False)
    for table in tables:
        table.to_csv(out_path, mode="a", header=False, index=False)
        print(f"{table['model'].iat[0]}: validation MAE {table['val_mae'].iat[0]}", flush=True)


def run(seed, test_start, out_path, width=0.1, config_path="config/config.yaml"):
    """
    Fits the benchmarks and trains the models for one seed and one test window,
    and writes the test forecasts.
    """
    params = load_config(config_path)
    params.update(
        SETTINGS, training=True, verbose=False, seed=seed, model_overrides=False,
        window_size=LONG_DAYS,
    )
    data = volume_panel(load_panel(params))
    parts = split_rows(len(data["dates"]), params, test_start, width)
    sets = {part: sample_set(data, rows) for part, rows in parts.items()}
    print("Samples:", ", ".join(f"{part} {len(sets[part][1])}" for part in sets), flush=True)
    benchmarks = benchmark_forecasts(sets, data)
    with tempfile.TemporaryDirectory() as workdir:
        forecasts = chain(benchmarks.items(), trained_forecasts(params, data, sets, workdir))
        run_id = (seed, test_start)
        tables = (forecast_rows(name, values, sets, data, run_id) for name, values in forecasts)
        write_tables(out_path, tables)


def load_forecasts(paths):
    """
    Seed-averaged test forecasts with their absolute errors (per model, window,
    day and stock), the mean validation MAE of each model over its runs and
    the number of runs.
    """
    forecasts = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    by_stock_day = forecasts.groupby(["model", "test_start", "date", "ticker"], sort=False)
    averaged = by_stock_day.agg(
        actual=("actual", "first"), prediction=("prediction", "mean"), spike=("spike", "first")
    ).reset_index()
    averaged["error"] = (averaged["actual"] - averaged["prediction"]).abs()
    runs = forecasts.groupby(["model", "seed", "test_start"], sort=False)["val_mae"].first()
    return averaged, runs.groupby("model", sort=False).mean(), runs.groupby("model").size()


def pooled_rows(averaged, daily, validation):
    """One row per model: pooled MAE, its comparison with HAR-X, spike days and validation."""
    errors = averaged.groupby("model", sort=False)["error"]
    mae = errors.mean()
    spike_mae = averaged[averaged["spike"] == 1].groupby("model")["error"].mean()
    other_mae = averaged[averaged["spike"] == 0].groupby("model")["error"].mean()
    by_window = averaged.groupby(["model", "test_start"])["error"].mean().unstack()
    rows = []
    for name in mae.sort_values().index:
        test = ic_test(daily[name], daily[REFERENCE])
        row = {
            "model": name,
            "mae": round(mae[name], 6),
            f"vs_{REFERENCE}_%": round(100 * (mae[name] / mae[REFERENCE] - 1), 2),
            f"p_vs_{REFERENCE}": round(test["p_value"], 3),
            f"windows_better_than_{REFERENCE}": int(
                (by_window.loc[name] < by_window.loc[REFERENCE]).sum()
            ),
            "mae_spike_days": round(spike_mae.get(name, np.nan), 6),
            "mae_other_days": round(other_mae.get(name, np.nan), 6),
            "val_mae": round(validation[name], 6),
        }
        if "Oracle" in mae:
            gain = mae[REFERENCE] - mae["Oracle"]
            row["oracle_share_%"] = round(100 * (mae[REFERENCE] - mae[name]) / gain, 1)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_lines(daily, validation):
    """The hypotheses (with the references chosen on validation) and the year against 30 days."""
    lines = []
    tests = (
        ("H1", [name for name in NEURAL if name != LONG_MODEL]),
        ("H2", list(LINEAR)),
    )
    for label, candidates in tests:
        candidates = [name for name in candidates if name in validation and name in daily]
        if LONG_MODEL not in daily or not candidates:
            continue
        reference = min(candidates, key=lambda name: validation[name])
        result = ic_test(daily[LONG_MODEL], daily[reference])
        p_value = one_sided(result)
        lines.append(
            f"- {label}: {LONG_MODEL} against {reference}, the lowest mean validation MAE of "
            f"{', '.join(candidates)}: daily MAE difference {result['mean']:+.6f}, "
            f"one-sided p = {p_value:.3f}: {verdict(p_value)}"
        )
    for long_name, short_name in PAIRS:
        if long_name in daily and short_name in daily:
            result = ic_test(daily[long_name], daily[short_name])
            lines.append(
                f"- {long_name} against {short_name}: daily MAE difference "
                f"{result['mean']:+.6f}, two-sided p = {result['p_value']:.3f}"
            )
    return lines


def table_text(frame):
    """A DataFrame as the lines of a Markdown table."""
    header = " | ".join(frame.columns)
    body = (" | ".join(str(value) for value in row) for row in frame.itertuples(index=False))
    return [f"| {header} |", "|" + "---|" * frame.shape[1], *(f"| {row} |" for row in body)]


def summarize(paths, out_path=None):
    """Pools the runs: MAE per model, tests against HAR-X, the hypotheses and the windows."""
    averaged, validation, runs = load_forecasts(paths)
    daily = averaged.groupby(["model", "date"])["error"].mean().unstack(0)
    pooled = pooled_rows(averaged, daily, validation)
    windows = (
        averaged.groupby(["test_start", "model"], sort=False)
        .agg(mae=("error", "mean"), days=("date", "nunique"), samples=("error", "size"))
        .reset_index()
        .sort_values(["test_start", "mae"])
    )
    windows["mae"] = windows["mae"].round(6)
    spike_share = averaged.drop_duplicates(["date", "ticker"])["spike"].mean()
    lines = [
        f"Runs per model: {', '.join(f'{name} {count}' for name, count in runs.items())}",
        f"{averaged['date'].nunique()} test days, {int(daily.count().max())} with forecasts; "
        f"share of spike stock-days {spike_share:.3f}",
        "",
        *table_text(pooled),
        "",
        *comparison_lines(daily, validation),
    ]
    publish_summary("Long memory", "\n".join(lines))
    if out_path:
        pooled.to_csv(out_path, index=False)
        out = Path(out_path)
        windows.to_csv(out.with_name(f"{out.stem}_windows{out.suffix}"), index=False)
    return pooled, windows


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
