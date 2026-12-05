"""
Segment confirmation: is the PatternDecoder with segment tokens better than the
Transformer with the same tokens on long forecasts?

With one token per segment of 24 steps instead of one per step, the
PatternDecoder (PatternDecoderSeg: its LSTM reads the segments, its decoder the
segment embeddings) had a lower test MSE than the Transformer with the same
segment tokens (TransformerSeg) in 10 of the 16 tasks of the ETT benchmarks of
long forecasts (by 1.1 % on average), a comparison found among several and
reported without a hypothesis. This study tests that lead on new data, with many
series instead of four data sets, and asks whether the PatternDecoder's
attention adds anything to a recurrent model over segments. The design was fixed
before any run:

- Data: the two hourly data sets of Lai et al. (2018, "Modeling Long- and
  Short-Term Temporal Patterns with Deep Neural Networks",
  github.com/laiguokun/multivariate-time-series-data) that the literature on
  long forecasts uses besides ETT: Electricity, the consumption of 321 clients
  from 2012 to 2014 (26,304 hours), and Traffic, the occupancy of 862 road
  sensors in the San Francisco Bay Area (17,544 hours). The standard splits of
  Autoformer: the first 70 % of the hours for training, the next 10 % for
  validation, the last 20 % for testing; each series standardized with the
  mean and standard deviation of its training part.
- Series: SERIES = 50 per data set, drawn at random (numpy's default_rng with
  the seed SELECTION_SEED = 0) among the series whose longest run of equal
  values lasts at most a week (MAX_RUN = 168 hours), which leaves out series
  with outages or a late start (5 of Electricity, 2 of Traffic). Each series is
  forecast on its own (univariate, one model per series).
- Task: from the last 336 hours (LOOKBACK) the next 96, 192, 336 or 720 hours
  (direct forecasts) for every window of the test part; MSE and MAE on the
  standardized scale over all windows and steps.
- Models: PatternDecoderSeg and TransformerSeg (patterndecoder/patterndecoder.py,
  patterndecoder/transformer.py), and SegRNN (Lin et al. 2023;
  patterndecoder/segrnn.py), a GRU over the same segments without attention,
  in the variant of the paper that forecasts the segments of the horizon in
  parallel. All three with segments of 24 hours and the settings SETTINGS (one
  encoder and one decoder layer, d_model 64, feed-forward width 256, 4 heads,
  dropout 0.3, learning rate 5e-4, batch size 128, MSE loss, RevIN, last-step
  readout, at most 10 epochs, early stopping after 3 epochs without a lower
  validation MSE). Benchmarks: the linear model (least squares from the window
  to the horizon, both minus the last value, with the ridge penalty of
  RIDGE_PENALTIES that has the lowest validation MSE), the last day repeated,
  the last value repeated.
- Runs: three seeds (1 to 3) for each data set and horizon, each job for all 50
  series of its data set; the MSE of a model on a series and horizon is the
  mean over its seeds.
- A model wins a series against another if the geometric mean over the four
  horizons of the ratio of their test MSEs is below 1 (the mean of the log
  ratios below 0), so that each horizon counts the same.
- Hypotheses, over the 100 series of both data sets:
  H1 (primary): PatternDecoderSeg wins against TransformerSeg on more series
  than chance would give: one-sided sign test at 5 %, that is, on at least
  WINS_NEEDED = 59 of the 100 series. If a series is won with a probability of
  0.625 (the share of tasks in the ETT benchmarks), the test finds that with a
  probability of 80 %.
  H2: PatternDecoderSeg wins against SegRNN in the same way (at least 59 of
  the 100 series): its attention adds something to a recurrent model over the
  same segments.
  The sign test treats the series as independent; the series of a data set
  share their hours, so its p-value is approximate. Reported as well: the wins
  per data set and horizon, one-sided Wilcoxon signed-rank tests of the mean
  log ratios, TransformerSeg against SegRNN, all three against the linear
  model, the mean MSE per task and the mean ranks.

The study runs in the workflow "Segment confirmation"
(.github/workflows/segment-confirmation.yml), one run per data set with one job
per seed and horizon. A run with the horizon 0 trains nothing; its summary takes,
for each data set, horizon and seed, the most complete result file of the runs
listed in ``extra_runs``, so that a run with the horizon 0 and both runs as
``extra_runs`` gives the test over the 100 series.

Usage:
    python -m patterndecoder.segment_confirmation data --data-set Traffic
    python -m patterndecoder.segment_confirmation run --data-set Traffic --horizon 96 \\
        --seed 1 --out run.csv
    python -m patterndecoder.segment_confirmation summarize run*.csv --out summary.csv
"""

import argparse
import gc
import hashlib
import math
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import binomtest, wilcoxon

from patterndecoder.data import LTSF_DATASETS, get_ltsf_data
from patterndecoder.experiments import build_model, publish_summary
from patterndecoder.utils import fit_model, load_config

LOOKBACK = 336
HORIZONS = (96, 192, 336, 720)
SEGMENT = 24
DAY = 24
RIDGE_PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
SHARES = {"fit": 0.7, "test": 0.2}
SERIES = 50
SELECTION_SEED = 0
MAX_RUN = 168
WINS_NEEDED = 59
# SHA-256 of the files of LTSF_DATASETS used for the published results
DATA_SHA256 = {
    "Electricity": "3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa",
    "Traffic": "c7be5a00519d344a5ec0eabdbfec5ea0c7dd1eed5f9b1a3843a93bb88086a56d",
}
SETTINGS = {
    "d_model": 64,
    "units": 256,
    "n_heads": 4,
    "n_layers_enc": 1,
    "n_layers_dec": 1,
    "dropout": 0.3,
    "learning_rate": 5.0e-4,
    "batch_size": 128,
    "epochs": 10,
    "patience": 3,
    "segment_length": SEGMENT,
    "readout": "last",
    "revin": True,
    "loss": ["mse"],
    "metrics": ["mse"],
    "n_features": 1,
    "window_size": LOOKBACK,
}
MODELS = (
    "models/segments/patterndecoder_seg.yaml",
    "models/segments/transformer_seg.yaml",
    "models/segments/segrnn.yaml",
)
LINEAR = "Linear"
PAIRS = (
    ("PatternDecoderSeg", "TransformerSeg"),
    ("PatternDecoderSeg", "SegRNN"),
    ("TransformerSeg", "SegRNN"),
    ("PatternDecoderSeg", LINEAR),
    ("TransformerSeg", LINEAR),
    ("SegRNN", LINEAR),
)
HYPOTHESES = {"H1": PAIRS[0], "H2": PAIRS[1]}
FIELDS = ["data_set", "series", "horizon", "model", "seed", "mse", "mae", "val_mse"]


def borders(rows):
    """End rows of the training, validation and test parts (70 %, 10 % and 20 %)."""
    fit, test = (int(rows * SHARES[part]) for part in ("fit", "test"))
    return {"fit": fit, "val": rows - test, "test": rows}


def windows(values, start, stop, horizon, lookback=LOOKBACK):
    """Inputs and targets of every window whose targets lie in the rows [start, stop)."""
    stacked = np.lib.stride_tricks.sliding_window_view(
        values[start - lookback : stop], lookback + horizon
    )
    return stacked[:, :lookback].copy(), stacked[:, lookback:].copy()


def sample_sets(values, horizon):
    """Windows of the training, validation and test parts, as in Autoformer's data loader."""
    ends = borders(len(values))
    starts = {"fit": LOOKBACK, "val": ends["fit"], "test": ends["val"]}
    return {part: windows(values, starts[part], end, horizon) for part, end in ends.items()}


def standardized(values):
    """A series standardized with the mean and standard deviation of its training part."""
    training = values[: borders(len(values))["fit"]]
    return (values - training.mean()) / training.std()


def longest_run(values):
    """The length of the longest run of equal consecutive values."""
    changes = np.flatnonzero(np.diff(values) != 0)
    bounds = np.concatenate(([-1], changes, [len(values) - 1]))
    return int(np.diff(bounds).max())


def selected_series(data, count=None):
    """
    The columns of ``data`` (hours by series) of the study: ``count`` (by
    default SERIES) drawn at random with SELECTION_SEED among those whose
    longest run of equal values lasts at most MAX_RUN hours, in ascending order.
    """
    eligible = [
        column for column in range(data.shape[1]) if longest_run(data[:, column]) <= MAX_RUN
    ]
    chosen = np.random.default_rng(SELECTION_SEED).choice(
        eligible, size=count or SERIES, replace=False
    )
    return sorted(int(column) for column in chosen)


def linear_forecasts(sets):
    """
    Validation and test forecasts of the linear model (least squares from the
    inputs to the targets, both minus the last input, with an intercept) for
    the ridge penalty of RIDGE_PENALTIES with the lowest validation MSE, and
    that penalty.
    """
    def relative(sample):
        return sample[0] - sample[0][:, -1:], sample[1] - sample[0][:, -1:]

    inputs, targets = relative(sets["fit"])
    input_mean, target_mean = inputs.mean(axis=0), targets.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh((inputs - input_mean).T @ (inputs - input_mean))
    projected = eigenvectors.T @ ((inputs - input_mean).T @ (targets - target_mean))

    def forecasts(penalty):
        weights = eigenvectors @ (projected / (eigenvalues + penalty)[:, None])
        return {
            part: (relative(sets[part])[0] - input_mean) @ weights + target_mean
            + sets[part][0][:, -1:]
            for part in ("val", "test")
        }

    candidates = {penalty: forecasts(penalty) for penalty in RIDGE_PENALTIES}
    best = min(
        RIDGE_PENALTIES,
        key=lambda penalty: float(np.mean((candidates[penalty]["val"] - sets["val"][1]) ** 2)),
    )
    return candidates[best], best


def benchmark_forecasts(sets):
    """Validation and test forecasts of the linear model, the last day and the last value."""
    linear, penalty = linear_forecasts(sets)
    print(f"Linear: ridge penalty {penalty}", flush=True)
    forecasts = {LINEAR: linear, "SeasonalNaive": {}, "LastValue": {}}
    for part in ("val", "test"):
        inputs, targets = sets[part]
        repeats = math.ceil(targets.shape[1] / DAY)
        forecasts["SeasonalNaive"][part] = np.tile(inputs[:, -DAY:], repeats)[:, : targets.shape[1]]
        forecasts["LastValue"][part] = np.repeat(inputs[:, -1:], targets.shape[1], axis=1)
    return forecasts


def batches(sample, batch, seed=None):
    """Batched dataset of (inputs, targets); with a seed shuffled."""
    inputs, targets = sample
    data = tf.data.Dataset.from_tensor_slices(
        (inputs[..., None].astype("float32"), targets.astype("float32"))
    )
    if seed is not None:
        data = data.shuffle(len(targets), seed=seed, reshuffle_each_iteration=True)
    return data.batch(batch).prefetch(tf.data.AUTOTUNE)


def trained_forecasts(params, sets, workdir):
    """Yields the name and the validation and test forecasts of each model of MODELS."""
    batch = int(params["batch_size"])
    for model_yaml in MODELS:
        model, config_path = build_model(params, model_yaml, workdir)
        settings = load_config(config_path)
        fit_batches = batches(sets["fit"], batch, seed=int(settings["seed"]))
        _, model = fit_model(model, fit_batches, batches(sets["val"], batch), settings)
        forecasts = {
            part: model.predict(batches(sets[part], batch), verbose=0) for part in ("val", "test")
        }
        del model, fit_batches
        tf.keras.backend.clear_session()  # pylint: disable=no-member
        gc.collect()
        yield load_config(model_yaml)["name"], forecasts


def loss_row(forecasts, sets):
    """Test MSE and MAE and validation MSE of one model's forecasts."""
    errors = forecasts["test"] - sets["test"][1]
    return {
        "mse": round(float(np.mean(errors**2)), 7),
        "mae": round(float(np.mean(np.abs(errors))), 7),
        "val_mse": round(float(np.mean((forecasts["val"] - sets["val"][1]) ** 2)), 7),
    }


def series_rows(params, values, workdir):
    """
    Yields the model name and the losses of each benchmark and model on one
    standardized series, for the horizon of ``params``.
    """
    sets = sample_sets(values, params["forecast_horizon"])
    forecasts = chain(benchmark_forecasts(sets).items(), trained_forecasts(params, sets, workdir))
    for name, model_forecasts in forecasts:
        yield {"model": name, **loss_row(model_forecasts, sets)}


def data_command(data_set, config_path="config/config.yaml"):
    """Downloads a data set if needed and reports its size and whether it is the published one."""
    params = load_config(config_path)
    frame = get_ltsf_data(data_set, params["data_path"])
    path = Path(f"{params['data_path']}{data_set}.txt.gz")
    matches = hashlib.sha256(path.read_bytes()).hexdigest() == DATA_SHA256[data_set]
    print(
        f"{data_set}: {frame.shape[0]} hours, {frame.shape[1]} series, checksum "
        f"{'matches' if matches else 'differs from'} the published data"
    )
    if not matches:
        print("::warning::The data differ from the data used for the published results")


def run(data_set, horizon, seed, out_path, config_path="config/config.yaml"):
    """
    Trains the models and computes the benchmarks on every series of a data set
    for one seed and one horizon; writes one row per series and model as soon
    as it is done, so that the rows survive an aborted job. With the horizon 0
    it only writes the header.
    """
    pd.DataFrame(columns=FIELDS).to_csv(out_path, index=False)
    horizon = int(horizon)
    if horizon == 0:
        return
    params = {
        **load_config(config_path), **SETTINGS, "training": True, "verbose": False,
        "seed": seed, "model_overrides": False, "forecast_horizon": horizon,
    }
    data = get_ltsf_data(data_set, params["data_path"]).to_numpy(dtype=float)
    chosen = selected_series(data)
    print(f"{data_set}: series {', '.join(map(str, chosen))}", flush=True)
    with tempfile.TemporaryDirectory() as workdir:
        for series in chosen:
            for row in series_rows(params, standardized(data[:, series]), workdir):
                row.update(data_set=data_set, series=series, horizon=horizon, seed=seed)
                pd.DataFrame([row], columns=FIELDS).to_csv(
                    out_path, mode="a", header=False, index=False
                )
                print(
                    f"Series {series}, {row['model']}: validation MSE {row['val_mse']:.5f}, "
                    f"test MSE {row['mse']:.5f}",
                    flush=True,
                )


def complete_runs(paths):
    """
    The rows of the runs: for each data set, horizon and seed those of the
    result file with the most rows, the first of equally complete files (a job
    that ran again replaces one that was aborted).
    """
    chosen = {}
    for path in paths:
        table = pd.read_csv(path)
        if table.empty:
            continue
        key = tuple(table.loc[0, ["data_set", "horizon", "seed"]])
        if key not in chosen or len(table) > len(chosen[key]):
            chosen[key] = table
    return pd.concat(chosen.values(), ignore_index=True)


def model_results(frame):
    """MSE, MAE and validation MSE per data set, series, horizon and model (seed means)."""
    results = frame.groupby(["data_set", "series", "horizon", "model"]).agg(
        mse=("mse", "mean"), mae=("mae", "mean"), val_mse=("val_mse", "mean"),
        seeds=("mse", "size"),
    )
    return results.reset_index()


def mse_by_model(results):
    """The test MSEs with one column per model and one row per data set, series and horizon."""
    return results.pivot_table(
        index=["data_set", "series", "horizon"], columns="model", values="mse"
    )


def series_ratios(results):
    """
    For each series and pair of PAIRS, the mean over the horizons of the log
    ratio of the test MSEs (below 0: the first model wins the series); missing
    where one of the horizons of the results lacks one of the two models.
    """
    wide = mse_by_model(results)
    ratios = pd.DataFrame(
        {
            f"{first} / {second}": np.log(wide[first] / wide[second])
            for first, second in PAIRS
            if first in wide and second in wide
        }
    )
    grouped = ratios.groupby(level=["data_set", "series"])
    return grouped.mean().where(grouped.count() == results["horizon"].nunique())


def table_text(frame):
    """A DataFrame as the lines of a Markdown table."""
    header = " | ".join(frame.columns)
    body = (" | ".join(str(value) for value in row) for row in frame.itertuples(index=False))
    return [f"| {header} |", "|" + "---|" * frame.shape[1], *(f"| {row} |" for row in body)]


def mse_table(results):
    """MSE (MAE) of every model per data set and horizon, as a Markdown table."""
    results = results.assign(
        cell=[f"{mse:.4f} ({mae:.4f})" for mse, mae in zip(results["mse"], results["mae"])]
    )
    wide = results.pivot_table(
        index="model", columns=["data_set", "horizon"], values="cell", aggfunc="first"
    )
    wide = wide.loc[results.groupby("model")["mse"].mean().sort_values().index]
    wide.columns = [f"{data_set} {horizon}" for data_set, horizon in wide.columns]
    return table_text(wide.reset_index())


def pair_lines(ratios):
    """Wins, mean ratio and the one-sided sign and Wilcoxon tests of each pair over the series."""
    lines = []
    for pair in ratios:
        values = ratios[pair].dropna()
        wins = int((values < 0).sum())
        per_set = ", ".join(
            f"{name} {int((group < 0).sum())} of {len(group)}"
            for name, group in values.groupby(level="data_set")
        )
        sign = binomtest(wins, len(values), 0.5, alternative="greater").pvalue
        signed_rank = wilcoxon(values, alternative="less").pvalue
        lines.append(
            f"- {pair}: wins {wins} of {len(values)} series ({per_set}); geometric mean of the "
            f"MSE ratio {100 * (math.exp(values.mean()) - 1):+.2f} %; sign test p = {sign:.4f}, "
            f"Wilcoxon p = {signed_rank:.4f}"
        )
    return lines


def horizon_wins(results):
    """For each pair, the series won per data set and horizon, as a table."""
    wide = mse_by_model(results)
    rows = []
    for first, second in PAIRS:
        if first in wide and second in wide:
            won = (wide[first] < wide[second]).groupby(level=["data_set", "horizon"]).sum()
            cells = {f"{name} {horizon}": int(count) for (name, horizon), count in won.items()}
            rows.append({"pair": f"{first} / {second}", **cells})
    return pd.DataFrame(rows)


def hypothesis_lines(ratios):
    """The verdicts on H1 and H2 over the series present."""
    lines = []
    for label, (first, second) in HYPOTHESES.items():
        pair = f"{first} / {second}"
        if pair not in ratios:
            continue
        values = ratios[pair].dropna()
        wins = int((values < 0).sum())
        p_value = binomtest(wins, len(values), 0.5, alternative="greater").pvalue
        lines.append(
            f"- {label}: {first} wins against {second} on {wins} of {len(values)} series "
            f"(sign test p = {p_value:.4f}; the design needs {WINS_NEEDED} of the 100 series "
            f"of both data sets)"
        )
    return lines


def summarize(paths, out_path=None):
    """Pools the runs: mean MSE per task, wins per series, the tests of H1 and H2, the ranks."""
    results = model_results(complete_runs(paths))
    ratios = series_ratios(results)
    tasks = results.groupby(["data_set", "horizon", "model"])[["mse", "mae"]].mean().reset_index()
    ranks = mse_by_model(results).rank(axis=1).mean().sort_values()
    counts = ratios.groupby(level="data_set").size()
    lines = [
        "Seeds per model, series and horizon: "
        + ", ".join(sorted({str(count) for count in results["seeds"]})),
        "Series: " + ", ".join(f"{name} {count}" for name, count in counts.items()),
        "",
        "Mean MSE (MAE) over the series:",
        "",
        *mse_table(tasks),
        "",
        "Series won per data set and horizon:",
        "",
        *table_text(horizon_wins(results)),
        "",
        *hypothesis_lines(ratios),
        *pair_lines(ratios),
        "- Mean rank over the series and horizons: "
        + ", ".join(f"{name} {rank:.2f}" for name, rank in ranks.items()),
    ]
    publish_summary("Segment confirmation", "\n".join(lines))
    if out_path:
        results.round(6).to_csv(out_path, index=False)
        out = Path(out_path)
        ratios.round(6).reset_index().to_csv(
            out.with_name(f"{out.stem}_series{out.suffix}"), index=False
        )
    return results, ratios


def main():
    """Command line entry point: data, run and summarize."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    data_parser = commands.add_parser("data")
    data_parser.add_argument("--data-set", choices=sorted(LTSF_DATASETS), required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--data-set", choices=sorted(LTSF_DATASETS), required=True)
    run_parser.add_argument("--horizon", type=int, required=True)
    run_parser.add_argument("--seed", type=int, required=True)
    run_parser.add_argument("--out", required=True)
    summary_parser = commands.add_parser("summarize")
    summary_parser.add_argument("paths", nargs="+")
    summary_parser.add_argument("--out", help="CSV file for the pooled results")
    args = parser.parse_args()
    if args.command == "data":
        data_command(args.data_set)
    elif args.command == "run":
        run(args.data_set, args.horizon, args.seed, args.out)
    else:
        summarize(args.paths, args.out)


if __name__ == "__main__":
    main()
