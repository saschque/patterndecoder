"""
Segment confirmation: does the lead of PatternDecoderSeg hold on new data?

The hypotheses of the ETT benchmark (patterndecoder/ett_benchmark.py,
results/ett_benchmark.md) did not hold, but one comparison it reported without a
hypothesis favoured the PatternDecoder: with one token per segment of 24 steps,
PatternDecoderSeg had a lower test MSE than TransformerSeg, the same segment
tokens in the Transformer, in 10 of the 16 tasks (by 1.1 % on average). Found
among several comparisons, that may be chance. This study tests it on data
that none of the earlier studies used, with many series instead of four data
sets, and asks whether the PatternDecoder's attention adds anything to a
recurrent model over segments. The design was fixed before any run:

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
  forecast on its own (univariate, one model per series), as the oil
  temperature in the ETT benchmark.
- Task: as in the ETT benchmark, from the last 336 hours the next 96, 192, 336
  or 720 hours (direct forecasts) for every window of the test part; MSE and MAE
  on the standardized scale over all windows and steps.
- Models: PatternDecoderSeg and TransformerSeg of the ETT benchmark, and SegRNN
  (Lin et al. 2023; patterndecoder/segrnn.py), a GRU over the same segments
  without attention, in the variant of the paper that forecasts the segments
  of the horizon in parallel. All three with segments of 24 hours and the
  settings of the ETT benchmark (one encoder and one decoder layer, d_model 64,
  feed-forward width 256, 4 heads, dropout 0.3, learning rate 5e-4, batch size
  128, MSE loss, RevIN, last-step readout, at most 10 epochs, early stopping
  after 3 epochs without a lower validation MSE). Benchmarks as there: the
  linear model with the ridge penalty chosen on validation, the last day
  repeated, the last value repeated.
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
  0.625 (the share of tasks in the ETT benchmark), the test finds that with a
  probability of 80 %.
  H2: PatternDecoderSeg wins against SegRNN in the same way (at least 59 of
  the 100 series): its attention adds something to a recurrent model over the
  same segments.
  The sign test treats the series as independent; the series of a data set
  share their hours, so its p-value is approximate. Reported as well: the wins
  per data set and horizon, one-sided Wilcoxon signed-rank tests of the mean
  log ratios, TransformerSeg against SegRNN, all three against the linear
  model, the mean MSE per task and the mean ranks.

The study runs in the workflow "Walk-forward evaluation" with the overrides
``{"study": "segment_confirmation"}``, the ticker Electricity or Traffic, the
seeds ``[1, 2, 3]`` and the horizons as the windows input
(``[96, 192, 336, 720]``). As in the ETT benchmark, a run with the horizon 0
trains nothing, and the summary takes, for each data set, horizon and seed, the
most complete result file of the runs (``extra_runs`` of the workflow): a run
with the horizon 0 and both runs as ``extra_runs`` gives the test over the 100
series.

Usage:
    python -m patterndecoder.segment_confirmation run --seed 1 --test-start 96 --out run.csv
    python -m patterndecoder.segment_confirmation summarize run*.csv --out summary.csv
"""

import math
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from patterndecoder.data import get_ltsf_data
from patterndecoder.ett_benchmark import (
    LOOKBACK,
    SETTINGS,
    benchmark_forecasts,
    complete_runs,
    mse_table,
    trained_forecasts,
    windows,
)
from patterndecoder.experiments import publish_summary, walk_forward_main
from patterndecoder.long_memory import table_text
from patterndecoder.utils import load_config

SHARES = {"fit": 0.7, "test": 0.2}
SERIES = 50
SELECTION_SEED = 0
MAX_RUN = 168
WINS_NEEDED = 59
MODELS = (
    "models/benchmarks/patterndecoder_seg.yaml",
    "models/benchmarks/transformer_seg.yaml",
    "models/benchmarks/segrnn.yaml",
)
PAIRS = (
    ("PatternDecoderSeg", "TransformerSeg"),
    ("PatternDecoderSeg", "SegRNN"),
    ("TransformerSeg", "SegRNN"),
    ("PatternDecoderSeg", "Linear"),
    ("TransformerSeg", "Linear"),
    ("SegRNN", "Linear"),
)
HYPOTHESES = {"H1": PAIRS[0], "H2": PAIRS[1]}
FIELDS = ["data_set", "series", "horizon", "model", "seed", "mse", "mae", "val_mse"]


def borders(rows):
    """End rows of the training, validation and test parts (70 %, 10 % and 20 %)."""
    fit, test = (int(rows * SHARES[part]) for part in ("fit", "test"))
    return {"fit": fit, "val": rows - test, "test": rows}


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
    forecasts = chain(
        benchmark_forecasts(sets, params["ticker"]).items(),
        trained_forecasts(params, sets, workdir, MODELS),
    )
    for name, model_forecasts in forecasts:
        yield {"model": name, **loss_row(model_forecasts, sets)}


def run(seed, test_start, out_path, _width=None, config_path="config/config.yaml"):
    """
    Trains the models and computes the benchmarks on every series of the
    configured data set for one seed and one horizon (the ``test_start``
    argument of the walk-forward command line); writes one row per series and
    model as soon as it is done, so that the rows survive an aborted job.
    """
    pd.DataFrame(columns=FIELDS).to_csv(out_path, index=False)
    horizon = int(test_start)
    if horizon == 0:
        return
    params = {
        **load_config(config_path), **SETTINGS, "training": True, "verbose": False,
        "seed": seed, "model_overrides": False, "forecast_horizon": horizon,
    }
    data_set = params["ticker"]
    data = get_ltsf_data(params).to_numpy(dtype=float)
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
    # the file with the most rows: a job writes a row per series and model
    results = model_results(complete_runs(paths, size=len))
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
            out.with_name(f"{out.stem}_windows{out.suffix}"), index=False
        )
    return results, ratios


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
