"""
ETT benchmark: the PatternDecoder on the standard benchmarks of long forecasts.

Informer and Autoformer were developed on the ETT data, the standard benchmarks
for forecasts over many steps. There self-attention is at a disadvantage: it is
permutation-invariant and loses temporal order (Zeng et al. 2023, "Are
Transformers Effective for Time Series Forecasting?"), a linear model beats the
Transformer models, and an RNN that reads segments instead of single steps
(SegRNN, Lin et al. 2023) beats the best of them. The PatternDecoder is the only
model of this repository with a recurrent memory; if it is better than the other
Transformers anywhere, it should be here. The design was fixed before any run:

- Data: the four ETT data sets (ETTh1 and ETTh2 hourly, ETTm1 and ETTm2 every 15
  minutes, from two transformer stations; Zhou et al. 2021,
  github.com/zhouhaoyi/ETDataset, CC BY 4.0), univariate: the oil temperature
  (OT). The standard splits of Informer: 12 months for training, 4 for
  validation and 4 for testing (8,640, 2,880 and 2,880 hours; four times as
  many quarter hours), standardized with the mean and standard deviation of
  the training part.
- Task: from the last LOOKBACK = 336 steps, the next 96, 192, 336 or 720 steps
  (direct forecasts), for every window of the test part (stride one step). MSE
  and MAE on the standardized scale over all windows and steps, as in the
  literature.
- Models: PatternDecoder, Transformer, DecoderOnlyTransformer, Informer and
  Autoformer with one token per step (dense token embedding), and two models
  with one token per segment of SEGMENT = 24 steps (a day of hourly data, six
  hours of 15-minute data), as in SegRNN and PatchTST: PatternDecoderSeg, whose
  LSTM reads the 14 segments instead of 336 steps, and TransformerSeg, the same
  segment tokens in the Transformer, its control (models/benchmarks/).
- Settings, the same for all seven: one encoder and one decoder layer, d_model
  64, feed-forward width 256, 4 heads, dropout 0.3, learning rate 5e-4, batch
  size 128, MSE loss, RevIN, last-step readout; at most 10 epochs, early
  stopping after 3 epochs without a lower validation MSE (so that the largest
  runs fit the six hours of a job).
- Benchmarks: a linear model, least squares from the 336 inputs to the
  forecasts, both minus the last input, with the ridge penalty of
  RIDGE_PENALTIES that gives the lowest validation MSE (a class of models that
  contains DLinear and NLinear); the last day repeated; the last value repeated.
- Runs: five seeds (1 to 5) for each data set and horizon; the MSE of a model is
  the mean over its seeds.
- Hypotheses, over the 16 tasks (four data sets times four horizons):
  H1 (primary): the PatternDecoder variant with the lower validation MSE
  (PatternDecoder or PatternDecoderSeg) has a lower test MSE than the other
  neural model with the lowest validation MSE in at least WINS_NEEDED = 13 of
  the 16 tasks.
  H2: that variant has a lower test MSE than the linear model in at least 13 of
  the 16 tasks.
  With independent tasks and no difference, 13 or more wins of 16 occur with a
  probability of 1.1 %; the tasks are not independent (the same data at four
  horizons), so the count is a criterion of consistency rather than an exact
  test. Reported as well: Diebold-Mariano tests per task (the squared errors of
  each window, averaged over its steps and over the seeds; Newey-West with as
  many lags as steps), MAE, the PatternDecoder against the Transformer with the
  same tokens, and segments against single steps.

Implementation note, added after the first runs: at 336 steps the
auto-correlation of Autoformer aggregates 67 shifted copies of its values, and
with forecasts in batches of 512 the jobs ran out of memory in about 15 of the
80 runs. From then on, forecasts are computed in batches of the training size
(128) and the memory is freed between the models; the design is unchanged.
The jobs that failed were run again, and the summary takes, for each data set,
horizon and seed, the most complete result file of the runs (the first of
equally complete ones: those of the first runs, ``extra_runs`` of the
workflow). A run with the horizon 0 trains nothing; with ``extra_runs`` it
only summarizes earlier runs.

The study runs in the workflow "Walk-forward evaluation" with the overrides
``{"study": "ett_benchmark"}``, the ticker ETTh1, ETTh2, ETTm1 or ETTm2, the
seeds ``[1, 2, 3, 4, 5]`` and the horizons as the windows input
(``[96, 192, 336, 720]``); the four summaries together give the 16 tasks.

Usage:
    python -m patterndecoder.ett_benchmark run --seed 1 --test-start 96 --out run.csv
    python -m patterndecoder.ett_benchmark summarize run*.csv --out summary.csv
"""

import gc
import math
import tempfile
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from patterndecoder.data import get_ett_data
from patterndecoder.embedding_control import one_sided
from patterndecoder.evaluation import newey_west_test
from patterndecoder.experiments import build_model, publish_summary, walk_forward_main
from patterndecoder.long_memory import table_text
from patterndecoder.utils import fit_model, load_config

LOOKBACK = 336
HORIZONS = (96, 192, 336, 720)
SEGMENT = 24
MONTHS = {"fit": 12, "val": 4, "test": 4}
RIDGE_PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
WINS_NEEDED = 13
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
    "token_embedding": "dense",
    "segment_length": SEGMENT,
    "readout": "last",
    "revin": True,
    "revin_days": None,
    "input_scale": 1,
    "loss": ["mse"],
    "metrics": ["mse"],
    "target_days": 1,
    "n_features": 1,
    "window_size": LOOKBACK,
}
MODELS = (
    "models/benchmarks/patterndecoder_seg.yaml",
    "models/patterndecoder.yaml",
    "models/benchmarks/transformer_seg.yaml",
    "models/transformer.yaml",
    "models/decoderonly.yaml",
    "models/informer.yaml",
    "models/autoformer.yaml",
)
PATTERN_DECODERS = ("PatternDecoder", "PatternDecoderSeg")
OTHERS = ("Transformer", "TransformerSeg", "DecoderOnlyTransformer", "Informer", "Autoformer")
LINEAR = "Linear"
BENCHMARKS = (LINEAR, "SeasonalNaive", "LastValue")
PAIRS = (
    ("PatternDecoderSeg", "TransformerSeg"),
    ("PatternDecoder", "Transformer"),
    ("PatternDecoderSeg", "PatternDecoder"),
    ("TransformerSeg", "Transformer"),
)
FIELDS = ["data_set", "horizon", "model", "seed", "window", "mse", "mae", "val_mse"]


def steps_per_day(data_set):
    """
    96 for the data sets every 15 minutes (ETTm), 24 for the hourly ones (ETTh,
    and Electricity and Traffic of patterndecoder/segment_confirmation.py).
    """
    return 96 if data_set.startswith("ETTm") else 24


def borders(data_set):
    """End rows of the training, validation and test parts (months of 30 days)."""
    month = 30 * steps_per_day(data_set)
    ends = np.cumsum([MONTHS[part] for part in ("fit", "val", "test")]) * month
    return dict(zip(("fit", "val", "test"), (int(end) for end in ends)))


def standardized_series(params):
    """The oil temperature of the configured data set, standardized with its training part."""
    values = get_ett_data(params)["OT"].to_numpy(dtype=float)
    training = values[: borders(params["ticker"])["fit"]]
    return (values - training.mean()) / training.std()


def windows(values, start, stop, horizon, lookback=LOOKBACK):
    """Inputs and targets of every window whose targets lie in the rows [start, stop)."""
    stacked = np.lib.stride_tricks.sliding_window_view(
        values[start - lookback : stop], lookback + horizon
    )
    return stacked[:, :lookback].copy(), stacked[:, lookback:].copy()


def sample_sets(values, data_set, horizon):
    """Windows of the training, validation and test parts, as in Informer's data loader."""
    ends = borders(data_set)
    return {
        "fit": windows(values, LOOKBACK, ends["fit"], horizon),
        "val": windows(values, ends["fit"], ends["val"], horizon),
        "test": windows(values, ends["val"], ends["test"], horizon),
    }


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


def benchmark_forecasts(sets, data_set):
    """Validation and test forecasts of the linear model, the last day and the last value."""
    linear, penalty = linear_forecasts(sets)
    print(f"Linear: ridge penalty {penalty}", flush=True)
    day = steps_per_day(data_set)
    forecasts = {LINEAR: linear, "SeasonalNaive": {}, "LastValue": {}}
    for part in ("val", "test"):
        inputs, targets = sets[part]
        repeats = math.ceil(targets.shape[1] / day)
        forecasts["SeasonalNaive"][part] = np.tile(inputs[:, -day:], repeats)[:, : targets.shape[1]]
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


def trained_forecasts(params, sets, workdir, models=None):
    """
    Yields the name and the validation and test forecasts of each model of
    ``models`` (model YAML files; by default MODELS).
    """
    batch = int(params["batch_size"])
    for model_yaml in models or MODELS:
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


def loss_table(name, forecasts, sets, run_id):
    """
    One model's test losses per window, with its validation MSE; ``run_id`` is
    (data set, horizon, seed).
    """
    errors = forecasts["test"] - sets["test"][1]
    validation_mse = float(np.mean((forecasts["val"] - sets["val"][1]) ** 2))
    table = pd.DataFrame(
        {
            "window": np.arange(len(errors)),
            "mse": np.round(np.mean(errors**2, axis=1), 7),
            "mae": np.round(np.mean(np.abs(errors), axis=1), 7),
        }
    )
    return table.assign(
        data_set=run_id[0], horizon=run_id[1], model=name, seed=run_id[2],
        val_mse=round(validation_mse, 7),
    )


def write_losses(out_path, forecasts, sets, run_id):
    """Writes each model's losses as soon as it is done, so that they survive an aborted job."""
    pd.DataFrame(columns=FIELDS).to_csv(out_path, index=False)
    for name, values in forecasts:
        table = loss_table(name, values, sets, run_id)
        table[FIELDS].to_csv(out_path, mode="a", header=False, index=False)
        print(
            f"{name}: validation MSE {table['val_mse'].iat[0]:.5f}, "
            f"test MSE {table['mse'].mean():.5f}",
            flush=True,
        )


def run(seed, test_start, out_path, _width=None, config_path="config/config.yaml"):
    """
    Trains the models and computes the benchmarks for one seed and one horizon
    (the ``test_start`` argument of the walk-forward command line); writes the
    test losses per window.
    """
    horizon = int(test_start)
    if horizon == 0:
        pd.DataFrame(columns=FIELDS).to_csv(out_path, index=False)
        return
    params = load_config(config_path)
    params.update(
        SETTINGS, training=True, verbose=False, seed=seed, model_overrides=False,
        forecast_horizon=horizon,
    )
    data_set = params["ticker"]
    sets = sample_sets(standardized_series(params), data_set, horizon)
    counts = ", ".join(f"{part} {len(sample[1])}" for part, sample in sets.items())
    print(f"Windows: {counts}", flush=True)
    with tempfile.TemporaryDirectory() as workdir:
        forecasts = chain(
            benchmark_forecasts(sets, data_set).items(), trained_forecasts(params, sets, workdir)
        )
        write_losses(out_path, forecasts, sets, (data_set, horizon, seed))


def model_count(table):
    """The number of models in a result file."""
    return table["model"].nunique()


def complete_runs(paths, size=model_count):
    """
    The losses of the runs: for each data set, horizon and seed those of the
    result file with the most models (by default; the largest ``size`` of the
    table), the first of equally complete files (a job that ran again replaces
    one that was aborted).
    """
    chosen = {}
    for path in paths:
        table = pd.read_csv(path)
        if table.empty:
            continue
        key = tuple(table.loc[0, ["data_set", "horizon", "seed"]])
        if key not in chosen or size(table) > size(chosen[key]):
            chosen[key] = table
    return pd.concat(chosen.values(), ignore_index=True)


def model_results(frame):
    """MSE, MAE and validation MSE per data set, horizon and model (means over the seeds)."""
    per_seed = frame.groupby(["data_set", "horizon", "model", "seed"]).agg(
        mse=("mse", "mean"), mae=("mae", "mean"), val_mse=("val_mse", "first")
    )
    results = per_seed.groupby(["data_set", "horizon", "model"]).agg(
        mse=("mse", "mean"), mae=("mae", "mean"), val_mse=("val_mse", "mean"),
        seed_sd=("mse", "std"), seeds=("mse", "size"),
    )
    return results.reset_index()


def paired_test(losses, task, models):
    """
    One-sided Diebold-Mariano test of the first model against the second in a
    task (data set, horizon): mean difference of the window losses and p-value.
    """
    difference = losses.loc[(*task, models[0])] - losses.loc[(*task, models[1])]
    result = newey_west_test(difference.to_numpy(), max_lag=int(task[1]))
    return result["mean"], one_sided(result)


def lowest_validation(table, names):
    """The model of ``names`` in the table (indexed by model) with the lowest validation MSE."""
    present = [name for name in names if name in table.index]
    return min(present, key=lambda name: table.at[name, "val_mse"])


def task_rows(results, losses):
    """For each task: the models chosen on validation and the tests of H1 and H2."""
    rows = []
    for task, table in results.groupby(["data_set", "horizon"]):
        table = table.set_index("model")
        chosen = lowest_validation(table, PATTERN_DECODERS)
        other = lowest_validation(table, OTHERS)
        row = {"data_set": task[0], "horizon": task[1], "pattern_decoder": chosen, "other": other}
        for label, reference in (("h1", other), ("h2", LINEAR)):
            difference, p_value = paired_test(losses, task, (chosen, reference))
            row[f"{label}_mse"] = round(table.at[reference, "mse"], 6)
            row[f"{label}_win"] = bool(table.at[chosen, "mse"] < table.at[reference, "mse"])
            row[f"{label}_difference"] = round(difference, 6)
            row[f"{label}_p"] = round(p_value, 3)
        row["pattern_decoder_mse"] = round(table.at[chosen, "mse"], 6)
        rows.append(row)
    return pd.DataFrame(rows)


def pair_lines(results):
    """Wins and mean relative MSE difference of the first model of each pair against the second."""
    wide = results.pivot_table(index=["data_set", "horizon"], columns="model", values="mse")
    lines = []
    for first, second in PAIRS:
        if first in wide and second in wide:
            relative = 100 * (wide[first] / wide[second] - 1)
            lines.append(
                f"- {first} against {second}: lower MSE in {int((relative < 0).sum())} of "
                f"{len(relative)} tasks, mean difference {relative.mean():+.2f} %"
            )
    ranks = wide.rank(axis=1).mean().sort_values()
    lines.append(
        "- Mean rank over the tasks: "
        + ", ".join(f"{name} {rank:.2f}" for name, rank in ranks.items())
    )
    return lines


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


def summarize(paths, out_path=None):
    """Pools the runs: MSE and MAE per task and model, the tests of H1 and H2, the pairs."""
    frame = complete_runs(paths)
    results = model_results(frame)
    losses = frame.groupby(["data_set", "horizon", "model", "window"])["mse"].mean()
    tasks = task_rows(results, losses)
    lines = [
        "Seeds per model and task: "
        + ", ".join(sorted({str(count) for count in results["seeds"]})),
        "",
        *mse_table(results),
        "",
        *table_text(tasks),
        "",
        f"- H1: the PatternDecoder variant chosen on validation beats the other neural model "
        f"chosen on validation in {int(tasks['h1_win'].sum())} of {len(tasks)} tasks",
        f"- H2: it beats the linear model in {int(tasks['h2_win'].sum())} of {len(tasks)} tasks",
        f"  (the design needs {WINS_NEEDED} of 16 over the four data sets for each)",
        *pair_lines(results),
    ]
    publish_summary("ETT benchmark", "\n".join(lines))
    if out_path:
        results.round(6).to_csv(out_path, index=False)
        out = Path(out_path)
        tasks.to_csv(out.with_name(f"{out.stem}_windows{out.suffix}"), index=False)
    return results, tasks


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
