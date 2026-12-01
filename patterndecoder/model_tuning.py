"""
Per-model tuning: does the PatternDecoder beat the other Transformers once
every model has its own tuned hyperparameters?

Pre-registered design, committed before any run of this study:

- Background: the earlier studies used one set of hyperparameters for every
  model, chosen on the validation data of the DAX daily returns
  (patterndecoder/tuning.py, results/seed_layer_study.md), where nothing is
  predictable and small, strongly regularized models win. Where there is a
  signal, these settings may hold models back, and one set for all models may
  favour some architectures.
- Data: the daily cross section on the SDAX and FTSE 250 panels (as in
  results/cross_section.md) and trading volume with RevIN on the S&P 500 and
  the Nasdaq-100 (as in results/embedding_control.md).
- Models: those of the earlier runs on each data set: all 13 for volume and
  on the SDAX, the nine of the confirmation on the FTSE 250.
- Search space: 1 to 3 encoder layers, 1 or 2 decoder layers, d_model 16, 32
  or 64, a feed-forward width of 2 or 4 times d_model, 2 or 4 attention heads,
  dropout 0.1 or 0.3, learning rate 1e-4, 3e-4 or 1e-3, and the convolutional
  or the dense token embedding (PatternDecoderNoConvBlock keeps its dense
  one). 24 combinations are drawn once from this grid with a fixed seed; with
  the default settings of config/config.yaml there are 25. Every model is
  trained with each of them and two seeds (101 and 102).
- Search data: only the training days of the first test window (the days
  before 50 % of the data), their last 20 % as validation data; all test
  windows lie after them. Each model gets the combination with the best mean
  validation score over the two seeds: the lowest validation MAE for volume,
  the highest validation IC for the panels. The chosen settings are committed
  (results/model_tuning_configs.json) before the evaluation runs.
- Evaluation: every model with its own settings, ten new seeds (21 to 30), the
  five walk-forward windows, otherwise as in the earlier studies.
- Hypothesis H1, one-sided at p < 0.05 and confirmed only if it holds on both
  panels: the PatternDecoder variant with the highest mean validation IC has a
  higher test IC than the other model with the highest mean validation IC
  (Newey-West test of the daily IC difference).
- Secondary: the same comparison for volume on the S&P 500 and the Nasdaq-100
  (one-sided Diebold-Mariano test of the MAE); the gain from tuning against
  the earlier runs with the default settings (descriptive, other seeds); the
  chosen settings.
- Expected beforehand: where there is a signal, tuning should improve most
  models somewhat; whether it changes the ranking of the architectures is open.

The workflow runs both stages with {"study": "model_tuning"} and "stage":
"search" or "evaluate" in the overrides. In the search stage, its seed input
numbers the model (1 to 13, or 1 to 9 on the FTSE 250) and its window input the
group of five settings (1 to 5).

Usage:
    python -m patterndecoder.model_tuning run --seed 3 --test-start 2 --out search.csv
    python -m patterndecoder.model_tuning summarize runs/*.csv --out summary.csv
"""

import itertools
import json
import os
import statistics
import tempfile
from collections import defaultdict

import numpy as np
import yaml

from patterndecoder import cross_section, robustness
from patterndecoder.embedding_control import one_sided, verdict
from patterndecoder.evaluation import diebold_mariano
from patterndecoder.experiments import (
    build_model,
    publish_summary,
    read_csv_rows,
    results_writer,
    walk_forward_main,
)
from patterndecoder.panel import load_panel, panel_data, panel_windows, split_rows
from patterndecoder.study import load_returns, model_files
from patterndecoder.utils import compile_and_train, load_config

SPACE = {
    "n_layers_enc": [1, 2, 3],
    "n_layers_dec": [1, 2],
    "d_model": [16, 32, 64],
    "units_factor": [2, 4],
    "n_heads": [2, 4],
    "dropout": [0.1, 0.3],
    "learning_rate": [1.0e-4, 3.0e-4, 1.0e-3],
    "token_embedding": ["conv", "dense"],
}
DEFAULT = {
    "n_layers_enc": 2,
    "n_layers_dec": 1,
    "d_model": 16,
    "units_factor": 4,
    "n_heads": 4,
    "dropout": 0.3,
    "learning_rate": 1.0e-4,
    "token_embedding": "conv",
}
TRIALS = 24
SPACE_SEED = 2026
SEARCH_SEEDS = (101, 102)
GROUPS = 5
FIRST_WINDOW = 0.5
CONFIGS_PATH = "results/model_tuning_configs.json"
SETTINGS = [
    "n_layers_enc", "n_layers_dec", "d_model", "units", "n_heads", "dropout", "learning_rate",
    "token_embedding",
]
SEARCH_FIELDS = ["model", "config", "seed", "val_mae", "val_ic"] + SETTINGS


def settings(combination):
    """Config values of one combination: the feed-forward width in units."""
    values = {key: value for key, value in combination.items() if key != "units_factor"}
    values["units"] = combination["units_factor"] * combination["d_model"]
    return values


def configurations():
    """The default settings, then TRIALS combinations drawn from SPACE without replacement."""
    grid = [
        dict(zip(SPACE, values))
        for values in itertools.product(*SPACE.values())
        if dict(zip(SPACE, values)) != DEFAULT
    ]
    picks = np.random.default_rng(SPACE_SEED).choice(len(grid), TRIALS, replace=False)
    return [settings(DEFAULT)] + [settings(grid[index]) for index in sorted(picks)]


def group_indices(group):
    """Indices of the settings in one of the GROUPS groups (1-based)."""
    return [int(i) for i in np.array_split(np.arange(len(configurations())), GROUPS)[group - 1]]


def is_panel(params):
    """Whether the config's ticker is a panel (cross section) or a single series."""
    return str(params["ticker"]).endswith("-PANEL")


def study_models(params):
    """Model files of the design: as in the earlier runs on the data set."""
    return cross_section.panel_model_files(params) if is_panel(params) else model_files()


def search_data(params):
    """Training data of the first test window: a series, or the panel's fit and validation sets."""
    if not is_panel(params):
        return robustness.split_window(load_returns(params), params, FIRST_WINDOW)[0]
    data = panel_data(load_panel(params), params.get("input_scale", 1))
    rows = split_rows(len(data["dates"]), params, FIRST_WINDOW)
    sets = {name: panel_windows(data, rows[name], params["window_size"]) for name in ("fit", "val")}
    sets["test"] = sets["val"]
    return sets


def trial_scores(trial, model_yaml, data, workdir):
    """Validation MAE (and IC for a panel) of one model trained with one setting and seed."""
    model, config_path = build_model(trial, model_yaml, workdir)
    if not is_panel(trial):
        history, _ = compile_and_train(model, data, config_path)
        return {"val_mae": float(min(history.history["val_mae"])), "val_ic": ""}
    forecasts = cross_section.train(model, data, load_config(config_path))
    return {
        "val_mae": float(np.mean(np.abs(forecasts["val"] - data["val"][1]))),
        "val_ic": cross_section.mean_ic(forecasts["val"], data["val"]),
    }


def search(model_number, group, out_path, params):
    """Trains one model with one group of settings and both search seeds."""
    model_yaml = study_models(params)[model_number - 1]
    name = load_config(model_yaml)["name"]
    data = search_data(params)
    candidates = configurations()
    with results_writer(out_path, SEARCH_FIELDS) as (write_row, workdir):
        for index in group_indices(group):
            for seed in SEARCH_SEEDS:
                trial = dict(params, **candidates[index], seed=seed)
                scores = trial_scores(trial, model_yaml, data, workdir)
                write_row({"model": name, "config": index, "seed": seed, **scores,
                           **candidates[index]})


def evaluate(seed, test_start, out_path, width, params):
    """Walk-forward run with each model's tuned settings (from CONFIGS_PATH)."""
    with open(CONFIGS_PATH, encoding="utf-8") as file:
        params["model_params"] = json.load(file)[params["ticker"]]
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "config.yaml")
        with open(path, "w", encoding="utf-8") as file:
            yaml.safe_dump(params, file)
        (cross_section if is_panel(params) else robustness).run(
            seed, test_start, out_path, width, path
        )


def run(seed, test_start, out_path, width=0.1, config_path="config/config.yaml"):
    """One job of the search (stage: search) or of the evaluation (stage: evaluate)."""
    params = load_config(config_path)
    params.update(training=True, verbose=False, model_overrides=False)
    if params.get("stage") == "search":
        search(int(seed), int(test_start), out_path, params)
    else:
        evaluate(seed, test_start, out_path, width, params)


def chosen_settings(rows):
    """
    Per model, the setting with the best mean validation score over the seeds
    (highest IC for panels, lowest MAE for series) and a summary row.
    """
    panel = any(row["val_ic"] not in ("", "nan") for row in rows)
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scores[row["model"]][int(row["config"])].append(
            float(row["val_ic"] if panel else row["val_mae"])
        )
    candidates = configurations()
    chosen, table, trials = {}, [], []
    for name, by_config in scores.items():
        means = {index: statistics.mean(values) for index, values in by_config.items()}
        best = (max if panel else min)(means, key=means.get)
        chosen[name] = candidates[best]
        table.append({
            "model": name,
            "trials": sum(len(values) for values in by_config.values()),
            "chosen": best,
            "val_score": round(means[best], 6),
            "default_val_score": round(means.get(0, float("nan")), 6),
            **candidates[best],
        })
        trials += [
            {"model": name, "config": index, "val_score": round(mean, 6), **candidates[index]}
            for index, mean in sorted(means.items())
        ]
    return chosen, table, trials


def search_summary(rows):
    """Markdown table of the chosen settings and their JSON for CONFIGS_PATH."""
    chosen, table, _ = chosen_settings(rows)
    columns = list(table[0])
    lines = [
        "Validation score: " + ("mean IC" if rows[0]["val_ic"] not in ("", "nan") else "mean MAE")
        + f" over the seeds {SEARCH_SEEDS}; setting 0 is the default.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    lines += ["| " + " | ".join(str(row[c]) for c in columns) + " |" for row in table]
    lines += ["", "TUNED_SETTINGS " + json.dumps(chosen, sort_keys=True)]
    return "\n".join(lines), table


def family_test_lines(validation, test, kind):
    """
    H1 or its secondary version: the best PatternDecoder variant against the
    best other model, both chosen on validation; ``test(name, other)`` returns
    the result of the comparison, ``kind`` is "IC" (higher is better) or "MAE".
    """
    benchmarks = robustness.BENCHMARKS + ("Reversal", "Linear")
    neural = sorted(name for name in validation if name not in benchmarks)
    pick = max if kind == "IC" else min
    tested = pick((n for n in neural if n.startswith("PatternDecoder")), key=validation.get)
    other = pick((n for n in neural if not n.startswith("PatternDecoder")), key=validation.get)
    result = test(tested, other)
    p_value = one_sided(result, better_if_positive=kind == "IC")
    difference = result.get("mean", result.get("mean_diff"))
    return [
        f"- H1: {tested} against {other} (both chosen on validation): {kind} difference "
        f"{difference:+.5f}, one-sided p = {p_value:.3f}: {verdict(p_value)} on this data set"
    ]


def series_lines(rows):
    """H1 for volume: Diebold-Mariano test of the MAE of the seed ensembles."""
    forecasts = robustness.ensemble_forecasts(rows)
    windows = robustness.windows_of(forecasts)
    models = {model for _, model in forecasts}
    validation = {
        m: statistics.mean(v for w in windows for v in forecasts[(w, m)]["val_mae"]) for m in models
    }

    def errors(model):
        return np.concatenate(
            [forecasts[(w, model)]["prediction"] - forecasts[(w, model)]["actual"] for w in windows]
        )

    return family_test_lines(
        validation, lambda a, b: diebold_mariano(errors(a), errors(b)), "MAE"
    )


def panel_lines(frames):
    """H1 for a panel: Newey-West test of the daily IC difference."""
    _, ics, validation = cross_section.daily_ics(frames)
    return family_test_lines(
        validation["val_ic"].dropna().to_dict(),
        lambda a, b: cross_section.ic_test(ics[a], ics[b]),
        "IC",
    )


def summarize(paths, out_path=None):
    """Summary of the search (chosen settings) or of the evaluation (results and H1)."""
    with open(paths[0], encoding="utf-8") as file:
        header = file.readline().strip().split(",")
    if "config" in header:
        rows = read_csv_rows(paths)
        text, table = search_summary(rows)
        publish_summary("Per-model tuning: chosen settings", text)
        if out_path:
            robustness.write_csv(out_path, table)
            robustness.write_csv(out_path.replace(".csv", "_windows.csv"), chosen_settings(rows)[2])
        return
    if "ticker" in header:
        frames = cross_section.load_forecasts(paths)
        cross_section.summarize(paths, out_path, frames)
        lines = panel_lines(frames)
    else:
        robustness.summarize(paths, out_path)
        lines = series_lines(read_csv_rows(paths))
    publish_summary("Per-model tuning: test of the design", "\n".join(lines))


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
