# pylint: disable=no-member
"""
Tests for the ETT benchmark study.

Run from the repository root with: python -m pytest tests
"""

import math

import numpy as np
import pandas as pd
import tensorflow as tf

from patterndecoder import ett_benchmark
from patterndecoder.data import get_ett_data
from patterndecoder.embedding import SegmentEmbedding, segments
from patterndecoder.utils import load_config, load_model
from tests.test_smoke import write_config


def write_ett(path, rows=14_400, seed=0):
    """A fake hourly ETT file: a daily cycle with a trend and noise in OT."""
    rng = np.random.default_rng(seed)
    hours = np.arange(rows)
    values = np.sin(2 * np.pi * hours / 24) + hours / rows + rng.normal(0, 0.1, rows)
    frame = pd.DataFrame(
        {"date": pd.date_range("2016-07-01", periods=rows, freq="h"), "HUFL": 1.0, "OT": values}
    )
    frame.to_csv(path, index=False)


def test_borders_follow_the_standard_splits():
    """12, 4 and 4 months of 30 days, of hours or of quarter hours."""
    assert ett_benchmark.borders("ETTh1") == {"fit": 8640, "val": 11520, "test": 14400}
    assert ett_benchmark.borders("ETTm2") == {"fit": 34560, "val": 46080, "test": 57600}
    assert ett_benchmark.steps_per_day("ETTh2") == 24 and ett_benchmark.steps_per_day("ETTm1") == 96


def test_windows_take_the_steps_right_before_their_targets():
    """On a ramp, each target window starts where its inputs end, inside its part."""
    values = np.arange(14_400, dtype=float)
    sets = ett_benchmark.sample_sets(values, "ETTh1", 96)
    assert [len(sets[part][1]) for part in ("fit", "val", "test")] == [8209, 2785, 2785]
    for part, start in (("fit", 336), ("val", 8640), ("test", 11520)):
        inputs, targets = sets[part]
        assert inputs.shape[1] == 336 and targets.shape[1] == 96
        np.testing.assert_array_equal(targets[:, 0], inputs[:, -1] + 1)
        assert targets[0, 0] == start and targets[-1, -1] == start + len(targets) + 94


def test_ett_data_are_read_from_the_data_path_and_standardized(tmp_path):
    """An existing file is not downloaded again; the training part has mean 0 and std 1."""
    write_ett(tmp_path / "ETTh1.csv")
    params = {"data_path": f"{tmp_path}/", "ticker": "ETTh1", "type": "csv"}
    assert list(get_ett_data(params).columns) == ["HUFL", "OT"]
    values = ett_benchmark.standardized_series(params)
    assert abs(values[:8640].mean()) < 1e-9 and abs(values[:8640].std() - 1) < 1e-9


def test_benchmarks_on_a_daily_cycle(tmp_path):
    """The linear model learns the cycle; the last day repeats; the last value stays."""
    write_ett(tmp_path / "ETTh1.csv")
    params = {"data_path": f"{tmp_path}/", "ticker": "ETTh1", "type": "csv"}
    sets = ett_benchmark.sample_sets(ett_benchmark.standardized_series(params), "ETTh1", 48)
    forecasts = ett_benchmark.benchmark_forecasts(sets, "ETTh1")
    inputs, targets = sets["test"]
    np.testing.assert_array_equal(forecasts["SeasonalNaive"]["test"][:, 24:], inputs[:, -24:])
    np.testing.assert_array_equal(forecasts["LastValue"]["test"][:, -1], inputs[:, -1])
    mse = {name: np.mean((values["test"] - targets) ** 2) for name, values in forecasts.items()}
    assert mse["Linear"] < mse["SeasonalNaive"] < mse["LastValue"]


def test_complete_runs_take_the_most_complete_file(tmp_path):
    """A complete file replaces an aborted one; of equally complete files the first stays."""
    def write(name, models, value):
        rows = [
            {"data_set": "ETTh1", "horizon": 96, "model": model, "seed": 1, "window": 0,
             "mse": value, "mae": value, "val_mse": value}
            for model in models
        ]
        pd.DataFrame(rows, columns=ett_benchmark.FIELDS).to_csv(tmp_path / name, index=False)
        return str(tmp_path / name)

    aborted = write("r1_s1_w96.csv", ["Linear", "PatternDecoder"], 1.0)
    complete = write("s1_w96.csv", ["Linear", "PatternDecoder", "Autoformer"], 2.0)
    again = write("s1_w96_again.csv", ["Linear", "PatternDecoder", "Autoformer"], 3.0)
    empty = write("s2_w96.csv", [], 0.0)
    frame = ett_benchmark.complete_runs([aborted, complete, again, empty])
    assert set(frame["model"]) == {"Linear", "PatternDecoder", "Autoformer"}
    assert (frame["mse"] == 2.0).all()


def test_a_run_with_horizon_zero_only_writes_the_header(tmp_path):
    """Horizon 0 trains nothing, so that a run can just summarize earlier runs."""
    path = tmp_path / "s0_w0.csv"
    ett_benchmark.run(0, 0, str(path))
    assert pd.read_csv(path).empty and list(pd.read_csv(path).columns) == ett_benchmark.FIELDS


def test_segments_keep_the_order_of_the_steps():
    """Segment k holds the steps k * length to (k + 1) * length - 1."""
    inputs = tf.reshape(tf.range(2 * 48 * 1, dtype=tf.float32), (2, 48, 1))
    cut = segments(inputs, 24).numpy()
    assert cut.shape == (2, 2, 24)
    np.testing.assert_array_equal(cut[0, 1], np.arange(24, 48))
    assert SegmentEmbedding(8, 24)(inputs).shape == (2, 2, 8)


def test_segment_models_forecast_every_step_of_the_horizon():
    """PatternDecoderSeg and TransformerSeg map a window of 336 steps to the horizon."""
    params = load_config("config/config.yaml")
    params.update(ett_benchmark.SETTINGS, d_model=8, units=16, forecast_horizon=96, seed=1)
    inputs = np.random.default_rng(3).normal(size=(2, 336, 1)).astype("float32")
    for path in ett_benchmark.MODELS[:3:2]:
        tf.keras.backend.clear_session()
        assert load_model(params, path)(inputs).shape == (2, 96)


def test_design_models_and_settings():
    """Seven neural models, the same settings for all, 13 of 16 wins needed."""
    names = [load_config(path)["name"] for path in ett_benchmark.MODELS]
    assert set(names) == set(ett_benchmark.PATTERN_DECODERS) | set(ett_benchmark.OTHERS)
    assert ett_benchmark.HORIZONS == (96, 192, 336, 720) and ett_benchmark.LOOKBACK == 336
    assert ett_benchmark.LOOKBACK % ett_benchmark.SEGMENT == 0
    chance = sum(math.comb(16, wins) for wins in range(13, 17)) / 2**16
    assert ett_benchmark.WINS_NEEDED == 13 and round(chance, 3) == 0.011


def test_run_and_summarize_on_a_fake_data_set(tmp_path, monkeypatch):
    """Two short runs give losses per window, the models chosen on validation and the tests."""
    write_ett(tmp_path / "ETTh1.csv")
    _, config_path = write_config(tmp_path, ticker="ETTh1", data_path=f"{tmp_path}/")
    monkeypatch.setattr(ett_benchmark, "MODELS", ett_benchmark.MODELS[:3:2])
    small = {**ett_benchmark.SETTINGS, "d_model": 8, "units": 16, "epochs": 1}
    monkeypatch.setattr(ett_benchmark, "SETTINGS", small)
    paths = [str(tmp_path / f"s{seed}.csv") for seed in (1, 2)]
    for seed, path in zip((1, 2), paths):
        ett_benchmark.run(seed, 24, path, config_path=config_path)
    frame = pd.read_csv(paths[0])
    assert list(frame.columns) == ett_benchmark.FIELDS
    expected = {"Linear", "SeasonalNaive", "LastValue", "PatternDecoderSeg", "TransformerSeg"}
    assert set(frame["model"]) == expected
    assert frame.groupby("model").size().unique().tolist() == [2880 - 24 + 1]

    results, tasks = ett_benchmark.summarize(paths, str(tmp_path / "summary.csv"))
    assert set(results["model"]) == expected and (results["seeds"] == 2).all()
    row = tasks.iloc[0]
    assert row["pattern_decoder"] == "PatternDecoderSeg" and row["other"] == "TransformerSeg"
    assert 0 <= row["h1_p"] <= 1 and 0 <= row["h2_p"] <= 1
    assert (tmp_path / "summary_windows.csv").exists()
