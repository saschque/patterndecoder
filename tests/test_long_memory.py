# pylint: disable=no-member
"""
Tests for the long-memory study.

Run from the repository root with: python -m pytest tests
"""

import numpy as np
import pandas as pd
import tensorflow as tf

from patterndecoder import long_memory, panel
from patterndecoder.revin import RevIN
from patterndecoder.utils import load_config, load_model
from tests.test_smoke import write_config

DATES = {"start": "2021-02-05", "end": "2026-02-06"}


def test_event_panel_has_periodic_spikes_and_a_known_oracle():
    """The spikes recur every EVENT_PERIOD days, and the oracle misses only the AR(1) shocks."""
    spikes = panel.event_spikes(200, 5)
    assert list(np.flatnonzero(spikes == panel.EVENT_SPIKE)) == [5, 68, 131, 194]
    assert spikes[6] == panel.EVENT_SPIKE * panel.EVENT_DECAY
    frame = panel.synthetic_event_panel(DATES)
    volume = frame.pivot(index="Date", columns="Ticker", values="Volume")
    oracle = frame.pivot(index="Date", columns="Ticker", values="Oracle")
    shocks = (np.log(volume) - oracle).iloc[1:].stack()
    assert abs(shocks.mean()) < 0.005 and abs(shocks.std() - panel.EVENT_SHOCK) < 0.005


def small_panel():
    """Two stocks on 40 business days; B has no volume on day 10 and no data on days 20 to 26."""
    dates = pd.bdate_range("2024-01-01", periods=40, name="Date")
    volume = pd.DataFrame({"A": np.full(40, 100.0), "B": np.full(40, 1000.0)}, index=dates)
    volume.loc[dates[30], "A"] = 400.0
    volume.loc[dates[10], "B"] = 0.0
    volume.loc[dates[20:27], "B"] = np.nan
    frame = volume.stack().rename("Volume").reset_index().rename(columns={"level_1": "Ticker"})
    return frame.assign(Close=1.0, High=1.0, Low=1.0)


def test_volume_panel_fills_short_gaps_and_marks_spikes():
    """Inputs fill gaps of up to FILL_DAYS days, targets keep them missing; spikes and calendar."""
    data = long_memory.volume_panel(small_panel())
    log_volume, target = data["features"][..., 0], data["target"]
    stock_b = data["tickers"].index("B")
    assert np.isnan(target[10, stock_b]) and log_volume[10, stock_b] == np.float32(np.log(1000))
    assert np.isfinite(log_volume[20:25, stock_b]).all()
    assert np.isnan(log_volume[25:27, stock_b]).all() and np.isnan(target[20:27, stock_b]).all()
    stock_a = data["tickers"].index("A")
    assert data["spike"][30, stock_a] and data["spike"][:, stock_a].sum() == 1
    assert data["features"].shape == (40, 2, long_memory.N_FEATURES)
    # each row carries the weekday of the next trading day: the Thursdays 4 and 11 January
    # carry Friday's, the Wednesday before carries Thursday's
    friday = data["features"][3, stock_a, 1:3]
    np.testing.assert_allclose(friday, data["features"][8, stock_a, 1:3], atol=1e-6)
    assert not np.allclose(friday, data["features"][2, stock_a, 1:3])


def test_sample_set_keeps_stock_days_with_complete_windows():
    """A stock-day needs a target and finite inputs on all ``days`` days before it."""
    data = long_memory.volume_panel(small_panel())
    keys, targets = long_memory.sample_set(data, np.arange(10, 40), days=10)
    stock_b = data["tickers"].index("B")
    rows_b = keys[keys[:, 1] == stock_b, 0]
    # B's target is missing on days 10 and 20 to 26 and its inputs on days 25 and 26
    assert set(rows_b) == set(range(11, 20)) | set(range(37, 40))
    assert len(keys[keys[:, 1] != stock_b]) == 30
    np.testing.assert_allclose(targets, data["target"][keys[:, 0], keys[:, 1]])


def test_har_regressors_are_means_over_the_days_before_and_around_the_lags():
    """On a ramp, each mean equals the ramp at the middle of its days."""
    ramp = np.arange(400, dtype=float)[:, None]
    short = long_memory.har_regressors(ramp)
    long = long_memory.har_regressors(ramp, extended=True)
    row = 300
    np.testing.assert_allclose(short[row, 0], [row - 1, row - 3, row - 11.5])
    middles = [row - (days + 1) / 2 for days in long_memory.LONG_MEANS]
    np.testing.assert_allclose(long[row, 0, 3:5], middles)
    np.testing.assert_allclose(long[row, 0, 5:], [row - lag for lag in long_memory.SEASONAL_LAGS])


def event_sets(test_start=0.8):
    """Data and samples of the synthetic event panel for one test window."""
    params = {**DATES, "validation_split": 0.2, "window_size": long_memory.LONG_DAYS}
    data = long_memory.volume_panel(panel.synthetic_event_panel(params))
    parts = panel.split_rows(len(data["dates"]), params, test_start)
    return data, {part: long_memory.sample_set(data, rows) for part, rows in parts.items()}


def test_benchmarks_on_the_event_panel():
    """The oracle is best; HAR-X long, with a year of history, beats HAR-X; persistence is worst."""
    data, sets = event_sets()
    forecasts = long_memory.benchmark_forecasts(sets, data)
    mae = {
        name: float(np.mean(np.abs(sets["test"][1] - values["test"])))
        for name, values in forecasts.items()
    }
    assert mae["Oracle"] < mae["HARXLong"] < mae["HARX"] < mae["Persistence"]
    assert abs(mae["Oracle"] - 0.8 * panel.EVENT_SHOCK) < 0.01


def test_window_batches_cut_the_days_before_each_target():
    """Each window holds the inputs of its stock on the ``days`` days before its target day."""
    features = np.arange(50 * 3 * 2, dtype="float32").reshape(50, 3, 2)
    keys = np.array([[40, 0], [12, 2], [30, 1]])
    targets = np.array([1.0, 2.0, 3.0], dtype="float32")
    windows, labels = next(iter(long_memory.window_batches(features, (keys, targets), 10, 8)))
    for window, (row, stock) in zip(windows.numpy(), keys):
        np.testing.assert_array_equal(window, features[row - 10 : row, stock])
    np.testing.assert_array_equal(labels.numpy()[:, 0], targets)


def model_params(window):
    """Small settings of the study for a model reading ``window`` days."""
    params = load_config("config/config.yaml")
    params.update(long_memory.SETTINGS, d_model=8, units=16, window_size=window, seed=3)
    return params


def test_long_models_compute_the_short_models_on_a_short_window():
    """With a window of RECENT_DAYS days, the year versions equal the models they extend."""
    inputs = np.random.default_rng(0).normal(size=(4, long_memory.RECENT_DAYS, 9))
    params = model_params(long_memory.RECENT_DAYS)
    for long_yaml, _ in long_memory.MODELS[:3]:
        short_yaml = long_yaml.replace("long_memory/", "").replace("_long", "")
        outputs = []
        for path in (long_yaml, short_yaml):
            tf.keras.backend.clear_session()
            outputs.append(load_model(params, path)(inputs.astype("float32")).numpy())
        np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)


def test_long_models_read_the_whole_window():
    """Changing only the first day of a year-long window changes the year versions' forecasts."""
    inputs = np.random.default_rng(1).normal(size=(2, long_memory.LONG_DAYS, 9)).astype("float32")
    changed = inputs.copy()
    changed[:, 0, 0] += 3.0
    for path, days in long_memory.MODELS[:3]:
        assert days == long_memory.LONG_DAYS
        tf.keras.backend.clear_session()
        model = load_model(model_params(days), path)
        assert not np.allclose(model(inputs).numpy(), model(changed).numpy())


class Zero(tf.keras.Model):  # pylint: disable=too-many-ancestors,too-few-public-methods
    """A model that forecasts zero."""

    def call(self, inputs, training=False):  # pylint: disable=unused-argument
        """Zero for each window."""
        return tf.zeros_like(inputs[:, -1, :1])


def test_revin_can_take_its_statistics_from_the_last_days():
    """A zero forecast maps back to the mean of the last ``stats_days`` days."""
    series = np.random.default_rng(2).normal(size=(3, 60, 2)).astype("float32")
    forecasts = RevIN(Zero(name="zero"), stats_days=30)(series).numpy()[:, 0]
    np.testing.assert_allclose(forecasts, series[:, -30:, 0].mean(axis=1), rtol=1e-4, atol=1e-5)
    full = RevIN(Zero(name="zero"))(series).numpy()[:, 0]
    np.testing.assert_allclose(full, series[:, :, 0].mean(axis=1), rtol=1e-4, atol=1e-5)


def test_design_models_and_settings():
    """The six models are the three architectures with 30 days and with a year of memory."""
    names = [load_config(path)["name"] for path, _ in long_memory.MODELS]
    assert names == list(long_memory.NEURAL)
    assert [days for _, days in long_memory.MODELS] == [260] * 3 + [30] * 3
    assert long_memory.SETTINGS["revin_days"] == long_memory.RECENT_DAYS == 30
    assert long_memory.SETTINGS["token_embedding"] == "dense"
    assert {long for long, _ in long_memory.PAIRS} == set(long_memory.NEURAL[:3])


def test_run_and_summarize_on_the_event_panel(tmp_path, monkeypatch):
    """Two short runs on the synthetic event panel give forecasts, a summary and the windows."""
    _, config_path = write_config(
        tmp_path,
        ticker=panel.SYNTHETIC_EVENT_PANEL,
        data_path=f"{tmp_path}/",
        start="2021-01-04",
        end="2022-12-31",
    )
    monkeypatch.setattr(long_memory, "MODELS", long_memory.MODELS[::3])
    monkeypatch.setattr(long_memory, "PASSES", 1)
    small = {**long_memory.SETTINGS, "d_model": 8, "units": 16}
    monkeypatch.setattr(long_memory, "SETTINGS", small)
    paths = [str(tmp_path / f"run{seed}.csv") for seed in (1, 2)]
    for seed, path in zip((1, 2), paths):
        long_memory.run(seed, 0.8, path, config_path=config_path)
    frame = pd.read_csv(paths[0])
    assert list(frame.columns) == long_memory.FIELDS
    expected = {"Persistence", "HARX", "HARXLong", "Oracle", "PatternDecoderLong", "PatternDecoder"}
    assert set(frame["model"]) == expected
    assert frame.groupby("model").size().nunique() == 1 and np.isfinite(frame["prediction"]).all()

    out = tmp_path / "summary.csv"
    pooled, windows = long_memory.summarize(paths, str(out))
    pooled = pooled.set_index("model")
    assert pooled["mae"].idxmin() == "Oracle" and pooled.loc["HARX", "oracle_share_%"] == 0
    assert set(pd.read_csv(tmp_path / "summary_windows.csv")["model"]) == expected
    assert set(windows["model"]) == expected
