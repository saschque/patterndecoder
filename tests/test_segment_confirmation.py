# pylint: disable=no-member
"""
Tests for the segment confirmation study, its segment models and SegRNN.

Run from the repository root with: python -m pytest tests
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import binom

from patterndecoder import segment_confirmation as study
from patterndecoder.data import LTSF_DATASETS, get_ltsf_data
from patterndecoder.embedding import segments
from patterndecoder.transformer import TransformerBlock
from patterndecoder.utils import load_config, load_model
from tests.test_smoke import write_config

SEGRNN = "models/segments/segrnn.yaml"


def write_series(path, rows=2_000, columns=4, seed=0):
    """A fake hourly data set without a header: daily cycles and noise; column 0 has an outage."""
    rng = np.random.default_rng(seed)
    hours = np.arange(rows)[:, None]
    values = 2 + np.sin(2 * np.pi * hours / 24 + np.arange(columns)) + rng.normal(
        0, 0.1, (rows, columns)
    )
    values[100:400, 0] = 0.0
    pd.DataFrame(values).to_csv(path, header=False, index=False, compression="gzip")


def small_params(**overrides):
    """The study settings with small models."""
    params = load_config("config/config.yaml")
    params.update(study.SETTINGS, d_model=8, units=16, forecast_horizon=96, seed=1)
    params.update(overrides)
    return params


def test_borders_follow_the_standard_splits():
    """70 % of the hours for training, 10 % for validation, 20 % for testing, as in Autoformer."""
    assert study.borders(26_304) == {"fit": 18_412, "val": 21_044, "test": 26_304}
    assert study.borders(17_544) == {"fit": 12_280, "val": 14_036, "test": 17_544}


def test_windows_take_the_steps_right_before_their_targets():
    """On a ramp, each target window starts where its inputs end, inside its part."""
    values = np.arange(2_000, dtype=float)
    sets = study.sample_sets(values, 96)
    ends = study.borders(2_000)
    assert ends == {"fit": 1_400, "val": 1_600, "test": 2_000}
    assert [len(sets[part][1]) for part in ("fit", "val", "test")] == [969, 105, 305]
    for part, start in (("fit", 336), ("val", 1_400), ("test", 1_600)):
        inputs, targets = sets[part]
        assert inputs.shape[1] == 336 and targets.shape[1] == 96
        np.testing.assert_array_equal(targets[:, 0], inputs[:, -1] + 1)
        assert targets[0, 0] == start and targets[-1, -1] == ends[part] - 1


def test_series_selection_skips_long_runs_and_is_fixed():
    """Series with a run of equal values longer than a week are never drawn."""
    assert study.longest_run(np.array([1.0, 1.0, 2.0, 2.0, 2.0, 3.0])) == 3
    assert study.longest_run(np.array([5.0, 5.0])) == 2
    data = np.random.default_rng(0).normal(size=(500, 8))
    data[:200, 3] = 0.0
    chosen = study.selected_series(data, 5)
    assert len(chosen) == 5 and 3 not in chosen and chosen == sorted(chosen)
    assert chosen == study.selected_series(data, 5)
    assert sorted(study.selected_series(data, 7)) == [0, 1, 2, 4, 5, 6, 7]


def test_benchmarks_on_a_daily_cycle():
    """On an exact daily cycle the last day repeated and the linear model are nearly exact."""
    hours = np.arange(3_000)
    values = np.sin(2 * np.pi * hours / 24)
    sets = study.sample_sets(values, 48)
    forecasts = study.benchmark_forecasts(sets)
    assert set(forecasts) == {"Linear", "SeasonalNaive", "LastValue"}
    np.testing.assert_allclose(forecasts["SeasonalNaive"]["test"], sets["test"][1], atol=1e-9)
    assert np.mean((forecasts["Linear"]["test"] - sets["test"][1]) ** 2) < 1e-3
    assert np.mean((forecasts["LastValue"]["test"] - sets["test"][1]) ** 2) > 0.1


def test_ltsf_data_are_read_from_the_data_path_and_checked(tmp_path, capsys):
    """An existing file is not downloaded again; a different file fails the checksum."""
    write_series(tmp_path / "Electricity.txt.gz")
    frame = get_ltsf_data("Electricity", f"{tmp_path}/")
    assert frame.shape == (2_000, 4) and set(LTSF_DATASETS) == {"Electricity", "Traffic"}
    values = study.standardized(frame[1].to_numpy())
    assert abs(values[:1_400].mean()) < 1e-9 and abs(values[:1_400].std() - 1) < 1e-9
    _, config_path = write_config(tmp_path, data_path=f"{tmp_path}/")
    study.data_command("Electricity", config_path)
    assert "2000 hours, 4 series, checksum differs" in capsys.readouterr().out


def test_segment_models_read_one_token_per_segment():
    """PatternDecoderSeg builds no encoder; both map 336 steps to the horizon via RevIN."""
    tf.keras.backend.clear_session()
    inputs = np.random.default_rng(3).normal(size=(2, 336, 1)).astype("float32")
    for path in study.MODELS[:2]:
        model = load_model(small_params(), path)
        assert model(inputs).shape == (2, 96)
        assert (model.inner.encoder is None) == ("patterndecoder_seg" in path)
        assert model.inner.output_seed is None
    assert TransformerBlock.output_seed == 42
    assert segments(inputs, 24).shape == (2, 14, 24)


def test_segrnn_forecasts_each_segment_from_the_final_state():
    """Each segment of the forecast is one GRU step from the state after the last segment."""
    params = small_params(forecast_horizon=48, revin=False, dropout=0.0)
    tf.keras.backend.clear_session()
    model = load_model(params, SEGRNN)
    inputs = np.random.default_rng(3).normal(size=(2, 336, 1)).astype("float32")
    forecasts = model(inputs, training=False).numpy()
    assert forecasts.shape == (2, 48)
    state = model.rnn(model.embedding(segments(inputs, 24)))
    query = tf.concat([model.position[1:2], model.channel], axis=-1)[None]
    second = model.projection(model.rnn(tf.repeat(query, 2, axis=0), initial_state=state))
    np.testing.assert_allclose(forecasts[:, 24:], second.numpy(), rtol=1e-4, atol=1e-5)


def test_segrnn_needs_a_horizon_of_whole_segments():
    """With RevIN it maps 336 steps to the horizon; a horizon of 30 steps is refused."""
    tf.keras.backend.clear_session()
    inputs = np.random.default_rng(3).normal(size=(2, 336, 1)).astype("float32")
    assert load_model(small_params(), SEGRNN)(inputs).shape == (2, 96)
    np.testing.assert_raises(ValueError, load_model, small_params(forecast_horizon=30), SEGRNN)


def test_design_models_settings_and_threshold():
    """Three neural models, 50 series per data set, 59 of 100 wins for a sign test at 5 %."""
    assert [load_config(path)["name"] for path in study.MODELS] == [
        "PatternDecoderSeg", "TransformerSeg", "SegRNN"
    ]
    assert study.HYPOTHESES == {
        "H1": ("PatternDecoderSeg", "TransformerSeg"), "H2": ("PatternDecoderSeg", "SegRNN")
    }
    assert study.SERIES == 50 and study.MAX_RUN == 168 and study.WINS_NEEDED == 59
    assert binom.sf(58, 100, 0.5) < 0.05 <= binom.sf(57, 100, 0.5)
    assert round(binom.sf(58, 100, 0.625), 2) == 0.80


def test_a_run_with_horizon_zero_only_writes_the_header(tmp_path):
    """Horizon 0 trains nothing, so that a run can just summarize earlier runs."""
    path = tmp_path / "s0_h0.csv"
    study.run("Traffic", 0, 0, str(path))
    assert pd.read_csv(path).empty and list(pd.read_csv(path).columns) == study.FIELDS


def test_complete_runs_take_the_most_complete_file(tmp_path):
    """A complete file replaces an aborted one; of equally complete files the first stays."""
    def write(name, models, value):
        rows = [
            {"data_set": "Traffic", "series": 2, "horizon": 96, "model": model, "seed": 1,
             "mse": value, "mae": value, "val_mse": value}
            for model in models
        ]
        pd.DataFrame(rows, columns=study.FIELDS).to_csv(tmp_path / name, index=False)
        return str(tmp_path / name)

    aborted = write("r1_s1_h96.csv", ["Linear", "SegRNN"], 1.0)
    complete = write("s1_h96.csv", ["Linear", "SegRNN", "TransformerSeg"], 2.0)
    again = write("s1_h96_again.csv", ["Linear", "SegRNN", "TransformerSeg"], 3.0)
    empty = write("s2_h96.csv", [], 0.0)
    frame = study.complete_runs([aborted, complete, again, empty])
    assert set(frame["model"]) == {"Linear", "SegRNN", "TransformerSeg"}
    assert (frame["mse"] == 2.0).all()


def test_run_and_summarize_on_a_fake_data_set(tmp_path, monkeypatch):
    """Short runs give one row per series and model, and the summary the ratios per series."""
    write_series(tmp_path / "Traffic.txt.gz")
    _, config_path = write_config(tmp_path, data_path=f"{tmp_path}/")
    monkeypatch.setattr(
        study, "SETTINGS", {**study.SETTINGS, "d_model": 8, "units": 16, "epochs": 1}
    )
    monkeypatch.setattr(study, "SERIES", 2)
    paths = []
    for seed in (1, 2):
        for horizon in (24, 48):
            paths.append(str(tmp_path / f"s{seed}_h{horizon}.csv"))
            study.run("Traffic", horizon, seed, paths[-1], config_path=config_path)
    frame = pd.read_csv(paths[0])
    assert list(frame.columns) == study.FIELDS and frame["series"].nunique() == 2
    expected = {"Linear", "SeasonalNaive", "LastValue", "PatternDecoderSeg", "TransformerSeg",
                "SegRNN"}
    assert set(frame["model"]) == expected and len(frame) == 2 * len(expected)
    assert 0 not in set(frame["series"])

    results, ratios = study.summarize(paths, str(tmp_path / "summary.csv"))
    assert set(results["model"]) == expected and (results["seeds"] == 2).all()
    assert len(ratios) == 2 and ratios.notna().all().all()
    assert list(ratios.columns)[:2] == ["PatternDecoderSeg / TransformerSeg",
                                        "PatternDecoderSeg / SegRNN"]
    assert (tmp_path / "summary_series.csv").exists()
