"""
Tests for the weekly cross-section study (patterndecoder/weekly_cross_section.py).

Run from the repository root with: python -m pytest tests
"""

import numpy as np
import pandas as pd

from patterndecoder import cross_section, panel, weekly_cross_section
from tests.test_smoke import write_config

PARAMS = {
    "start": "2022-01-03",
    "end": "2023-01-01",
    "window_size": 30,
    "validation_split": 0.2,
    "target_days": 5,
}


def test_panel_data_sums_the_next_five_days():
    """The five-day target sums the excess returns of the day and the four after it."""
    synthetic = panel.synthetic_panel(PARAMS)
    daily, weekly = panel.panel_data(synthetic), panel.panel_data(synthetic, target_days=5)
    expected = np.full_like(daily["target"], np.nan)
    for row in range(len(expected) - 4):
        expected[row] = daily["target"][row : row + 5].sum(axis=0)
    np.testing.assert_allclose(weekly["target"], expected, equal_nan=True)
    assert np.isnan(weekly["target"][-4:]).all()
    np.testing.assert_allclose(weekly["features"], daily["features"], equal_nan=True)
    np.testing.assert_allclose(weekly["oracle"], 0.9091 * daily["oracle"], equal_nan=True)


def test_split_rows_leave_out_the_last_days_of_each_part():
    """No five-day target of one part sums returns of the next part."""
    rows = panel.split_rows(1000, PARAMS, 0.5)
    assert rows["fit"][0] == 30 and rows["fit"][-1] == 395
    assert rows["val"][0] == 400 and rows["val"][-1] == 495
    assert rows["test"][0] == 500 and rows["test"][-1] == 595
    assert rows["fit"][-1] + 4 < rows["val"][0] and rows["val"][-1] + 4 < rows["test"][0]


def test_reversal_rule_uses_the_excess_return_of_the_last_days():
    """The weekly reversal rule regresses on the sum of the last five excess returns."""
    inputs = np.random.default_rng(1).normal(size=(50, 30, 4)).astype("float32")
    weekly = cross_section.reversal_design(inputs, 5)
    np.testing.assert_allclose(weekly[:, 1], inputs[:, -5:, 0].sum(axis=1), rtol=1e-6)
    np.testing.assert_allclose(cross_section.reversal_design(inputs)[:, 1], inputs[:, -1, 0])


def forecasts(window_days=60, stocks=30, seed=4):
    """Seed-averaged-like forecasts of two windows: stronger signals for some models."""
    rng = np.random.default_rng(seed)
    strengths = {
        "Naive": (0.0, 0.0),
        "Reversal": (0.2, 0.2),
        "Linear": (0.1, 0.1),
        "Transformer": (0.3, 0.3),
        "PatternDecoder": (0.3, 0.25),
        "PatternDecoderNoConvBlock": (0.6, 0.5),
    }
    rows = []
    for start, first in ((0.5, "2024-01-01"), (0.6, "2024-06-03")):
        dates = pd.bdate_range(first, periods=window_days).strftime("%Y-%m-%d")
        actual = rng.normal(0, 0.03, (window_days, stocks))
        for seed_number in (1, 2):
            for model, (strength, val_ic) in strengths.items():
                noise = rng.normal(0, 0.03, actual.shape) if strength else 0.0
                prediction = strength * actual + noise if strength else np.zeros_like(actual)
                rows.append(
                    pd.DataFrame(
                        {
                            "model": model,
                            "seed": seed_number,
                            "test_start": start,
                            "date": np.repeat(dates, stocks),
                            "ticker": np.tile([f"S{i}" for i in range(stocks)], window_days),
                            "actual": actual.ravel(),
                            "prediction": np.ravel(prediction),
                            "val_mae": 0.02,
                            "val_ic": val_ic,
                            "target_days": 5,
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def test_week_starts_take_every_fifth_day_of_each_window():
    """Each starting day gives every fifth test day of each window."""
    averaged = forecasts()[["test_start", "date"]].drop_duplicates()
    starts = weekly_cross_section.week_starts(averaged, 5)
    assert len(starts) == 5 and all(len(dates) == 24 for dates in starts)
    first_window = sorted(averaged.loc[averaged["test_start"] == 0.5, "date"])
    assert list(starts[0][:12]) == first_window[::5]
    assert list(starts[2][:12]) == first_window[2::5]


def test_weekly_portfolio_holds_each_pick_for_a_week():
    """Known picks give the annualized weekly return, turnover and break-even cost."""
    dates = [f"2024-01-{day:02d}" for day in range(1, 21)]
    frame = pd.DataFrame(
        {
            "date": np.repeat(dates, 10),
            "ticker": np.tile([f"S{i}" for i in range(10)], 20),
            "prediction": np.tile(np.arange(10.0), 20),
            "actual": np.tile(0.001 * np.arange(10.0), 20),
        }
    )
    result = weekly_cross_section.weekly_portfolio(frame, pd.Index(dates[::5]), 5)
    assert np.isclose(result["long_short_gross_%"], round(100 * 252 / 5 * 0.008, 2))
    assert np.isclose(result["turnover"], 0.5)
    assert np.isclose(result["break_even_bp"], 160.0)


def test_summarize_tests_the_hypotheses(tmp_path, monkeypatch, capsys):
    """A clearly stronger PatternDecoderNoConvBlock passes H1 and H2 on both tests."""
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    path = tmp_path / "runs.csv"
    forecasts().to_csv(path, index=False)
    out = tmp_path / "summary.csv"
    weekly_cross_section.summarize([str(path)], str(out))
    text = capsys.readouterr().out
    assert "Regression benchmark for H2 (higher mean validation IC): Reversal" in text
    assert "Comparison model (highest mean validation IC of the others): Transformer" in text
    for label in ("H1", "H2"):
        line = next(line for line in text.splitlines() if line.startswith(f"- {label}:"))
        assert line.endswith("holds on this panel"), line
    pooled = pd.read_csv(out).set_index("model")
    tested = pooled.loc["PatternDecoderNoConvBlock"]
    assert tested["ic"] > tested["ic_vs_Reversal"] > 0 and tested["p_ic_weekly"] < 0.05
    assert tested["long_short_gross_%"] > 0 and isinstance(tested["net_all_starts_%"], str)
    assert np.isnan(pooled.loc["Naive", "ic"])
    windows = pd.read_csv(tmp_path / "summary_windows.csv")
    assert (windows["days"] == 60).all()


def test_run_and_summarize_on_the_synthetic_panel(tmp_path, monkeypatch):
    """Five-day runs on the synthetic panel leave out the last four days and find the oracle."""
    _, config_path = write_config(
        tmp_path,
        ticker=panel.SYNTHETIC_PANEL,
        data_path=f"{tmp_path}/",
        start=PARAMS["start"],
        end=PARAMS["end"],
        target_days=5,
    )
    monkeypatch.setattr(cross_section, "model_files", lambda: ["models/patterndecoder.yaml"])
    monkeypatch.setattr(cross_section, "PASSES", 1)
    paths = [str(tmp_path / f"run{seed}.csv") for seed in (1, 2)]
    for seed, path in zip((1, 2), paths):
        weekly_cross_section.run(seed, 0.5, path, width=0.4, config_path=str(config_path))
    frame = pd.read_csv(paths[0])
    assert list(frame.columns) == cross_section.FIELDS and (frame["target_days"] == 5).all()
    assert frame.groupby("model")["date"].nunique().eq(100).all()
    out = tmp_path / "summary.csv"
    weekly_cross_section.summarize(paths, str(out))
    pooled = pd.read_csv(out).set_index("model")
    assert pooled.loc["Oracle", "ic"] > 0.03 and pooled.loc["Reversal", "ic"] > 0
    assert np.isfinite(pooled.loc["PatternDecoder", "ic"])
