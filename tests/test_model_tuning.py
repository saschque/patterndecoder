"""
Tests for the per-model tuning study (patterndecoder/model_tuning.py).

Run from the repository root with: python -m pytest tests
"""

import json

import numpy as np
import pandas as pd
import yaml

from patterndecoder import cross_section, model_tuning, panel, robustness
from patterndecoder.embedding import DenseTokenEmbedding, TokenEmbedding
from patterndecoder.experiments import build_model
from patterndecoder.utils import load_config
from tests.test_embedding_control import series_rows
from tests.test_smoke import write_config


def test_settings_are_fixed_and_valid():
    """25 distinct settings, the default first, drawn the same way every time."""
    settings = model_tuning.configurations()
    assert len(settings) == 25 and settings == model_tuning.configurations()
    assert settings[0] == {
        "n_layers_enc": 2, "n_layers_dec": 1, "d_model": 16, "units": 64, "n_heads": 4,
        "dropout": 0.3, "learning_rate": 1.0e-4, "token_embedding": "conv",
    }
    assert len({json.dumps(s, sort_keys=True) for s in settings}) == 25
    for setting in settings:
        assert setting["d_model"] % setting["n_heads"] == 0
        assert setting["units"] in (2 * setting["d_model"], 4 * setting["d_model"])
    groups = [model_tuning.group_indices(group) for group in range(1, 6)]
    assert sorted(i for group in groups for i in group) == list(range(25))
    assert {len(group) for group in groups} == {5}


def test_build_model_applies_the_settings_of_one_model(tmp_path):
    """Tuned settings replace the general ones only for the model they name."""
    params = load_config("config/config.yaml")
    params.update(training=True, verbose=False)
    params["model_params"] = {
        "Transformer": {"d_model": 32, "units": 64, "token_embedding": "dense"}
    }
    model, config_path = build_model(params, "models/transformer.yaml", str(tmp_path))
    written = load_config(config_path)
    assert written["d_model"] == 32 and "model_params" not in written
    assert isinstance(model.token_embedding, DenseTokenEmbedding)
    other, config_path = build_model(params, "models/decoderonly.yaml", str(tmp_path))
    assert load_config(config_path)["d_model"] == 16
    assert isinstance(other.token_embedding, TokenEmbedding)


def search_rows(panel_scores):
    """Search rows of two models, three settings and two seeds."""
    rows = []
    for name, scores in (("A", (0.5, 0.4, 0.6)), ("B", (0.3, 0.35, 0.2))):
        for index, score in enumerate(scores):
            for seed, noise in zip(model_tuning.SEARCH_SEEDS, (-0.01, 0.01)):
                rows.append({
                    "model": name, "config": str(index), "seed": str(seed),
                    "val_mae": str(score + noise),
                    "val_ic": str(score + noise) if panel_scores else "",
                })
    return rows


def test_search_chooses_on_the_mean_validation_score():
    """Lowest mean validation MAE for series, highest mean validation IC for panels."""
    candidates = model_tuning.configurations()
    chosen, table, trials = model_tuning.chosen_settings(search_rows(panel_scores=False))
    assert chosen == {"A": candidates[1], "B": candidates[2]}
    assert table[0]["trials"] == 6 and table[0]["default_val_score"] == 0.5
    assert len(trials) == 6
    chosen, _, _ = model_tuning.chosen_settings(search_rows(panel_scores=True))
    assert chosen == {"A": candidates[2], "B": candidates[1]}
    text, _ = model_tuning.search_summary(search_rows(panel_scores=True))
    settings = json.loads(text.split("TUNED_SETTINGS ", 1)[1])
    assert settings["A"] == candidates[2]


def test_ties_go_to_the_lowest_setting_whatever_the_row_order():
    """Equal mean scores choose the setting with the lower index."""
    rows = [
        {"model": "A", "config": config, "seed": "101", "val_mae": "0.2", "val_ic": ""}
        for config in ("3", "1", "2")
    ]
    candidates = model_tuning.configurations()
    for ordered in (rows, rows[::-1]):
        chosen, _, _ = model_tuning.chosen_settings(ordered)
        assert chosen == {"A": candidates[1]}


def test_family_test_compares_the_validation_choices():
    """H1 compares the PatternDecoder variant and the other model best on validation."""
    lines = model_tuning.series_lines(series_rows())
    assert lines[0].startswith("- H1: PatternDecoderNoConvBlock against ")
    assert lines[0].endswith("holds on this data set")


def test_panel_family_test_uses_the_daily_ic(tmp_path):
    """On a panel the comparison uses the IC and the validation IC."""
    rng = np.random.default_rng(2)
    frames = []
    for model, strength, val_ic in (("Naive", 0.0, 0.0), ("PatternDecoder", 0.6, 0.05),
                                    ("PatternDecoder_Conv", 0.1, 0.01), ("Transformer", 0.1, 0.04)):
        dates = pd.bdate_range("2024-01-01", periods=80).strftime("%Y-%m-%d")
        actual = np.random.default_rng(9).normal(0, 0.02, (80, 20))
        noise = rng.normal(0, 0.02, actual.shape) * bool(strength)
        frames.append(pd.DataFrame({
            "model": model, "seed": 21, "test_start": 0.5, "date": np.repeat(dates, 20),
            "ticker": np.tile([f"S{i}" for i in range(20)], 80), "actual": actual.ravel(),
            "prediction": (strength * actual + noise).ravel(), "val_mae": 0.01,
            "val_ic": val_ic, "target_days": 1,
        }))
    path = tmp_path / "panel.csv"
    pd.concat(frames)[cross_section.FIELDS].to_csv(path, index=False)
    lines = model_tuning.panel_lines(cross_section.load_forecasts([str(path)]))
    assert lines[0].startswith("- H1: PatternDecoder against Transformer")
    assert lines[0].endswith("holds on this data set")


def test_run_dispatches_the_stages(tmp_path, monkeypatch):
    """The search gets the model and group numbers; the evaluation the tuned settings."""
    calls = {}
    monkeypatch.setattr(model_tuning, "search", lambda *args: calls.update(search=args[:2]))
    _, config_path = write_config(tmp_path, ticker="^GSPC", stage="search")
    model_tuning.run(3, 2.0, "out.csv", config_path=config_path)
    assert calls["search"] == (3, 2)
    tuned = {"^GSPC": {"Transformer": {"d_model": 32}}}
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(tuned), encoding="utf-8")
    monkeypatch.setattr(model_tuning, "CONFIGS_PATH", str(path))
    monkeypatch.setattr(
        robustness, "run", lambda *args: calls.update(evaluate=load_config(args[4])["model_params"])
    )
    _, config_path = write_config(tmp_path, ticker="^GSPC", stage="evaluate")
    model_tuning.run(21, 0.5, "out.csv", config_path=config_path)
    assert calls["evaluate"] == tuned["^GSPC"]


def small_search(tmp_path, monkeypatch, **changes):
    """Runs the search for the first model with two small settings and one seed."""
    small = [
        dict(model_tuning.configurations()[0], d_model=8, units=16, n_heads=2),
        dict(model_tuning.configurations()[0], d_model=8, units=16, n_heads=2,
             token_embedding="dense"),
    ]
    monkeypatch.setattr(model_tuning, "configurations", lambda: small)
    monkeypatch.setattr(model_tuning, "SEARCH_SEEDS", (1,))
    params, _ = write_config(tmp_path, data_path=f"{tmp_path}/", epochs=1, patience=1, **changes)
    params.update(training=True, verbose=False, model_overrides=False, stage="search")
    out = tmp_path / "search.csv"
    model_tuning.search(1, 1, str(out), params)
    return pd.read_csv(out)


def test_search_trains_a_series_model(tmp_path, monkeypatch):
    """A series search writes the validation MAE of each setting."""
    frame = small_search(tmp_path, monkeypatch, ticker="SYNTH-AR")
    assert len(frame) == 1 and np.isfinite(frame["val_mae"]).all()
    assert frame["val_ic"].isna().all()


def test_search_trains_a_panel_model(tmp_path, monkeypatch):
    """A panel search writes the validation MAE and IC of each setting."""
    monkeypatch.setattr(cross_section, "PASSES", 1)
    frame = small_search(
        tmp_path, monkeypatch, ticker=panel.SYNTHETIC_PANEL, start="2022-01-03", end="2023-01-01"
    )
    assert len(frame) == 1 and np.isfinite(frame[["val_mae", "val_ic"]]).all().all()


def test_tuned_settings_file_matches_the_design():
    """If committed, the tuned settings cover the data sets and models of the design."""
    try:
        with open(model_tuning.CONFIGS_PATH, encoding="utf-8") as file:
            tuned = json.load(file)
    except FileNotFoundError:
        return
    for ticker, by_model in tuned.items():
        params = dict(load_config("config/config.yaml"), ticker=ticker)
        names = {load_config(path)["name"] for path in model_tuning.study_models(params)}
        assert set(by_model) == names
        assert all(setting in model_tuning.configurations() for setting in by_model.values())
        assert yaml.safe_dump(by_model)
