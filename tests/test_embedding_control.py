"""
Tests for the embedding control study (patterndecoder/embedding_control.py).

Run from the repository root with: python -m pytest tests
"""

import numpy as np
import pandas as pd

from patterndecoder import cross_section, embedding_control, robustness
from patterndecoder.data import describe_volume
from patterndecoder.embedding import DenseTokenEmbedding, TokenEmbedding
from patterndecoder.experiments import build_model
from patterndecoder.utils import load_config
from tests.test_smoke import write_config


def test_control_models_use_the_dense_embedding(tmp_path):
    """The controls are the Transformer and the decoder-only Transformer with a dense embedding."""
    params = load_config("config/config.yaml")
    params.update(training=True, verbose=False, n_features=1)
    originals = ("models/transformer.yaml", "models/decoderonly.yaml")
    for control_yaml, original_yaml in zip(embedding_control.CONTROL_FILES, originals):
        control, _ = build_model(params, control_yaml, str(tmp_path))
        original, _ = build_model(params, original_yaml, str(tmp_path))
        assert isinstance(control.token_embedding, DenseTokenEmbedding)
        assert isinstance(original.token_embedding, TokenEmbedding)
        assert type(control).__mro__[1] is type(original)
        assert load_config(control_yaml)["name"] in embedding_control.CONTROLS


def test_run_trains_the_models_of_the_design(tmp_path, monkeypatch):
    """Volume runs train all models and the controls; panel runs the six models of the 3 x 2."""
    calls = {}

    def recorder(kind):
        return lambda *args: calls.update({kind: load_config(args[4])["model_files"]})

    monkeypatch.setattr(robustness, "run", recorder("series"))
    monkeypatch.setattr(cross_section, "run", recorder("panel"))
    _, series_config = write_config(tmp_path, ticker="^NDX")
    embedding_control.run(11, 0.5, "out.csv", config_path=series_config)
    _, panel_config = write_config(tmp_path, ticker="SDAX-PANEL")
    embedding_control.run(11, 0.5, "out.csv", config_path=panel_config)
    assert len(calls["series"]) == 15
    assert set(embedding_control.CONTROL_FILES) <= set(calls["series"])
    names = {load_config(path)["name"] for path in calls["panel"]}
    assert names == {name for pair in embedding_control.PAIRS for name in pair}


def series_rows(days=200, seed=3):
    """Forecast rows of two windows and two seeds; PatternDecoderNoConvBlock is clearly best."""
    rng = np.random.default_rng(seed)
    models = {  # name: (weight of the actual value, validation MAE)
        "Naive": (0.0, 0.9),
        "PatternDecoderNoConvBlock": (0.7, 0.5),
        "PatternDecoder": (0.3, 0.7),
        "Transformer": (0.4, 0.8),
        "Informer": (0.3, 0.6),
        "DecoderOnlyTransformer": (0.3, 0.7),
        "TransformerNoConvBlock": (0.4, 0.7),
        "DecoderOnlyTransformerNoConvBlock": (0.3, 0.6),
    }
    rows = []
    for start, first in ((0.5, "2024-01-01"), (0.6, "2024-11-01")):
        dates = pd.bdate_range(first, periods=days).strftime("%Y-%m-%d")
        actual = rng.normal(0, 1, days)
        for seed_number in (11, 12):
            for model, (weight, val_mae) in models.items():
                noise = rng.normal(0, 0.3, days) if weight else np.zeros(days)
                rows += [
                    {"model": model, "seed": seed_number, "test_start": start, "date": date,
                     "actual": value, "prediction": weight * value + error, "val_mae": val_mae}
                    for date, value, error in zip(dates, actual, noise)
                ]
    return rows


def test_series_tests_choose_the_references_on_validation():
    """H1 compares with the best original model and H2 with the best control, both on validation."""
    lines = embedding_control.series_lines(series_rows())
    assert lines[0].startswith("- H1: PatternDecoderNoConvBlock against Informer")
    assert lines[1].startswith(
        "- H2: PatternDecoderNoConvBlock against DecoderOnlyTransformerNoConvBlock"
    )
    assert all(line.endswith("holds on this market") for line in lines[:2])
    assert len(lines) == 5 and "dense embedding, PatternDecoder: MAE -" in lines[4]


def test_panel_tests_use_the_daily_ic(tmp_path):
    """H2 on a panel compares daily ICs with the control of higher validation IC."""
    rng = np.random.default_rng(5)
    strengths = {
        "Naive": (0.0, 0.0),
        "PatternDecoderNoConvBlock": (0.6, 0.05),
        "PatternDecoder": (0.2, 0.03),
        "Transformer": (0.2, 0.03),
        "DecoderOnlyTransformer": (0.2, 0.03),
        "TransformerNoConvBlock": (0.2, 0.04),
        "DecoderOnlyTransformerNoConvBlock": (0.2, 0.02),
    }
    frames = []
    for start, first in ((0.5, "2024-01-01"), (0.6, "2024-06-03")):
        dates = pd.bdate_range(first, periods=60).strftime("%Y-%m-%d")
        actual = rng.normal(0, 0.02, (60, 25))
        for model, (strength, val_ic) in strengths.items():
            prediction = strength * actual + rng.normal(0, 0.02, actual.shape) * bool(strength)
            frames.append(pd.DataFrame({
                "model": model, "seed": 11, "test_start": start, "date": np.repeat(dates, 25),
                "ticker": np.tile([f"S{i}" for i in range(25)], 60), "actual": actual.ravel(),
                "prediction": prediction.ravel(), "val_mae": 0.01, "val_ic": val_ic,
                "target_days": 1,
            }))
    path = tmp_path / "panel.csv"
    pd.concat(frames)[cross_section.FIELDS].to_csv(path, index=False)
    lines = embedding_control.panel_lines(cross_section.load_forecasts([str(path)]))
    assert lines[0].startswith("- H2: PatternDecoderNoConvBlock minus TransformerNoConvBlock")
    assert lines[0].endswith("holds on this panel") and len(lines) == 4


def test_describe_volume_counts_days_with_volume():
    """Days with zero or missing volume do not count as reported."""
    volume = pd.Series([100.0, 0.0, np.nan, 50.0, 70.0])
    assert describe_volume(volume) == "volume reported on 3 of 5 days (60.0 %)"
