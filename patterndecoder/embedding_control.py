"""
Embedding control: is the lead of PatternDecoderNoConvBlock due to the
PatternDecoder or to its dense token embedding, and does it hold on new markets?

Pre-registered design, committed before any run of this study:

- Background: PatternDecoderNoConvBlock is the only model that led repeatedly:
  in trading volume with RevIN (first of 13 models on the DAX and the S&P 500,
  results/revin.md) and in the daily cross section (highest IC on the SDAX and
  the FTSE 250, results/cross_section.md). It differs from the other models in
  two ways: like every PatternDecoder, an LSTM over the inputs takes the place
  of the encoder; unlike every other model, each day is embedded by a dense
  projection instead of a convolution over neighbouring days.
- Control models: TransformerNoConvBlock and DecoderOnlyTransformerNoConvBlock,
  the Transformer and the decoder-only Transformer with the dense token
  embedding of PatternDecoderNoConvBlock (models/controls/). With the
  Transformer, the decoder-only Transformer and the PatternDecoder each in both
  versions, embedding and architecture vary independently (3 x 2).
- Use case A, trading volume with RevIN as in results/revin.md (overrides
  {"series": "log_volume", "input_scale": 1, "revin": true}), the 13 models and
  the two controls, ten new seeds (11 to 20), the five walk-forward windows:
  - two new markets: of the candidates, in this order, Nasdaq-100 (^NDX),
    Nikkei 225 (^N225), FTSE 100 (^FTSE) and CAC 40 (^FCHI), the first two
    with a reported volume on at least 99 % of the trading days from 5 February
    2021 to 5 February 2026, as printed by the data job before any training;
  - the DAX and the S&P 500 again, with the new seeds.
- Use case B, the daily cross section as in results/cross_section.md on the
  SDAX and FTSE 250 panels, with the six models of the 3 x 2 design and the
  new seeds.
- Hypotheses: one-sided Diebold-Mariano tests (absolute errors, Newey-West) of
  the pooled seed-ensemble forecasts; each counts as confirmed only if
  p < 0.05 on both new markets.
  H1 (replication): PatternDecoderNoConvBlock has a lower MAE than the best of
  the seven non-PatternDecoder models of the earlier studies (Transformer,
  Transformer_Conv, Transformer_Logsparse, DecoderOnlyTransformer,
  DecoderOnlyTransformer_Conv, Informer, Autoformer), chosen on the mean
  validation MAE.
  H2 (architecture, not embedding): PatternDecoderNoConvBlock has a lower MAE
  than the better of the two control models, chosen on the mean validation MAE.
- Secondary: H2 on the DAX and the S&P 500 and, with the IC instead of the
  MAE (one-sided Newey-West test of the daily IC difference, control chosen on
  the mean validation IC), on the SDAX and the FTSE 250; for each of the three
  architectures the effect of the dense embedding (dense minus convolutional,
  two-sided tests).
- Expected beforehand: H1 is plausible but not certain (on the DAX,
  PatternDecoderNoConvBlock was level with the Transformer); H2 is open.

Usage (the workflow runs it with {"study": "embedding_control"} in the overrides):
    python -m patterndecoder.embedding_control run --seed 11 --test-start 0.5 --out run.csv
    python -m patterndecoder.embedding_control summarize runs/*.csv --out summary.csv
"""

import os
import statistics
import tempfile

import numpy as np
import yaml

from patterndecoder import cross_section, robustness
from patterndecoder.evaluation import diebold_mariano
from patterndecoder.experiments import publish_summary, read_csv_rows, walk_forward_main
from patterndecoder.study import model_files
from patterndecoder.utils import load_config

ALPHA = 0.05
TESTED = "PatternDecoderNoConvBlock"
ORIGINAL_OTHERS = (
    "Transformer",
    "Transformer_Conv",
    "Transformer_Logsparse",
    "DecoderOnlyTransformer",
    "DecoderOnlyTransformer_Conv",
    "Informer",
    "Autoformer",
)
CONTROLS = ("TransformerNoConvBlock", "DecoderOnlyTransformerNoConvBlock")
# (convolutional embedding, dense embedding) for each architecture
PAIRS = (
    ("Transformer", "TransformerNoConvBlock"),
    ("DecoderOnlyTransformer", "DecoderOnlyTransformerNoConvBlock"),
    ("PatternDecoder", "PatternDecoderNoConvBlock"),
)
CONTROL_FILES = [
    "models/controls/transformer_noconv.yaml",
    "models/controls/decoderonly_noconv.yaml",
]
PANEL_FILES = [
    "models/transformer.yaml",
    "models/decoderonly.yaml",
    "models/patterndecoder.yaml",
    "models/patterndecoder_noconv.yaml",
] + CONTROL_FILES


def run(seed, test_start, out_path, width=0.1, config_path="config/config.yaml"):
    """
    Trains the models of the design for one seed and one test window: with the
    config and the model list of the design written to a temporary config.
    """
    params = load_config(config_path)
    panel = str(params["ticker"]).endswith("-PANEL")
    params["model_files"] = PANEL_FILES if panel else model_files() + CONTROL_FILES
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "config.yaml")
        with open(path, "w", encoding="utf-8") as file:
            yaml.safe_dump(params, file)
        (cross_section if panel else robustness).run(seed, test_start, out_path, width, path)


def one_sided(result, better_if_positive=False):
    """One-sided p-value from a two-sided test: the model is better (mean difference < 0)."""
    mean = result.get("mean_diff", result.get("mean"))
    if not np.isfinite(result["p_value"]):
        return float("nan")
    better = mean > 0 if better_if_positive else mean < 0
    return result["p_value"] / 2 if better else 1 - result["p_value"] / 2


def verdict(p_value):
    """Text for a one-sided test at ALPHA."""
    return "holds" if p_value < ALPHA else "does not hold"


def series_lines(rows):
    """Hypothesis tests and embedding effects for volume (MAE of the seed ensembles)."""
    forecasts = robustness.ensemble_forecasts(rows)
    windows = robustness.windows_of(forecasts)
    models = sorted({model for _, model in forecasts})

    def errors(model):
        return np.concatenate(
            [forecasts[(w, model)]["prediction"] - forecasts[(w, model)]["actual"] for w in windows]
        )

    val = {
        m: statistics.mean(v for w in windows for v in forecasts[(w, m)]["val_mae"]) for m in models
    }
    lines = []
    for label, candidates in (("H1", ORIGINAL_OTHERS), ("H2", CONTROLS)):
        reference = min((c for c in candidates if c in val), key=val.get)
        result = diebold_mariano(errors(TESTED), errors(reference))
        p_value = one_sided(result)
        change = 100 * result["mean_diff"] / float(np.mean(np.abs(errors(reference))))
        lines.append(
            f"- {label}: {TESTED} against {reference} (chosen on validation): MAE "
            f"{change:+.2f} %, one-sided p = {p_value:.3f}: {verdict(p_value)} on this market"
        )
    for conv, dense in PAIRS:
        result = diebold_mariano(errors(dense), errors(conv))
        change = 100 * result["mean_diff"] / float(np.mean(np.abs(errors(conv))))
        lines.append(
            f"- dense embedding, {conv}: MAE {change:+.2f} % "
            f"(two-sided p = {result['p_value']:.3f})"
        )
    return lines


def panel_lines(frames):
    """Hypothesis H2 and embedding effects for the cross section (daily IC)."""
    _, ics, validation = cross_section.daily_ics(frames)
    control = validation.loc[list(CONTROLS), "val_ic"].idxmax()
    test = cross_section.ic_test(ics[TESTED], ics[control])
    p_value = one_sided(test, better_if_positive=True)
    lines = [
        f"- H2: {TESTED} minus {control} (chosen on validation): IC {test['mean']:+.4f}, "
        f"one-sided p = {p_value:.3f}: {verdict(p_value)} on this panel"
    ]
    for conv, dense in PAIRS:
        test = cross_section.ic_test(ics[dense], ics[conv])
        lines.append(
            f"- dense embedding, {conv}: IC {test['mean']:+.4f} "
            f"(two-sided p = {test['p_value']:.3f})"
        )
    return lines


def summarize_with(paths, out_path, panel_tests, series_tests):
    """
    Prints the usual walk-forward or cross-section summary (optionally written
    as CSV) and returns the lines of a design's tests: ``panel_tests(frames)``
    for a panel, ``series_tests(rows)`` for a single series.
    """
    with open(paths[0], encoding="utf-8") as file:
        panel = "ticker" in file.readline().strip().split(",")
    if panel:
        frames = cross_section.load_forecasts(paths)
        cross_section.summarize(paths, out_path, frames)
        return panel_tests(frames)
    robustness.summarize(paths, out_path)
    return series_tests(read_csv_rows(paths))


def summarize(paths, out_path=None):
    """Prints the usual summary and the tests of the design."""
    lines = summarize_with(paths, out_path, panel_lines, series_lines)
    publish_summary("Embedding control: tests of the design", "\n".join(lines))


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
