# pylint: disable=E1101
"""
Weekly cross section: which stocks of a panel do best over the next five trading days?

Pre-registered design, committed before any run with five-day targets on a
panel. It follows the daily cross-section study (patterndecoder/cross_section.py)
and the weekly study of the DAX (patterndecoder/weekly.py):

- Question: do the models rank the stocks by their excess return over the next
  five trading days, and does a portfolio rebalanced once a week cover its
  costs? Short-term reversal, the signal found at the daily horizon in small
  and mid caps, has been documented at the weekly horizon (Lehmann 1990), and
  trading once a week incurs costs a fifth as often as trading every day.
- Target: each stock's excess log return over the next five trading days, the
  sum of its daily excess log returns (log return minus the mean log return of
  the panel's stocks that day); a stock with a missing day is left out of that
  day. Set by the override {"target_days": 5}.
- Inputs, models and training as in the daily study: the 30 days before the
  forecast with excess return, panel return, relative volume and range (the
  window length stays fixed at 30 days); one model for all stocks, trained on
  every day's five-day target; quarter-pass epochs, at most 10 passes, early
  stopping after 2 passes. SDAX: all 13 models; FTSE 250: the nine models of
  the confirmation.
- Panels: SDAX-PANEL (63 stocks) and FTSE250-PANEL (203 stocks) with the
  universes, data and date range of the daily study (5 February 2021 to 5
  February 2026). Not extended back in time: the universes are lists of 2020
  and 2023, so earlier years would hold only the companies that survived.
- Walk-forward: the five test windows of the daily study (August 2023 to
  February 2026), ten seeds, forecasts averaged over the seeds. Targets are
  summed within the training, validation and test days: the last four days of
  each part are left out, so no target reaches into the next part.
- Benchmarks: zero; the weekly reversal rule ("Reversal"), the LAD regression
  of the five-day excess return on the excess return of the previous five
  days; Linear, the LAD regression on all inputs; on the synthetic panel, the
  oracle.
- Main measure: the IC, the Spearman rank correlation between the forecasts
  and the five-day excess returns across the stocks of a day, averaged over
  the test days and tested with Newey-West (a) on all days, i.e. overlapping
  targets, with at least four lags, and (b) on every fifth day of each test
  window from its first day, i.e. non-overlapping weeks. A result counts only
  if p < 0.05 in both tests.
- Hypotheses, one-sided, each confirmed only if it holds on both panels:
  H1: PatternDecoderNoConvBlock has a positive mean IC.
  H2: PatternDecoderNoConvBlock has a higher mean IC than the regression
  benchmark (Reversal or Linear) with the higher mean validation IC.
  Secondary: PatternDecoderNoConvBlock and the PatternDecoder against the
  other neural model with the highest mean validation IC; everything else is
  descriptive.
- Portfolio: on every fifth day of each test window from its first day, buy
  the fifth of the stocks with the highest forecasts and sell the fifth with
  the lowest short, with equal weights, and hold for five days; costs of 5
  basis points per unit of turnover; annualized with 252 / 5 weeks a year;
  the break-even cost per unit of turnover. Robustness: the same for the four
  other starting days.
- Positive control first: two seeds on the synthetic panel (SYNTH-PANEL), whose
  daily excess returns reverse by 10 % of the previous day's; its oracle, the
  expected five-day excess return, is 0.91 times the next day's.
- Expected beforehand: a positive IC is likely, since weekly reversal is
  documented for small stocks; whether the models beat the reversal rule and
  whether the portfolio covers its costs is open, more likely not.

Usage:
    python -m patterndecoder.weekly_cross_section run --seed 1 --test-start 0.5 --out run.csv
    python -m patterndecoder.weekly_cross_section summarize runs/*.csv --out summary.csv
"""

import numpy as np
import pandas as pd

from patterndecoder.cross_section import (
    BENCHMARKS,
    COMPARED,
    COST,
    SHARE,
    TRADING_DAYS,
    daily_mae,
    ic_test,
    load_forecasts,
    run,
    window_rows,
)
from patterndecoder.experiments import publish_summary, walk_forward_main
from patterndecoder.panel import daily_ic, long_short

ALPHA = 0.05
TESTED = "PatternDecoderNoConvBlock"
REGRESSIONS = ("Reversal", "Linear")


def week_starts(averaged, days):
    """
    For each of the ``days`` possible starting days, the dates on every
    ``days``-th test day of each window from that day on.
    """
    by_window = [sorted(dates.unique()) for _, dates in averaged.groupby("test_start")["date"]]
    return [
        pd.Index([date for dates in by_window for date in dates[phase::days]])
        for phase in range(days)
    ]


def ic_tests(values, weekly, days):
    """
    Newey-West tests of a daily IC series (or IC differences): on all days with
    at least ``days - 1`` lags, and on the non-overlapping days ``weekly``.
    """
    count = int(values.notna().sum())
    overlapping = ic_test(values, max_lag=max(int(count ** (1 / 3)), days - 1))
    return overlapping, ic_test(values[values.index.isin(weekly)])


def one_sided(test):
    """One-sided p-value for a positive mean, from a two-sided test."""
    if not np.isfinite(test["p_value"]):
        return float("nan")
    return test["p_value"] / 2 if test["mean"] > 0 else 1 - test["p_value"] / 2


def weekly_portfolio(frame, starts, days):
    """
    Long-short portfolio rebalanced on the days ``starts`` and held for ``days``
    days: annualized mean returns before and after costs, Sharpe ratio after
    costs, turnover per rebalancing and break-even cost in basis points.
    """
    returns = long_short(frame[frame["date"].isin(starts)], SHARE, COST)
    periods = TRADING_DAYS / days
    net = returns["net"]
    return {
        "long_short_gross_%": round(100 * periods * returns["gross"].mean(), 2),
        "long_short_net_%": round(100 * periods * net.mean(), 2),
        "sharpe_net": round(float(net.mean() / net.std() * np.sqrt(periods)), 2),
        "turnover": round(float(returns["turnover"].mean()), 3),
        "break_even_bp": round(
            float(1e4 * returns["gross"].mean() / returns["turnover"].mean()), 2
        ),
    }


def model_row(name, frames, ics, starts, validation):
    """Pooled results of one model: IC tests, MAE, weekly portfolio and validation results."""
    frame, averaged = frames
    days = len(starts)
    own = averaged[averaged["model"] == name]
    overlapping, weekly = ic_tests(ics[name], starts[0], days)
    row = {
        "model": name,
        "ic": overlapping["mean"],
        "p_ic": overlapping["p_value"],
        "ic_weekly": weekly["mean"],
        "p_ic_weekly": weekly["p_value"],
        "single_run_ic": np.mean(
            [daily_ic(runs).mean() for _, runs in frame[frame["model"] == name].groupby("seed")]
        ),
    }
    for reference in REGRESSIONS:
        overlapping, weekly = ic_tests(ics[name] - ics[reference], starts[0], days)
        row[f"ic_vs_{reference}"] = overlapping["mean"]
        row[f"p_vs_{reference}"] = overlapping["p_value"]
        row[f"p_vs_{reference}_weekly"] = weekly["p_value"]
    zero = daily_mae(averaged[averaged["model"] == "Naive"])
    row["mae_vs_zero_%"] = 100 * (daily_mae(own).mean() / zero.mean() - 1)
    if np.isfinite(row["ic"]):
        phases = [weekly_portfolio(own, dates, days) for dates in starts]
        row.update(phases[0])
        nets = [phase["long_short_net_%"] for phase in phases]
        row["net_all_starts_%"] = f"{min(nets)} to {max(nets)}"
    row["val_ic"], row["val_mae"] = validation.loc[name, "val_ic"], validation.loc[name, "val_mae"]
    if "Oracle" in ics:
        row["oracle_share"] = row["ic"] / ics["Oracle"].mean()
    return {
        key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()
    }


def hypothesis_lines(validation, ics, starts):
    """The pre-registered tests on this panel: H1, H2 and the secondary comparisons."""
    if TESTED not in ics:
        return [f"{TESTED} was not trained, so the hypotheses are not tested."]
    benchmark = validation.loc[list(REGRESSIONS), "val_ic"].idxmax()
    others = [
        name for name in validation.index
        if not name.startswith("PatternDecoder") and name not in BENCHMARKS
    ]
    tests = [("H1", TESTED, None), ("H2", TESTED, benchmark)]
    lines = [f"Regression benchmark for H2 (higher mean validation IC): {benchmark}"]
    if others:
        comparison = validation.loc[others, "val_ic"].idxmax()
        lines.append(f"Comparison model (highest mean validation IC of the others): {comparison}")
        tests += [("secondary", name, comparison) for name in COMPARED if name in ics]
    for label, name, reference in tests:
        values = ics[name] if reference is None else ics[name] - ics[reference]
        overlapping, weekly = ic_tests(values, starts[0], len(starts))
        p_values = one_sided(overlapping), one_sided(weekly)
        holds = all(p < ALPHA for p in p_values)
        subject = f"{name} IC" if reference is None else f"{name} minus {reference}"
        lines.append(
            f"- {label}: {subject} {overlapping['mean']:+.4f} on all days (one-sided "
            f"p = {p_values[0]:.3f}), {weekly['mean']:+.4f} on non-overlapping weeks "
            f"(p = {p_values[1]:.3f}): {'holds' if holds else 'does not hold'} on this panel"
        )
    return lines


def summary_text(pooled, windows, frames, starts):
    """Markdown summary: test period, table of the pooled results and the hypothesis tests."""
    frame, averaged = frames
    stocks = averaged.groupby("date")["ticker"].nunique()
    first = {}
    for row in windows:
        first.setdefault(row["test_start"], f"{row['first_day']} to {row['last_day']}")
    days = len(starts)
    columns = list(max(pooled, key=len))
    lines = [
        f"Target: excess log return over the next {days} trading days. Test windows: "
        f"{'; '.join(first[start] for start in sorted(first))}. {frame['seed'].nunique()} "
        f"seeds, {stocks.size} test days ({len(starts[0])} non-overlapping weeks), "
        f"{stocks.mean():.1f} stocks per day. IC: Spearman rank correlation between the "
        "seed-averaged forecasts and the excess returns; p: Newey-West test on all days "
        f"(at least {days - 1} lags) / on every {days}th day. Portfolio: rebalanced on every "
        f"{days}th day from the first day of each window and held {days} days, costs "
        f"{COST * 1e4:.0f} bp per unit of turnover; net_all_starts: net return a year for "
        "each of the possible starting days.",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for row in sorted(pooled, key=lambda r: -np.nan_to_num(r["ic"], nan=-9)):
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def summarize(paths, out_path=None):
    """Prints the pooled results and the hypothesis tests; optionally writes them as CSV."""
    frames = load_forecasts(paths)
    frame, averaged = frames
    days = int(frame["target_days"].iloc[0])
    models = list(dict.fromkeys(averaged["model"]))
    ics = {name: daily_ic(averaged[averaged["model"] == name]) for name in models}
    validation = (
        frame.groupby(["model", "seed", "test_start"])[["val_mae", "val_ic"]].first()
        .groupby("model").mean()
    )
    starts = week_starts(averaged, days)
    pooled = [model_row(name, frames, ics, starts, validation) for name in models]
    windows = window_rows(averaged, models)
    text = summary_text(pooled, windows, frames, starts)
    text += "\n\n" + "\n".join(hypothesis_lines(validation, ics, starts))
    publish_summary(f"Cross-section evaluation, {days}-day returns", text)
    if out_path:
        pd.DataFrame(pooled, columns=list(max(pooled, key=len))).to_csv(out_path, index=False)
        pd.DataFrame(windows).to_csv(out_path.replace(".csv", "_windows.csv"), index=False)


def main():
    """Command line entry point."""
    walk_forward_main(__doc__.split("\n\n", maxsplit=1)[0], run, summarize)


if __name__ == "__main__":
    main()
