############################################################################################
#   Chronos2 : projection de l'investissement à partir du dernier trimestre observé, avec
#   les hypothèses officielles de l'exercice (MPE) - Anna Petronevich
#                         -----
#    The backtests (covariate_selection.py, combine_covariate_forecasts.py) say which ways
#    of using the covariates work. This script applies the same ways to today's projection:
#    it forecasts TARGET_COLUMN PREDICTION_LENGTH quarters ahead from LAST_OBSERVED, and
#    the projection assumptions get the official values of the exercise (FUTURE_FILE) over
#    the horizon instead of realised values or Chronos2's forecasts. One forecast per
#    covariate set tested in the backtest:
#      - sets with assumptions -> "(assumptions official)": official future values;
#      - "(assumptions past-only)" sets, the equation variables and the dummies: history only;
#      - no covariates.
#    and the same averages as combine_covariate_forecasts.py (mean, median, trimmed mean,
#    inverse-MAFE weights, mean of the 3 best sets). Inverse-MAFE weights and the 3 best
#    sets use each set's most recent known errors in the backtest (for an official-
#    assumptions set: the errors of the same set in the backtest's assumptions mode).
#    Growth-rate forecasts are also turned into levels (compounded from LAST_OBSERVED).
#
#    Inputs:
#      - MODEL_PATH, INPUT_FILE and settings of covariate_selection.py
#      - FUTURE_FILE : excel des hypothèses de l'exercice (colonne DATE + hypothèses) sur
#        les trimestres après LAST_OBSERVED
#      - the backtest results: <results folder>/<run>/covariate_selection.xlsx
#    Outputs (OUTPUT_DIR) :
#      - projection.xlsx : prévisions trimestrielles (niveau et croissance) et croissances
#        annuelles par méthode, poids et ensembles retenus, hypothèses utilisées
#      - projection_<run>.png : réalisé récent et projections des principales méthodes
#                         -----
#  A.Petronevich et AI
############################################################################################


############### Settings ##################################################################

FUTURE_FILE = "Inputs/RawDataInvMPEMars2026_1999_future.xlsx"
FUTURE_SHEET = 0
FUTURE_DATE_COLUMN = "DATE"

RUNS = None                     # None = every run of covariate_selection.py; e.g. ["level", "qoq_cov"]
# Folder holding the backtest results <run>/covariate_selection.xlsx. None = the folder of
# the current ASSUMPTIONS_MODE of covariate_selection.py.
RESULTS_FOLDER = None
OUTPUT_DIR = "Outputs/projection"
HISTORY_YEARS = 6               # observed quarters shown before the projection on the charts
# Methods drawn on the charts (all methods are in the Excel file)
CHART_METHODS = ["none", "[selected]", "Mean, all sets", "Median, all sets", "Mean of 3 best sets (recent MAFE)"]


############### Get installed #####################

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import covariate_selection as cs            # data, transformations, forecasting
import combine_covariate_forecasts as cc    # the averages and their settings

MODE_RE = re.compile(r"\s*\((assumptions [^)]*)\)$")


#####################  Get the data  ######################################################

def run_dir(run):
    return os.path.join(RESULTS_FOLDER, run) if RESULTS_FOLDER else cs.results_dir(run)


def load_official(columns):
    """Official assumptions over the quarters after LAST_OBSERVED, by quarter."""
    raw = pd.read_excel(FUTURE_FILE, sheet_name=FUTURE_SHEET)
    by_lower = {str(c).strip().lower(): c for c in raw.columns}
    if FUTURE_DATE_COLUMN.lower() not in by_lower:
        raise KeyError(f"{FUTURE_DATE_COLUMN} not found in {FUTURE_FILE}")
    out = pd.DataFrame({"q": cs.to_dates(raw[by_lower[FUTURE_DATE_COLUMN.lower()]]).dt.to_period("Q")})
    missing = []
    for c in columns:
        if c.lower() in by_lower:
            out[c] = pd.to_numeric(raw[by_lower[c.lower()]], errors="coerce")
        else:
            missing.append(c)
    if missing:
        print(f"  Not in {FUTURE_FILE}, their future values stay missing: {missing}", flush=True)
    out = out[out["q"] > cs.quarter(cs.LAST_OBSERVED)].sort_values("q").head(cs.PREDICTION_LENGTH)
    print(f"  official assumptions: {len(out)} quarters, {out['q'].min()} to {out['q'].max()}", flush=True)
    return out.set_index("q")


def backtest_sets(run):
    """The sets tested in the backtest, their covariates, and the projection version of each:
    (projection name, backtest name for the recent errors, past-only columns, future columns)."""
    path = os.path.join(run_dir(run), "covariate_selection.xlsx")
    if not os.path.exists(path):
        return None, None, None
    xl = pd.ExcelFile(path)
    definitions = pd.read_excel(xl, "sets").fillna("")
    forecasts = pd.read_excel(xl, "forecasts", parse_dates=["cutoff"])
    summary = pd.read_excel(xl, "summary")
    selected = summary.loc[summary["set"].str.contains(r"\[selected\]"), "set"]
    selected = selected.str.replace(r"\s*\[selected\]", "", regex=True).iloc[0] if len(selected) else None
    future_col = "covariates with future values" if "covariates with future values" in definitions else None
    if future_col is None:
        raise ValueError(f"{path} comes from a version of covariate_selection.py without assumption modes: rerun it")

    sets = {}
    for _, row in definitions.iterrows():
        name = row["set"].replace("  [selected]", "")
        past = [c for c in row["past-only covariates"].split(", ") if c]
        future = [c for c in row[future_col].split(", ") if c]
        mode = MODE_RE.search(name)
        base = MODE_RE.sub("", name)
        if future:     # assumptions with future values (forecast or realised): official values now
            proj = f"{base} (assumptions official)"
            # recent errors: those of the backtest's main mode, realised only as a fallback
            if proj not in sets or "forecast" in (mode.group(1) if mode else ""):
                sets[proj] = (name, past, future)
        else:
            sets[name] = (name, past, future)
    selected_proj = None
    if selected:
        selected_proj = f"{MODE_RE.sub('', selected)} (assumptions official)" if \
            MODE_RE.sub("", selected) + " (assumptions official)" in sets else selected
    return sets, forecasts, selected_proj


################## Projection ###############################

def project(pipeline, data, run, sets, official):
    """One forecast per set from LAST_OBSERVED, official assumptions over the horizon."""
    exp = cs.Experiment(pipeline, data, run)           # target (and covariates) as in the backtest
    series = exp.series
    last = len(series) - 1
    # official assumptions in the same transformation as the backtest's covariates: the
    # history and the official path are joined, then transformed (continuity at the cut-off)
    future_cols = sorted({c for _, _, f in sets.values() for c in f})
    paths = None
    if future_cols:
        raw = data[data["DATE"].dt.to_period("Q") <= cs.quarter(cs.LAST_OBSERVED)][["DATE"] + future_cols]
        ahead = official.reindex(columns=future_cols)
        ahead = ahead.assign(DATE=ahead.index.to_timestamp(how="start")).reset_index(drop=True)
        joined = pd.concat([raw, ahead[["DATE"] + future_cols]], ignore_index=True)
        if exp.rules:
            joined = cs.transform_covariates(joined, {c: r for c, r in exp.rules.items() if c in future_cols})
        joined["q"] = joined["DATE"].dt.to_period("Q")
        paths = joined[joined["q"] > cs.quarter(cs.LAST_OBSERVED)].drop(columns="DATE")
        paths["item_id"] = series["DATE"].iloc[last].strftime("%Y-%m-%d")
    out = {}
    for proj, (_, past, future) in sets.items():
        pred = cs.forecast(pipeline, series, exp.full, past, future, [last], paths if future else None)
        out[proj] = pred.sort_values("horizon")["predictions"].to_numpy(dtype=float)
    return pd.DataFrame(out, index=pd.RangeIndex(1, cs.PREDICTION_LENGTH + 1, name="horizon")), exp


def recent_errors(forecasts, sets):
    """MAFE of each set over its last WEIGHT_WINDOW backtest forecasts with a known outcome,
    by horizon (missing with fewer than MIN_HISTORY)."""
    known = forecasts.dropna(subset=["actual"])
    rows = {}
    for proj, (backtest_name, _, _) in sets.items():
        g = known[known["set"] == backtest_name].sort_values("cutoff")
        err = (g["predictions"] - g["actual"]).abs().groupby(g["horizon"])
        rows[proj] = err.apply(lambda e: e.tail(cc.WEIGHT_WINDOW).mean() if len(e) >= cc.MIN_HISTORY else np.nan)
    return pd.DataFrame(rows).reindex(range(1, cs.PREDICTION_LENGTH + 1))


def averages(table, errors):
    """The averages of combine_covariate_forecasts.py, applied to the projection."""
    names = list(table.columns)
    out, notes = {}, {}
    for name, rule, method in cc.COMBINATIONS:
        cols = cc.members(names, rule)
        values = table[cols].to_numpy(dtype=float)
        if method == "mean":
            out[name] = np.nanmean(values, axis=1)
        elif method == "median":
            out[name] = np.nanmedian(values, axis=1)
        elif method == "trimmed":
            out[name] = cc.trimmed_mean(values, cc.TRIM)
        elif method in ("inverse_mafe", "best_k"):
            e = errors[cols].to_numpy(dtype=float)
            res, used = np.full(len(table), np.nan), []
            for i in range(len(table)):
                ok = np.isfinite(e[i]) & np.isfinite(values[i])
                if method == "inverse_mafe":
                    w = np.where(ok, 1 / np.where(ok, e[i], 1), 0) if ok.any() else np.isfinite(values[i]).astype(float)
                    res[i] = np.nansum(w * values[i]) / w.sum()
                    used.append("; ".join(f"{cols[j]}: {w[j] / w.sum():.0%}" for j in np.argsort(-w)[:5] if w[j] > 0))
                else:
                    pick = np.flatnonzero(ok)[np.argsort(e[i][ok], kind="stable")[:cc.BEST_K]] \
                        if ok.sum() >= cc.BEST_K else np.flatnonzero(np.isfinite(values[i]))
                    res[i] = values[i][pick].mean()
                    used.append(" | ".join(cols[j] for j in pick) if ok.sum() >= cc.BEST_K else "all sets")
            out[name] = res
            notes[name] = used
    return pd.DataFrame(out, index=table.index), pd.DataFrame(notes, index=table.index)


def to_levels(table, exp, run, data):
    """Quarterly levels: as they are for the level run, compounded from the last observed
    level for the growth runs."""
    if run == "level":
        return table
    level_at = data.set_index(data["DATE"].dt.to_period("Q"))[cs.TARGET_COLUMN]
    base = level_at[cs.quarter(cs.LAST_OBSERVED)]
    return base * (1 + table / 100).cumprod()


def annual_growth(levels, data):
    """Annual average growth (%) of each method for the calendar years the projection
    touches: observed quarters completed with the projected ones."""
    observed = data.set_index(data["DATE"].dt.to_period("Q"))[cs.TARGET_COLUMN]
    observed = observed[observed.index <= cs.quarter(cs.LAST_OBSERVED)]
    quarters = pd.period_range(cs.quarter(cs.LAST_OBSERVED) + 1, periods=len(levels), freq="Q")
    rows = {}
    for method in levels.columns:
        s = pd.concat([observed, pd.Series(levels[method].to_numpy(), index=quarters)])
        yearly = s.groupby(s.index.year).agg(["mean", "size"])
        growth = 100 * (yearly["mean"] / yearly["mean"].shift() - 1)
        full_years = yearly["size"] == 4
        rows[method] = growth[full_years & full_years.shift(fill_value=False)]
    table = pd.DataFrame(rows).T
    years = [y for y in table.columns if y >= cs.quarter(cs.LAST_OBSERVED).year]
    return table[years]


################## Plot #####################################

def plot_projection(levels, data, run, path):
    palette = ["#8c8c8c", "#2a6fdb", "#e8710a", "#1a9e77", "#7b4fb3"]
    observed = data.set_index(data["DATE"].dt.to_period("Q"))[cs.TARGET_COLUMN]
    observed = observed[(observed.index <= cs.quarter(cs.LAST_OBSERVED)) &
                        (observed.index > cs.quarter(cs.LAST_OBSERVED) - 4 * HISTORY_YEARS)]
    quarters = pd.period_range(cs.quarter(cs.LAST_OBSERVED) + 1, periods=len(levels), freq="Q")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(observed.index.to_timestamp(), observed.to_numpy(), color="#1f1f1f", linewidth=2, label="Observed")
    shown = [m for m in levels.columns if any(m == c or (c == "[selected]" and m.endswith("[selected]"))
                                              for c in CHART_METHODS)]
    for color, method in zip(palette, shown):
        x = [cs.quarter(cs.LAST_OBSERVED).to_timestamp()] + list(quarters.to_timestamp())
        y = [observed.iloc[-1]] + list(levels[method])
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=3,
                linestyle="--" if method == "none" else "-", label=method)
    ax.axvline(cs.quarter(cs.LAST_OBSERVED).to_timestamp(), color="#595959", linestyle=":", linewidth=1)
    ax.set_ylabel(f"{cs.TARGET_COLUMN} (level)")
    ax.set_title(f"Chronos2 projection from {cs.LAST_OBSERVED} with the official assumptions\n"
                 f"forecasting {cs.unit(run)}" + ("" if run == "level" else ", shown in level"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


################## Main #####################################

def main(pipeline=None):
    data = cs.load_data()
    runs = [r for r in (RUNS or cs.TRANSFORMS)]
    loaded = {r: backtest_sets(r) for r in runs}
    runs = [r for r in runs if loaded[r][0] is not None]
    if not runs:
        print(f"No backtest results in {run_dir('<run>')}: run covariate_selection.py first")
        return
    if pipeline is None:
        pipeline = cs.load_model(cs.MODEL_PATH)
    official = load_official(sorted({c for r in runs for _, _, f in loaded[r][0].values() for c in f}))
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    sheets = {}
    for run in runs:
        sets, forecasts, selected = loaded[run]
        print(f"\n{cs.TARGET_COLUMN}, {cs.unit(run)}: projection from {cs.LAST_OBSERVED} with {len(sets)} sets", flush=True)
        table, exp = project(pipeline, data, run, sets, official)
        av, notes = averages(table, recent_errors(forecasts, sets))
        if selected in table.columns:
            table = table.rename(columns={selected: selected + "  [selected]"})
        both = pd.concat([av, table], axis=1)
        quarters = pd.period_range(cs.quarter(cs.LAST_OBSERVED) + 1, periods=len(both), freq="Q").astype(str)
        levels = to_levels(both, exp, run, data)
        growth = annual_growth(levels, data)
        print("  annual average growth, %:")
        print(growth.round(2).to_string())
        sheets[run] = (both.set_axis(quarters), levels.set_axis(quarters), growth, notes.set_axis(quarters))
        plot_projection(levels, data, run, os.path.join(OUTPUT_DIR, f"projection_{run}.png"))

    path = os.path.join(OUTPUT_DIR, "projection.xlsx")
    try:
        writer = pd.ExcelWriter(path, engine="openpyxl")
    except PermissionError:
        path = path.replace(".xlsx", f"_{pd.Timestamp.now():%Y%m%d_%H%M%S}.xlsx")
        writer = pd.ExcelWriter(path, engine="openpyxl")
    with writer:
        for run, (raw, levels, growth, notes) in sheets.items():
            growth.to_excel(writer, sheet_name=f"{run}_annual_growth")
            levels.T.to_excel(writer, sheet_name=f"{run}_levels")
            if run != "level":
                raw.T.to_excel(writer, sheet_name=f"{run}_qoq_growth")
            notes.to_excel(writer, sheet_name=f"{run}_weights_best_sets")
        official.assign(quarter=official.index.astype(str)).set_index("quarter").to_excel(
            writer, sheet_name="official_assumptions")
    print(f"\nSaved {path} and charts in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
