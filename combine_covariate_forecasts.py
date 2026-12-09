############################################################################################
#   Chronos2 : moyennes de prévisions avec différents jeux de covariables, comparées aux
#   prévisions simples - Anna Petronevich
#                         -----
#    When the useful covariates change over time, the forecasting literature recommends
#    averaging forecasts made with different predictor sets rather than picking one set.
#    This script reads the forecasts saved by covariate_selection.py (no model is run) and,
#    at each cut-off and horizon, averages the forecasts of several covariate sets:
#      - mean, median and trimmed mean with equal weights;
#      - weights inversely proportional to each set's recent error: its MAFE over its last
#        WEIGHT_WINDOW forecasts whose outcome was known at the cut-off (only information
#        available at the cut-off; equal weights until MIN_HISTORY such errors exist).
#    The averages are compared with the simple forecasts: no covariates, each covariate set
#    alone (the set selected by forward selection included) and a no-change forecast, on
#    the same periods as covariate_selection.py (ratios to no covariates, Diebold-Mariano
#    tests, results by year).
#    Sets with realised assumptions are left out of the averages (EXCLUDE): those values
#    were not known at the cut-off.
#
#    Inputs: <results folder>/<run>/covariate_selection.xlsx (covariate_selection.py)
#    Outputs (same folder) :
#      - combinations.xlsx : synthèse (moyennes et prévisions simples), ratios par horizon
#        et par année, tests de Diebold-Mariano, poids, prévisions moyennes
#      - combinations_ranking.png, combinations_by_horizon.png, combinations_by_year.png
#                         -----
#  A.Petronevich et AI
############################################################################################


############### Settings ##################################################################

RUNS = None                     # None = every run of covariate_selection.py; e.g. ["qoq_cov"]
# Folder holding <run>/covariate_selection.xlsx. None = the folder of the current
# ASSUMPTIONS_MODE of covariate_selection.py. Results made before the assumption modes
# existed are in "Outputs/covariate_selection" - there, sets with assumptions had their
# REALISED future values: averaging them is not real-time.
RESULTS_FOLDER = None
EXCLUDE = ["(assumptions realised)"]    # sets whose name contains one of these are not averaged

# (name, members, method). members: "all" = every set not excluded (no covariates
# included); "singles" = no covariates + each group alone. method: "mean", "median",
# "trimmed" (mean without the TRIM share of highest and lowest values), "inverse_mafe".
COMBINATIONS = [
    ("Mean, all sets", "all", "mean"),
    ("Mean, no covariates + single groups", "singles", "mean"),
    ("Median, all sets", "all", "median"),
    ("Trimmed mean, all sets", "all", "trimmed"),
    ("Inverse-MAFE weights, all sets", "all", "inverse_mafe"),
]
TRIM = 0.2                      # trimmed mean: share removed at each end
WEIGHT_WINDOW = 8               # inverse-MAFE weights: number of recent known errors used
MIN_HISTORY = 4                 # inverse-MAFE weights: equal weights before that many errors


############### Get installed #####################

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import covariate_selection as cs    # same data, periods and tests as the selection


#####################  Get the data  ######################################################

def run_dir(run):
    return os.path.join(RESULTS_FOLDER, run) if RESULTS_FOLDER else cs.results_dir(run)


def load(run):
    path = os.path.join(run_dir(run), "covariate_selection.xlsx")
    if not os.path.exists(path):
        return None, None
    forecasts = pd.read_excel(path, sheet_name="forecasts", parse_dates=["cutoff"])
    forecasts["target_quarter"] = pd.PeriodIndex(forecasts["target_quarter"], freq="Q")
    summary = pd.read_excel(path, sheet_name="summary")
    selected = summary.loc[summary["set"].str.contains(r"\[selected\]"), "set"]
    selected = selected.str.replace(r"\s*\[selected\]", "", regex=True).iloc[0] if len(selected) else None
    return forecasts, selected


def no_change(run, frame):
    """No-change forecast: the last observed value of the target at the cut-off (level, or
    last growth rate in the growth runs)."""
    exp = cs.Experiment(None, cs.load_data(), run)    # no model call: only builds the target series
    last = exp.series.set_index("DATE")[cs.TARGET_COLUMN]
    return frame["cutoff"].map(last).to_numpy()


################## Combinations #############################

def members(sets, rule):
    eligible = [s for s in sets if not any(e in s for e in EXCLUDE)]
    if rule == "all":
        return eligible
    if rule == "singles":
        return [s for s in eligible if s == "none" or " + " not in s.split(" (")[0]]
    raise ValueError(f"Unknown members rule {rule!r}")


def trimmed_mean(values, share):
    """Row-wise mean without the `share` highest and lowest values (missing values ignored)."""
    out = np.full(values.shape[0], np.nan)
    for i, row in enumerate(values):
        row = np.sort(row[np.isfinite(row)])
        k = int(np.floor(share * len(row)))
        if len(row):
            out[i] = row[k:len(row) - k].mean() if len(row) > 2 * k else row.mean()
    return out


def inverse_mafe(wide, actual, cols):
    """Weights of each set at (cut-off, horizon): 1 / its MAFE over its last WEIGHT_WINDOW
    forecasts at the same horizon whose target quarter was observed by the cut-off."""
    errors = (wide[cols].sub(actual, axis=0)).abs()
    index = wide.index.to_frame(index=False)
    target_q = wide["target_quarter"].to_numpy()
    combined = np.full(len(wide), np.nan)
    weights_log = []
    for h, rows in index.groupby("horizon").groups.items():
        rows = np.asarray(rows)
        order = rows[np.argsort(index.loc[rows, "cutoff"].to_numpy())]
        for r in order:
            cutoff_q = index.loc[r, "cutoff"].to_period("Q")
            past = [p for p in order if pd.notna(target_q[p]) and target_q[p] <= cutoff_q]
            past_err = errors.iloc[past[-WEIGHT_WINDOW:]] if past else errors.iloc[[]]
            values = wide.iloc[r][cols].to_numpy(dtype=float)
            if len(past_err.dropna(how="all")) >= MIN_HISTORY:
                w = 1 / past_err.mean().to_numpy(dtype=float)
                w = np.where(np.isfinite(w) & np.isfinite(values), w, 0)
            else:
                w = np.isfinite(values).astype(float)
            if w.sum() > 0:
                combined[r] = np.nansum(w * values) / w.sum()
                weights_log.append(dict(zip(cols, w / w.sum()), cutoff=index.loc[r, "cutoff"], horizon=h))
    return combined, pd.DataFrame(weights_log)


def build(forecasts, run):
    """One frame per forecast to score: the simple ones and the averages."""
    wide = forecasts.pivot_table(index=["cutoff", "horizon"], columns="set", values="predictions")
    truth = forecasts.drop_duplicates(["cutoff", "horizon"]).set_index(["cutoff", "horizon"])
    wide = wide.join(truth[["target_quarter", "actual"]])
    sets = [c for c in wide.columns if c not in ("target_quarter", "actual")]
    base = wide.index.to_frame(index=False).assign(target_quarter=wide["target_quarter"].to_numpy(),
                                                   actual=wide["actual"].to_numpy())
    simple = {s: base.assign(predictions=wide[s].to_numpy()) for s in sets}
    simple["No change"] = base.assign(predictions=no_change(run, base))

    averages, weights, used = {}, None, {}
    for name, rule, method in COMBINATIONS:
        cols = members(sets, rule)
        used[name] = cols
        values = wide[cols].to_numpy(dtype=float)
        if method == "mean":
            pred = np.nanmean(values, axis=1)
        elif method == "median":
            pred = np.nanmedian(values, axis=1)
        elif method == "trimmed":
            pred = trimmed_mean(values, TRIM)
        elif method == "inverse_mafe":
            pred, weights = inverse_mafe(wide, wide["actual"], cols)
        else:
            raise ValueError(f"Unknown method {method!r}")
        averages[name] = base.assign(predictions=pred)
    return simple, averages, weights, used


################## Evaluation ###############################

def score(simple, averages, selected):
    """Ratios to no covariates on both periods, DM tests against no covariates and against
    the selected set, one row per forecast."""
    baseline = simple["none"]
    reference = simple.get(selected) if selected else None
    rows, by_horizon = [], {}
    for group_kind, group in (("average", averages), ("simple", simple)):
        for name, res in group.items():
            kind = "not real-time" if group_kind == "simple" and any(e in name for e in EXCLUDE) else group_kind
            ratio_eval = cs.mafe(res, "evaluation") / cs.mafe(baseline, "evaluation")
            ratio_sel = cs.mafe(res, "selection") / cs.mafe(baseline, "selection")
            rmse_eval = cs.rmse(res, "evaluation") / cs.rmse(baseline, "evaluation")
            dm = cs.dm_vs_baseline(res, baseline)
            row = {"forecast": name + ("  [selected]" if name == selected else ""), "type": kind,
                   "average MAFE ratio, evaluation": ratio_eval.mean(),
                   "average RMSE ratio, evaluation": rmse_eval.mean(),
                   "average MAFE ratio, selection": ratio_sel.mean(),
                   "horizons better than no covariates (DM 5%)": int(((dm["DM stat"] < 0) & (dm["p-value"] < 0.05)).sum()),
                   "horizons worse than no covariates (DM 5%)": int(((dm["DM stat"] > 0) & (dm["p-value"] < 0.05)).sum())}
            if reference is not None and name != selected:
                dm_sel = cs.dm_vs_baseline(res, reference)
                row["horizons better than selected set (DM 5%)"] = int(((dm_sel["DM stat"] < 0) & (dm_sel["p-value"] < 0.05)).sum())
                row["horizons worse than selected set (DM 5%)"] = int(((dm_sel["DM stat"] > 0) & (dm_sel["p-value"] < 0.05)).sum())
            rows.append(row)
            by_horizon[row["forecast"]] = ratio_eval
    summary = pd.DataFrame(rows).sort_values("average MAFE ratio, evaluation").reset_index(drop=True)
    return summary, pd.DataFrame(by_horizon).T.reindex(summary["forecast"])


def ratio_by_year(res, baseline):
    """MAFE ratio to no covariates by cut-off year, all final quarters (both periods)."""
    def by_year(frame):
        s = cs.sample(frame, "all")
        return (s["predictions"] - s["actual"]).abs().groupby(s["cutoff"].dt.year).mean()
    return by_year(res) / by_year(baseline)


################## Plot #####################################

COLORS = {"average": "#2a6fdb", "simple": "#8c8c8c", "not real-time": "#d9d9d9"}


def plot_ranking(summary, run, path):
    s = summary.iloc[::-1]
    fig, ax = plt.subplots(figsize=(12, 0.32 * len(s) + 2))
    ax.axvline(1, color="#1f1f1f", linewidth=1)
    ax.scatter(s["average MAFE ratio, evaluation"], range(len(s)), s=40, zorder=3,
               color=[COLORS[t] for t in s["type"]], edgecolors="white", linewidths=0.8)
    ax.set_yticks(range(len(s)), s["forecast"], fontsize=7.5)
    for tick, kind in zip(ax.get_yticklabels(), s["type"]):
        if kind == "average":
            tick.set_fontweight("bold")
    for kind, label in (("average", "Average of covariate sets"), ("simple", "Simple forecast"),
                        ("not real-time", "Realised assumptions (reference, not real-time)")):
        if kind in set(s["type"]):
            ax.scatter([], [], color=COLORS[kind], s=40, label=label)
    ax.set_xlabel("Average MAFE ratio to no covariates,\nevaluation period (< 1: better)")
    ax.set_title(f"Averaged vs simple forecasts, {cs.unit(run)}")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lines(table, run, xlabel, title, path):
    """Ratio to no covariates of a few forecasts; one line each, colour by role."""
    palette = ["#2a6fdb", "#e8710a", "#1a9e77", "#8c8c8c", "#7b4fb3", "#c23b5a"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.axhline(1, color="#1f1f1f", linewidth=1, label="No covariates")
    for color, (name, row) in zip(palette, table.iterrows()):
        dashed = not name.startswith(tuple(c[0] for c in COMBINATIONS))
        ax.plot(row.index, row.to_numpy(dtype=float), color=color, linewidth=2, marker="o", markersize=4,
                linestyle="--" if dashed else "-", label=name)
    if xlabel.startswith("Forecast horizon"):
        ax.set_xticks(list(table.columns))
    if xlabel == "Cut-off year":
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        split = cs.quarter(cs.SELECTION_END).year + 0.5
        ax.axvline(split, color="#595959", linestyle=":", linewidth=1.2, label="Selection | evaluation period")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MAFE ratio to no covariates (< 1: better)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


################## Save #####################################

def save_excel(path, summary, horizon_table, year_table, used, weights, averages):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        horizon_table.to_excel(writer, sheet_name="ratio_by_horizon_eval")
        year_table.to_excel(writer, sheet_name="ratio_by_year")
        pd.DataFrame([{"average": k, "sets averaged": ", ".join(v), "number of sets": len(v)} for k, v in used.items()]
                     ).to_excel(writer, sheet_name="averaged_sets", index=False)
        if weights is not None and len(weights):
            avg_w = weights.drop(columns=["cutoff", "horizon"]).mean().sort_values(ascending=False)
            avg_w.rename("average weight").to_frame().to_excel(writer, sheet_name="inverse_mafe_weights")
        pd.concat([f.assign(forecast=k) for k, f in averages.items()]).assign(
            target_quarter=lambda d: d["target_quarter"].astype(str)).to_excel(
            writer, sheet_name="average_forecasts", index=False)


################## Main #####################################

def main():
    for run in RUNS or cs.TRANSFORMS:
        forecasts, selected = load(run)
        if forecasts is None:
            print(f"{run}: no results in {run_dir(run)}, run covariate_selection.py first")
            continue
        print(f"\n{cs.TARGET_COLUMN}, {cs.unit(run)}", flush=True)
        simple, averages, weights, used = build(forecasts, run)
        for name, cols in used.items():
            print(f"  {name}: {len(cols)} sets", flush=True)
        summary, horizon_table = score(simple, averages, selected)

        print(f"\n  Evaluation period (cut-offs after {cs.SELECTION_END}, final quarters up to {cs.LAST_FINAL}), "
              f"ratios to no covariates (< 1: better):")
        print(summary.round(3).to_string(index=False))

        # by year: no covariates is the reference; best simple set, selected set, averages
        # best real-time simple forecast (realised assumptions and the no-change forecast left out)
        candidates = summary[(summary["type"] == "simple") & ~summary["forecast"].isin(["none", "No change"])]
        best_simple = candidates["forecast"].iloc[0]
        shown = {"Best simple set: " + best_simple.replace("  [selected]", ""): simple[best_simple.replace("  [selected]", "")]}
        if selected and selected != "none" and selected in simple:
            shown["Selected set: " + selected] = simple[selected]
        shown.update({k: averages[k] for k in ["Mean, all sets", "Inverse-MAFE weights, all sets"] if k in averages})
        year_table = pd.DataFrame({k: ratio_by_year(v, simple["none"]) for k, v in shown.items()}).T

        out = run_dir(run)
        save_excel(os.path.join(out, "combinations.xlsx"), summary, horizon_table, year_table, used, weights, averages)
        plot_ranking(summary, run, os.path.join(out, "combinations_ranking.png"))
        main_rows = [r for r in horizon_table.index
                     if r.startswith(("Mean, all", "Inverse-MAFE", "Median")) or "[selected]" in r]
        plot_lines(horizon_table.loc[main_rows], run, "Forecast horizon (quarters)",
                   f"Evaluation period, {cs.unit(run)}", os.path.join(out, "combinations_by_horizon.png"))
        plot_lines(year_table, run, "Cut-off year",
                   f"By cut-off year (selection period up to {cs.SELECTION_END}), {cs.unit(run)}",
                   os.path.join(out, "combinations_by_year.png"))
        print(f"  Saved {os.path.join(out, 'combinations.xlsx')} and charts", flush=True)


if __name__ == "__main__":
    main()
