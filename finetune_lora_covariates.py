############################################################################################
#   Chronos2 : fine-tuning LoRA avec covariables, évalué sur 2023-2026
#                                   - Anna Petronevich
#                         -----
#    Four forecasts of TARGET_COLUMN from the same cut-offs, scored on the target quarters
#    EVAL_START..LAST_OBSERVED (forecasts made from the quarter before EVAL_START on):
#      - zero-shot, no covariates;
#      - zero-shot, with the COVARIATE_GROUPS assumptions as past-only covariates;
#      - LoRA fine-tuned on the target alone;
#      - LoRA fine-tuned on the target with the same past-only covariates.
#    Each adapter is trained only on data up to its refit date (Chronos2.fit() samples
#    windows anywhere in what it receives), re-trained every REFIT_EVERY quarters and used
#    for the cut-offs until the next refit. The covariates are past-only: the model sees
#    their history, never their future values.
#    Data, transformation of the target and of the covariates (RUN) come from
#    covariate_selection.py. Caveat: quarters after 2022Q4 are not final yet; they are the
#    ground truth here because the evaluation is on 2023-2026.
#
#    Inputs: MODEL_PATH, INPUT_FILE and settings of covariate_selection.py; peft installed
#    Outputs (OUTPUT_DIR/<RUN>) :
#      - finetune_covariates.xlsx : MAFE/RMSE par horizon des 4 prévisions, ratios au
#        zero-shot sans covariables, Diebold-Mariano, pertes d'entraînement, durées, prévisions
#      - accuracy_by_horizon.xlsx / .png : MAFE, RMSE, biais et nombre de prévisions par
#        horizon, pour chacune des 4 variantes (toutes les prévisions faites après 2022Q4)
#      - hair_charts.png ; checkpoints/ : un adaptateur LoRA par variante et date
#    "python finetune_lora_covariates.py --rescore" recalcule les tableaux de précision à
#    partir des prévisions déjà enregistrées, sans relancer le modèle.
#                         -----
#  A.Petronevich et AI
############################################################################################


############### Settings ##################################################################

RUN = "qoq_cov"                 # "level", "qoq" or "qoq_cov" (see covariate_selection.py)
COVARIATE_GROUPS = ["BRENT", "TEURIBOR", "USDEXR", "fr_cmd", "fr_cxd", "fr_een", "fr_ltn", "fr_wdr"]
EVAL_START = "2023Q1"           # first target quarter scored; the last is LAST_OBSERVED

REFIT_EVERY = 4                 # quarters between two re-trainings of each adapter
LORA_CONFIG = {                 # Chronos2's default LoRA configuration
    "r": 8,
    "lora_alpha": 16,
    "target_modules": ["self_attention.q", "self_attention.v", "self_attention.k",
                       "self_attention.o", "output_patch_embedding.output_layer"],
}
LEARNING_RATE = 1e-5            # the value Chronos2 recommends for LoRA
NUM_STEPS = 200
BATCH_SIZE = 64                 # series per step, covariates included (target + 18 covariates = 19 per window)
SEED = 0

OUTPUT_DIR = "Outputs/finetune_covariates"
PROJECTION_CUTOFF = "2023Q2"    # cut-off of the single-projection chart (projection_<cut-off>.png)


############### Get installed #####################

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import covariate_selection as cs    # data, transformations, forecasting, scoring tools


def load_model():
    try:
        import peft  # noqa: F401
    except ImportError:
        # without peft, Chronos2.fit() silently falls back to full fine-tuning
        raise ImportError("Le package peft est nécessaire pour LoRA : pip install peft")
    return cs.load_model(cs.MODEL_PATH)


def loss_recorder():
    """Trainer callback keeping the training losses of a fit."""
    from transformers import TrainerCallback

    class LossRecorder(TrainerCallback):
        def __init__(self):
            self.history = []

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                self.history.append({"step": state.global_step, **logs})

    return LossRecorder()


################## Fine-tuning ##############################

def training_input(series, pos, covariates):
    """The target (and covariates) up to the refit date only. Leading quarters where a
    covariate is missing (e.g. the first growth rate) are dropped."""
    window = series.iloc[:pos + 1]
    if covariates:
        first = window[covariates].notna().all(axis=1).idxmax()
        window = window.loc[first:]
        return [{"target": window[cs.TARGET_COLUMN].to_numpy(dtype=float),
                 "past_covariates": {c: window[c].to_numpy(dtype=float) for c in covariates}}]
    return [window[cs.TARGET_COLUMN].to_numpy(dtype=float)]


def fine_tune(pipeline, series, pos, covariates, variant, label):
    np.random.seed(SEED + pos)    # the training windows are drawn with numpy
    recorder = loss_recorder()
    start = time.time()
    tuned = pipeline.fit(
        inputs=training_input(series, pos, covariates),
        prediction_length=cs.PREDICTION_LENGTH,
        finetune_mode="lora",
        lora_config=dict(LORA_CONFIG),
        learning_rate=LEARNING_RATE,
        num_steps=NUM_STEPS,
        batch_size=BATCH_SIZE,
        output_dir=os.path.join(OUTPUT_DIR, RUN, "checkpoints", variant, label),
        callbacks=[recorder],
        remove_printer_callback=True,
        seed=SEED,
        logging_steps=max(NUM_STEPS // 10, 1),
    )
    return tuned, recorder.history, time.time() - start


################## Main #####################################

VARIANTS = {    # name -> (fine-tuned, uses covariates)
    "Zero-shot, no covariates": (False, False),
    "Zero-shot, covariates": (False, True),
    "LoRA, no covariates": (True, False),
    "LoRA, covariates": (True, True),
}


def score(results):
    s = results[(results["target_quarter"] >= cs.quarter(EVAL_START)) &
                (results["target_quarter"] <= cs.quarter(cs.LAST_OBSERVED)) & results["actual"].notna()]
    e = s["predictions"] - s["actual"]
    return pd.DataFrame({"MAFE": e.abs().groupby(s["horizon"]).mean(),
                         "RMSE": np.sqrt((e ** 2).groupby(s["horizon"]).mean()),
                         "N": e.groupby(s["horizon"]).size()}), s


def dm_test(s, base):
    """Diebold-Mariano by horizon on absolute errors, on the evaluation sample (cs's helper
    only keeps final quarters). Few forecasts per horizon here: n < 10 gives no test."""
    keys = ["cutoff", "horizon"]
    both = s[keys + ["predictions", "actual"]].merge(base[keys + ["predictions"]], on=keys, suffixes=("", "_base"))
    rows = {h: cs.diebold_mariano((g["predictions"] - g["actual"]).abs(), (g["predictions_base"] - g["actual"]).abs(), h)
            for h, g in both.sort_values("cutoff").groupby("horizon")}
    return pd.DataFrame(rows, index=["DM stat", "p-value"]).T


def accuracy_by_horizon(results):
    """Accuracy of each variant at each horizon, on every forecast whose target quarter is
    in EVAL_START..LAST_OBSERVED: MAFE, RMSE, mean error (bias), number of forecasts, and
    MAFE ratio to zero-shot without covariates. One table per measure, horizons in rows."""
    s = results[(results["target_quarter"] >= cs.quarter(EVAL_START)) &
                (results["target_quarter"] <= cs.quarter(cs.LAST_OBSERVED)) & results["actual"].notna()]
    e = (s["predictions"] - s["actual"]).rename("e")
    g = pd.concat([s[["variant", "horizon"]], e], axis=1).groupby(["horizon", "variant"])["e"]
    order = [v for v in VARIANTS if v in set(s["variant"])]
    tables = {
        "MAFE": g.apply(lambda x: x.abs().mean()).unstack("variant")[order],
        "RMSE": g.apply(lambda x: np.sqrt((x ** 2).mean())).unstack("variant")[order],
        "Bias (mean error)": g.mean().unstack("variant")[order],
        "N forecasts": g.size().unstack("variant")[order],
    }
    tables["MAFE ratio to zero-shot, no cov."] = tables["MAFE"].div(tables["MAFE"]["Zero-shot, no covariates"], axis=0)
    for t in tables.values():
        t.loc["Average"] = t.mean() if t is not tables["N forecasts"] else t.sum()
    return tables


def plot_accuracy(tables, path):
    mafe = tables["MAFE"].drop(index="Average")
    n = tables["N forecasts"].drop(index="Average").iloc[:, 0]
    styles = {"Zero-shot, no covariates": ("#8c8c8c", "-"), "Zero-shot, covariates": ("#8c8c8c", "--"),
              "LoRA, no covariates": ("#2a6fdb", "-"), "LoRA, covariates": ("#2a6fdb", "--")}
    fig, ax = plt.subplots(figsize=(10, 5.5))
    average = tables["MAFE"].loc["Average"]
    for name in mafe.columns:
        color, style = styles.get(name, ("#1f1f1f", "-"))
        ax.plot(mafe.index, mafe[name], color=color, linestyle=style, marker="o", markersize=4, linewidth=2,
                label=f"{name}: average over horizons {average[name]:.2f}")
    ax.set_xticks(list(mafe.index), [f"{h}\n(n={int(n[h])})" for h in mafe.index], fontsize=8)
    ax.set_xlabel("Forecast horizon (quarters); n = number of forecasts scored")
    ax.set_ylabel(f"MAFE ({cs.unit(RUN)})")
    ax.set_title(f"Accuracy by horizon, target quarters {EVAL_START} to {cs.LAST_OBSERVED} "
                 f"(not final after {cs.LAST_FINAL})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_accuracy(results, out_dir):
    tables = accuracy_by_horizon(results)
    print("\nMAFE by horizon (last row: average over horizons):")
    print(tables["MAFE"].round(3).to_string())
    print("\nNumber of forecasts scored by horizon:", tables["N forecasts"].iloc[:-1, 0].astype(int).tolist())
    path = os.path.join(out_dir, "accuracy_by_horizon.xlsx")
    try:
        writer = pd.ExcelWriter(path, engine="openpyxl")
    except PermissionError:
        path = path.replace(".xlsx", f"_{pd.Timestamp.now():%Y%m%d_%H%M%S}.xlsx")
        writer = pd.ExcelWriter(path, engine="openpyxl")
    with writer:
        row = 0
        for name, table in tables.items():    # all measures on one sheet, one block each
            pd.DataFrame({name: []}).to_excel(writer, sheet_name="accuracy_by_horizon", startrow=row, index=False)
            table.to_excel(writer, sheet_name="accuracy_by_horizon", startrow=row + 1)
            row += len(table) + 4
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name.split(" (")[0][:31])
    plot_accuracy(tables, os.path.join(out_dir, "accuracy_by_horizon.png"))
    print(f"Saved {path} and accuracy_by_horizon.png")


def plot_projection(results, series, cutoff, path):
    """The projections made at one cut-off by the four variants, against the observed series."""
    q = cs.quarter(cutoff)
    observed = series.set_index(series["DATE"].dt.to_period("Q"))[cs.TARGET_COLUMN]
    r = results[results["cutoff"].dt.to_period("Q") == q]
    if r.empty:
        print(f"  no forecasts made at {q}: projection chart skipped")
        return
    last_target = q + int(r["horizon"].max())
    shown = observed[(observed.index >= q - 12) & (observed.index <= last_target)]
    styles = {"Zero-shot, no covariates": ("#8c8c8c", "-"), "Zero-shot, covariates": ("#8c8c8c", "--"),
              "LoRA, no covariates": ("#2a6fdb", "-"), "LoRA, covariates": ("#2a6fdb", "--")}
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(shown.index.to_timestamp(), shown.to_numpy(), color="#1f1f1f", linewidth=2.2, marker="o",
            markersize=3, label="Observed")
    rows = []
    for name in VARIANTS:
        path_ = r[r["variant"] == name].sort_values("horizon")
        if path_.empty:
            continue
        color, style = styles[name]
        x = [q.to_timestamp()] + [(q + int(h)).to_timestamp() for h in path_["horizon"]]
        y = [observed.get(q, np.nan)] + list(path_["predictions"])
        err = (path_["predictions"] - path_["actual"]).abs().mean()
        ax.plot(x, y, color=color, linestyle=style, linewidth=2, marker="o", markersize=3,
                label=f"{name} (MAFE {err:.2f} over {path_['actual'].notna().sum()} quarters)")
        targets = pd.PeriodIndex([q + int(h) for h in path_["horizon"]], name="target_quarter")
        rows.append(pd.Series(path_["predictions"].to_numpy(), index=targets, name=name))
    ax.axvline(q.to_timestamp(), color="#595959", linestyle=":", linewidth=1)
    ax.text(q.to_timestamp(), ax.get_ylim()[1], f" cut-off {q}", va="top", fontsize=8, color="#595959")
    ax.axhline(0, color="#595959", linewidth=0.6)
    ax.set_ylabel(f"{cs.TARGET_COLUMN}, {cs.unit(RUN)}")
    ax.set_title(f"Projections made at {q} (data up to {q}) vs observed; quarters after {cs.LAST_FINAL} not final yet")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    table = pd.concat(rows, axis=1)
    table.insert(0, "Observed", [observed.get(t, np.nan) for t in table.index])
    print(f"\nProjections made at {q}:")
    print(table.round(2).to_string())
    print(f"Saved {path}")


def rescore():
    """Accuracy tables from the forecasts already saved by a previous run (no model)."""
    out_dir = os.path.join(OUTPUT_DIR, RUN)
    results = pd.read_excel(os.path.join(out_dir, "finetune_covariates.xlsx"), sheet_name="forecasts",
                            parse_dates=["cutoff"])
    results["target_quarter"] = pd.PeriodIndex(results["target_quarter"], freq="Q")
    report_accuracy(results, out_dir)
    series = cs.Experiment(None, cs.load_data(), RUN).series     # observed values only, no model
    plot_projection(results, series, PROJECTION_CUTOFF,
                    os.path.join(out_dir, f"projection_{cs.quarter(PROJECTION_CUTOFF)}.png"))


def plot(results, series, path):
    observed = series.set_index(series["DATE"].dt.to_period("Q"))[cs.TARGET_COLUMN]
    observed = observed[observed.index >= cs.quarter(EVAL_START) - 16]
    fig, axes = plt.subplots(len(VARIANTS), 1, figsize=(11, 3.2 * len(VARIANTS) + 1), sharex=True, sharey=True)
    for ax, (name, (tuned, _)) in zip(axes, VARIANTS.items()):
        color = "#2a6fdb" if tuned else "#8c8c8c"
        r = results[results["variant"] == name]
        for cutoff, hair in r.groupby("cutoff"):
            q = cutoff.to_period("Q")
            hair = hair.sort_values("horizon")
            x = [q.to_timestamp()] + [(q + h).to_timestamp() for h in hair["horizon"]]
            ax.plot(x, [observed.get(q, np.nan)] + list(hair["predictions"]), color=color, alpha=0.6, linewidth=1)
        ax.plot(observed.index.to_timestamp(), observed.to_numpy(), color="#1f1f1f", linewidth=2)
        ax.axvline(cs.quarter(EVAL_START).to_timestamp(), color="#595959", linestyle=":", linewidth=1)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel(cs.TARGET_COLUMN, fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(f"Forecasts from each cut-off vs observed (black), {cs.unit(RUN)}\n"
                 f"dotted line: start of the evaluation ({EVAL_START}); quarters after {cs.LAST_FINAL} not final yet")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(pipeline=None):
    if pipeline is None:
        pipeline = load_model()
    out_dir = os.path.join(OUTPUT_DIR, RUN)
    os.makedirs(out_dir, exist_ok=True)

    data = cs.load_data()
    exp = cs.Experiment(pipeline, data, RUN)       # target and covariates transformed as in the backtest
    series = exp.series
    covariates = [c for g in COVARIATE_GROUPS for c in exp.groups.get(g, ([], []))[1]]
    missing = [g for g in COVARIATE_GROUPS if g not in exp.groups]
    if missing:
        print(f"  groups not in the data, left out: {missing}")
    quarters = series["DATE"].dt.to_period("Q")
    last = len(series) - 1
    cutoffs = [p for p in range(last) if quarters.iloc[p] >= cs.quarter(EVAL_START) - 1]
    refits = cutoffs[::REFIT_EVERY]
    n_fits = len(refits) * sum(t for t, _ in VARIANTS.values())
    print(f"{cs.TARGET_COLUMN}, {cs.unit(RUN)}: {len(covariates)} past-only covariates, cut-offs "
          f"{quarters.iloc[cutoffs[0]]} to {quarters.iloc[cutoffs[-1]]}, {len(refits)} refits, "
          f"{n_fits} fine-tunings of {NUM_STEPS} steps", flush=True)

    results, training, timings = [], [], []
    for name, (tuned, use_cov) in VARIANTS.items():
        cov = covariates if use_cov else []
        if not tuned:
            pred = cs.forecast(pipeline, series, exp.full, cov, [], cutoffs)
            results.append(pred.assign(variant=name, refit=""))
            continue
        for k, pos in enumerate(refits):
            block = [c for c in cutoffs if pos <= c < (refits[k + 1] if k + 1 < len(refits) else last)]
            label = str(quarters.iloc[pos])
            model, history, seconds = fine_tune(pipeline, series, pos, cov, name, label)
            timings.append({"variant": name, "refit": label, "seconds": seconds})
            training += [{"variant": name, "refit": label, **h} for h in history]
            done = len(timings)
            losses = [h["loss"] for h in history if "loss" in h]
            loss_text = f", loss {losses[0]:.3g} -> {losses[-1]:.3g}" if losses else ""
            print(f"  {name}, refit {label}: {seconds / 60:.1f} min{loss_text}; "
                  f"about {np.mean([t['seconds'] for t in timings]) * (n_fits - done) / 60:.0f} min left", flush=True)
            pred = cs.forecast(model, series, exp.full, cov, [], block)
            results.append(pred.assign(variant=name, refit=label))

    results = pd.concat(results).merge(exp.truth, on=["cutoff", "horizon"])
    scores = {name: score(results[results["variant"] == name]) for name in VARIANTS}
    base_tab, base = scores["Zero-shot, no covariates"]
    rows, by_horizon = [], {}
    for name, (tab, s) in scores.items():
        ratio = tab["MAFE"] / base_tab["MAFE"]
        dm = dm_test(s, base) if name != "Zero-shot, no covariates" else None
        rows.append({"forecast": name, "average MAFE": tab["MAFE"].mean(),
                     "average MAFE ratio to zero-shot without covariates": ratio.mean(),
                     "average RMSE ratio": (tab["RMSE"] / base_tab["RMSE"]).mean(),
                     "horizons better (DM 5%)": int(((dm["DM stat"] < 0) & (dm["p-value"] < 0.05)).sum()) if dm is not None else "",
                     "horizons worse (DM 5%)": int(((dm["DM stat"] > 0) & (dm["p-value"] < 0.05)).sum()) if dm is not None else ""})
        by_horizon[name] = ratio
    summary = pd.DataFrame(rows)
    print(f"\nTarget quarters {EVAL_START} to {cs.LAST_OBSERVED} (not final after {cs.LAST_FINAL}); "
          f"few forecasts per horizon ({int(base_tab['N'].min())} to {int(base_tab['N'].max())}): read with care")
    print(summary.round(3).to_string(index=False))

    path = os.path.join(out_dir, "finetune_covariates.xlsx")
    try:
        writer = pd.ExcelWriter(path, engine="openpyxl")
    except PermissionError:
        path = path.replace(".xlsx", f"_{pd.Timestamp.now():%Y%m%d_%H%M%S}.xlsx")
        writer = pd.ExcelWriter(path, engine="openpyxl")
    with writer:
        summary.to_excel(writer, sheet_name="summary", index=False)
        pd.DataFrame(by_horizon).T.to_excel(writer, sheet_name="MAFE_ratio_by_horizon")
        pd.concat({k: v[0] for k, v in scores.items()}, names=["variant", "horizon"]).to_excel(writer, sheet_name="MAFE_RMSE_N")
        pd.DataFrame(training).to_excel(writer, sheet_name="training", index=False)
        pd.DataFrame(timings).to_excel(writer, sheet_name="timings", index=False)
        pd.DataFrame({"covariates (past-only)": covariates}).to_excel(writer, sheet_name="covariates", index=False)
        results.assign(target_quarter=results["target_quarter"].astype(str)).to_excel(
            writer, sheet_name="forecasts", index=False)
    plot(results, series, os.path.join(out_dir, "hair_charts.png"))
    print(f"Saved {path} and hair_charts.png")
    report_accuracy(results, out_dir)
    plot_projection(results, series, PROJECTION_CUTOFF,
                    os.path.join(out_dir, f"projection_{cs.quarter(PROJECTION_CUTOFF)}.png"))


if __name__ == "__main__":
    import sys
    rescore() if "--rescore" in sys.argv else main()
