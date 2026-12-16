"""Metrics, the cost-based decision threshold, and charts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def metrics(y, p):
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    order = np.argsort(-p)
    top = order[: int(round(0.1 * len(p)))]
    return dict(
        auc=float(roc_auc_score(y, p)),
        pr_auc=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, p)),
        base_rate=float(y.mean()),
        mean_predicted=float(p.mean()),
        top_decile_rate=float(y[top].mean()),
        top_decile_lift=float(y[top].mean() / y.mean()),
        top_decile_capture=float(y[top].sum() / y.sum()),
    )


def calibration_table(y, p, bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"),
                                n=("y", "size")).reset_index()


def net_value_curve(y, p, cost, value, effect):
    """Expected net value of intervening on the top k people ranked by risk, for
    every k. Each intervention costs `cost`; it prevents a share `effect` of the
    outcomes among the people it reaches, each worth `value`. Uses the observed
    outcomes in the test set, so the curve reflects who actually went on to have
    the outcome."""
    order = np.argsort(-np.asarray(p), kind="stable")
    ys, ps = np.asarray(y)[order], np.asarray(p)[order]
    k = np.arange(1, len(ys) + 1)
    net = effect * value * np.cumsum(ys) - cost * k
    return pd.DataFrame({"share_targeted": k / len(ys), "threshold": ps, "net_value": net,
                         "outcomes_reached": np.cumsum(ys)})


def best_threshold(y, p, cost, value, effect):
    c = net_value_curve(y, p, cost, value, effect)
    i = int(c.net_value.idxmax())
    best = c.iloc[i]
    n = len(c)
    return dict(
        threshold=float(best.threshold),
        breakeven_probability=cost / (effect * value),
        share_targeted=float(best.share_targeted),
        n_targeted=int(round(best.share_targeted * n)),
        net_value=float(best.net_value),
        net_value_per_1000_people=float(best.net_value / n * 1000),
        outcomes_reached=int(best.outcomes_reached),
        share_of_outcomes_reached=float(best.outcomes_reached / np.sum(y)),
        net_value_treat_everyone=float(c.net_value.iloc[-1]),
    )


def plot_calibration(tables: dict, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 5), dpi=150)
    lim = max(t.mean_predicted.max() for t in tables.values()) * 1.08
    lim = max(lim, max(t.observed_rate.max() for t in tables.values()) * 1.08)
    ax.plot([0, lim], [0, lim], color="#999", lw=1, ls=":", label="Perfect calibration")
    style = {"Gradient boosting, calibrated": ("#c0392b", "-"),
             "Gradient boosting, raw": ("#e8a39b", "--"),
             "Logistic regression": ("#2f6db3", "-")}
    for name, t in tables.items():
        col, ls = style.get(name, ("#444", "-"))
        ax.plot(t.mean_predicted, t.observed_rate, marker="o", ms=3.5, color=col, ls=ls, label=name)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Predicted probability (decile mean)")
    ax.set_ylabel("Observed rate")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_net_value(curves: dict, marker, path, title, currency, per=1000):
    """curves: label -> (curve, is_base_case). marker: dict with share_targeted,
    threshold and net value per 1,000 for the operating threshold to mark."""
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    others = [k for k, (_, base) in curves.items() if not base]
    shades = plt.cm.Blues(np.linspace(0.35, 0.85, max(len(others), 1)))
    shade = dict(zip(others, shades))
    for label, (c, base) in curves.items():
        n = len(c)
        ax.plot(c.share_targeted * 100, c.net_value / n * per, lw=2.6 if base else 1.3,
                color="#c0392b" if base else shade[label],
                label=label + (" (base case)" if base else ""), zorder=3 if base else 2)
    ax.axhline(0, color="#444", lw=0.8)
    ax.axvline(marker["share_targeted"] * 100, color="#c0392b", lw=0.8, ls=":")
    ax.annotate(f"Chosen threshold: risk ≥ {marker['threshold']:.0%}\n"
                f"targets top {marker['share_targeted']:.0%}",
                xy=(marker["share_targeted"] * 100, marker["net_value_per_1000"]),
                xytext=(8, 14), textcoords="offset points", fontsize=8.5, color="#c0392b")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Share of people targeted, highest risk first (%)")
    ax.set_ylabel(f"Expected net value per 1,000 people ({currency})")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_drivers(table: pd.DataFrame, path, title):
    t = table.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=150)
    colors = ["#c0392b" if d == "raises risk" else "#2f6db3" if d == "lowers risk" else "#999"
              for d in t.direction]
    ax.barh(t.label, t.mean_abs_shap, color=colors)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title(title, loc="left", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    fig.text(0.01, 0.01, "Red: higher values raise risk. Blue: higher values lower risk. "
             "Grey: categorical or mixed.", fontsize=7, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
