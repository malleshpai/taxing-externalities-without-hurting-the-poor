"""Runs the calibration and writes everything the paper uses.

    python run.py

Outputs
    ../img/income.pdf, flights.pdf, flightsByIncome.pdf, taxpicture.pdf, counterfactualflight.pdf
    output/optimal_taxes.tex   Table 1 of the paper
    output/robustness.tex      robustness table (online appendix)
    output/numbers.tex         every number quoted in the text, as LaTeX macros
    output/results.json        the same in machine-readable form
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import airtax as A

HERE = Path(__file__).resolve().parent
IMG = HERE.parent / "img"
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 13,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "figure.figsize": (5.2, 3.4),
        "legend.frameon": False,
    }
)
GREYS = ["#3a3a3a", "#c8c8c8", "#858585", "#f0f0f0"]
EDGE = dict(edgecolor="#555555", linewidth=0.5)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name)
    plt.close(fig)


def grouped_bars(ax, series: list[np.ndarray], labels: list[str], ticks: list[str]):
    n = len(series)
    width = 0.8 / n
    pos = np.arange(len(ticks))
    for k, (vals, lab) in enumerate(zip(series, labels)):
        ax.bar(pos + (k - (n - 1) / 2) * width, vals, width, label=lab, color=GREYS[k], **EDGE)
    ax.set_xticks(pos)
    ax.set_xticklabels(ticks)


# ----------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------
def fig_income(s: A.Settings):
    bins, real = A.load_income("census_2021")
    fig, ax = plt.subplots()
    grouped_bars(ax, [real, A.income_bin_shares(s)], ["Data", "Model"], bins)
    ax.set_xticklabels(bins, rotation=90)
    ax.set_xlabel("Income bin (in thousand dollars per year)")
    ax.set_ylabel("Share of households")
    ax.legend(loc="upper left")
    _save(fig, "income.pdf")


def fig_flights(cal: A.Calibration):
    s = cal.settings
    fig, ax = plt.subplots()
    ticks = [str(k) for k in range(9)] + [r"$\geq 9$"]
    grouped_bars(ax, [A.load_trips(), A.trip_shares(cal.mu_rho, cal.s_rho, s.price, s.a)], ["Data", "Model"], ticks)
    ax.set_xlabel("Round trips in 2015")
    ax.set_ylabel("Share of adults")
    ax.legend(loc="upper right")
    _save(fig, "flights.pdf")


def fig_flights_by_income(cal: A.Calibration):
    obs = 100 * A.load_travel_by_income()
    mod = 100 * A.travel_by_income(cal.mu_rho, cal.s_rho, cal.q, cal.cut1, cal.cut2, cal.settings)
    cols, ticks = [], []
    for j, b in enumerate(["0-40", "40-80", r"$\geq$80"]):
        cols += [obs[:, j], mod[:, j]]
        ticks += [f"Data {b}", f"Model {b}"]
    cols = np.array(cols)
    cols = 100 * cols / cols.sum(axis=1, keepdims=True)  # the survey column for 80+ sums to 99
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    pos = np.array([0, 1, 2.4, 3.4, 4.8, 5.8])
    bottom = np.zeros(6)
    for k, lab in enumerate(["Never flown", "Occasional air traveler", "Frequent air traveler"]):
        ax.bar(pos, cols[:, k], 0.9, bottom=bottom, label=lab, color=GREYS[k], **EDGE)
        bottom += cols[:, k]
    ax.set_xticks(pos)
    ax.set_xticklabels(ticks, rotation=90)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Share (in %)")
    ax.set_xlabel("Household income (in thousand dollars per year)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=11, columnspacing=0.9, handletextpad=0.4)
    _save(fig, "flightsByIncome.pdf")


def fig_taxes(out: dict[str, A.Outcome]):
    fig, ax = plt.subplots()
    n = len(out["utilitarian"].trip_taxes)
    ticks = [str(k) if k % 2 else "" for k in range(1, n + 1)]
    grouped_bars(ax, [out["utilitarian"].trip_taxes, out["allocative"].trip_taxes], ["Utilitarian", "Allocative"], ticks)
    ax.set_xlabel("Round trip")
    ax.set_ylabel("Tax (in dollars)")
    ax.legend(loc="upper left", ncol=2)
    ax.set_ylim(0, 1.25 * max(out["utilitarian"].trip_taxes.max(), out["allocative"].trip_taxes.max()))
    _save(fig, "taxpicture.pdf")


def _coarse(d: np.ndarray) -> np.ndarray:
    return np.array([d[0], d[1], d[2:5].sum(), d[5:8].sum(), d[8:].sum()])


def fig_counterfactual(out: dict[str, A.Outcome]):
    fig, ax = plt.subplots()
    keys = ["no_tax", "pigouvian", "allocative", "utilitarian"]
    labels = ["No tax (fitted model)", "Pigouvian", "Allocative", "Utilitarian"]
    grouped_bars(ax, [_coarse(out[k].trip_dist) for k in keys], labels, ["0", "1", "2-4", "5-7", r"$\geq 8$"])
    ax.set_xlabel("Number of round trips")
    ax.set_ylabel("Share of adults")
    ax.legend(loc="upper right")
    _save(fig, "counterfactualflight.pdf")


# ----------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------
def _check_budget_balance(out: dict[str, A.Outcome], label: str = ""):
    """Budget balance: both ways of computing the rebate must agree."""
    for o in out.values():
        assert abs(o.rebate - o.rebate_check) < 1e-3 * max(1.0, abs(o.rebate)), (
            label,
            o.name,
            o.rebate,
            o.rebate_check,
        )


def table_main(out: dict[str, A.Outcome]) -> str:
    rows = []
    for k in ["allocative", "utilitarian", "pigouvian", "no_tax"]:
        o = out[k]
        taxes = " & ".join(f"{t:.0f}" for t in o.trip_taxes[:6])
        rows.append(f"{o.name} & {o.mean_trips:.2f} & {o.rebate:.0f} & {taxes} \\\\")
    rows[0] = "\\rule{0pt}{2.5ex}" + rows[0]
    head = r"""\begin{tabular}{l c c c c c c c c}
 \hline \hline
  & \multirow{2}{*}{Avg trips} & \multirow{2}{*}{Rebate} & \multicolumn{6}{c}{Round-trip taxes}\\
  & & & 1$^{\text{st}}$ & 2$^{\text{nd}}$ & 3$^{\text{rd}}$ & 4$^{\text{th}}$ & 5$^{\text{th}}$ & 6$^{\text{th}}$\\ [0.5ex]
 \hline
"""
    return head + "\n".join(rows) + "\n \\hline \\hline\n\\end{tabular}\n"


def variants() -> list[tuple[str, A.Settings, str]]:
    m15, s15 = A.fit_income("census_2015")
    return [
        ("Baseline", A.Settings(), "wls"),
        ("Pigouvian tax \\$25", A.Settings(pigou=25), "wls"),
        ("Pigouvian tax \\$100", A.Settings(pigou=100), "wls"),
        ("Elasticity $-0.8$", A.Settings(elasticity=-0.8), "wls"),
        ("Elasticity $-1.5$", A.Settings(elasticity=-1.5), "wls"),
        ("Weaker redistributive motive (\\$1.5 for \\$1)", A.Settings(redistribution_ratio=1.5), "wls"),
        ("Stronger redistributive motive (\\$3 for \\$1)", A.Settings(redistribution_ratio=3.0), "wls"),
        ("Income distribution fitted to 2015 Census bins", A.Settings(mu_income=m15, sd_income=s15), "wls"),
        ("WTP fitted by maximum likelihood", A.Settings(), "ml"),
        ("WTP fit also targets mean trips (2.1)", A.Settings(), "wls+mean"),
    ]


def table_robustness() -> tuple[str, list[dict]]:
    lines, records = [], []
    for name, s, method in variants():
        cal = A.calibrate(s, method=method)
        o = A.run(cal)
        _check_budget_balance(o, name)
        u, al = o["utilitarian"], o["allocative"]
        rec = dict(
            variant=name, mu_rho=cal.mu_rho, var_rho=cal.s_rho**2, q=cal.q, xi=cal.xi, beta=cal.beta,
            trips_no_tax=o["no_tax"].mean_trips, trips_pigou=o["pigouvian"].mean_trips,
            util=dict(trips=u.mean_trips, rebate=u.rebate, tax1=u.trip_taxes[0], tax6=u.trip_taxes[5]),
            alloc=dict(trips=al.mean_trips, rebate=al.rebate, tax1=al.trip_taxes[0], tax6=al.trip_taxes[5]),
        )
        records.append(rec)
        lines.append(
            f"{name} & {cal.beta:.2f} & {o['no_tax'].mean_trips:.2f} & {o['pigouvian'].mean_trips:.2f}"
            f" & {u.mean_trips:.2f} & {u.rebate:.0f} & {u.trip_taxes[0]:.0f} & {u.trip_taxes[5]:.0f}"
            f" & {al.mean_trips:.2f} & {al.rebate:.0f} & {al.trip_taxes[0]:.0f} & {al.trip_taxes[5]:.0f} \\\\"
        )
    lines[0] = "\\rule{0pt}{2.5ex}" + lines[0]
    head = r"""\begin{tabular}{l c c c c c c c c c c c}
 \hline \hline
  & & \multicolumn{2}{c}{Avg trips} & \multicolumn{4}{c}{Utilitarian} & \multicolumn{4}{c}{Allocative}\\
  & $\beta$ & No tax & Pigou & Trips & Rebate & 1$^{\text{st}}$ & 6$^{\text{th}}$ & Trips & Rebate & 1$^{\text{st}}$ & 6$^{\text{th}}$\\ [0.5ex]
 \hline
"""
    return head + "\n".join(lines) + "\n \\hline \\hline\n\\end{tabular}\n", records


# ----------------------------------------------------------------------------------------------------
# Numbers quoted in the text
# ----------------------------------------------------------------------------------------------------
def numbers(cal: A.Calibration, out: dict[str, A.Outcome], robust: list[dict], linear: dict[str, dict[str, float]]) -> dict[str, str]:
    s = cal.settings
    u, al, pg, nt = out["utilitarian"], out["allocative"], out["pigouvian"], out["no_tax"]
    cut = lambda o: f"{100 * (1 - o.mean_trips / nt.mean_trips):.0f}"
    half = next(r for r in robust if "25" in r["variant"])
    mean_fit = next(r for r in robust if "mean trips" in r["variant"])
    base = robust[0]
    drop = lambda obj, k: 100 * (1 - half[obj][k] / base[obj][k])
    trips = A.load_trips()
    n = {
        "calMuRho": f"{cal.mu_rho:.1f}",
        "calVarRho": f"{cal.s_rho**2:.1f}",
        "calQ": f"{cal.q:.2f}",
        "calXi": f"{cal.xi:.2f}",
        "calBeta": f"{cal.beta:.2f}",
        "calGamma": f"{s.gamma:.2f}",
        "calTaxUtilFirst": f"{u.trip_taxes[0]:.0f}",
        "calTaxUtilSixth": f"{u.trip_taxes[5]:.0f}",
        "calTaxUtilTypical": f"{round(float(np.mean(u.trip_taxes[:6])), -1):.0f}",
        "calTaxAllocFirst": f"{al.trip_taxes[0]:.0f}",
        "calTaxAllocSixth": f"{al.trip_taxes[5]:.0f}",
        "calRebateUtil": f"{u.rebate:.0f}",
        "calRebateAlloc": f"{al.rebate:.0f}",
        "calRebatePigou": f"{pg.rebate:.0f}",
        "calRebateLow": f"{round(min(u.rebate, al.rebate), -1):.0f}",
        "calRebateHigh": f"{round(max(u.rebate, al.rebate), -1):.0f}",
        "calTripsNoTax": f"{nt.mean_trips:.1f}",
        "calTripsSurvey": f"{s.mean_trips_survey:.1f}",
        "calCutPigou": cut(pg),
        "calCutUtil": cut(u),
        "calCutAlloc": cut(al),
        "calShareZeroOne": f"{100 * (trips[0] + trips[1]):.0f}",
        "calRebateUtilMeanFit": f"{mean_fit['util']['rebate']:.0f}",
        "calRebateAllocMeanFit": f"{mean_fit['alloc']['rebate']:.0f}",
        "calTripsNoTaxMeanFit": f"{mean_fit['trips_no_tax']:.1f}",
        "calHalfUtilDrop": f"{drop('util', 'tax1'):.0f}",
        "calHalfAllocDropFirst": f"{drop('alloc', 'tax1'):.0f}",
        "calHalfAllocDropSixth": f"{drop('alloc', 'tax6'):.0f}",
        "calLinTaxUtil": f"{linear['utilitarian']['tax']:.0f}",
        "calLinShareUtil": f"{100 * linear['utilitarian']['gain_share']:.1f}",
        "calLinTaxAlloc": f"{linear['allocative']['tax']:.0f}",
        "calLinShareAlloc": f"{100 * linear['allocative']['gain_share']:.1f}",
    }
    return n


def main():
    cal = A.calibrate()
    g = A.Grid(cal)
    out = A.run(cal)
    _check_budget_balance(out, "Baseline")
    linear = {
        "utilitarian": A.optimal_linear_comparison(cal, g, 0.0),
        "allocative": A.optimal_linear_comparison(cal, g, 1.0),
    }

    fig_income(cal.settings)
    fig_flights(cal)
    fig_flights_by_income(cal)
    fig_taxes(out)
    fig_counterfactual(out)

    (OUT / "optimal_taxes.tex").write_text(table_main(out))
    rob_tex, rob = table_robustness()
    (OUT / "robustness.tex").write_text(rob_tex)
    nums = numbers(cal, out, rob, linear)
    (OUT / "numbers.tex").write_text(
        "% Generated by calibration/run.py. Do not edit by hand.\n"
        + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in nums.items())
    )
    results = dict(
        calibration=cal.summary(),
        settings={k: getattr(cal.settings, k) for k in cal.settings.__dataclass_fields__},
        outcomes={
            k: dict(mean_trips=o.mean_trips, rebate=o.rebate, trip_taxes=list(o.trip_taxes), trip_dist=list(o.trip_dist))
            for k, o in out.items()
        },
        linear_comparison=linear,
        travel_by_income_model=A.travel_by_income(cal.mu_rho, cal.s_rho, cal.q, cal.cut1, cal.cut2, cal.settings).tolist(),
        robustness=rob,
        numbers=nums,
    )
    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))

    print(f"mu_rho = {cal.mu_rho:.4f}, var_rho = {cal.s_rho**2:.4f}, q = {cal.q:.4f}, xi = {cal.xi:.4f}, beta = {cal.beta:.4f}")
    for o in out.values():
        print(f"{o.name:12s} trips {o.mean_trips:.3f}  rebate {o.rebate:7.2f}  taxes " + " ".join(f"{t:7.2f}" for t in o.trip_taxes[:6]))
    for k, v in linear.items():
        print(f"Linear {k:11s} tax {v['tax']:6.2f}  trips {v['mean_trips']:.3f}  rebate {v['rebate']:6.2f}  gain_share {100*v['gain_share']:.2f}%")


if __name__ == "__main__":
    main()
