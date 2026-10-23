"""Step 9 - figures for the manuscript (PNG 600 dpi, SVG, PDF, EPS) from the CSV outputs.

Every figure is produced only from files written by the earlier steps.
Font: Times New Roman (falls back to the metric-compatible Liberation Serif).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from common import base_parser, load_config, load_layer, out_path

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "TeX Gyre Termes", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.6, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
SCI, SOC, COMB, YEL, MAG, VIO = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"
GRAY = "#7a7a7a"
CM = 1 / 2.54
# light-to-medium blues only, so that all cell lettering can be black (journal rule: lettering in black)
BLUES = LinearSegmentedColormap.from_list("blues", ["#f7fafe", "#cfe0f5", "#94bce9", "#5b97dc"])
LAYER_NAME = {"sci": "Scientific collaboration", "soc": "Social interaction"}


def save(fig, cfg, name):
    p = out_path(cfg, "figures", name)
    for ext in ["png", "svg", "pdf", "eps"]:
        kw = {"dpi": 600} if ext == "png" else {}
        fig.savefig(str(p) + "." + ext, **kw)
    plt.close(fig)


def anon(ids):
    return [f"P{k + 1:02d}" for k in range(len(ids))]


# ----------------------------------------------------------------------------- figures
def fig_networks(cfg):
    """Layer overview WITHOUT individual-level relational data (restricted-access dataset): (a) distribution of
    the 380 directed ratings per layer, (b) joint distribution of the (scientific, social) rating of the same
    directed tie, (c) rater-level mean difference d_i (social - scientific), sorted, unlabelled."""
    Ws, ids = load_layer(cfg, "sci")
    Wo, _ = load_layer(cfg, "soc")
    m = ~np.eye(20, dtype=bool)
    fig, axs = plt.subplots(1, 3, figsize=(17 * CM, 5.9 * CM), gridspec_kw={"width_ratios": [1.05, 1.0, 1.05]})
    x = np.arange(1, 6)
    for off, W, nm, c in [(-0.2, Ws, "sci", SCI), (0.2, Wo, "soc", SOC)]:
        v = W[m]
        axs[0].bar(x + off, [(v == k).mean() * 100 for k in x], width=0.38, color=c, label=LAYER_NAME[nm])
    axs[0].set_xticks(x); axs[0].set_xlabel("Rating (1 = very low, 5 = very high)")
    axs[0].set_ylabel("Share of directed ratings (%)")
    axs[0].legend(frameon=False, loc="upper right", fontsize=7); axs[0].set_title("(a) Rating distribution", loc="left")
    J = np.zeros((5, 5))
    for a_, b_ in zip(Ws[m].astype(int), Wo[m].astype(int)):
        J[b_ - 1, a_ - 1] += 1
    J = 100 * J / m.sum()
    im = axs[1].imshow(J, cmap=BLUES, origin="lower", vmin=0, vmax=J.max())
    for i in range(5):
        for j in range(5):
            axs[1].text(j, i, f"{J[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="black")
    axs[1].set_xticks(range(5)); axs[1].set_xticklabels(x); axs[1].set_yticks(range(5)); axs[1].set_yticklabels(x)
    axs[1].set_xlabel("Scientific rating"); axs[1].set_ylabel("Social rating"); axs[1].grid(False)
    axs[1].set_title("(b) Same tie in both layers (% of 380)", loc="left")
    d = np.sort([(Wo[i, m[i]] - Ws[i, m[i]]).mean() for i in range(20)])
    axs[2].bar(np.arange(1, 21), d, color=[SOC if v > 0 else SCI for v in d], width=0.75)
    axs[2].axhline(0, color="#111111", lw=0.7)
    axs[2].set_xticks([1, 5, 10, 15, 20]); axs[2].set_xlabel("Raters, sorted (unlabelled)")
    axs[2].set_ylabel(r"$d_i$ = mean social $-$ scientific")
    axs[2].set_title("(c) Rater-level mean difference", loc="left")
    fig.tight_layout(w_pad=1.2)
    save(fig, cfg, "fig01_layers_overview")
    # plotted values only (aggregates; no pair-level ratings, raters unlabelled)
    rows = [{"panel": "a", "layer": nm, "rating": int(k), "share_percent": float((W[m] == k).mean() * 100)}
            for W, nm in [(Ws, "sci"), (Wo, "soc")] for k in x]
    rows += [{"panel": "b", "scientific_rating": j + 1, "social_rating": i + 1, "percent_of_380": float(J[i, j])}
             for i in range(5) for j in range(5)]
    rows += [{"panel": "c", "rank": k + 1, "d_i": float(v)} for k, v in enumerate(d)]
    dd = out_path(cfg, "figures", "data", "x").parent
    dd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dd / "fig01_layers_overview_data.csv", index=False)


def fig_FK(cfg):
    k = pd.read_csv(out_path(cfg, "tables", "k_analysis.csv"))
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    fig, ax = plt.subplots(figsize=(8.5 * CM, 6.5 * CM))
    for nm, c in [("sci", SCI), ("soc", SOC)]:
        d = k[k.layer == nm]
        e = ex[ex.scenario == nm]
        ax.plot(d.K, d.F_opt, "-o", color=c, label=f"{LAYER_NAME[nm]}: exact optimum $F^*$")
        ax.plot(e.K, e.F_mean_random, "--", color=c, lw=1.0, label=f"{LAYER_NAME[nm]}: mean of all feasible teams")
        ax.fill_between(e.K, e.F_mean_random - e.F_sd_random, e.F_mean_random + e.F_sd_random, color=c, alpha=0.12, lw=0)
    ax.set_xlabel("Team size $K$"); ax.set_ylabel("Within-team rating sum $F(K)$")
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    save(fig, cfg, "fig02_F_of_K")


def fig_DK(cfg):
    k = pd.read_csv(out_path(cfg, "tables", "k_analysis.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(17 * CM, 5.8 * CM))
    for nm, c in [("sci", SCI), ("soc", SOC)]:
        d = k[k.layer == nm]
        axs[0].plot(d.K, d.D_opt, "-o", color=c, label=LAYER_NAME[nm])
        axs[0].plot(d.K, d.D_random_mean, ":", color=c, lw=1.0)
        axs[1].plot(d.K, d.strong4 * 100, "-o", color=c)
        axs[1].plot(d.K, d.strong5 * 100, "--s", color=c, lw=1.0)
        axs[2].plot(d.K, d.perturb_mean_jaccard, "-o", color=c, label=f"{LAYER_NAME[nm]}, tie-aware")
        axs[2].plot(d.K, d.perturb_mean_jaccard_first_listed, "--", color=c, lw=1.0, marker="x", ms=4,
                    label=f"{LAYER_NAME[nm]}, first listed optimum")
    axs[0].set_ylabel("Mean directed rating $D(K)$"); axs[0].set_title("(a) Mean rating inside optimal team", loc="left")
    axs[0].text(9.9, 2.0, "dotted: all-team mean", ha="right", fontsize=6.5, color="black")
    axs[0].set_ylim(1.5, 5.6)        # free band at the top for the legend (no line crosses it)
    axs[1].set_ylabel("Strong ties inside team (%)"); axs[1].set_title("(b) Strong-tie share", loc="left")
    axs[2].set_ylabel("Mean Jaccard index"); axs[2].set_ylim(0, 1.05)
    axs[2].set_title("(c) Stability under rating noise", loc="left")
    axs[0].legend(frameon=False, fontsize=6.5, loc="upper right"); axs[1].text(0.98, 0.97, "solid: rating $\\geq$ 4\ndashed: rating = 5", transform=axs[1].transAxes, ha="right", va="top", fontsize=6.5, color="black"); axs[2].legend(frameon=False, fontsize=5.8, loc="lower left")
    for a in axs:
        a.set_xlabel("Team size $K$"); a.set_xticks(range(3, 11))
    fig.tight_layout()
    save(fig, cfg, "fig03_D_strong_stability")


METHOD_LABEL = {
    "exact_enumeration": "Exact enumeration", "random": "Random feasible teams (4096)", "greedy": "Greedy",
    "multistart_greedy": "Multi-start greedy", "local_search_1swap": "1-swap local search",
    "simulated_annealing": "Simulated annealing", "tabu_search": "Tabu search", "genetic_algorithm": "Genetic algorithm",
    "qaoa_p1_x": "QAOA, X mixer, p = 1", "uniform_all__qaoa_p1_x": "   (a) random bitstrings, same shots",
    "uniform_matched__qaoa_p1_x": "   (b) random feasible, same number",
    "qaoa_p2_x": "QAOA, X mixer, p = 2", "uniform_all__qaoa_p2_x": "   (a) random bitstrings, same shots",
    "uniform_matched__qaoa_p2_x": "   (b) random feasible, same number",
    "qaoa_p1_xy_ring": "QAOA, XY mixer‡, p = 1", "uniform_matched__qaoa_p1_xy_ring": "   (b) 4096 random feasible teams",
    "qaoa_p2_xy_ring": "QAOA, XY mixer‡, p = 2", "uniform_matched__qaoa_p2_xy_ring": "   (b) 4096 random feasible teams",
}


def fig_algorithms(cfg):
    a = pd.read_csv(out_path(cfg, "tables", "algorithm_comparison.csv"))
    order = [m for m in METHOD_LABEL if m in set(a.method)]
    fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 9.6 * CM), sharey=True)
    for ax, nm in zip(axs, ["sci", "soc"]):
        d = a[a.scenario == nm].pivot(index="method", columns="K", values="gap_mean").reindex(order) * 100
        im = ax.imshow(d.values, cmap=BLUES, vmin=0, vmax=max(5, np.nanmax(d.values)), aspect="auto")
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                v = d.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="black")
        ax.set_xticks(range(d.shape[1])); ax.set_xticklabels(d.columns)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([METHOD_LABEL[m] for m in order], fontsize=7)
        ax.set_xlabel("Team size $K$"); ax.grid(False)
        ax.set_title(f"({'ab'[axs.tolist().index(ax)]}) {LAYER_NAME[nm]}", loc="left")
    fig.colorbar(im, ax=axs, fraction=0.02, pad=0.01, label="Mean relative gap (%)")
    save(fig, cfg, "fig08_algorithm_gaps")


def fig_qaoa(cfg):
    """QAOA diagnostics from outputs/tables/qaoa_instance_means.csv (recomputed from the stored angles and seeds).
    P_opt = probability of measuring ANY optimal team in one shot (sum over tied optima)."""
    s = pd.read_csv(out_path(cfg, "tables", "qaoa_instance_means.csv"))
    s = s[s.run_set == "main"]
    fig, axs = plt.subplots(2, 3, figsize=(17 * CM, 11.0 * CM))
    series = [("x", 1, SCI, "-o", "X mixer, p = 1"), ("x", 2, VIO, "-s", "X mixer, p = 2"),
              ("xy_ring", 1, COMB, "--^", "XY mixer‡, p = 1"), ("xy_ring", 2, YEL, "--v", "XY mixer‡, p = 2")]
    for r, nm in enumerate(["sci", "soc"]):
        d = s[s.scenario == nm]
        for mixer, p, c, st, lab in series:
            e = d[(d.mixer == mixer) & (d.p == p)].sort_values("K")
            if e.empty:
                continue
            if mixer == "x":
                axs[r, 0].errorbar(e.K, e.p_f, yerr=e.p_f_sd, fmt=st, color=c, label=lab, capsize=2)
            axs[r, 1].errorbar(e.K, e.r, yerr=e.r_sd, fmt=st, color=c, label=lab, capsize=2)
            axs[r, 2].errorbar(e.K, e.p_opt, yerr=e.p_opt_sd, fmt=st, color=c, label=lab, capsize=2)
        e = d[(d.mixer == "x") & (d.p == 1)].sort_values("K")
        axs[r, 0].plot(e.K, e.p_f_unif, "-.", color=GRAY, lw=1.0, label="uniform bitstrings (p = 0)")
        axs[r, 1].plot(e.K, e.r_unif, ":", color=GRAY, lw=1.3, label="uniform feasible team")
        axs[r, 2].plot(e.K, e.p_opt_unif_feas, ":", color=GRAY, lw=1.3, label="uniform feasible team")
        axs[r, 2].plot(e.K, e.p_opt_unif_all, "-.", color=GRAY, lw=1.0, label="uniform bitstrings (p = 0)")
        axs[r, 0].set_yscale("log"); axs[r, 2].set_yscale("log")
        axs[r, 0].set_ylabel(f"{LAYER_NAME[nm]}\n" + r"$P_f$")
        axs[r, 1].set_ylabel(r"$r$ = E[$F$ | feasible] / $F^*$")
        axs[r, 2].set_ylabel(r"$P_{opt}$ (all optimal teams)")
    for c, t in enumerate(["(a) Feasibility probability", "(b) Conditional ratio", "(c) Optimum per shot"]):
        axs[0, c].set_title(t, loc="left")
    for a in axs.ravel():
        a.set_xticks(range(3, 11))
    for a in axs[1]:
        a.set_xlabel("Team size $K$")
    hl = {}
    for a in (axs[0, 0], axs[0, 1], axs[0, 2]):
        for h, l in zip(*a.get_legend_handles_labels()):
            hl.setdefault(l, h)
    order = [x[4] for x in series] + ["uniform feasible team", "uniform bitstrings (p = 0)"]
    ls = [l for l in order if l in hl]
    hs = [hl[l] for l in ls]
    fig.legend(hs, ls, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, cfg, "fig09_qaoa_diagnostics")


def fig_lambda(cfg):
    s = pd.read_csv(out_path(cfg, "tables", "qaoa_instance_means.csv"))
    s = s[(s.mixer == "x") & s.scenario.isin(["sci", "soc"]) & s.run_set.isin(["main", "lambda_sensitivity"])]
    if (s.run_set == "lambda_sensitivity").sum() == 0:
        return
    fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 7.6 * CM))
    for nm, c in [("sci", SCI), ("soc", SOC)]:
        for spec, st, lw in [("main", "-o", 1.6), ("lambda_sensitivity", "--s", 1.2)]:
            for p, alpha in [(1, 1.0), (2, 0.55)]:
                e = s[(s.scenario == nm) & (s.run_set == spec) & (s.p == p)].sort_values("K")
                if e.empty:
                    continue
                lab = f"{LAYER_NAME[nm]}, $\\lambda$ = {'200' if spec == 'main' else '10K+1'}, p = {p}"
                axs[0].plot(e.K, e.p_f, st, color=c, alpha=alpha, lw=lw, label=lab)
                axs[1].plot(e.K, e.r, st, color=c, alpha=alpha, lw=lw, label=lab)
        e = s[(s.scenario == nm) & (s.run_set == "main") & (s.p == 1)].sort_values("K")
        axs[1].plot(e.K, e.r_unif, ":", color="#111111", lw=1.0,
                    label="uniform feasible team" if nm == "sci" else None)
    axs[0].set_yscale("log"); axs[0].set_ylabel(r"$P_f$ = P(|x| = K)"); axs[0].set_title("(a) Feasibility probability", loc="left")
    axs[1].set_ylabel(r"$r$ = E[$F$ | feasible] / $F^*$"); axs[1].set_title("(b) Conditional ratio", loc="left")
    for a in axs:
        a.set_xlabel("Team size $K$"); a.set_xticks(range(3, 11))
    h, l = axs[0].get_legend_handles_labels()
    h2, l2 = axs[1].get_legend_handles_labels()
    h += [hh for hh, ll in zip(h2, l2) if ll == "uniform feasible team"]; l += ["uniform feasible team"]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    save(fig, cfg, "fig10_qaoa_lambda_sensitivity")


def fig_pareto(cfg):
    pf = pd.read_csv(out_path(cfg, "results", "pareto_fronts.csv"))
    ex = pd.read_csv(out_path(cfg, "results", "exact_results.csv"))
    from solve_exact import combos_array, team_values
    from common import pair_matrix
    Ws, _ = load_layer(cfg, "sci"); Wo, _ = load_layer(cfg, "soc")
    Cs, Co = pair_matrix(Ws), pair_matrix(Wo)
    fig, axs = plt.subplots(2, 4, figsize=(17 * CM, 8.8 * CM))
    for ax, K in zip(axs.ravel(), range(3, 11)):
        A = combos_array(20, K)
        rng = np.random.default_rng(0)
        sel = rng.choice(A.shape[0], min(4000, A.shape[0]), replace=False)
        ax.scatter(team_values(Cs, A[sel]), team_values(Co, A[sel]), s=1.5, color="#c9c9c9", lw=0, rasterized=True)
        f = pf[pf.K == K].sort_values("F_sci")
        ax.plot(f.F_sci, f.F_soc, "-o", color="#111111", ms=2.5, lw=0.9, label="Pareto front")
        for scen, c, mk, lab in [("sci", SCI, "s", "sci optimum"), ("soc", SOC, "D", "soc optimum"),
                                 ("comb_a0.50", COMB, "*", r"$\alpha=0.5$ optimum")]:
            r = ex[(ex.scenario == scen) & (ex.K == K)].iloc[0]
            ax.plot(r.F_sci, r.F_soc, mk, color=c, ms=6 if mk == "*" else 4.5, label=lab, mec="white", mew=0.4)
        ax.set_title(f"K = {K}", loc="left")
        ax.tick_params(labelsize=6.5)
        ax.margins(x=0.08, y=0.08)          # keep the optimum markers inside the axes (no clipped symbols)
    for a in axs[1]:
        a.set_xlabel("$F_{sci}$")
    for a in axs[:, 0]:
        a.set_ylabel("$F_{soc}$")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, cfg, "fig11_pareto_fronts")


def fig_combined(cfg):
    c = pd.read_csv(out_path(cfg, "tables", "combined_tradeoff.csv"))
    order = ["sci", "comb_a1.00", "comb_a0.75", "comb_a0.50", "comb_a0.25", "comb_a0.00", "soc", "rawsum"]
    lab = {"sci": "Scientific only", "soc": "Social only", "rawsum": "Raw sum (baseline)",
           "comb_a1.00": r"$\alpha$=1.00", "comb_a0.75": r"$\alpha$=0.75", "comb_a0.50": r"$\alpha$=0.50",
           "comb_a0.25": r"$\alpha$=0.25", "comb_a0.00": r"$\alpha$=0.00"}
    fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 7.6 * CM), gridspec_kw={"width_ratios": [1.15, 1]})
    M = c.pivot(index="scenario", columns="K", values="min_share").loc[order] * 100
    im = axs[0].imshow(M.values, cmap=BLUES, vmin=65, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            axs[0].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="black")
    axs[0].set_xticks(range(M.shape[1])); axs[0].set_xticklabels(M.columns)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([lab[o] for o in order], fontsize=7)
    axs[0].set_xlabel("Team size $K$"); axs[0].grid(False)
    axs[0].set_title("(a) Worse-layer share of its own optimum (%)", loc="left")
    d = c[c.scenario == "comb_a0.50"].sort_values("K")
    axs[1].plot(d.K, d.share_of_sci_opt * 100, "-o", color=SCI, label=r"$\alpha$=0.5 team: % of $F^*_{sci}$")
    axs[1].plot(d.K, d.share_of_soc_opt * 100, "-s", color=SOC, label=r"$\alpha$=0.5 team: % of $F^*_{soc}$")
    s = c[c.scenario == "sci"].sort_values("K"); o = c[c.scenario == "soc"].sort_values("K")
    axs[1].plot(s.K, s.share_of_soc_opt * 100, ":", color=SOC, lw=1.0, label=r"sci-optimal team: % of $F^*_{soc}$")
    axs[1].plot(o.K, o.share_of_sci_opt * 100, ":", color=SCI, lw=1.0, label=r"soc-optimal team: % of $F^*_{sci}$")
    axs[1].set_xlabel("Team size $K$"); axs[1].set_ylabel("Share of layer optimum (%)"); axs[1].set_xticks(range(3, 11))
    axs[1].legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    axs[1].set_title("(b) Cross-layer retention", loc="left")
    fig.tight_layout()
    save(fig, cfg, "fig12_combined_tradeoff")


def fig_angles(cfg, gates_json, name):
    """Angles read from the gate-list JSON of the Qiskit circuit (the same object that is drawn and exported)."""
    from common import pair_matrix
    g = json.load(open(gates_json))
    ops = g["ops"]
    meta = g["meta"]
    n = meta["n"]
    scen = g["params"]["scenario"]
    from build_qubo import get_scenario
    C = get_scenario(cfg, scen)[0]
    strength = C.sum(1)
    cost_layers = [o for o in ops if o["name"] in ("rz", "rzz")]
    layer_starts = [k for k, o in enumerate(ops) if o["name"] == "barrier" and str(o.get("label", "")).startswith("U_C")]
    for li, st in enumerate(layer_starts, start=1):
        en = layer_starts[li] if li < len(layer_starts) else len(ops)
        seg = ops[st:en]
        M = np.full((n, n), np.nan)
        rz = np.zeros(n)
        for o in seg:
            if o["name"] == "rzz":
                i, j = o["qubits"]; M[i, j] = M[j, i] = o["params"][0]
            elif o["name"] == "rz":
                rz[o["qubits"][0]] = o["params"][0]
        rx = [o["params"][0] for o in seg if o["name"] in ("rx", "rxx")]
        fig, axs = plt.subplots(1, 2, figsize=(17 * CM, 6.6 * CM))
        vals = M[np.triu_indices(n, 1)]
        vals = vals[np.isfinite(vals)]
        u, cnt = np.unique(np.round(vals, 12), return_counts=True)
        axs[0].bar(u, cnt, width=(np.ptp(u) / 40 if np.ptp(u) > 0 else 1e-6), color=SCI)
        axs[0].set_xlabel(r"RZZ angle $2\gamma J_{ij}$ (rad)"); axs[0].set_ylabel("Number of qubit pairs")
        axs[0].ticklabel_format(axis="x", style="plain", useOffset=False)
        axs[0].set_title(f"(a) All {vals.size} RZZ angles, layer {li}", loc="left")
        dd = out_path(cfg, "figures", "data", "x").parent
        dd.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"rzz_angle_rad": u, "number_of_pairs": cnt}).to_csv(dd / f"{name}_angles_layer{li}_hist.csv", index=False)
        axs[1].plot(strength, rz, "o", color=SCI, ms=4)
        k_, b_ = np.polyfit(strength, rz, 1)
        xs = np.linspace(strength.min(), strength.max(), 10)
        axs[1].plot(xs, k_ * xs + b_, "-", color="#111111", lw=0.8)
        axs[1].set_xlabel(r"Node strength $s_i=\sum_j c_{ij}$")
        axs[1].set_ylabel(r"RZ angle $2\gamma h_i$ (rad)")
        axs[1].set_title(f"(b) 20 RZ angles vs node strength", loc="left")
        axs[1].text(0.02, 0.97, f"slope = {k_:.2e} rad per rating unit\nmixer angle = {rx[0]:.4f} rad (all qubits)",
                    transform=axs[1].transAxes, ha="left", va="top", fontsize=6.5)
        fig.tight_layout()
        save(fig, cfg, f"{name}_angles_layer{li}")


def fig_questionnaire(cfg):
    """Anonymised, clean re-drawing of the two questionnaire panels (no names, no selected answers)."""
    from matplotlib.patches import FancyBboxPatch
    fig, axs = plt.subplots(2, 1, figsize=(17 * CM, 8.4 * CM))
    panels = [("(a) SCIENTIFIC COLLABORATION", "How much scientific (educational-research) collaboration do you have with"),
              ("(b) SOCIAL & CULTURAL INTERACTION", "How much social and cultural interaction do you have with")]
    levels = ["Very Low", "Low", "Medium", "High", "Very High"]
    for ax, (title, q) in zip(axs, panels):
        ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
        ax.add_patch(FancyBboxPatch((0.1, 0.1), 9.8, 3.0, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    facecolor="white", edgecolor="#333333", lw=0.8))
        ax.text(0.35, 2.75, title, fontsize=8, fontweight="bold", va="center")
        ax.text(0.35, 2.2, q, fontsize=9, va="center")
        ax.text(0.35, 1.75, "[colleague name removed for publication] ?", fontsize=9, va="center", style="italic")
        for k, lev in enumerate(levels):
            x0 = 0.9 + k * 1.75
            ax.add_patch(FancyBboxPatch((x0, 0.55), 1.4, 0.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                                        facecolor="white", edgecolor="#111111", lw=0.8))
            ax.text(x0 + 0.7, 0.825, lev, fontsize=8, ha="center", va="center")
            ax.text(x0 + 0.7, 0.32, f"coded {k + 1}", fontsize=7, ha="center", va="center", color="#111111")
    fig.tight_layout(h_pad=0.6)
    save(fig, cfg, "fig00_questionnaire_anonymised")


def main():
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()
    cfg = load_config(args)
    jobs = {"questionnaire": fig_questionnaire, "networks": fig_networks, "FK": fig_FK, "DK": fig_DK,
            "algorithms": fig_algorithms, "qaoa": fig_qaoa, "lambda": fig_lambda, "pareto": fig_pareto,
            "combined": fig_combined}
    for k, f in jobs.items():
        if args.only and k not in args.only:
            continue
        try:
            f(cfg)
            print("figure", k, "done")
        except FileNotFoundError as e:
            print("figure", k, "skipped (missing input):", e)
    gj = Path(cfg["output_dir"], "circuits")
    for g in sorted(gj.glob("*_K*_p*_x/*_logical_gates.json")):
        if not args.only or "angles" in args.only:
            fig_angles(cfg, g, "fig_angles_" + g.parent.name)


if __name__ == "__main__":
    main()
