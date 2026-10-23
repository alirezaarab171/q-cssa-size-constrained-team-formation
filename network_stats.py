"""Network-aware inference for comparing the two rating layers.

Ratings on the ties of one network are not independent observations: every rater contributes 19 ratings
(rater style) and every colleague receives 19 ratings (popularity). A tie-level Wilcoxon test treats the
380 differences as independent and overstates the evidence. This module provides the procedures used in
the paper instead:

1. Rater-cluster sign-flip permutation test (exact). The unit of resampling is the rater. Under H0
   (no systematic layer difference) the sign of each rater's mean difference d_i = mean_j (W^soc_ij - W^sci_ij)
   is exchangeable. All 2^20 sign patterns are enumerated, so the p-value is exact (no Monte Carlo error).
2. Vertex (node) bootstrap for confidence intervals (Snijders & Borgatti 1999): nodes are resampled with
   replacement and the induced sub-network is analysed; this keeps the dependence of ties that share a
   rater OR a target. Percentile intervals, recorded seed.
3. QAP (quadratic assignment procedure) permutation test for the cross-layer tie correlation
   (Krackhardt 1988): rows and columns of one layer are permuted jointly, which preserves the
   within-layer network structure and breaks only the alignment of the two layers.
The naive tie-level Wilcoxon test is still computed, but only for comparison with the previous version.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def offdiag(W):
    n = W.shape[0]
    return W[~np.eye(n, dtype=bool)]


def rater_mean_differences(Ws, Wo):
    D = (Wo - Ws).astype(float)
    n = D.shape[0]
    np.fill_diagonal(D, np.nan)
    return np.nanmean(D, axis=1)          # one value per rater (19 ratings each)


def signflip_exact(d, chunk=1 << 16):
    """Exact two-sided sign-flip test of mean(d) = 0 over all 2^n sign patterns."""
    d = np.asarray(d, float)
    n = d.size
    t_obs = abs(d.mean())
    total = 1 << n
    ge = 0
    bits = np.arange(n, dtype=np.int64)
    for start in range(0, total, chunk):
        idx = np.arange(start, min(total, start + chunk), dtype=np.int64)
        S = 1 - 2 * ((idx[:, None] >> bits) & 1)            # +-1 matrix
        t = np.abs(S @ d) / n
        ge += int((t >= t_obs - 1e-12).sum())
    return {"statistic_mean_rater_difference": float(d.mean()), "n_patterns": total,
            "p_value_two_sided_exact": ge / total, "n_raters_positive": int((d > 0).sum()),
            "n_raters_negative": int((d < 0).sum()), "n_raters_zero": int((d == 0).sum())}


def _tie_stats(Ws, Wo):
    a, b = offdiag(Ws), offdiag(Wo)
    return {"mean_diff": float((b - a).mean()),
            "spearman": float(stats.spearmanr(a, b)[0]),
            "pearson": float(np.corrcoef(a, b)[0, 1]),
            "share_soc_gt_sci": float((b > a).mean())}


def vertex_bootstrap(Ws, Wo, B, rng, conf=0.95):
    n = Ws.shape[0]
    obs = _tie_stats(Ws, Wo)
    draws = {k: [] for k in obs}
    for _ in range(B):
        idx = rng.integers(0, n, n)
        same = idx[:, None] == idx[None, :]          # duplicated node -> not a real tie
        As, Ao = Ws[np.ix_(idx, idx)], Wo[np.ix_(idx, idx)]
        m = ~same
        a, b = As[m], Ao[m]
        if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
            continue
        draws["mean_diff"].append((b - a).mean())
        draws["spearman"].append(stats.spearmanr(a, b)[0])
        draws["pearson"].append(np.corrcoef(a, b)[0, 1])
        draws["share_soc_gt_sci"].append((b > a).mean())
    lo, hi = (1 - conf) / 2, 1 - (1 - conf) / 2
    out = {}
    for k, v in draws.items():
        v = np.asarray(v, float)
        out[k] = {"estimate": obs[k], "ci_low": float(np.quantile(v, lo)), "ci_high": float(np.quantile(v, hi)),
                  "bootstrap_sd": float(v.std(ddof=1)), "replicates_used": int(v.size)}
    return out


def qap_test(Ws, Wo, P, rng, method="spearman"):
    a = offdiag(Ws)
    f = (lambda x, y: stats.spearmanr(x, y)[0]) if method == "spearman" else (lambda x, y: np.corrcoef(x, y)[0, 1])
    r_obs = f(a, offdiag(Wo))
    n = Ws.shape[0]
    ge = 0
    for _ in range(P):
        perm = rng.permutation(n)
        r = f(a, offdiag(Wo[np.ix_(perm, perm)]))
        ge += abs(r) >= abs(r_obs) - 1e-12
    return {"method": method, "r_observed": float(r_obs), "permutations": P,
            "p_value_two_sided": (ge + 1) / (P + 1)}


def naive_wilcoxon(Ws, Wo):
    a, b = offdiag(Ws), offdiag(Wo)
    w = stats.wilcoxon(b, a)
    return {"statistic": float(w.statistic), "p_value": float(w.pvalue),
            "note": "assumes 380 independent tie differences - NOT valid for network data; for comparison only"}


def layer_inference(Ws, Wo, cfg):
    st = cfg.get("statistics", {})
    seed = int(cfg["master_seed"])
    d = rater_mean_differences(Ws, Wo)
    res = {
        "unit_of_resampling": {"signflip": "rater (20 clusters of 19 ratings)",
                               "bootstrap": "node (vertex bootstrap of the induced sub-network)",
                               "qap": "node labels of the social layer (rows and columns jointly)"},
        "seeds": {"bootstrap": [seed, 11], "qap": [seed, 12]},
        "rater_mean_differences": d.tolist(),
        "signflip": signflip_exact(d),
        "vertex_bootstrap": vertex_bootstrap(Ws, Wo, int(st.get("bootstrap_replicates", 5000)),
                                             np.random.default_rng([seed, 11]), float(st.get("confidence", 0.95))),
        "qap_spearman": qap_test(Ws, Wo, int(st.get("qap_permutations", 5000)), np.random.default_rng([seed, 12]), "spearman"),
        "naive_wilcoxon_for_comparison": naive_wilcoxon(Ws, Wo),
    }
    return res
