"""Length objectives, paired inference, and sensitivity analyses."""

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import pearsonr, rankdata, spearmanr, t


PREDICTORS = {
    "zipf": "A_zipf", "piantadosi": "B_piantadosi", "pimentel": "C_pimentel",
    "rms": "rms_s", "uid": "E_uid",
}
PRIMARY_OUTCOMES = ("letters", "phonemes", "duration_sum_ms")
SECONDARY_OUTCOMES = ("actual_duration_ms", "duration_trimmed_sum_ms")


def word_variance(p, mu, variance, lengths):
    conditional_rate = mu / lengths
    return p @ (variance / lengths**2 + (conditional_rate - p @ conditional_rate)**2)


def solve_uid(p, mu, m, r):
    """Solve the convex inverse-length KKT equations without a dense matrix."""
    budget = (p @ mu) / r
    variance = np.maximum(0, m - mu**2)
    if not np.any(variance > 0):
        return mu / r, 0.0, "deterministic_exact"

    increment_max = np.cbrt(1 / m)
    curvature = p @ (variance / m)

    def increment(center):
        # With the positive multiplier set to one, solve m*d*(a+d)^2=1.
        a = mu * center / m
        lower = np.zeros_like(m)
        denominator = m * a**2
        upper = np.divide(1, denominator, out=increment_max.copy(), where=denominator > 1 / increment_max)
        for _ in range(42):
            d = (lower + upper) / 2
            low = m * d * (a + d)**2 < 1
            lower = np.where(low, d, lower)
            upper = np.where(low, upper, d)
        return (lower + upper) / 2

    def residual(center):
        return p @ (mu * increment(center)) - center * curvature

    upper = 1.0
    while residual(upper) > 0:
        upper *= 2
    center = brentq(residual, 0, upper, xtol=1e-12, rtol=1e-12)
    inverse = mu * center / m + increment(center)
    original = 1 / inverse
    lengths = original * budget / (p @ original)
    kkt = abs(residual(center)) / max(p @ (mu * increment(center)), center * curvature)
    if kkt > 1e-7 or not np.isclose(p @ lengths, budget, rtol=1e-12, atol=0):
        raise ValueError(f"UID KKT or budget check failed: {kkt=}")
    return lengths, kkt, "converged_kkt"


def objectives(frame, r):
    out = frame.copy()
    p = out.n_w.to_numpy(dtype=float)
    p /= p.sum()
    mu, m = out.mu.to_numpy(), out.m.to_numpy()
    if not np.all(mu > 0) or np.any(m < mu**2 - 1e-9) or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid surprisal moments or type probabilities.")
    variance = np.maximum(0, m - mu**2)
    h, total_rms = p @ mu, p @ np.sqrt(m)
    q = out.train_count.to_numpy(dtype=float) + 1
    q /= q.sum()
    out["p_w"], out["q_train"], out["variance"] = p, q, variance
    out["A_zipf"] = -np.log2(q)
    out["B_piantadosi"] = mu / r
    out["C_pimentel"] = m / (r * mu)
    out["D_independent_R_times_Rbar"] = m / mu
    out["E_uid"], kkt, status = solve_uid(p, mu, m, r)
    out["F_piantadosi_symbol"] = mu / r
    out["rms_s"] = np.sqrt(m)
    out["G_pimentel_symbol"] = total_rms / (r * h) * out.rms_s
    out["H_independent_R_symbol_times_Rbar"] = total_rms / h * out.rms_s
    out["I_uid_symbol"] = h / (r * total_rms) * out.rms_s

    def symbol_cost(lengths):
        budget = p @ lengths
        return (p @ (variance / lengths + lengths * (mu / lengths - r)**2)) / budget

    e, i = out.E_uid.to_numpy(), out.I_uid_symbol.to_numpy()
    feasible = [out[col].to_numpy() for col in ["B_piantadosi", "C_pimentel", "I_uid_symbol"]]
    if np.any(out.A_zipf > 0):
        feasible.append(out.A_zipf.to_numpy())
    value = word_variance(p, mu, variance, e)
    benchmark = min(word_variance(p, mu, variance, length * h / (r * (p @ length))) for length in feasible)
    for col in ["G_pimentel_symbol", "H_independent_R_symbol_times_Rbar", "I_uid_symbol"]:
        if not np.allclose(out[col] / out[col].iloc[0], out.rms_s / out.rms_s.iloc[0]):
            raise ValueError("Symbol-weighted scale equivalence failed.")
    if value > benchmark + 1e-9 or not np.allclose([h / (p @ e), h / (p @ i)], r):
        raise ValueError("UID throughput or feasible benchmark check failed.")
    a = dict(
        n_types=len(out), n_tokens=int(out.n_w.sum()), H_bits=h, T_bits=total_rms, reference_rate=r,
        A_expected_code_length_under_q_bits=q @ out.A_zipf,
        A_expected_code_length_under_p_bits=p @ out.A_zipf, A_kraft=np.exp2(-out.A_zipf).sum(),
        B_objective=p @ (mu / out.B_piantadosi - r)**2,
        C_objective=p @ (variance / out.C_pimentel**2 + (mu / out.C_pimentel - r)**2),
        D_objective_coefficient_on_Rbar_squared=p @ (
            m / out.D_independent_R_times_Rbar**2 - 2 * mu / out.D_independent_R_times_Rbar
        ),
        E_objective=value, E_best_feasible_benchmark=benchmark, E_throughput=h / (p @ e),
        E_solver_status=status, E_kkt_relative_error=kkt,
        F_objective=(p @ (out.F_piantadosi_symbol * (mu / out.F_piantadosi_symbol - r)**2)) / (p @ out.F_piantadosi_symbol),
        G_objective=symbol_cost(out.G_pimentel_symbol.to_numpy()),
        H_objective_coefficient_on_Rbar_squared=(
            (p @ (m / out.H_independent_R_symbol_times_Rbar)) - 2 * h
        ) / (p @ out.H_independent_R_symbol_times_Rbar),
        I_objective=(p @ (variance / i + i * (mu / i - r)**2)) / (p @ i),
        I_throughput=h / (p @ i),
    )
    return out, a


def moments(scored):
    return scored.assign(squared=lambda table: table.s_bits**2).groupby("word").agg(
        n_w=("s_bits", "size"), mu=("s_bits", "mean"), m=("squared", "mean"),
        q05=("s_bits", lambda values: values.quantile(.05)),
        q50=("s_bits", "median"), q95=("s_bits", lambda values: values.quantile(.95)),
        max_bits=("s_bits", "max"), surprisal_over_20=("s_bits", lambda values: (values > 20).sum()),
    )


def weighted_correlation(x, y, weights):
    weights = weights / weights.sum(axis=-1, keepdims=True)
    dx = x - np.sum(weights * x, axis=-1, keepdims=True)
    dy = y - np.sum(weights * y, axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(weights * dx**2, axis=-1) * np.sum(weights * dy**2, axis=-1))
    numerator = np.sum(weights * dx * dy, axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def alpha(x, y, w):
    numerator, denominator = np.sum(w * x * y, axis=-1), np.sum(w * x**2, axis=-1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def weighted_mse(x, y, w, coefficient):
    return np.sum(w * (y - np.expand_dims(coefficient, -1) * x)**2, axis=-1) / np.sum(w, axis=-1)


def calibration_sets(x, y, rng):
    # Sort by frequency, then block within coarse outcome bins to preserve both marginals.
    groups = np.array_split(np.argsort(x, kind="stable"), min(5, max(1, len(x) // 8)))
    calibration, evaluation = [], []
    for group in groups:
        ordered = group[np.argsort(y[group], kind="stable")]
        for block in np.array_split(ordered, max(1, len(ordered) // 5)):
            rng.shuffle(block)
            boundary = min(len(block) - 1, max(1, round(0.6 * len(block))))
            calibration.extend(block[:boundary])
            evaluation.extend(block[boundary:])
    return np.array(calibration), np.array(evaluation)


def partial_association(x, y, z, rank):
    if rank:
        x, y, z = map(rankdata, (x, y, z))
    design = np.column_stack([np.ones(len(z)), z])
    if np.ptp(z) == 0:
        return np.nan, np.nan
    dx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    dy = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if np.linalg.norm(dx) < 1e-10 or np.linalg.norm(dy) < 1e-10:
        return np.nan, np.nan
    effect = np.clip(dx @ dy / (np.linalg.norm(dx) * np.linalg.norm(dy)), -1, 1)
    pvalue = 0.0 if abs(effect) == 1 else 2 * t.sf(abs(effect) * np.sqrt((len(x) - 3) / (1 - effect**2)), len(x) - 3)
    return effect, pvalue


def interval(values):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)


def evaluation_rows(frame, outcome, ids, config, bootstrap=True):
    if len(frame) < 5:
        return [], [], [], []
    rng = np.random.default_rng(config["seed"])
    y, w = frame[outcome].to_numpy(), frame.n_w.to_numpy(dtype=float)
    cal, evaluation = calibration_sets(frame.train_count.to_numpy(), y, rng)
    n_rep = config["bootstrap_replicates"] if bootstrap else 0
    draw = rng.integers(len(y), size=(n_rep, len(y)))
    cal_draw = cal[rng.integers(len(cal), size=(n_rep, len(cal)))]
    eval_draw = evaluation[rng.integers(len(evaluation), size=(n_rep, len(evaluation)))]
    y_draw, w_draw = y[draw], w[draw]
    ranks_y = rankdata(y_draw, axis=1)
    rows, partial, bootstrap_values = [], [], {}
    scope = dict(ids, outcome=outcome, n_types=len(frame), n_tokens=int(w.sum()))
    assignment = [
        dict(scope, word=frame.word.iloc[i], type_partition=label)
        for label, indices in (("calibration", cal), ("evaluation", evaluation)) for i in indices
    ]
    for name, field in PREDICTORS.items():
        x = frame[field].to_numpy()
        xa = alpha(x, y, w)
        sa, sp = spearmanr(x, y) if np.ptp(x) and np.ptp(y) else (np.nan, np.nan)
        pa, pp = pearsonr(x, y) if np.ptp(x) and np.ptp(y) else (np.nan, np.nan)
        trained = alpha(x[cal], y[cal], w[cal])
        boot_s = weighted_correlation(rankdata(x[draw], axis=1), ranks_y, np.ones_like(w_draw)) if n_rep else np.array([])
        boot_p = weighted_correlation(x[draw], y_draw, np.ones_like(w_draw)) if n_rep else np.array([])
        boot_m = weighted_mse(x[draw], y_draw, w_draw, alpha(x[draw], y_draw, w_draw))
        boot_test = weighted_mse(x[eval_draw], y[eval_draw], w[eval_draw],
                                 alpha(x[cal_draw], y[cal_draw], w[cal_draw]))
        mse = weighted_mse(x, y, w, xa)
        bootstrap_values[name] = (boot_s, boot_m, sa, mse)
        bounds = {}
        for key, values in [("spearman", boot_s), ("pearson", boot_p), ("wmse", boot_m), ("heldout_wmse", boot_test)]:
            bounds.update(zip((key + "_lo", key + "_hi"), interval(values)))
        rows.append(dict(
            scope, predictor=name, spearman=sa, spearman_p=sp, pearson=pa, pearson_p=pp, wmse=mse,
            weighted_pearson=weighted_correlation(x, y, w), alpha=xa,
            unweighted_mse=np.mean((y - xa * x)**2), weight_sum=(w / w.sum()).sum(),
            alpha_heldout=trained, heldout_wmse=weighted_mse(x[evaluation], y[evaluation], w[evaluation], trained),
            n_calibration=len(cal), n_evaluation=len(evaluation), n_evaluation_tokens=int(w[evaluation].sum()),
            in_sample_fit="all_matched_test_types", heldout_fit="disjoint_calibration_types",
            uncertainty="paired_type_bootstrap_fixed_predictors" if n_rep else "none", n_bootstrap=n_rep, **bounds,
        ))
        if name != "zipf":
            for method in ("spearman", "pearson"):
                effect, pvalue = partial_association(x, y, frame.A_zipf.to_numpy(), method == "spearman")
                partial.append(dict(scope, predictor=name, method=method, control="training_unigram_surprisal",
                                    correlation=effect, p_value=pvalue))
    pairs = []
    for first, second in itertools.combinations(PREDICTORS, 2):
        a_s, a_m, estimate_s, estimate_m = bootstrap_values[first]
        b_s, b_m, estimate_sb, estimate_mb = bootstrap_values[second]
        s_low, s_high = interval(a_s - b_s)
        m_low, m_high = interval(a_m - b_m)
        pairs.append(dict(scope, first=first, second=second, spearman_delta=estimate_s-estimate_sb,
                          spearman_lo=s_low, spearman_hi=s_high, wmse_delta=estimate_m-estimate_mb,
                          wmse_lo=m_low, wmse_hi=m_high, n_bootstrap=n_rep))
    return rows, partial, pairs, assignment


def reliability(scored, thresholds, seed):
    full = scored.groupby("word").size()
    speakers = np.random.default_rng(seed).permutation(sorted(scored.speaker.unique()))
    first = scored.speaker.isin(speakers[:len(speakers) // 2])
    halves = []
    for subset in (scored[first], scored[~first]):
        grouped = subset.assign(squared=subset.s_bits**2).groupby("word").agg(
            count=("s_bits", "size"), mu=("s_bits", "mean"), m=("squared", "mean"),
        )
        halves.append(grouped.assign(ratio=grouped.m / grouped.mu))
    merged = halves[0].join(halves[1], how="inner", lsuffix="_a", rsuffix="_b")
    rows = []
    for threshold in thresholds:
        subset = merged.loc[(full.reindex(merged.index) >= threshold) & (merged.count_a >= 2) & (merged.count_b >= 2)]
        for metric in ("mu", "m", "ratio"):
            a, b = subset[f"{metric}_a"], subset[f"{metric}_b"]
            rows.append(dict(
                min_test_count=threshold, min_per_half=2, moment=metric, n_types=len(subset),
                n_tokens=int((subset.count_a + subset.count_b).sum()),
                eligible_full_count=int((full >= threshold).sum()),
                speakers_a=" ".join(speakers[:len(speakers) // 2]),
                speakers_b=" ".join(speakers[len(speakers) // 2:]),
                spearman=spearmanr(a, b).statistic if len(a) >= 3 and a.nunique() > 1 and b.nunique() > 1 else np.nan,
                pearson=pearsonr(a, b).statistic if len(a) >= 3 and a.nunique() > 1 and b.nunique() > 1 else np.nan,
            ))
    return rows


def adjust_bh(values):
    out = np.full(len(values), np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    order = finite[np.argsort(np.asarray(values)[finite])]
    count = len(order)
    if count:
        adjusted = np.asarray(values)[order] * count / np.arange(1, count + 1)
        out[order] = np.minimum(1, np.minimum.accumulate(adjusted[::-1])[::-1])
    return out


def speaker_bootstrap(scored, primary, config):
    """Resample test speakers, then re-estimate moments, UID and metrics."""
    main = primary["word_predictors"]
    threshold = config["min_test_counts"][0]
    main = main.query("filter == 'alphabet' and min_test_count == @threshold and type_cap != 'top10000'")
    rows, draws = [], []
    for lm, types in main.groupby("lm_id"):
        types = types.drop_duplicates("word").set_index("word")
        lm_scores = scored.loc[scored.lm_id.eq(lm), ["speaker", "word", "s_bits"]].copy()
        speakers = sorted(lm_scores.speaker.unique())
        lm_scores["s2"] = lm_scores.s_bits**2
        totals = lm_scores.groupby(["speaker", "word"]).agg(n=("s_bits", "size"), s=("s_bits", "sum"), s2=("s2", "sum"))
        arrays = {
            name: totals[name].unstack(fill_value=0).reindex(index=speakers, columns=types.index, fill_value=0).to_numpy()
            for name in ("n", "s", "s2")
        }
        rng = np.random.default_rng(config["seed"])
        n_boot = config["bootstrap_replicates"]
        weights = rng.multinomial(len(speakers), np.full(len(speakers), 1 / len(speakers)), size=n_boot)
        conditions = {outcome: [] for outcome in PRIMARY_OUTCOMES}
        counts = weights @ arrays["n"]
        sums, squares = weights @ arrays["s"], weights @ arrays["s2"]
        for number, (n, s, s2) in enumerate(zip(counts, sums, squares, strict=True)):
            observed = n > 0
            if observed.sum() < 5:
                continue
            group = types.loc[observed].assign(n_w=n[observed], mu=s[observed] / n[observed], m=s2[observed] / n[observed])
            estimate, _ = objectives(group, config["reference_rate"])
            draws.append(dict(lm_id=lm, replicate=number, n_types=len(estimate), n_tokens=int(estimate.n_w.sum()),
                              **dict(zip(speakers, weights[number]))))
            for outcome in PRIMARY_OUTCOMES:
                y, w = estimate[outcome].to_numpy(), estimate.n_w.to_numpy(dtype=float)
                x = estimate[list(PREDICTORS.values())].to_numpy().T
                rho = weighted_correlation(rankdata(x, axis=1), rankdata(y), np.ones_like(w))
                error = weighted_mse(x, y, w, alpha(x, y, w))
                conditions[outcome].append((rho, error))
        for outcome, estimates in conditions.items():
            if not estimates:
                continue
            distributions = np.asarray(estimates)
            for i, j in itertools.combinations(range(len(PREDICTORS)), 2):
                s_low, s_high = interval(distributions[:, 0, i] - distributions[:, 0, j])
                m_low, m_high = interval(distributions[:, 1, i] - distributions[:, 1, j])
                rows.append(dict(lm_id=lm, outcome=outcome, split_index=0, min_test_count=threshold,
                                 n_full_types=len(types), n_full_tokens=int(types.n_w.sum()), n_speakers=len(speakers),
                                 first=list(PREDICTORS)[i], second=list(PREDICTORS)[j],
                                 n_bootstrap=len(estimates), spearman_lo=s_low, spearman_hi=s_high,
                                 wmse_lo=m_low, wmse_hi=m_high))
    return pd.DataFrame(rows), pd.DataFrame(draws)


def analyze(scored, lexical, lengths, config, split_index):
    train = lexical.loc[lexical["split"].eq("train")].groupby("word").size().rename("train_count")
    results = {name: [] for name in ("metrics", "partial_correlations", "pairwise", "reliability", "objectives", "type_partitions")}
    predictors, eligibility = [], []
    for lm, scored_lm in scored.groupby("lm_id"):
        broad = moments(scored_lm).join(train).fillna({"train_count": 0}).reset_index().merge(lengths, on="word", validate="1:1")
        broad["train_count"] = broad.train_count.astype(int)
        broad.sort_values(["train_count", "word"], ascending=[False, True], inplace=True)
        all_words, audit = objectives(broad, config["reference_rate"])
        ids = dict(split_index=split_index, lm_id=lm)
        results["objectives"].append(dict(ids, vocabulary="broad_all_scored", **audit))
        predictors.append(all_words.assign(**ids, vocabulary="broad_all_scored"))
        broad_uid = all_words.set_index("word").E_uid
        for row in reliability(scored_lm, config["min_test_counts"], config["seed"]):
            results["reliability"].append(dict(ids, **row))
        filters = {
            "alphabet": broad.word.str.fullmatch("[a-z]+"),
            "no_punctuation": ~broad.word.str.contains(r"[^\w]", regex=True),
            "all_lexical": pd.Series(True, index=broad.index),
        }
        for kind, accepted in filters.items():
            for threshold in config["min_test_counts"]:
                lexical_set = broad.loc[accepted & (broad.n_w >= threshold)]
                matched = lexical_set.dropna(subset=list(PRIMARY_OUTCOMES))
                eligibility.append(dict(
                    ids, filter=kind, min_test_count=threshold, lexical_types=len(lexical_set),
                    lexical_tokens=int(lexical_set.n_w.sum()), matched_types=len(matched),
                    matched_tokens=int(matched.n_w.sum()), dictionary_covered=int(lexical_set.phonemes.notna().sum()),
                ))
                cap = config["type_caps"][0]
                caps = [(f"top{cap}" if len(matched) > cap else "all_available", matched.head(cap))]
                if len(matched) > cap:
                    caps.append(("all_available", matched))
                caps.extend((f"top{n}", matched.head(n)) for n in config["type_caps"][1:] if len(matched) > n)
                for cap_label, selected in caps:
                    if len(selected) < 5:
                        continue
                    vocab = f"{kind}_min{threshold}_{cap_label}"
                    table, audit = objectives(selected, config["reference_rate"])
                    metadata = dict(ids, vocabulary=vocab, filter=kind, min_test_count=threshold, type_cap=cap_label)
                    results["objectives"].append(dict(metadata, **audit))
                    predictors.append(table.assign(**metadata))
                    variants = [("matched", table, PRIMARY_OUTCOMES + SECONDARY_OUTCOMES)]
                    if kind == "alphabet" and threshold == config["min_test_counts"][0] and cap_label == caps[0][0]:
                        variants.append(("broad_uid", table.assign(E_uid=table.word.map(broad_uid)), PRIMARY_OUTCOMES))
                    for scope, candidate, outcomes in variants:
                        for outcome in outcomes:
                            clean = candidate.dropna(subset=[outcome])
                            evaluated = evaluation_rows(clean, outcome, dict(metadata, uid_scope=scope), config)
                            for name, rows in zip(("metrics", "partial_correlations", "pairwise", "type_partitions"), evaluated):
                                # Membership needs only one copy per outcome for the two UID scopes.
                                if name != "type_partitions" or scope == "matched":
                                    results[name].extend(rows)
    tables = {key: pd.DataFrame(rows) for key, rows in results.items()}
    tables["word_predictors"] = pd.concat(predictors, ignore_index=True)
    tables["coverage"] = pd.DataFrame(eligibility)
    return tables
