"""Type-matched comparisons of Zipf and four contextual predictors."""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import objectives, evaluation_rows


def compare(frame, predictors, outcomes, metadata, *, seed, destination):
    metrics, pairwise, objective_rows, lengths = [], [], [], []
    for outcome in outcomes:
        eligible = frame.dropna(subset=[outcome]).copy()
        if len(eligible) < 5:
            continue
        for lm, columns in predictors.items():
            x = eligible.assign(mu=eligible[columns[0]], m=eligible[columns[1]])
            fitted, audit = objectives(x, r=1.)
            if "zipf_full" in fitted:
                fitted["A_zipf"] = fitted.zipf_full
                audit = {k.replace("A_", "A_within_sample_", 1) if k.startswith("A_") else k: v for k, v in audit.items()}
                audit["A_global_code_mean_under_test_p_bits"] = fitted.p_w @ fitted.A_zipf
            condition = dict(metadata, lm_id=lm, vocabulary=outcome)
            scores, _, pairs, _ = evaluation_rows(
                fitted, outcome, condition, {"seed": seed, "bootstrap_replicates": 199},
            )
            metrics.extend(scores)
            pairwise.extend(pairs)
            objective_rows.append(dict(condition, **audit))
            lengths.append(fitted.assign(**condition))
    if not metrics:
        raise ValueError("No comparable evaluation outcomes")
    metrics = pd.DataFrame(metrics)
    metrics["legacy_root_wmse"] = np.sqrt(metrics.wmse)
    objective_table = pd.DataFrame(objective_rows)
    np.testing.assert_allclose(objective_table[["E_throughput", "I_throughput"]], 1., atol=1e-12)
    if not (objective_table.E_objective <= objective_table.E_best_feasible_benchmark + 1e-9).all():
        raise ValueError("UID objective exceeded its feasible benchmark")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(destination / "metrics.csv", index=False)
    pd.DataFrame(pairwise).to_csv(destination / "pairwise.csv", index=False)
    objective_table.to_csv(destination / "objectives.csv", index=False)
    pd.concat(lengths, ignore_index=True).to_parquet(destination / "word_predictors.parquet", index=False)
    return metrics
