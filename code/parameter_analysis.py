"""
Parameter-importance analysis for phenotype subgroups.

The script performs:
1. Kruskal-Wallis tests with epsilon-squared effect sizes.
2. Cross-validated multinomial logistic regression using balanced accuracy.
3. Permutation importance on the fitted full-data model.
4. A combined rank based on p value, effect size, and permutation importance.

Example
-------
python parameter_importance_analysis.py data.csv \
    --label subgroup \
    --params vup RyR XI TT IK1 IKr IKs Ito NCX INa INaK gLCC \
    --output results
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DEFAULT_PARAMETERS = [
    "vup", "RyR", "XI", "TT",
    "IK1", "IKr", "IKs", "Ito",
    "NCX", "INa", "INaK", "gLCC",
]

DEFAULT_GROUPS = [
    "Robust",
    "Alternan-prone",
    "DAD-prone",
    "Alternans/DAD-prone",
]


def epsilon_squared(h_statistic: float, n_groups: int, n_total: int) -> float:
    """Return the Kruskal-Wallis epsilon-squared effect size."""
    denominator = n_total - n_groups
    if denominator <= 0:
        return np.nan
    return max(0.0, (h_statistic - n_groups + 1) / denominator)


def kruskal_summary(
    data: pd.DataFrame,
    label: str,
    parameters: Sequence[str],
    groups: Sequence[str],
) -> pd.DataFrame:
    """Calculate Kruskal-Wallis statistics for each parameter."""
    rows = []

    for parameter in parameters:
        samples = [
            pd.to_numeric(
                data.loc[data[label] == group, parameter],
                errors="coerce",
            ).dropna().to_numpy()
            for group in groups
        ]
        samples = [values for values in samples if len(values) > 0]

        if len(samples) < 2:
            h_statistic = p_value = effect_size = np.nan
            n_total = sum(map(len, samples))
        else:
            n_total = sum(map(len, samples))
            try:
                h_statistic, p_value = kruskal(*samples)
            except ValueError:
                # scipy raises when all observations are identical.
                h_statistic, p_value = 0.0, 1.0
            effect_size = epsilon_squared(
                h_statistic,
                len(samples),
                n_total,
            )

        rows.append({
            "parameter": parameter,
            "n_total": n_total,
            "n_groups": len(samples),
            "H": h_statistic,
            "p_value": p_value,
            "epsilon_squared": effect_size,
        })

    return pd.DataFrame(rows)


def analyze_parameter_importance(
    data: pd.DataFrame,
    label: str = "subgroup",
    parameters: Sequence[str] = DEFAULT_PARAMETERS,
    groups: Sequence[str] | None = DEFAULT_GROUPS,
    n_splits: int = 5,
    permutation_repeats: int = 30,
    random_state: int = 42,
) -> dict[str, pd.DataFrame | float]:
    """
    Analyze parameter differences and predictive importance.

    Returns
    -------
    dict
        Contains ``kruskal``, ``cv_scores``, ``permutation_importance``,
        ``ranking``, ``cv_mean``, and ``cv_std``.
    """
    if label not in data.columns:
        raise ValueError(f"Missing label column: {label}")

    available_parameters = [p for p in parameters if p in data.columns]
    if not available_parameters:
        raise ValueError("None of the requested parameter columns were found.")

    data = data[data[label].notna()].copy()

    if groups is not None:
        available_groups = [
            group for group in groups
            if group in data[label].unique()
        ]
        if len(available_groups) >= 2:
            data = data[data[label].isin(available_groups)].copy()
            groups = available_groups
        else:
            groups = sorted(data[label].unique())
    else:
        groups = sorted(data[label].unique())

    if len(groups) < 2:
        raise ValueError("At least two phenotype groups are required.")

    class_counts = data[label].value_counts()
    effective_splits = min(n_splits, int(class_counts.min()))
    if effective_splits < 2:
        raise ValueError(
            "Each phenotype group must contain at least two observations."
        )

    kruskal_df = kruskal_summary(
        data,
        label,
        available_parameters,
        groups,
    )

    x = data[available_parameters].apply(pd.to_numeric, errors="coerce")
    y = data[label]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="lbfgs",
            max_iter=5000,
            class_weight="balanced",
            random_state=random_state,
        )),
    ])

    scoring = make_scorer(balanced_accuracy_score)
    cv = StratifiedKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=random_state,
    )

    scores = cross_val_score(
        model,
        x,
        y,
        cv=cv,
        scoring=scoring,
    )

    model.fit(x, y)
    perm = permutation_importance(
        model,
        x,
        y,
        scoring=scoring,
        n_repeats=permutation_repeats,
        random_state=random_state,
    )

    permutation_df = pd.DataFrame({
        "parameter": available_parameters,
        "permutation_importance_mean": perm.importances_mean,
        "permutation_importance_std": perm.importances_std,
    })

    ranking = kruskal_df.merge(
        permutation_df,
        on="parameter",
        how="inner",
    )
    ranking["neg_log10_p"] = -np.log10(
        ranking["p_value"].clip(lower=1e-300)
    )
    ranking["rank_p"] = ranking["neg_log10_p"].rank(
        ascending=False,
        method="average",
    )
    ranking["rank_effect_size"] = ranking["epsilon_squared"].rank(
        ascending=False,
        method="average",
    )
    ranking["rank_permutation"] = ranking[
        "permutation_importance_mean"
    ].rank(
        ascending=False,
        method="average",
    )
    ranking["mean_rank"] = ranking[
        ["rank_p", "rank_effect_size", "rank_permutation"]
    ].mean(axis=1)
    ranking = ranking.sort_values(
        ["mean_rank", "permutation_importance_mean", "epsilon_squared"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    ranking.insert(0, "final_order", np.arange(1, len(ranking) + 1))

    return {
        "kruskal": kruskal_df.sort_values(
            ["p_value", "epsilon_squared"],
            ascending=[True, False],
        ),
        "cv_scores": pd.DataFrame({
            "fold": np.arange(1, len(scores) + 1),
            "balanced_accuracy": scores,
        }),
        "permutation_importance": permutation_df.sort_values(
            "permutation_importance_mean",
            ascending=False,
        ),
        "ranking": ranking,
        "cv_mean": float(np.mean(scores)),
        "cv_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze parameter importance across phenotype subgroups."
    )
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--label", default="subgroup")
    parser.add_argument(
        "--params",
        nargs="+",
        default=DEFAULT_PARAMETERS,
        help="Parameter columns to analyze.",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=DEFAULT_GROUPS,
        help="Groups to include, in preferred order.",
    )
    parser.add_argument("--output", type=Path, default=Path("importance_results"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = pd.read_csv(args.input_csv)
    results = analyze_parameter_importance(
        data=data,
        label=args.label,
        parameters=args.params,
        groups=args.groups,
        n_splits=args.folds,
        permutation_repeats=args.repeats,
        random_state=args.seed,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    results["kruskal"].to_csv(
        args.output / "kruskal_epsilon_squared.csv",
        index=False,
    )
    results["cv_scores"].to_csv(
        args.output / "cv_balanced_accuracy.csv",
        index=False,
    )
    results["permutation_importance"].to_csv(
        args.output / "permutation_importance.csv",
        index=False,
    )
    results["ranking"].to_csv(
        args.output / "parameter_ranking.csv",
        index=False,
    )

    print(f"Balanced accuracy: {results['cv_mean']:.4f} ± {results['cv_std']:.4f}")
    print(f"Results saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
