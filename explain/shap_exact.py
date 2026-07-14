"""
Exact Shapley-value attribution for a linear (logistic regression) model.

For a linear model, the SHAP value of feature i at point x, relative to the
baseline (feature means), has a closed form:

    phi_i = coefficient_i * (x_i - mean_i)

These phi_i values sum exactly to (model's logit at x) - (model's logit at
the mean point) -- the same additivity property the SHAP paper defines for
any model, but here it's exact rather than approximated by sampling
coalitions (as KernelSHAP would need to do for a non-linear model). This is
the payoff of choosing logistic regression for a compliance-audit demo: the
explanation is provably correct, not just plausible.

Production note: for a non-linear model (XGBoost, a neural net) this file's
`exact_shap` is replaced by the real `shap` package's KernelExplainer or
TreeExplainer, which approximate the same additive decomposition via
sampling. The interface (`explain(applicant) -> list[Contribution]`) is
designed to stay the same either way.
"""
from __future__ import annotations
from dataclasses import dataclass

from model import TrainedModel, FEATURES, FEATURE_LABELS


@dataclass
class Contribution:
    feature: str
    label: str
    value: float
    contribution: float  # signed effect on the logit, in this feature's units


def exact_shap(trained: TrainedModel, applicant: dict) -> list[Contribution]:
    contributions = []
    for f in FEATURES:
        coef = trained.coefficients[f]
        mean = trained.feature_means[f]
        x = applicant[f]
        phi = coef * (x - mean)
        contributions.append(Contribution(
            feature=f, label=FEATURE_LABELS[f], value=x, contribution=phi
        ))
    contributions.sort(key=lambda c: abs(c.contribution), reverse=True)
    return contributions


def baseline_logit(trained: TrainedModel) -> float:
    """The model's logit at the mean applicant -- the reference point every
    SHAP contribution above is measured against."""
    import numpy as np
    coefs = np.array([trained.coefficients[f] for f in FEATURES])
    means = np.array([trained.feature_means[f] for f in FEATURES])
    return float(trained.model.intercept_[0] + coefs @ means)
