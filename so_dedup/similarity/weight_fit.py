"""Estimate one convex fusion weight from judged development pairs."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit_lexical_weight(pairs, labels):
    """Return the lexical weight in raw [0, 1] score units and fit metadata.

    Pass development pairs with columns (lexical, semantic) and aligned binary
    labels. Fit a nonnegative logistic slope per standardized feature and an
    unpenalized intercept, then convert the slopes back to raw score units.
    """
    pairs = np.asarray(pairs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or labels.shape != (len(pairs),):
        raise ValueError("Expected an (N, 2) score matrix and N binary labels.")
    if not np.isfinite(pairs).all() or np.any((pairs < -1e-6) | (pairs > 1 + 1e-6)):
        raise ValueError("Lexical and semantic scores must be finite and in [0, 1].")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Weight fitting requires both positive and negative development labels.")

    centered = pairs - pairs.mean(axis=0)
    scale = centered.std(axis=0)
    scale = np.where(scale > np.finfo(np.float64).eps, scale, 1.0)
    design = centered / scale
    regularization = 0.1

    def objective(parameters):
        intercept, slopes = parameters[0], parameters[1:]
        logit = intercept + design @ slopes
        residual = expit(logit) - labels
        loss = np.mean(np.logaddexp(0, logit) - labels * logit)
        loss += 0.5 * regularization * (slopes @ slopes)
        gradient = np.r_[residual.mean(), design.T @ residual / len(labels) + regularization * slopes]
        return loss, gradient

    prevalence = labels.mean()
    initial = [np.log(prevalence / (1 - prevalence)), 0.0, 0.0]
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(None, None), (0, None), (0, None)])
    if not fit.success:
        raise RuntimeError(f"Fusion weight fitting failed: {fit.message}")

    slopes = fit.x[1:] / scale
    total = slopes.sum()
    weight = float(slopes[0] / total) if total > 0 else 1.0
    return weight, {
        "method": "standardized_nonnegative_logistic",
        "status": "fitted" if total > 0 else "no_signal",
        "development_pairs": len(labels),
        "development_positives": int(labels.sum()),
        "regularization": regularization,
        "feature_scales": scale.tolist(),
        "raw_slopes": slopes.tolist(),
        "lexical_weight": weight,
    }


def fit_feature_weights(values, labels, anchor, regularization=0.1):
    """Fit convex similarity weights with an L2 penalty towards the original blend."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    anchor = np.asarray(anchor, dtype=np.float64)
    if (values.ndim != 2 or labels.shape != (len(values),) or anchor.shape != (values.shape[1],)
            or not np.all(np.isfinite(values)) or not np.array_equal(np.unique(labels), [0, 1])
            or not np.all(np.isfinite(anchor)) or (anchor < 0).any() or not np.isclose(anchor.sum(), 1)
            or not np.isfinite(regularization) or regularization <= 0):
        raise ValueError("Expected finite pair features, binary labels and a convex anchor.")
    anchor = anchor / anchor.sum()
    centered = values - values.mean(axis=0)
    spread = (centered @ anchor).std()
    design = centered / max(float(spread), 1e-12)

    def objective(parameters):
        intercept, weights = parameters[0], parameters[1:]
        logits = intercept + design @ weights
        difference = weights - anchor
        residual = expit(logits) - labels
        loss = np.mean(np.logaddexp(0, logits) - labels * logits) + regularization * (difference @ difference)
        gradient = np.r_[residual.mean(), design.T @ residual / len(labels) + 2 * regularization * difference]
        return loss, gradient

    constraint = {"type": "eq", "fun": lambda parameters: parameters[1:].sum() - 1,
                  "jac": lambda parameters: np.r_[0.0, np.ones_like(anchor)]}
    fit = minimize(objective, np.r_[0.0, anchor], method="SLSQP", jac=True, constraints=constraint,
                   bounds=[(None, None), *[(0, 1)] * len(anchor)])
    if not fit.success:
        raise RuntimeError(f"Feature weight fitting failed: {fit.message}")
    weights = np.clip(fit.x[1:], 0, 1)
    weights /= weights.sum()
    return weights, {"pairs": len(labels), "positives": int(labels.sum()),
                     "anchor": anchor.tolist(), "regularization": regularization}
