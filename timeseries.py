"""Basic time-series transformations and AR(1) estimation."""

import numpy as np


def price_returns(prices, kind="simple"):
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 1 or len(prices) < 2 or not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("prices must be finite, positive 1D data with at least 2 points")
    if kind == "simple":
        return prices[1:] / prices[:-1] - 1.0
    if kind == "log":
        return np.diff(np.log(prices))
    raise ValueError("kind must be 'simple' or 'log'")


def rolling_volatility(returns, window=20, annualisation=252):
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or window < 2 or window > len(r) or annualisation <= 0:
        raise ValueError("invalid returns, window or annualisation")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must be finite")
    out = np.full(len(r), np.nan)
    for i in range(window - 1, len(r)):
        out[i] = np.std(r[i-window+1:i+1], ddof=1) * np.sqrt(annualisation)
    return out


def fit_ar1(values):
    """Fit x[t] = intercept + phi*x[t-1] + error using OLS."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) < 3 or not np.all(np.isfinite(x)):
        raise ValueError("values must be finite 1D data with at least 3 points")
    design = np.column_stack([np.ones(len(x)-1), x[:-1]])
    intercept, phi = np.linalg.lstsq(design, x[1:], rcond=None)[0]
    residuals = x[1:] - design @ np.array([intercept, phi])
    return {"intercept": float(intercept), "phi": float(phi),
            "residual_std": float(np.std(residuals, ddof=2)) if len(residuals) > 2 else 0.0}


def forecast_ar1(values, model, steps=1):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)) or steps < 1:
        raise ValueError("values must be finite 1D data and steps positive")
    out = []
    current = float(x[-1])
    for _ in range(steps):
        current = model["intercept"] + model["phi"] * current
        out.append(current)
    return np.asarray(out)


def walk_forward_ar1(values, min_train=50):
    """One-step expanding-window predictions; prediction at t uses data < t."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or min_train < 3 or len(x) <= min_train or not np.all(np.isfinite(x)):
        raise ValueError("need finite 1D data longer than min_train >= 3")
    predictions = np.full(len(x), np.nan)
    for t in range(min_train, len(x)):
        model = fit_ar1(x[:t])
        predictions[t] = model["intercept"] + model["phi"] * x[t-1]
    return predictions


def forecast_errors(actual, predicted):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    mask = np.isfinite(actual) & np.isfinite(predicted)
    if actual.shape != predicted.shape or not np.any(mask):
        raise ValueError("actual and predicted must match and contain finite pairs")
    errors = actual[mask] - predicted[mask]
    return {"mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors**2)))}
