"""Synthetic AR(1) series: fit and evaluate one-step forecasts."""

import numpy as np
from timeseries import fit_ar1, walk_forward_ar1, forecast_errors, rolling_volatility


def main():
    rng = np.random.default_rng(42)
    x = np.zeros(600)
    for t in range(1, len(x)):
        x[t] = 0.15 + 0.65 * x[t-1] + rng.normal(0, 1)

    model = fit_ar1(x[:400])
    predictions = walk_forward_ar1(x, min_train=400)
    mask = np.isfinite(predictions)
    print("Fitted training model:", model)
    print("Walk-forward errors:", forecast_errors(x[mask], predictions[mask]))
    vol = rolling_volatility(np.diff(x), window=20)
    print("Last rolling volatility estimate:", vol[-1])


if __name__ == "__main__":
    main()
