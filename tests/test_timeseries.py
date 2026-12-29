import unittest
import numpy as np
from timeseries import (price_returns, rolling_volatility, fit_ar1,
                        forecast_ar1, walk_forward_ar1, forecast_errors)


class TimeSeriesTests(unittest.TestCase):
    def test_returns(self):
        np.testing.assert_allclose(price_returns([100, 110, 121]), [.1, .1])
        np.testing.assert_allclose(price_returns([100, np.e*100], "log"), [1])

    def test_rolling_volatility_alignment(self):
        result = rolling_volatility([1, 2, 3, 4], window=3)
        self.assertTrue(np.isnan(result[:2]).all())
        self.assertTrue(np.isfinite(result[2:]).all())

    def test_ar1_fit(self):
        x = np.array([1, 2, 3, 4, 5], dtype=float)
        model = fit_ar1(x)
        self.assertAlmostEqual(model["phi"], 1.0)

    def test_forecast(self):
        model = {"intercept": 1.0, "phi": .5}
        np.testing.assert_allclose(forecast_ar1([2], model, 2), [2, 2])

    def test_walk_forward_no_early_predictions(self):
        x = np.arange(20, dtype=float)
        pred = walk_forward_ar1(x, min_train=10)
        self.assertTrue(np.isnan(pred[:10]).all())
        self.assertTrue(np.isfinite(pred[10:]).all())

    def test_errors(self):
        result = forecast_errors([1, 2], [2, 2])
        self.assertAlmostEqual(result["mae"], .5)


if __name__ == "__main__":
    unittest.main()
