# Time Series Research Lab

A compact Python research toolkit for return analysis, rolling volatility, AR(1) estimation and walk-forward forecasting.

## Features
- Convert positive price series to simple/log returns
- Rolling volatility estimator
- OLS AR(1) model with one-step forecasts
- Expanding-window walk-forward evaluation
- Naive zero-return benchmark
- Tests for calculations and forecast alignment

## Run
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python example.py
```

## Research cautions
Forecasts are statistical estimates, not trading recommendations. The AR(1) model is deliberately simple and may be inappropriate for many financial series. Use chronological splits, compare against baselines, and avoid tuning on the test period. The toolkit does not automatically adjust for corporate actions, missing trading days, structural breaks or data snooping.
