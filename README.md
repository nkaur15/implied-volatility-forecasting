# Implied Volatility Forecasting — S&P 500 (VIX)

Forecasting next-day implied volatility of the S&P 500, measured by the **VIX index** using traditional time-series models (ARIMA, GJR-GARCH), and ML models (an LSTM neural network, and **Timestral-209M**, a pretrained time-series foundation model from Mistral AI). Forecasts are compared on accuracy (RMSE, MAE, MAPE, Diebold-Mariano tests) and on economic value through a backtested volatility-timing strategy.

Everything is done in one notebook: [`implied_volatility_forecasting_sp500.ipynb`](implied_volatility_forecasting_sp500.ipynb).

## Project outline

1. **Data:** daily VIX and S&P 500 (1990 – Dec 2026) from Yahoo Finance; SPY and 13-week T-bill yields (^IRX) for the backtest.
2. **Exploratory analysis:** volatility clustering (ACF of squared returns, ARCH-LM test), persistence (ACF/PACF, ADF and KPSS stationarity tests), the leverage effect, the volatility risk premium (VIX vs realized volatility), and mean-reversion half-life.
3. **Models:**
   - Naive benchmark (tomorrow's VIX = today's VIX) (our baseline)
   - ARIMA(1,0,5) on log VIX, selected by AIC and validation performance
   - GJR-GARCH(1,1,1) with Student's t errors on S&P 500 returns
   - LSTM (5-seed average), with 11 features and a VIX-only version
   - Timestral-209M, zero-shot (no training on our data)
4. **Evaluation:** walk-forward one-step-ahead forecasts.
   - Train 1990–2016, validate 2017–2020, test 2021–Dec 2026 (1,488 days).
   - Models are refit on 1990–2020 before the single test run.
5. **Backtest:** hold SPY with weight = 19.7 / forecast VIX (capped at 100%), with the rest in T-bills; 0.02% trading cost; plus a one-day-delay robustness check and directional accuracy.

## Key results (test period 2021 – Dec 2026)

| Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| Naive (tomorrow = today) | 1.866 | 1.149 | 5.52 |
| ARIMA(1,0,5) | 1.825 | 1.124 | 5.41 |
| **LSTM (11 features)** | **1.815** | **1.104** | 5.30 |
| LSTM (VIX only) | 1.833 | 1.125 | 5.41 |
| Timestral-209M (zero-shot) | 1.839 | 1.108 | **5.29** |

- **All models beat the naive forecast by a small but statistically significant margin.** Diebold-Mariano tests use Newey-West standard errors; Timestral's gain was significant on absolute errors only.
- **The extra features drive the LSTM's edge.**
  - The 11-feature LSTM significantly beat the VIX-only LSTM.
  - The VIX-only LSTM was no better than ARIMA.
- **Timestral, with no training on VIX, was statistically tied with the best trained model.**
- **GJR-GARCH performed poorly as a VIX forecaster.** It models the volatility of S&P 500 returns, not VIX itself, so it misses the volatility risk premium.
- **Better forecasts did not add economic value.**
  - The volatility-timing strategy lowered volatility (14.1% vs 16.9%) and drawdown (−22.3% vs −24.5%).
  - But it trailed buy & hold on a risk-adjusted basis: Sharpe 0.56 vs 0.65.
  - Every model produced nearly identical results to the naive forecast.
- **Directional accuracy:** only the 11-feature LSTM clearly beat the "always predict down" baseline (59.4% vs 55.6%).

## Limitations

- A single underlying asset (S&P 500) and a single test period (2021–2026, mostly a bull market).
- One-day forecast horizon only; daily VIX changes are mostly noise.
- Models were fit once and not refit during the test period.
- One simple trading strategy with simplified transaction costs.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook implied_volatility_forecasting_sp500.ipynb
```

Then run all cells.

- **First run:** downloads the market data from Yahoo Finance into `data/`, and the Timestral model weights (about 840 MB) from Hugging Face.
- **Run time:** about 35 minutes for a full run on a CPU.
- **Results may differ slightly from the saved outputs.**
  - The notebook downloads data up to the current date, while the saved outputs use data through **2026-12-04**.
  - To match them closely, set `END_DATE` in the settings cell to `"2026-12-04"`.
  - Small differences can remain, because Yahoo Finance revises adjusted prices over time and LSTM training can vary slightly across machines.

## Data sources

All market data comes from Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance): `^VIX`, `^GSPC`, `SPY` and `^IRX`. The data files are not included in this repository; the notebook downloads them automatically.

## Further Work

To add more assets to the model to further improve the current model and the backtesting results.

*This project is for educational purposes only and is not investment advice.*
