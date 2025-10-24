import os
import json
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import yfinance as yf
from scipy.optimize import minimize
from typing import Optional, List, Dict, Any
import time
import hashlib

# ----------------------------
# Кэш для yfinance (1 час)
# ----------------------------
_DATA_CACHE = {}
_CACHE_TTL = 3600  # seconds

def fetch_stock_data_cached(ticker: str) -> pd.DataFrame:
    now = time.time()
    cache_key = ticker
    if cache_key in _DATA_CACHE:
        data, timestamp = _DATA_CACHE[cache_key]
        if now - timestamp < _CACHE_TTL:
            return data.copy()
    try:
        data = yf.download(ticker, period="2y", progress=False)
        _DATA_CACHE[cache_key] = (data.copy(), now)
        return data
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to fetch stock data")

# ----------------------------
# Вспомогательные функции (из Streamlit-кода)
# ----------------------------

def wilson_confidence_interval(count, nobs, alpha=0.05):
    if nobs == 0:
        return 0.0, 0.0
    if count == 0:
        return 0.0, 1.0 - (alpha / 2) ** (1 / nobs)
    if count == nobs:
        return (alpha / 2) ** (1 / nobs), 1.0
    z = 1.96
    p = count / nobs
    denominator = 1 + z**2 / nobs
    centre_adjusted_probability = p + z**2 / (2 * nobs)
    adjusted_standard_deviation = np.sqrt((p * (1 - p) + z**2 / (4 * nobs)) / nobs)
    lower = (centre_adjusted_probability - z * adjusted_standard_deviation) / denominator
    upper = (centre_adjusted_probability + z * adjusted_standard_deviation) / denominator
    return np.clip(lower, 0.0, 1.0), np.clip(upper, 0.0, 1.0)

def compute_rsi(prices, window=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))

def calibrate_heston(log_returns, window=60):
    data = log_returns[-window:] if len(log_returns) >= window else log_returns
    if len(data) < 20:
        return np.array([2.0, 0.04, 0.3, -0.5, 0.04])
    data = data[np.isfinite(data)]
    if len(data) < 20:
        return np.array([2.0, 0.04, 0.3, -0.5, 0.04])
    daily_var = np.var(data)
    hist_var = np.clip(daily_var * 252, 1e-4, 1.0)
    vol_ann = np.std(data) * np.sqrt(252)
    x0 = np.array([3.0, hist_var, 0.4, -0.6, vol_ann**2])

    def loss(params):
        kappa, theta, xi, rho, v0 = params
        if not (0.1 <= kappa <= 20 and 1e-4 <= theta <= 1.0 and 0.01 <= xi <= 2.0 and -0.99 <= rho <= -0.01 and 1e-4 <= v0 <= 1.0):
            return 1e6
        try:
            var_loss = (theta - hist_var)**2
            kurt_model = 3 * xi**2 / (kappa * theta + 1e-8)
            kurt_hist = ((np.mean((data - np.mean(data))**4) / (daily_var**2)) - 3) if daily_var > 1e-8 else 0.0
            kurt_loss = (kurt_model - max(kurt_hist, 0))**2
            return var_loss + kurt_loss
        except:
            return 1e6

    try:
        res = minimize(loss, x0, method='L-BFGS-B',
                       bounds=[(0.1, 20), (1e-4, 1.0), (0.01, 2.0), (-0.99, -0.01), (1e-4, 1.0)],
                       options={'maxiter': 200})
        if res.success and np.all(np.isfinite(res.x)):
            return res.x
    except:
        pass
    return x0

def simulate_heston_paths(S0, kappa, theta, xi, rho, v0, T, n_paths=2000, n_steps=None, seed=42):
    if n_steps is None:
        n_steps = max(int(T * 252 * 5), 20)
    dt = T / n_steps
    np.random.seed(seed)
    if n_steps == 0:
        return np.full((n_paths, 1), S0)
    S = np.full((n_paths, n_steps + 1), S0, dtype=np.float64)
    v = np.full(n_paths, v0, dtype=np.float64)
    for t in range(1, n_steps + 1):
        Z1 = np.random.randn(n_paths)
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.randn(n_paths)
        v_plus = np.maximum(v, 0.0)
        drift = -0.5 * v_plus * dt
        diffusion = np.sqrt(v_plus * dt) * Z1
        S[:, t] = S[:, t-1] * np.exp(drift + diffusion)
        v = np.maximum(v0, v + kappa * (theta - v_plus) * dt + xi * np.sqrt(v_plus * dt) * Z2)
    return np.maximum(S, 1e-8)

def simulate_gbm_paths(S0, vol, T, n_paths=2000, n_steps=None, seed=42):
    if n_steps is None:
        n_steps = max(int(T * 252 * 5), 20)
    dt = T / n_steps
    np.random.seed(seed)
    if n_steps == 0:
        return np.full((n_paths, 1), S0)
    Z = np.random.randn(n_paths, n_steps)
    drift = -0.5 * vol**2 * dt
    diffusion = vol * np.sqrt(dt) * Z
    logS = np.log(S0) + np.cumsum(drift + diffusion, axis=1)
    S = np.exp(np.hstack([np.full((n_paths, 1), S0), logS]))
    return np.maximum(S, 1e-8)

def run_simple_backtest(full_data: pd.DataFrame, ticker: str, model_choice: str, forecast_days: int, window_size: int = 60):
    data_period = full_data.tail(180).copy()
    if len(data_period) < forecast_days + 10:
        return None
    train_data = data_period.iloc[:-forecast_days]
    test_data = data_period.iloc[-forecast_days:]
    start_price = float(train_data['Close'].iloc[-1])
    end_price_actual = float(test_data['Close'].iloc[-1])

    def _simulate(data, days):
        close = data['Close'].dropna()
        log_prices = np.log(close.values)
        log_returns = np.diff(log_prices)
        log_returns = log_returns[np.isfinite(log_returns)]
        recent = log_returns[-window_size:] if len(log_returns) >= window_size else log_returns
        sigma = float(np.std(recent) * np.sqrt(252)) if len(recent) >= 20 else 0.2
        current = float(close.iloc[-1])
        T = days / 252.0
        if model_choice == "Heston":
            params = calibrate_heston(recent)
            paths = simulate_heston_paths(current, *params, T, n_paths=1000)
        else:
            paths = simulate_gbm_paths(current, sigma, T, n_paths=1000)
        return np.median(paths[:, -1])

    pred = _simulate(train_data, forecast_days)
    gbm_pred = _simulate(train_data, forecast_days) if model_choice != "GBM (Baseline)" else pred
    if model_choice == "GBM (Baseline)":
        gbm_pred = pred

    mape = abs(pred - end_price_actual) / end_price_actual * 100
    gbm_mape = abs(gbm_pred - end_price_actual) / end_price_actual * 100

    return {
        "start_price": start_price,
        "actual_price": end_price_actual,
        "predicted_median": float(pred),
        "gbm_predicted_median": float(gbm_pred),
        "mape_model": float(mape),
        "mape_gbm": float(gbm_mape)
    }

# ----------------------------
# FastAPI App
# ----------------------------

app = FastAPI(title="Stochastic Stock Forecaster API")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/forecast")
async def forecast(request: Request):
    try:
        body = await request.json()
        ticker = body.get("ticker", "").strip().upper()
        days = body.get("days", 5)
        model = body.get("model", "Heston")
        target_price = body.get("target_price")
        window_size = body.get("window_size", 60)

        if not ticker:
            raise HTTPException(status_code=400, detail="Ticker is required")
        if not (1 <= days <= 30):
            raise HTTPException(status_code=400, detail="Days must be between 1 and 30")
        if model not in ["Heston", "SABR", "GBM (Baseline)", "Double Exp Jump-Diffusion", "Regime-Switching Heston"]:
            model = "Heston"
        if not (30 <= window_size <= 180):
            window_size = 60

        data = fetch_stock_data_cached(ticker)
        if data.empty or len(data) < 60:
            raise HTTPException(status_code=400, detail="Not enough historical data")

        close_prices = data['Close'].dropna()
        current_price = float(close_prices.iloc[-1])
        log_prices = np.log(close_prices.values)
        log_returns = np.diff(log_prices)
        log_returns = log_returns[np.isfinite(log_returns)]
        recent_returns = log_returns[-window_size:] if len(log_returns) >= window_size else log_returns
        sigma_hist = float(np.std(recent_returns) * np.sqrt(252)) if len(recent_returns) >= 20 else 0.2

        T = days / 252.0
        n_paths = 2000

        # Simulate
        if model == "Heston":
            params = calibrate_heston(recent_returns)
            all_paths = simulate_heston_paths(current_price, *params, T, n_paths=n_paths)
        else:
            all_paths = simulate_gbm_paths(current_price, sigma_hist, T, n_paths=n_paths)

        future_prices = all_paths[:, -1]
        future_prices = future_prices[np.isfinite(future_prices) & (future_prices > 0)]
        if len(future_prices) == 0:
            raise HTTPException(status_code=500, detail="Simulation produced no valid prices")

        # Probabilities
        p0 = current_price
        def prob_range(lo, hi):
            cnt = np.sum((future_prices > lo) & (future_prices <= hi))
            n = len(future_prices)
            prob = cnt / n if n > 0 else 0.0
            ci = wilson_confidence_interval(cnt, n)
            return {"prob": prob, "ci": ci}

        probs = {
            "up_0_5": prob_range(p0, p0 * 1.05),
            "up_5_10": prob_range(p0 * 1.05, p0 * 1.10),
            "down_0_5": prob_range(p0 * 0.95, p0),
            "down_5_10": prob_range(p0 * 0.90, p0 * 0.95),
            "extreme": {
                "prob": float(np.mean((future_prices > p0 * 1.10) | (future_prices < p0 * 0.90))),
                "ci": wilson_confidence_interval(
                    int(np.sum((future_prices > p0 * 1.10) | (future_prices < p0 * 0.90))),
                    len(future_prices)
                )
            }
        }

        # Target price
        target_result = None
        if target_price is not None and target_price > 0:
            cnt = np.sum(future_prices >= target_price)
            n = len(future_prices)
            prob = cnt / n if n > 0 else 0.0
            ci = wilson_confidence_interval(cnt, n)
            target_result = {"target_price": target_price, "prob": prob, "ci": ci}

        # Backtest
        backtest = run_simple_backtest(data, ticker, model, days, window_size)

        # Representative paths (first in each bin)
        def find_path(lo, hi):
            mask = (future_prices > lo) & (future_prices <= hi)
            idx = np.where(mask)[0][0] if np.any(mask) else np.argmin(np.abs(future_prices - (lo + hi) / 2))
            return all_paths[idx].tolist()

        paths = {
            "up_5_10": find_path(p0 * 1.05, p0 * 1.10),
            "up_0_5": find_path(p0, p0 * 1.05),
            "down_0_5": find_path(p0 * 0.95, p0),
            "down_5_10": find_path(p0 * 0.90, p0 * 0.95)
        }

        return JSONResponse({
            "success": True,
            "ticker": ticker,
            "current_price": current_price,
            "forecast_days": days,
            "model": model,
            "window_size": window_size,
            "future_prices": future_prices.tolist(),
            "probabilities": probs,
            "target_result": target_result,
            "backtest": backtest,
            "scenario_paths": paths,
            "expected_return_pct": float((np.median(future_prices) / current_price - 1) * 100)
        })

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.get("/plot")
async def plot_data():
    # This endpoint is not strictly needed if frontend uses /forecast data directly
    # But kept for extensibility
    return JSONResponse({"message": "Use /forecast to get plot data"})
