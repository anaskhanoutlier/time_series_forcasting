

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats, signal
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# SECTION 1: GENERATE REALISTIC TIME SERIES DATA
# ─────────────────────────────────────────

def generate_time_series(n_years=8, seed=42):
    """
    Generate a realistic monthly time series with:
    - Long-term trend (linear growth)
    - Seasonal pattern (12-month cycle)
    - Cyclical component (business cycle ~48 months)
    - Random noise
    Simulates: Monthly retail sales in ₹ lakhs
    """
    np.random.seed(seed)
    n = n_years * 12          # total months
    t = np.arange(n)

    # Components
    trend     = 100 + 0.8 * t                              # upward linear trend
    seasonal  = 20 * np.sin(2 * np.pi * t / 12) + \
                10 * np.cos(2 * np.pi * t / 12)            # annual seasonality
    cyclical  = 15 * np.sin(2 * np.pi * t / 48)            # 4-year business cycle
    noise     = np.random.normal(0, 8, n)                   # random white noise

    sales = trend + seasonal + cyclical + noise
    sales = np.maximum(sales, 10)   # no negative sales

    # Date index
    dates = pd.date_range(start='2016-01', periods=n, freq='MS')

    df = pd.DataFrame({
        'date'     : dates,
        'sales'    : np.round(sales, 2),
        'trend'    : np.round(trend, 2),
        'seasonal' : np.round(seasonal, 2),
        'cyclical' : np.round(cyclical, 2),
        'noise'    : np.round(noise, 2),
    })
    df = df.set_index('date')
    return df


# ─────────────────────────────────────────
# SECTION 2: DESCRIPTIVE STATS & STATIONARITY
# ─────────────────────────────────────────

def descriptive_analysis(df):
    """Compute rolling statistics and test stationarity."""
    series = df['sales']

    print("\n━━━ DESCRIPTIVE STATISTICS ━━━")
    print(f"  Observations : {len(series)}")
    print(f"  Mean         : {series.mean():.2f}")
    print(f"  Std Dev      : {series.std():.2f}")
    print(f"  Min / Max    : {series.min():.2f} / {series.max():.2f}")
    print(f"  Skewness     : {series.skew():.4f}")
    print(f"  Kurtosis     : {series.kurtosis():.4f}")

    # Rolling statistics
    roll_mean = series.rolling(window=12).mean()
    roll_std  = series.rolling(window=12).std()

    # Augmented Dickey-Fuller Test (Stationarity)
    print("\n━━━ AUGMENTED DICKEY-FULLER TEST (Stationarity) ━━━")
    for label, s in [("Original", series),
                     ("1st Difference", series.diff().dropna())]:
        result = adfuller(s)
        print(f"\n  [{label}]")
        print(f"  ADF Statistic : {result[0]:.4f}")
        print(f"  p-value       : {result[1]:.4f}")
        print(f"  Critical (5%) : {result[4]['5%']:.4f}")
        if result[1] < 0.05:
            print(f"  → STATIONARY ✓ (Reject H₀ of unit root)")
        else:
            print(f"  → NON-STATIONARY (Fail to reject H₀)")

    return roll_mean, roll_std


# ─────────────────────────────────────────
# SECTION 3: MOVING AVERAGES & SMOOTHING
# ─────────────────────────────────────────

def moving_averages(series):
    """Simple Moving Average, Weighted MA, and Exponential Moving Average."""
    results = {}

    # Simple Moving Average (SMA)
    for window in [3, 6, 12]:
        results[f'SMA_{window}'] = series.rolling(window=window).mean()

    # Exponential Moving Average (EMA)
    for span in [3, 6, 12]:
        results[f'EMA_{span}'] = series.ewm(span=span, adjust=False).mean()

    # Weighted Moving Average (WMA) — weights: more recent = higher weight
    def wma(s, window):
        weights = np.arange(1, window + 1)
        return s.rolling(window).apply(
            lambda x: np.dot(x, weights) / weights.sum(), raw=True)

    results['WMA_6'] = wma(series, 6)

    return results


# ─────────────────────────────────────────
# SECTION 4: DECOMPOSITION
# ─────────────────────────────────────────

def decompose_series(series):
    """
    Seasonal decomposition using Statsmodels.
    Separates time series into: Trend + Seasonal + Residual
    """
    # Additive model: y = T + S + R
    decomp_add = seasonal_decompose(series, model='additive', period=12)

    # Multiplicative model: y = T * S * R
    decomp_mul = seasonal_decompose(series, model='multiplicative', period=12)

    return decomp_add, decomp_mul


# ─────────────────────────────────────────
# SECTION 5: ACF / PACF ANALYSIS
# ─────────────────────────────────────────

def acf_pacf_analysis(series):
    """
    Autocorrelation Function (ACF) and
    Partial Autocorrelation Function (PACF).
    Used to determine ARIMA(p,d,q) parameters.
    """
    diff_series = series.diff().dropna()

    acf_vals  = acf(diff_series, nlags=24, alpha=0.05)
    pacf_vals = pacf(diff_series, nlags=24, alpha=0.05)

    print("\n━━━ ACF / PACF ANALYSIS ━━━")
    print("  ACF values (lags 1-6):", np.round(acf_vals[0][1:7], 4))
    print("  PACF values (lags 1-6):", np.round(pacf_vals[0][1:7], 4))
    print("  → Suggested ARIMA order: check plots for p (PACF cutoff) and q (ACF cutoff)")

    return acf_vals, pacf_vals


# ─────────────────────────────────────────
# SECTION 6: ARIMA MODEL
# ─────────────────────────────────────────

def fit_arima(series, train_size=0.85):
    """
    Fit ARIMA(p,d,q) model.
    Uses ARIMA(1,1,1) — standard starting point.
    Evaluates on holdout test set.
    """
    n_train = int(len(series) * train_size)
    train = series.iloc[:n_train]
    test  = series.iloc[n_train:]

    print(f"\n━━━ ARIMA MODEL ━━━")
    print(f"  Train size : {len(train)} observations")
    print(f"  Test size  : {len(test)} observations")

    # ARIMA(1,1,1)
    model = ARIMA(train, order=(1, 1, 1))
    fitted = model.fit()

    print(f"\n  ARIMA(1,1,1) Summary:")
    print(f"  AIC = {fitted.aic:.2f}   BIC = {fitted.bic:.2f}")
    print(f"  Log-Likelihood = {fitted.llf:.2f}")

    # Forecast on test set
    forecast = fitted.forecast(steps=len(test))
    forecast_conf = fitted.get_forecast(steps=len(test)).conf_int()

    # Error metrics
    rmse = np.sqrt(np.mean((test.values - forecast.values) ** 2))
    mae  = np.mean(np.abs(test.values - forecast.values))
    mape = np.mean(np.abs((test.values - forecast.values) / test.values)) * 100

    print(f"\n  Test Set Metrics:")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  MAE  = {mae:.4f}")
    print(f"  MAPE = {mape:.2f}%")

    # Future forecast (next 12 months)
    future_model = ARIMA(series, order=(1, 1, 1)).fit()
    future_forecast = future_model.get_forecast(steps=12)
    future_mean     = future_forecast.predicted_mean
    future_ci       = future_forecast.conf_int()

    return train, test, forecast, forecast_conf, future_mean, future_ci, rmse, mape


# ─────────────────────────────────────────
# SECTION 7: EXPONENTIAL SMOOTHING (Holt-Winters)
# ─────────────────────────────────────────

def holt_winters_forecast(series, train_size=0.85):
    """
    Triple Exponential Smoothing (Holt-Winters) for
    series with trend + seasonality.
    Compares additive vs multiplicative seasonal model.
    """
    n_train = int(len(series) * train_size)
    train = series.iloc[:n_train]
    test  = series.iloc[n_train:]

    print("\n━━━ HOLT-WINTERS EXPONENTIAL SMOOTHING ━━━")
    results = {}

    for seasonal_type in ['additive', 'multiplicative']:
        hw = ExponentialSmoothing(train, trend='add',
                                   seasonal=seasonal_type,
                                   seasonal_periods=12).fit()
        forecast = hw.forecast(len(test))
        rmse = np.sqrt(np.mean((test.values - forecast.values)**2))
        mape = np.mean(np.abs((test.values - forecast.values)/test.values))*100
        print(f"  [{seasonal_type.capitalize()}] RMSE={rmse:.2f}, MAPE={mape:.2f}%")
        results[seasonal_type] = {'model': hw, 'forecast': forecast,
                                   'rmse': rmse, 'mape': mape}

    return results, train, test


# ─────────────────────────────────────────
# SECTION 8: VISUALIZATION
# ─────────────────────────────────────────

def visualize_all(df, roll_mean, roll_std, decomp,
                  ma_results, train, test, arima_forecast,
                  future_mean, future_ci, hw_results):

    series = df['sales']
    sns.set_style("whitegrid")

    # ── Figure 1: Overview & Decomposition ──
    fig1 = plt.figure(figsize=(16, 14))
    fig1.suptitle("Time Series Analysis — Monthly Retail Sales\n"
                  "BSc Mathematics + Statistics | Python · Statsmodels · Pandas · NumPy",
                  fontsize=13, fontweight='bold')
    gs1 = gridspec.GridSpec(3, 2, figure=fig1, hspace=0.5, wspace=0.35)

    # Raw series + rolling stats
    ax1 = fig1.add_subplot(gs1[0, :])
    ax1.plot(series.index, series, label='Monthly Sales', color='steelblue', linewidth=1.5, alpha=0.7)
    ax1.plot(roll_mean.index, roll_mean, label='12M Rolling Mean', color='red', linewidth=2)
    ax1.fill_between(roll_std.index,
                     roll_mean - 2*roll_std,
                     roll_mean + 2*roll_std,
                     alpha=0.15, color='red', label='±2 Std Dev Band')
    ax1.set_title("Raw Time Series with 12-Month Rolling Statistics", fontweight='bold')
    ax1.legend(fontsize=8)
    ax1.set_ylabel("Sales (₹ Lakhs)")
    ax1.grid(True, alpha=0.3)

    # Decomposition — Trend
    ax2 = fig1.add_subplot(gs1[1, 0])
    ax2.plot(decomp.trend.index, decomp.trend, color='darkblue', linewidth=2)
    ax2.set_title("Trend Component", fontweight='bold')
    ax2.set_ylabel("Trend")
    ax2.grid(True, alpha=0.3)

    # Decomposition — Seasonal
    ax3 = fig1.add_subplot(gs1[1, 1])
    ax3.plot(decomp.seasonal.index, decomp.seasonal, color='green', linewidth=1.5)
    ax3.set_title("Seasonal Component (Period=12)", fontweight='bold')
    ax3.set_ylabel("Seasonality")
    ax3.grid(True, alpha=0.3)

    # Decomposition — Residual
    ax4 = fig1.add_subplot(gs1[2, 0])
    ax4.bar(decomp.resid.index, decomp.resid,
            color=np.where(decomp.resid >= 0, 'steelblue', 'tomato'),
            width=20, alpha=0.7)
    ax4.axhline(0, color='black', linewidth=0.8)
    ax4.set_title("Residual Component", fontweight='bold')
    ax4.set_ylabel("Residual")

    # Moving Average Comparison
    ax5 = fig1.add_subplot(gs1[2, 1])
    ax5.plot(series.index, series, label='Raw', color='lightgray', linewidth=1, alpha=0.8)
    ax5.plot(ma_results['SMA_3'].index, ma_results['SMA_3'],
             label='SMA(3)', color='blue', linewidth=1.5)
    ax5.plot(ma_results['SMA_12'].index, ma_results['SMA_12'],
             label='SMA(12)', color='red', linewidth=2)
    ax5.plot(ma_results['EMA_6'].index, ma_results['EMA_6'],
             label='EMA(6)', color='green', linewidth=1.5, linestyle='--')
    ax5.set_title("Moving Averages Comparison", fontweight='bold')
    ax5.legend(fontsize=7)
    ax5.grid(True, alpha=0.3)

    plt.savefig("project11_ts_overview.png", dpi=150, bbox_inches='tight')
    plt.show()

    # ── Figure 2: Forecasting ──
    fig2, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig2.suptitle("Time Series Forecasting — ARIMA & Holt-Winters\n"
                  "Statistics + Data Science | Python · Statsmodels",
                  fontsize=12, fontweight='bold')

    # ARIMA Forecast
    ax = axes[0, 0]
    ax.plot(train.index, train, label='Training Data', color='steelblue', linewidth=1.5)
    ax.plot(test.index, test, label='Actual (Test)', color='black', linewidth=2)
    ax.plot(test.index, arima_forecast, label='ARIMA(1,1,1) Forecast',
            color='red', linewidth=2, linestyle='--')
    ax.set_title("ARIMA(1,1,1) — Test Set Forecast", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylabel("Sales (₹ Lakhs)")

    # Future Forecast (next 12 months)
    ax = axes[0, 1]
    ax.plot(series.index, series, label='Historical', color='steelblue', linewidth=1.5)
    ax.plot(future_mean.index, future_mean, label='12M Forecast',
            color='red', linewidth=2, linestyle='--')
    ax.fill_between(future_ci.index, future_ci.iloc[:, 0], future_ci.iloc[:, 1],
                    alpha=0.2, color='red', label='95% CI')
    ax.set_title("ARIMA — 12-Month Future Forecast", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Holt-Winters Comparison
    ax = axes[1, 0]
    ax.plot(train.index, train, label='Train', color='steelblue', linewidth=1.5)
    ax.plot(test.index, test, label='Actual', color='black', linewidth=2)
    for s_type, color in [('additive', 'green'), ('multiplicative', 'orange')]:
        rmse = hw_results[s_type]['rmse']
        ax.plot(test.index, hw_results[s_type]['forecast'],
                label=f'HW {s_type.capitalize()} (RMSE={rmse:.1f})',
                color=color, linewidth=2, linestyle='--')
    ax.set_title("Holt-Winters Exponential Smoothing", fontweight='bold')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Residual diagnostics
    ax = axes[1, 1]
    fitted_hw = hw_results['additive']['model']
    resid = series.iloc[:int(len(series)*0.85)] - fitted_hw.fittedvalues
    ax.plot(resid.index, resid, color='purple', linewidth=1, alpha=0.7)
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5)
    ax.fill_between(resid.index, resid, 0, alpha=0.2, color='purple')
    ax.set_title("Residuals — Holt-Winters Additive", fontweight='bold')
    ax.set_ylabel("Residual")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("project11_ts_forecast.png", dpi=150, bbox_inches='tight')
    plt.show()

    print("✅ Plots saved: project11_ts_overview.png, project11_ts_forecast.png")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def main():
    print("=" * 65)
    print("PROJECT 11: Time Series Analysis & Forecasting")
    print("BSc Mathematics + Statistics | IGNOU + AMU")
    print("Python · NumPy · Pandas · Statsmodels · Matplotlib")
    print("=" * 65)

    # Generate data
    df = generate_time_series(n_years=8)
    series = df['sales']
    print(f"\n  Time Series: {df.index[0].strftime('%b %Y')} → {df.index[-1].strftime('%b %Y')}")
    print(f"  Total Observations: {len(df)}")
    print(f"\n  First 6 rows:\n{df[['sales']].head(6)}")

    # Analysis
    roll_mean, roll_std = descriptive_analysis(df)
    decomp_add, decomp_mul = decompose_series(series)
    acf_pacf_analysis(series)
    ma_results = moving_averages(series)

    # Models
    train, test, arima_fcast, fcast_ci, future_mean, future_ci, rmse, mape = fit_arima(series)
    hw_results, _, _ = holt_winters_forecast(series)

    # Model comparison
    print("\n━━━ MODEL COMPARISON ━━━")
    print(f"  {'Model':<35} {'RMSE':>8} {'MAPE':>8}")
    print(f"  {'─'*53}")
    print(f"  {'ARIMA(1,1,1)':<35} {rmse:>8.2f} {mape:>7.2f}%")
    for stype in ['additive', 'multiplicative']:
        r = hw_results[stype]['rmse']
        m = hw_results[stype]['mape']
        print(f"  {f'Holt-Winters ({stype})':<35} {r:>8.2f} {m:>7.2f}%")

    # Visualize
    print("\n📊 Generating visualizations...")
    visualize_all(df, roll_mean, roll_std, decomp_add, ma_results,
                  train, test, arima_fcast, future_mean, future_ci, hw_results)


if __name__ == "__main__":
    main()
