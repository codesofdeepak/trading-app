import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data.fetcher import fetch_stock
from analysis.indicators import add_indicators
from analysis.signals import generate_signals
from analysis.correlation import correlation_matrix
from analysis.portfolio import optimize_portfolio
from analysis.backtest import backtest_portfolio
from models.lstm_model import lstm_forecast

st.set_page_config("Stock Analytics Platform", layout="wide")
st.title("📈 Stock Analytics, Forecasting & Portfolio Platform")

stocks = {
    "Apple": "AAPL.US",
    "Microsoft": "MSFT.US",
    "Google": "GOOGL.US",
    "Amazon": "AMZN.US",
    "Tesla": "TSLA.US"
}

selected = st.multiselect("Select Stocks", stocks.keys(), default=["Apple", "Microsoft"])
page = st.radio("Select Page", [
    "📊 Analysis & Signals",
    "📊 Correlation",
    "📈 Portfolio Optimization",
    "💼 Portfolio Backtesting",
    "🤖 LSTM Forecast"
])

if not selected:
    st.stop()

dfs = {}
for name in selected:
    df = fetch_stock(stocks[name])
    df = add_indicators(df)
    df = generate_signals(df)
    dfs[name] = df

# ---------------- ANALYSIS ----------------
if page == "📊 Analysis & Signals":
    for name, df in dfs.items():
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close"))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA20"))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="MA50"))

        buys = df[df["Signal"] == 1]
        sells = df[df["Signal"] == -1]

        fig.add_trace(go.Scatter(
            x=buys["Date"], y=buys["Close"],
            mode="markers", marker=dict(color="green", size=7), name="Buy"
        ))
        fig.add_trace(go.Scatter(
            x=sells["Date"], y=sells["Close"],
            mode="markers", marker=dict(color="red", size=7), name="Sell"
        ))

        st.subheader(name)
        st.plotly_chart(fig, use_container_width=True)

# ---------------- CORRELATION ----------------
elif page == "📊 Correlation":
    corr = correlation_matrix(dfs)
    fig = px.imshow(corr, text_auto=True, title="Correlation Heatmap")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- PORTFOLIO OPT ----------------
elif page == "📈 Portfolio Optimization":
    returns = pd.DataFrame({n: df["Return"] for n, df in dfs.items()}).dropna()
    ret, vol, sharpe, weights = optimize_portfolio(returns)

    st.metric("Expected Return", f"{ret:.2%}")
    st.metric("Volatility", f"{vol:.2%}")
    st.metric("Sharpe Ratio", f"{sharpe:.2f}")

    st.dataframe(pd.DataFrame({
        "Stock": returns.columns,
        "Weight": weights
    }))

# ---------------- BACKTEST ----------------
elif page == "💼 Portfolio Backtesting":
    returns = pd.DataFrame({n: df["Return"] for n, df in dfs.items()}).dropna()
    _, _, _, weights = optimize_portfolio(returns)
    equity = backtest_portfolio(returns, weights)

    fig = px.line(equity, title="Portfolio Equity Curve")
    st.plotly_chart(fig, use_container_width=True)

# ---------------- LSTM ----------------
else:
    stock = selected[0]
    df = dfs[stock]
    prediction = lstm_forecast(df["Close"])
    st.success(f"📈 Next Closing Price Prediction for {stock}: {prediction:.2f}")
