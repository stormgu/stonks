"""Streamlit app: LSTM price forecast plus a Gemini company assessment.

Run locally:  streamlit run app.py
On Streamlit Community Cloud, add GOOGLE_API_KEY under App settings > Secrets.
"""
import os
import re
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Stock outlook", page_icon="📈", layout="wide")

CURRENCY_SYMBOLS = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£", "JPY": "¥"}


def money(value: float, currency: str) -> str:
    prefix = CURRENCY_SYMBOLS.get(currency, f"{currency} " if currency else "")
    return f"{prefix}{value:,.2f}"


def resolve_api_key(typed: str) -> str:
    """Sidebar input wins, then Streamlit secrets, then the environment."""
    if typed:
        return typed.strip()
    try:
        return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        return os.getenv("GOOGLE_API_KEY", "")


# ------------------------------------------------------------------
# Data and Gemini (cached so repeat runs don't hit the APIs again)
# ------------------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def load_prices(ticker: str):
    tk = yf.Ticker(ticker)
    df = tk.history(period="3y", auto_adjust=True)
    if df.empty:
        raise ValueError(
            f"No price data found for '{ticker}'. Use a Yahoo Finance symbol, "
            "such as AAPL or RELIANCE.NS."
        )
    prices = df[["Close"]].copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    try:
        currency = tk.history_metadata.get("currency", "")
    except Exception:
        currency = ""
    return prices, currency


@st.cache_data(ttl=3600, show_spinner=False)
def gemini_assessment(ticker: str, model_name: str, use_search: bool, _api_key: str) -> dict:
    from google import genai
    from google.genai import types

    prompt = f"""You are a professional equity research analyst.
Analyze the company with stock ticker {ticker}.

Provide a concise assessment covering:
1. Current business health and competitive position
2. Recent news / catalysts (last 1-2 months)
3. Key risks
4. Overall sentiment (bullish / neutral / bearish)

At the very end, give a single numerical score between -1.0 (very bearish)
and +1.0 (very bullish) on its own line like this:
SCORE: 0.35"""

    client = genai.Client(api_key=_api_key)

    def call(search: bool):
        config = (
            types.GenerateContentConfig(tools=[types.Tool(google_search=types.GoogleSearch())])
            if search
            else None
        )
        return client.models.generate_content(model=model_name, contents=prompt, config=config)

    grounded = use_search
    try:
        response = call(use_search)
    except Exception:
        if not use_search:
            raise
        grounded = False  # search grounding unavailable for this key or model
        response = call(False)

    text = (response.text or "").strip()
    matches = re.findall(r"SCORE:\s*\**\s*([+-]?\d*\.?\d+)", text, flags=re.I)
    score = max(-1.0, min(1.0, float(matches[-1]))) if matches else 0.0
    return {"text": text, "score": score, "grounded": grounded}


# ------------------------------------------------------------------
# Pipeline: prices -> Gemini -> LSTM -> forecast
# ------------------------------------------------------------------
def run_pipeline(ticker, lookback, horizon, epochs, model_name, use_search, api_key):
    st.write(f"Downloading 3 years of prices for {ticker}…")
    prices, currency = load_prices(ticker)
    if len(prices) < lookback + horizon + 120:
        raise ValueError(
            f"Only {len(prices)} trading days of data for {ticker}. "
            "Pick a longer-listed stock or a shorter look-back window."
        )

    gemini = {"text": "", "score": 0.0, "grounded": False, "error": None}
    if api_key:
        st.write("Asking Gemini for a company assessment…")
        try:
            gemini.update(gemini_assessment(ticker, model_name, use_search, api_key))
        except Exception as exc:
            gemini["error"] = f"Gemini request failed: {exc}"
    else:
        gemini["error"] = "No Google AI API key found, so the Gemini step was skipped."

    st.write("Training the LSTM…")
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import Callback, EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.utils import set_random_seed

    set_random_seed(42)
    data = prices.copy()
    data["GeminiScore"] = gemini["score"]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(lookback, len(scaled) - horizon + 1):
        X.append(scaled[i - lookback : i])
        y.append(scaled[i + horizon - 1, 0])
    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.85)
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    model = Sequential(
        [
            Input(shape=(X.shape[1], X.shape[2])),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")

    bar = st.progress(0.0, text="Starting training…")

    class Progress(Callback):
        def on_epoch_end(self, epoch, logs=None):
            bar.progress((epoch + 1) / epochs, text=f"Training: epoch {epoch + 1} of {epochs}")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=32,
        callbacks=[EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True), Progress()],
        verbose=0,
    )
    bar.empty()

    lo, hi = scaler.data_min_[0], scaler.data_max_[0]

    def to_price(s):
        return np.asarray(s) * (hi - lo) + lo

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    test_pred = to_price(model.predict(X_test, verbose=0).ravel())
    test_true = to_price(y_test)
    naive = to_price(X_test[:, -1, 0])  # "price stays where it is today"
    next_price = float(to_price(model.predict(scaled[-lookback:][None, ...], verbose=0)[0][0]))
    dates = data.index[lookback + split + horizon - 1 : lookback + len(X) + horizon - 1]
    K.clear_session()

    return {
        "ticker": ticker,
        "currency": currency,
        "horizon": horizon,
        "current": float(prices["Close"].iloc[-1]),
        "predicted": next_price,
        "prices": prices["Close"],
        "test": pd.DataFrame({"Actual": test_true, "LSTM": test_pred, "No-change baseline": naive}, index=dates),
        "loss": pd.DataFrame(history.history).rename(columns={"loss": "Training", "val_loss": "Validation"}),
        "rmse_model": rmse(test_pred, test_true),
        "rmse_naive": rmse(naive, test_true),
        "gemini": gemini,
    }


# ------------------------------------------------------------------
# Display
# ------------------------------------------------------------------
def render_result(r):
    cur, h, g = r["currency"], r["horizon"], r["gemini"]
    change = r["predicted"] - r["current"]
    pct = change / r["current"] * 100
    sign = "+" if change >= 0 else "-"

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{r['ticker']} latest close", money(r["current"], cur))
    c2.metric(
        f"LSTM estimate in {h} trading days",
        money(r["predicted"], cur),
        f"{sign}{money(abs(change), cur)} ({pct:+.2f}%)",
    )
    c3.metric("Gemini sentiment (-1 to +1)", f"{g['score']:+.2f}" if g["text"] else "n/a")

    tab_forecast, tab_gemini, tab_model = st.tabs(["Forecast", "Gemini analysis", "Model check"])

    with tab_forecast:
        direction = "up" if change > 0 else "down"
        st.markdown(f"The model leans **{direction}** over the next {h} trading days.")
        st.subheader(f"{r['ticker']} closing price, last 3 years")
        st.line_chart(r["prices"])

    with tab_gemini:
        if g["error"]:
            st.warning(g["error"])
        if g["text"]:
            st.caption(
                "Grounded with Google Search."
                if g["grounded"]
                else "Not grounded in live search, so recent news may be out of date."
            )
            st.markdown(g["text"].replace("$", "\\$"))  # stop $...$ rendering as math

    with tab_model:
        a, b = st.columns(2)
        a.metric("LSTM error on held-out days (RMSE)", money(r["rmse_model"], cur))
        b.metric("No-change baseline error (RMSE)", money(r["rmse_naive"], cur))
        if r["rmse_model"] >= r["rmse_naive"]:
            st.caption("The LSTM did not beat assuming the price stays put, so don't read much into its estimate.")
        st.subheader("Held-out period: actual vs predicted")
        st.line_chart(r["test"])
        st.subheader("Training loss")
        st.line_chart(r["loss"])


# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    with st.form("settings"):
        ticker = st.text_input(
            "Stock ticker",
            value="AAPL",
            help="Yahoo Finance symbol, for example AAPL, MSFT, TSLA or RELIANCE.NS.",
        ).strip().upper()
        horizon = st.slider("Days ahead to predict", 1, 10, 5)
        lookback = st.slider("Look-back window (days)", 20, 120, 60, step=10)
        epochs = st.slider("Max training epochs", 5, 60, 40, step=5)
        st.divider()
        model_name = st.text_input("Gemini model", value="gemini-3.5-flash")
        use_search = st.checkbox("Ground Gemini with Google Search", value=True)
        typed_key = st.text_input(
            "Google AI API key",
            type="password",
            help="Optional if GOOGLE_API_KEY is already set in the app's secrets.",
        )
        run = st.form_submit_button("Run analysis", type="primary")

st.title("Stock outlook: LSTM forecast and Gemini analysis")
st.warning(
    "Educational demo, not financial advice. A model trained on past prices "
    "cannot reliably predict where a stock goes next."
)

if run:
    st.session_state.pop("result", None)
    if not ticker:
        st.error("Enter a ticker symbol in the sidebar.")
    else:
        with st.status(f"Analyzing {ticker}…", expanded=True) as status:
            try:
                st.session_state["result"] = run_pipeline(
                    ticker, lookback, horizon, epochs, model_name, use_search, resolve_api_key(typed_key)
                )
                status.update(label="Analysis complete", state="complete", expanded=False)
            except Exception as exc:
                status.update(label="Analysis failed", state="error")
                st.error(f"{exc}")

if "result" in st.session_state:
    render_result(st.session_state["result"])
else:
    st.info("Enter a ticker in the sidebar, then choose Run analysis.")
