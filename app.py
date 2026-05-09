import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- Page Config ---
st.set_page_config(page_title="Real-Time FinTracker", layout="wide")
st.title("📈 Real-Time Financial Tracker & Predictor")

# --- Sidebar Inputs ---
st.sidebar.header("Configuration")
ticker_symbol = st.sidebar.text_input("Enter Ticker (e.g., AAPL, BTC-USD)", value="AAPL")
time_period = st.sidebar.selectbox("Select History", ("1mo", "3mo", "6mo", "1y", "2y"))
predict_days = st.sidebar.slider("Days to Predict into Future", 1, 30, 7)

# --- Step 1: Data Fetching ---
@st.cache_data(ttl=600)
def load_data(ticker, period):
    # Fetch data
    data = yf.download(ticker, period=period, interval="1d")
    
    # FIX: Recent yfinance versions return a MultiIndex header. 
    # This flattens it to ensure we can access 'Close' and 'Date' easily.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
        
    data.reset_index(inplace=True)
    return data

try:
    df = load_data(ticker_symbol, time_period)

    if df.empty or len(df) < 2:
        st.error("No data found or not enough data to predict. Check the ticker symbol.")
    else:
        # --- Step 2: Feature Engineering ---
        # Using ordinal dates works better for Plotly timelines than a simple index
        df['Date_Ordinal'] = df['Date'].map(datetime.toordinal)
        X = df[['Date_Ordinal']].values
        y = df['Close'].values.reshape(-1, 1)

        # --- Step 3: Modeling ---
        model = LinearRegression()
        model.fit(X, y)

        # Predict future steps
        last_date = df['Date'].iloc[-1]
        future_dates = [last_date + timedelta(days=i) for i in range(1, predict_days + 1)]
        future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
        predictions = model.predict(future_ordinals)

        # --- Step 4: Visualization ---
        fig = go.Figure()

        # Actual Price (Blue line)
        fig.add_trace(go.Scatter(
            x=df['Date'], 
            y=df['Close'], 
            name="Historical Close", 
            line=dict(color='royalblue', width=2)
        ))

        # Predicted Price (Red dotted line)
        # We start the prediction line from the last known price to make it look connected
        conn_x = [df['Date'].iloc[-1]] + future_dates
        conn_y = [df['Close'].iloc[-1]] + list(predictions.flatten())

        fig.add_trace(go.Scatter(
            x=conn_x, 
            y=conn_y, 
            name="Future Trend", 
            line=dict(color='firebrick', dash='dot', width=2)
        ))

        fig.update_layout(
            title=f"{ticker_symbol} Price Trend Analysis",
            xaxis_title="Date",
            yaxis_title="Price (USD)",
            hovermode="x unified",
            template="plotly_dark" # Makes it look more professional
        )
        
        # FIX: Replaced use_container_width with width='stretch' as per your warning
        st.plotly_chart(fig, width='stretch')

        # --- Step 5: Metrics ---
        st.divider()
        col1, col2, col3 = st.columns(3)
        
        current_price = float(df['Close'].iloc[-1])
        predicted_price = float(predictions[0])
        price_diff = predicted_price - current_price
        pct_change = (price_diff / current_price) * 100

        col1.metric("Current Price", f"${current_price:.2f}")
        col2.metric("Predicted (Next Day)", f"${predicted_price:.2f}", f"{price_diff:+.2f}")
        col3.metric("7-Day Trend", f"{'Upward' if predictions[-1] > current_price else 'Downward'}", f"{pct_change:.2f}%")

        with st.expander("View Raw Data"):
            st.dataframe(df.tail(20), use_container_width=True)

except Exception as e:
    st.error(f"An error occurred: {e}")