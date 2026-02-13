import streamlit as st
import pandas as pd
import sys
import os
from pathlib import Path

# Add project root to path
# Assuming running from portfolio_risk_analyzer dir or root
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root))

from portfolio_risk_analyzer.src.data.data_fetcher import DataFetcher
from portfolio_risk_analyzer.src.features.technical_indicators import TechnicalIndicators
from portfolio_risk_analyzer.src.risk.risk_calculator import RiskCalculator
from portfolio_risk_analyzer.src.risk.monte_carlo import MonteCarloSimulator
from portfolio_risk_analyzer.src.visualization.plotter import Plotter
from portfolio_risk_analyzer.config.config import get_config

st.set_page_config(page_title="Risk Analyzer", layout="wide")

st.title("Real-Time Portfolio Risk Analyzer")

# Sidebar
st.sidebar.header("Configuration")
tickers = st.sidebar.multiselect(
    "Select Tickers",
    get_config("data.tickers", ["AAPL", "MSFT"]),
    default=["AAPL"]
)
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2023-01-01"))
forecast_days = st.sidebar.slider("Forecast Days", 10, 365, 30)
simulations = st.sidebar.slider("Monte Carlo Simulations", 100, 5000, 1000)

if st.sidebar.button("Run Analysis"):
    if not tickers:
        st.error("Please select at least one ticker.")
    else:
        with st.spinner("Fetching Data..."):
            fetcher = DataFetcher(tickers)
            try:
                # Fetch data
                data = fetcher.fetch_data(start_date=str(start_date))
                
                # If multiple tickers, yf returns multi-index. 
                # For simplicity in this demo, let's handle single ticker or pick first
                # In a real app we'd aggregate portfolio.
                
                # Assume Equal Weight Portfolio for simplicity if > 1 ticker
                # Or just analyze the first one for deep dive 
                
                st.success("Data Fetched Successfully!")
                
                # Create tabs
                tab1, tab2, tab3 = st.tabs(["Market Analysis", "Risk Analysis", "Forecast"])
                
                with tab1:
                    st.subheader("Market Data & Technicals")
                    
                    for ticker in tickers:
                        # Extract ticker data
                        if len(tickers) > 1:
                            df = data[ticker].copy() # yf multi-index
                        else:
                            df = data.copy() # yf single level if only one ticker? 
                            # yf.download with group_by='ticker' might still be multi-level if force
                            # Let's inspect columns to be safe or try/except
                            if isinstance(df.columns, pd.MultiIndex):
                                df = data[ticker].copy()

                        df = TechnicalIndicators.calculate_technical_indicators(df)
                        
                        st.markdown(f"### {ticker}")
                        st.plotly_chart(Plotter.plot_price_with_indicators(df, ticker), use_container_width=True)
                        
                        # Metrics
                        latest = df.iloc[-1]
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Close", f"{latest['Close']:.2f}", f"{latest['Daily_Return']*100:.2f}%")
                        c2.metric("RSI", f"{latest['RSI']:.2f}")
                        c3.metric("Volatility (20d)", f"{latest['Volatility_20']:.2f}")

                with tab2:
                    st.subheader("Risk Metrics")
                    # Calculate Portfolio Returns
                    # Simple equal weight
                    if len(tickers) > 1:
                        # Need to align close prices
                        closes = data.xs('Close', level=1, axis=1) if isinstance(data.columns, pd.MultiIndex) else data['Close']
                        # However yfinance group_by='ticker' structure is different: [Ticker, Attribute] ??
                        # Actually group_by='ticker' -> columns are (Ticker, Attribute)
                        # So data[ticker]['Close'] is correct.
                        
                        closes = pd.DataFrame({t: data[t]['Close'] for t in tickers})
                        returns = closes.pct_change().dropna()
                        weights = np.array([1/len(tickers)] * len(tickers))
                        port_ret = returns.dot(weights)
                    else:
                        ticker = tickers[0]
                        if isinstance(data.columns, pd.MultiIndex):
                            df = data[ticker]
                        else:
                            df = data
                        returns = df['Close'].pct_change().dropna()
                        port_ret = returns

                    var_95 = RiskCalculator.calculate_daily_var(port_ret)
                    es_95 = RiskCalculator.calculate_expected_shortfall(port_ret)
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Value at Risk (95%)", f"{var_95*100:.2f}%")
                    col2.metric("Expected Shortfall (95%)", f"{es_95*100:.2f}%")
                    
                    st.markdown("""
                    **Value at Risk (VaR)** estimates the maximum potential loss over a specific time period at a given confidence level.
                    **Expected Shortfall (ES)** estimates the average loss in cases where the loss exceeds the VaR.
                    """)

                with tab3:
                    st.subheader("Monte Carlo Forecast")
                    
                    # Run simulation on Portfolio
                    last_price = 10000 # Assume $10k portfolio base
                    
                    mu = port_ret.mean() * 252
                    sigma = port_ret.std() * np.sqrt(252)
                    
                    mc = MonteCarloSimulator(num_simulations=simulations, time_horizon=forecast_days)
                    paths = mc.simulate(last_price, mu, sigma)
                    
                    st.plotly_chart(Plotter.plot_monte_carlo(paths, title=f"Portfolio Simulation ({forecast_days} days)"), use_container_width=True)
                    
                    stats = mc.get_simulation_stats(paths[-1, :])
                    st.write("Forecast Statistics (End of Period):")
                    st.json(stats)

            except Exception as e:
                st.error(f"An error occurred: {e}")
                st.exception(e)
else:
    st.info("Select parameters and click 'Run Analysis' to start.")
