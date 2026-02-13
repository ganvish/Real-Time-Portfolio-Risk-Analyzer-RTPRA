import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

class Plotter:
    @staticmethod
    def plot_price_with_indicators(df: pd.DataFrame, ticker: str):
        """
        Create an interactive candlestick chart with Bollinger Bands.
        """
        fig = go.Figure()

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price'
        ))

        # Bollinger Bands
        if 'BB_Upper' in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df['BB_Upper'],
                line=dict(color='gray', width=1, dash='dot'),
                name='Upper BB'
            ))
            fig.add_trace(go.Scatter(
                x=df.index, y=df['BB_Lower'],
                line=dict(color='gray', width=1, dash='dot'),
                fill='tonexty', # fill to trace0 (upper bb)
                name='Lower BB'
            ))
            
        fig.update_layout(
            title=f"{ticker} Price Analysis",
            yaxis_title="Price",
            xaxis_rangeslider_visible=False,
            template="plotly_dark"
        )
        return fig

    @staticmethod
    def plot_monte_carlo(paths: np.ndarray, title: str = "Monte Carlo Simulation"):
        """
        Plot Monte Carlo simulation paths.
        paths: (time_steps, num_simulations)
        """
        # Downsample if too many simulations for performance
        n_sims = paths.shape[1]
        if n_sims > 100:
            indices = np.random.choice(n_sims, 100, replace=False)
            paths_to_plot = paths[:, indices]
        else:
            paths_to_plot = paths

        fig = go.Figure()
        
        for i in range(paths_to_plot.shape[1]):
            fig.add_trace(go.Scatter(
                y=paths_to_plot[:, i],
                mode='lines',
                line=dict(width=1, color='rgba(0, 255, 255, 0.1)'),
                showlegend=False
            ))
            
        # Plot mean path in bold
        mean_path = np.mean(paths, axis=1)
        fig.add_trace(go.Scatter(
            y=mean_path,
            mode='lines',
            line=dict(width=3, color='white'),
            name='Mean Path'
        ))

        fig.update_layout(
            title=title,
            yaxis_title="Portfolio Value",
            xaxis_title="Days",
            template="plotly_dark"
        )
        return fig

    @staticmethod
    def plot_anomaly_score(dates, scores, threshold):
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=dates, y=scores,
            mode='lines',
            name='Reconstruction Error'
        ))
        
        fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Anomaly Threshold")
        
        fig.update_layout(title="Anomaly Detection Score", template="plotly_dark")
        return fig
