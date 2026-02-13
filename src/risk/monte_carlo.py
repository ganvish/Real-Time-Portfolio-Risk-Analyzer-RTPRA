import numpy as np
import pandas as pd
from typing import Tuple

class MonteCarloSimulator:
    def __init__(self, num_simulations: int = 1000, time_horizon: int = 252):
        self.num_simulations = num_simulations
        self.time_horizon = time_horizon

    def simulate(self, current_price: float, mu: float, sigma: float) -> np.ndarray:
        """
        Simulate future price paths using Geometric Brownian Motion (GBM).
        Returns shape (time_horizon, num_simulations)
        """
        dt = 1 / 252 # Daily time step assuming 252 trading days
        
        # GBM Formula: S_t = S_0 * exp((mu - 0.5*sigma^2)*t + sigma*W_t)
        # We simulate cumulative returns
        
        # generate random component
        dz = np.random.normal(0, np.sqrt(dt), (self.time_horizon, self.num_simulations))
        
        # Calculate drift and diffusion
        drift = (mu - 0.5 * sigma**2) * dt
        diffusion = sigma * dz
        
        # Daily Log Returns
        daily_log_returns = drift + diffusion
        
        # Cumulative Log Returns
        cum_log_returns = np.cumsum(daily_log_returns, axis=0)
        
        # Price paths
        price_paths = current_price * np.exp(cum_log_returns)
        
        # Add starting price at t=0
        start_row = np.full((1, self.num_simulations), current_price)
        price_paths = np.vstack([start_row, price_paths])
        
        return price_paths

    def get_simulation_stats(self, final_prices: np.ndarray) -> dict:
        return {
            "mean_final_price": np.mean(final_prices),
            "median_final_price": np.median(final_prices),
            "std_final_price": np.std(final_prices),
            "5th_percentile": np.percentile(final_prices, 5),
            "95th_percentile": np.percentile(final_prices, 95)
        }
