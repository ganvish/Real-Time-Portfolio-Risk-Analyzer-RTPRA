import numpy as np
import pandas as pd
from scipy.stats import norm

class RiskCalculator:
    @staticmethod
    def calculate_daily_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate scalar Daily Value at Risk (VaR) using parametric method.
        """
        if returns.empty:
            return 0.0
        
        mu = returns.mean()
        sigma = returns.std()
        
        # VaR = - (mu + z * sigma)
        # For 95% confidence, z is approx -1.645
        z_score = norm.ppf(1 - confidence_level) 
        var = -(mu + z_score * sigma)
        return var

    @staticmethod
    def calculate_expected_shortfall(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional VaR (Expected Shortfall).
        """
        if returns.empty:
            return 0.0
        
        var = RiskCalculator.calculate_daily_var(returns, confidence_level)
        # Filter returns worse than VaR (essentially, below -VaR if var is positive representation of loss)
        # But here VaR is positive number representing % loss.
        # Returns are e.g., -0.02.
        # cutoff is actually norm.ppf(1-confidence_level) quantile of returns
        cutoff = returns.quantile(1 - confidence_level)
        
        shortfall = returns[returns <= cutoff].mean()
        return -shortfall # Return as positive number representing loss

    @staticmethod
    def calculate_portfolio_var(weights: np.array, cov_matrix: pd.DataFrame, confidence_level: float = 0.95) -> float:
        port_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        z_score = norm.ppf(1 - confidence_level)
        return -z_score * port_std
