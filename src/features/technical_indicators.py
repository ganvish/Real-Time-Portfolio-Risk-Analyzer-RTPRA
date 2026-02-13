import pandas as pd
import numpy as np

class TechnicalIndicators:
    @staticmethod
    def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate technical indicators for a given DataFrame of prices.
        Expects 'Close' column.
        """
        # Copy to avoid SettingWithCopy warnings if slice
        df = df.copy()
        
        # Simple Moving Averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # Volatility (Rolling standard deviation)
        df['Volatility_20'] = df['Close'].rolling(window=20).std()
        
        # Daily Returns
        df['Daily_Return'] = df['Close'].pct_change()
        
        # RSI
        df['RSI'] = TechnicalIndicators.calculate_rsi(df['Close'])
        
        # Bollinger Bands
        df['BB_Upper'], df['BB_Lower'] = TechnicalIndicators.calculate_bollinger_bands(df['Close'])
        
        return df

    @staticmethod
    def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def calculate_bollinger_bands(series: pd.Series, window: int = 20, num_std: int = 2):
        sma = series.rolling(window=window).mean()
        std = series.rolling(window=window).std()
        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)
        return upper_band, lower_band
