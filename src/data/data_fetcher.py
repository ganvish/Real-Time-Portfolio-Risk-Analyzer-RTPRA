import yfinance as yf
import pandas as pd
from typing import List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher:
    def __init__(self, tickers: List[str]):
        self.tickers = tickers

    def fetch_data(self, start_date: str, end_date: Optional[str] = None, interval: str = "1d") -> pd.DataFrame:
        """
        Fetch historical data for the initialized tickers.
        Returns a DataFrame with MultiIndex columns (Attribute, Ticker).
        """
        logger.info(f"Fetching data for {self.tickers} from {start_date} to {end_date}")
        try:
            data = yf.download(
                tickers=self.tickers,
                start=start_date,
                end=end_date,
                interval=interval,
                group_by='ticker',
                auto_adjust=True,
                threads=True
            )
            
            if data.empty:
                logger.warning("No data fetched. Check tickers or date range.")
                return pd.DataFrame()
            
            # If single ticker, yfinance doesn't return multi-index in the same way sometimes,
            # but group_by='ticker' usually handles it.
            # Let's clean up if needed.
            return data
        except Exception as e:
            logger.error(f"Error fetching data: {e}")
            raise

    def get_latest_price(self) -> pd.DataFrame:
        """
        Get the latest available price for tickers.
        """
        return yf.download(self.tickers, period="1d", group_by='ticker', auto_adjust=True)
