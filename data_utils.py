import pandas as pd
import numpy as np
import yfinance as yf

def download_and_preprocess_data(ticker, start_date, end_date):
    """
    Downloads and preprocesses stock data by removing missing values.
    
    Parameters:
    - ticker (str): Stock ticker symbol.
    - start_date (str): Start date in 'YYYY-MM-DD' format.
    - end_date (str): End date in 'YYYY-MM-DD' format.

    Returns:
    - data (DataFrame): Preprocessed adjusted close price data.
    """
    # Download the adjusted close price data
    data = yf.download(ticker, start=start_date, end=end_date)['Adj Close']
    
    # Drop rows with missing values
    data = data.dropna()
    
    return data

def calculate_returns(data):
    """
    Calculates simple returns and log returns from the adjusted close price data.
    
    Parameters:
    - data (DataFrame): Preprocessed adjusted close price data.
    
    Returns:
    - simple_returns (DataFrame): Simple returns of the stock.
    - log_returns (DataFrame): Log returns of the stock.
    """
    # Calculate simple returns
    simple_returns = data.pct_change().dropna()
    
    # Calculate log returns
    log_returns = np.log(data / data.shift(1)).dropna()
    
    return simple_returns, log_returns
