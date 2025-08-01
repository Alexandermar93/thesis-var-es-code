# risk_metrics.py

# Import necessary libraries
from scipy.stats import norm, t, genpareto  # Include genpareto for EVT
from scipy.optimize import minimize
import numpy as np  # Provides numerical operations for arrays
import pandas as pd  # Handles data manipulation, particularly with DataFrames
from arch import arch_model  # Used for GARCH volatility models

#function to include skewed distribution


# Function to calculate Historical VaR (Value at Risk)
def calculate_historical_var(returns, confidence_level, window):
    """
    Calculate the Historical VaR based on past returns over a rolling window.
    
    Parameters:
    returns (pd.Series): The asset returns.
    confidence_level (float): The confidence level for VaR (e.g., 0.95).
    window (int): The rolling window size (e.g., 252 days for 1-year daily returns).
    
    Returns:
    pd.Series: VaR values over time.
    """
    return returns.rolling(window=window).quantile(1 - confidence_level)

# Function to calculate EWMA (Exponentially Weighted Moving Average) Volatility
def calculate_ewma_volatility(returns, lambda_=0.94):
    """
    Calculate the EWMA volatility.
    
    Parameters:
    returns (pd.Series): The asset returns.
    lambda_ (float): The decay factor (default is 0.94).
    
    Returns:
    pd.Series: EWMA volatility over time.
    """
    ewma_variance = returns.shift(1).ewm(com=(1 - lambda_) / lambda_, adjust=False).var()
    return np.sqrt(ewma_variance)

# Function to calculate Historical Volatility
def calculate_historical_volatility(returns, window):
    """
    Calculate historical volatility assuming mean returns are zero (Equation 3.21).
    
    Parameters:
    returns (pd.Series): The asset returns.
    window (int): The rolling window size for volatility (e.g., 252 days).
    
    Returns:
    pd.Series: Historical volatility over time.
    """
    squared_returns = returns ** 2
    rolling_variance = squared_returns.rolling(window=window).mean()
    rolling_volatility = np.sqrt(rolling_variance)
    return rolling_volatility

# Function to calculate Volatility-Weighted Historical Returns
def calculate_volatility_weighted_returns(returns, window):
    """
    Adjust returns based on their historical volatility to weight them dynamically.
    
    Parameters:
    returns (pd.Series): The asset returns.
    window (int): The rolling window size for historical volatility.
    
    Returns:
    pd.Series: Adjusted (volatility-weighted) returns.
    """
    historical_volatility = calculate_historical_volatility(returns, window)
    most_recent_volatility = historical_volatility.shift(1)  # Lag the most recent volatility
    adjusted_returns = returns.shift(1) * (most_recent_volatility / historical_volatility)
    return adjusted_returns.dropna()

# Function to calculate GARCH (1,1) Volatility
def calculate_garch_volatility(returns):
    """
    Use a GARCH(1,1) model to estimate the volatility of returns.
    
    Parameters:
    returns (pd.Series): The asset returns.
    
    Returns:
    pd.Series: GARCH volatility over time.
    """
    returns = returns.dropna()
    garch_model = arch_model(returns, vol='Garch', p=1, q=1, dist='normal', rescale=False)
    garch_fitted = garch_model.fit(disp='off')
    return garch_fitted.conditional_volatility

# Function to calculate Parametric VaR with Normal or t-Distribution
def calculate_parametric_var(returns, confidence_level, distribution='normal', df=None):
    """
    Calculate Parametric VaR using either a Normal or t-Distribution.
    
    Parameters:
    returns (pd.Series): The asset returns.
    confidence_level (float): The confidence level for VaR (e.g., 0.95).
    distribution (str): The distribution type ('normal' or 't').
    df (int, optional): Degrees of freedom for t-distribution (required if using t-distribution).
    
    Returns:
    float: VaR estimate.
    """
    mean = returns.mean()
    std_dev = returns.std()
    
    if distribution == 'normal':
        var = mean - std_dev * norm.ppf(confidence_level)
    elif distribution == 't':
        if df is None:
            raise ValueError("Degrees of freedom 'df' must be provided for t-distribution.")
        var = mean - std_dev * t.ppf(confidence_level, df)
    else:
        raise ValueError("Unsupported distribution. Choose 'normal' or 't'.")
    
    return var

# Filtered Historical Simulation (FHS) with dynamic VaR and ES
def filtered_historical_simulation(returns, confidence_level, window, num_simulations=1000):
    """
    Perform a Filtered Historical Simulation (FHS) with dynamic VaR and ES.
    
    Parameters:
    returns (pd.Series): The asset returns.
    confidence_level (float): The confidence level for VaR (e.g., 0.95).
    window (int): The rolling window size for historical data.
    num_simulations (int): The number of simulations for bootstrap sampling.
    
    Returns:
    pd.Series, pd.Series: VaR and ES series over time.
    """
    var_list = []
    es_list = []
    
    # Loop over each time point, starting from 'window' to have enough data
    for i in range(window, len(returns)):
        # Use a rolling window of data up to time i
        returns_window = returns.iloc[i - window:i]
        
        # Fit GARCH model on the windowed data
        garch_model = arch_model(returns_window, vol='Garch', p=1, q=1, dist='normal', rescale=False)
        garch_fitted = garch_model.fit(disp='off', options={'maxiter': 1000, 'ftol': 1e-6})
        conditional_volatility = garch_fitted.conditional_volatility
        standardized_returns = garch_fitted.resid / conditional_volatility
        
        # Forecast future volatility
        forecast_volatility = garch_fitted.forecast(horizon=1).variance.values[-1, 0]**0.5
        
        # Bootstrap standardized residuals from the windowed data
        bootstrap_returns = np.random.choice(standardized_returns, size=num_simulations, replace=True)
        
        # Use mean of the windowed returns or set to zero
        mean_return = returns_window.mean()
        
        # Simulate future returns
        simulated_returns = mean_return + bootstrap_returns * forecast_volatility
        
        # Calculate VaR
        var_t1 = np.percentile(simulated_returns, (1 - confidence_level) * 100)
        var_list.append(var_t1)
        
        # Calculate ES
        returns_below_var = simulated_returns[simulated_returns < var_t1]
        es_t1 = returns_below_var.mean() if len(returns_below_var) > 0 else np.nan
        es_list.append(es_t1)
    
    # Create index aligned with the returns series
    index = returns.index[window:]
    var_df = pd.Series(var_list, index=index)
    es_df = pd.Series(es_list, index=index)
    
    return var_df, es_df

# Monte Carlo Simulation for VaR and ES
def monte_carlo_simulation(returns, confidence_level, window, distribution='normal', volatility_model='std', df=None, lambda_=0.94, num_simulations=100000):
    """
    Compute VaR and ES using Monte Carlo Simulation with various volatility and distribution models.
    
    Parameters:
    - returns (pd.Series): The asset returns.
    - confidence_level (float): The confidence level for VaR (e.g., 0.95).
    - window (int): The rolling window size for historical data.
    - distribution (str): The distribution type ('normal' or 't').
    - volatility_model (str): The model used to estimate volatility ('std', 'ewma', 'historical', 'garch').
    - df (int, optional): Degrees of freedom for t-distribution.
    - lambda_ (float, optional): Decay factor for EWMA volatility.
    - num_simulations (int): Number of simulations for Monte Carlo.
    
    Returns:
    - pd.Series: VaR values over time.
    - pd.Series: ES values over time.
    """
    
    var_list = []
    es_list = []
    
    # Loop over each time point after enough initial data is collected
    for i in range(window, len(returns)):
        returns_window = returns.iloc[i - window:i]
        mean_return = returns_window.mean()

        # Select volatility model
        if volatility_model == 'std':
            volatility = returns_window.std()
        elif volatility_model == 'ewma':
            volatility = calculate_ewma_volatility(returns_window, lambda_).iloc[-1]
        elif volatility_model == 'historical':
            volatility = calculate_historical_volatility(returns_window, window).iloc[-1]
        elif volatility_model == 'garch':
            volatility = calculate_garch_volatility(returns_window).iloc[-1]
        else:
            raise ValueError("Unsupported volatility model. Choose 'std', 'ewma', 'historical', or 'garch'.")

        # Generate simulated returns
        if distribution == 'normal':
            simulated_returns = mean_return + volatility * np.random.normal(size=num_simulations)
        elif distribution == 't':
            if df is None:
                raise ValueError("Degrees of freedom 'df' must be provided for t-distribution.")
            simulated_returns = mean_return + volatility * np.random.standard_t(df, size=num_simulations)
        else:
            raise ValueError("Unsupported distribution. Choose 'normal' or 't'.")

        # Calculate VaR
        var_t1 = np.percentile(simulated_returns, (1 - confidence_level) * 100)
        var_list.append(var_t1)
        
        # Calculate ES
        es_t1 = simulated_returns[simulated_returns < var_t1].mean() if np.sum(simulated_returns < var_t1) > 0 else np.nan
        es_list.append(es_t1)

    # Convert lists to Series and align with the returns index
    index = returns.index[window:]
    var_df = pd.Series(var_list, index=index, name="VaR")
    es_df = pd.Series(es_list, index=index, name="ES")
    
    return var_df, es_df

# Function to align the starting dates for all methods
def align_start_dates(var_dict):
    """
    Align the start date for all methods to ensure comparability.
    
    Parameters:
    var_dict (dict): Dictionary of VaR results from different methods.
    
    Returns:
    pd.Timestamp: The common start date across all methods.
    """
    start_dates = [df.dropna().index[0] for df in var_dict.values()]
    common_start_date = max(start_dates)  # The latest start date
    return common_start_date

# Main function to compute both VaR (Value at Risk) and ES (Expected Shortfall) using different methods and volatility models
def compute_var_es(returns, confidence_level, window, method='historical', distribution='normal', volatility_model='std', df=None, lambda_=0.94, num_simulations=1000, threshold_quantile=0.95):
    """
    This function computes both VaR and ES using different methods and volatility models.
    
     Parameters:
        - returns (pd.Series): The asset returns (log or simple).
        - confidence_level (float): The confidence level for VaR calculation (e.g., 0.95).
        - window (int): The rolling window size used to compute statistics (e.g., 252 for 1 year of daily data).
        - method (str): The method used for VaR calculation. Options include:
            - 'historical': Based on past historical returns.
            - 'volatility_weighted_historical': Uses volatility-adjusted historical returns.
            - 'parametric': Based on statistical models (Normal or t-distributions).
            - 'filtered_historical': Uses GARCH modeling to simulate returns.
            - 'extreme_value_theory': Uses EVT with the POT model.
            - 'monte_carlo': Uses Monte Carlo simulation for flexible distributions and volatility.
        - distribution (str): The distribution type for parametric VaR ('normal' or 't').
        - volatility_model (str): The model used to estimate volatility ('std', 'ewma', 'historical', 'garch').
        - df (int, optional): Degrees of freedom for t-distribution.
        - lambda_ (float, optional): The decay factor for EWMA volatility (default is 0.94).
        - num_simulations (int, optional): Number of simulations for Monte Carlo (default is 1000).
        - threshold_quantile (float, optional): Threshold quantile for EVT (default is 0.95).
    
    Returns:
    - dict: A dictionary of VaR results for each method used.
    - dict: A dictionary of ES results for each method used.
    """
    
    # Initialize dictionaries to store the results for VaR and ES from different methods
    var_dict = {}  # Will store the calculated VaR for each method
    es_dict = {}  # Will store the calculated ES for each method
    
    # Define the list of methods to compute. If the method is set to 'all', include all available methods.
    methods = ['historical', 'volatility_weighted_historical', 'parametric', 'filtered_historical', 'extreme_value_theory', 'monte_carlo'] if method == 'all' else [method]
    
    # Loop through each selected method to calculate VaR and ES
    for method in methods:
        if method == 'historical':
            # Historical VaR: Simply based on the quantile of past returns
            var_df = calculate_historical_var(returns, confidence_level, window)
            # Historical ES: The average of returns below the VaR threshold (tail risk)
            es_df = returns.rolling(window).apply(lambda x: x[x < x.quantile(1 - confidence_level)].mean(), raw=False)
           
                     
        
        elif method == 'volatility_weighted_historical':
            # Volatility-Weighted Historical Simulation:
            # Adjust returns based on their historical volatility to get more realistic VaR estimates
            adjusted_returns = calculate_volatility_weighted_returns(returns, window)
            # Calculate VaR using historical simulation on adjusted (volatility-weighted) returns
            var_df = calculate_historical_var(adjusted_returns, confidence_level, window)
            # Calculate ES: Average of the adjusted returns below the VaR threshold
            es_df = adjusted_returns.rolling(window).apply(lambda x: x[x < x.quantile(1 - confidence_level)].mean(), raw=False)
        
        elif method == 'filtered_historical':
            # Filtered Historical Simulation (FHS): Uses GARCH models to simulate returns
            var_df, es_df = filtered_historical_simulation(returns, confidence_level, window, num_simulations)
        
        elif method == 'parametric':
            # Parametric VaR: Based on statistical distributions (Normal or t-distribution)
            rolling_mean = returns.rolling(window).mean()  # Calculate the rolling mean of returns
            
            # Choose the appropriate volatility model
            if volatility_model == 'std':
                # Standard deviation (volatility) over a rolling window
                rolling_volatility = returns.rolling(window).std()
            elif volatility_model == 'ewma':
                # EWMA volatility model: Gives more weight to recent data
                rolling_volatility = calculate_ewma_volatility(returns, lambda_)
            elif volatility_model == 'historical':
                # Historical volatility over a rolling window
                rolling_volatility = calculate_historical_volatility(returns, window)
            elif volatility_model == 'garch':
                # GARCH (1,1) volatility model: Accounts for volatility clustering
                rolling_volatility = calculate_garch_volatility(returns)
                rolling_volatility = rolling_volatility.reindex(returns.index)  # Align indices
            else:
                # Error if an unsupported volatility model is used
                raise ValueError("Unsupported volatility model. Choose 'std', 'ewma', 'historical', or 'garch'.")
            
            # Parametric VaR calculation based on the chosen distribution
            if distribution == 'normal':
                # Normal distribution: VaR is based on the mean and standard deviation of returns
                var_values = rolling_mean - rolling_volatility * norm.ppf(confidence_level)
                # Parametric ES based on the normal distribution
                es_values = rolling_mean - rolling_volatility * (norm.pdf(norm.ppf(confidence_level)) / (1 - confidence_level))
            elif distribution == 't':
                # t-distribution: Used for heavy-tailed data (more extreme events)
                if df is None:
                    raise ValueError("Degrees of freedom 'df' must be provided for t-distribution.")
                var_values = rolling_mean - rolling_volatility * t.ppf(confidence_level, df)
                # Parametric ES based on t-distribution
                x = t.ppf(confidence_level, df)
                es_values = rolling_mean - rolling_volatility * ((df + x**2) / (df - 1)) * t.pdf(x, df) / (1 - confidence_level)
                
                
            else:
                # Error if an unsupported distribution is used
                raise ValueError("Unsupported distribution. Choose 'normal' or 't'.")
            
            # Convert results to pandas Series to align with the returns index
            var_df = pd.Series(var_values, index=returns.index)
            es_df = pd.Series(es_values, index=returns.index)
        
        elif method == 'monte_carlo':
            var_df, es_df = monte_carlo_simulation(
        returns=returns,
        confidence_level=confidence_level,
        window=window,
        distribution=distribution,
        volatility_model=volatility_model,
        df=df,
        lambda_=lambda_,
        num_simulations=num_simulations
    )
            
            
        else:
            # Error if an unsupported method is chosen
            raise ValueError("Unsupported method. Choose 'historical', 'volatility_weighted_historical', 'parametric', 'filtered_historical', or 'extreme_value_theory'.")
        
        # Store the results for each method in the corresponding dictionaries
        var_dict[method] = var_df  # Store VaR results for the current method
        es_dict[method] = es_df  # Store ES results for the current method
    
    # Return both the VaR and ES results as dictionaries
    return var_dict, es_dict
