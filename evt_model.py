# Import required libraries
import pandas as pd                     # For handling time series and tabular data
import numpy as np                      # For numerical operations
from scipy.stats import genpareto       # Generalized Pareto Distribution (GPD) functions
from scipy.optimize import minimize     # For numerical optimization of GPD parameters

# Fit the Generalized Pareto Distribution (GPD) to excess returns with parameter constraints
def fit_gpd_with_constraints(exceedances):
    # Negative log-likelihood function for GPD
    def neg_log_likelihood(params, data):
        xi, beta = params
        if beta <= 0:
            return np.inf  # Invalid scale parameter
        likelihood = -np.sum(genpareto.logpdf(data, c=xi, scale=beta))
        return likelihood

    # Initial guesses for shape (xi) and scale (beta)
    xi_init = 0.1
    beta_init = np.std(exceedances) * 0.5
    initial_params = [xi_init, beta_init]

    # Constraints: xi < 0.9 (to avoid infinite mean), beta > 0
    bounds = [(-np.inf, 0.9), (1e-6, np.inf)]

    # Use L-BFGS-B optimization to minimize negative log-likelihood
    result = minimize(neg_log_likelihood, x0=initial_params, args=(exceedances,),
                      method='L-BFGS-B', bounds=bounds)

    # Return estimated parameters if optimization is successful, else NaNs
    return result.x if result.success else (np.nan, np.nan)

# Apply EVT to returns and fit GPD to the right tail (above threshold)
def apply_evt_to_returns(returns, threshold_quantile=0.95):
    u = returns.quantile(threshold_quantile)                     # Define threshold (e.g., 95th percentile)
    exceedances = returns[returns > u] - u                       # Compute exceedances above threshold
    N_u = len(exceedances)                                       # Number of exceedances
    # Fit GPD if exceedances are available
    xi_hat, beta_hat = fit_gpd_with_constraints(exceedances) if N_u > 0 else (np.nan, np.nan)
    return u, exceedances, N_u, xi_hat, beta_hat

# Compute one-step-ahead VaR and ES based on GPD parameters
def compute_var_es_evt(returns, u, xi_hat, beta_hat, N_u, window_size, confidence_level):
    prob_exc = 1 - confidence_level                              # Tail probability (e.g., 0.01 for 99%)
    term = (prob_exc * N_u) / window_size                        # Scaled tail probability

    # Ensure valid estimates before computing
    if N_u > 0 and xi_hat != 0 and not np.isnan(xi_hat) and not np.isnan(beta_hat):
        # VaR estimation formula from EVT theory
        VaR = -(u + (beta_hat / xi_hat) * ((term) ** (-xi_hat) - 1))

        # ES estimation: different formula depending on xi < 1 (finite mean)
        ES = -(VaR / (1 - xi_hat)) + ((beta_hat - xi_hat * u) / (1 - xi_hat)) if xi_hat < 1 else np.inf
    else:
        VaR, ES = np.nan, np.nan  # Invalid case
    return VaR, ES

# Apply rolling-window EVT estimation of VaR and ES across the return series
def rolling_window_var_es(returns, window_size=500, confidence_level=0.99, threshold_quantile=0.95):
    dates, VaR_list, ES_list = [], [], []

    # Slide the window over the return series
    for i in range(window_size, len(returns)):
        returns_window = returns.iloc[i - window_size:i]  # Current rolling window
        # Apply EVT to the window
        u, exceedances, N_u, xi_hat, beta_hat = apply_evt_to_returns(returns_window, threshold_quantile)
        # Compute EVT-based VaR and ES
        VaR, ES = compute_var_es_evt(returns_window, u, xi_hat, beta_hat, N_u, window_size, confidence_level)
        
        # Store the results with corresponding date
        dates.append(returns.index[i])
        VaR_list.append(VaR)
        ES_list.append(ES)
    
    # Create two separate DataFrames for time series of VaR and ES
    var_df = pd.DataFrame(VaR_list, index=dates, columns=["VaR"])
    es_df = pd.DataFrame(ES_list, index=dates, columns=["ES"])
    
    return var_df, es_df  # Return results for plotting or evaluation
