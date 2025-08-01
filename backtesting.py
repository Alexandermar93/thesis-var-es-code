from scipy.stats import chi2
from scipy.stats import ttest_1samp
import numpy as np

# Kupiec Test
def kupiec_test(returns, var_series, confidence_level):
    breaches = returns < var_series
    num_breaches = breaches.sum()
    num_observations = len(returns)
    expected_fail_rate = 1 - confidence_level
    observed_fail_rate = num_breaches / num_observations

    lr_pof = -2 * np.log((1 - expected_fail_rate)**(num_observations - num_breaches) * 
                         expected_fail_rate**num_breaches) + \
             2 * np.log((1 - observed_fail_rate)**(num_observations - num_breaches) * 
                        observed_fail_rate**num_breaches)
    
    p_value_pof = 1 - chi2.cdf(lr_pof, df=1)
    test_passed_pof = p_value_pof > 0.05

    return {
        "Number of Breaches": num_breaches,
        "Observed Failure Rate": observed_fail_rate,
        "Expected Failure Rate": expected_fail_rate,
        "Likelihood Ratio (POF)": lr_pof,
        "P-Value (POF)": p_value_pof,
        "Test Passed (POF)": test_passed_pof
    }

def christoffersen_test(returns, var_series, confidence_level):
    breaches = returns < var_series  # Identify breaches
    breaches = breaches.to_numpy()  # Convert to numpy array for efficient indexing

    # Initialize transition counters
    n00 = n01 = n10 = n11 = 0

    # Loop over the breaches array to count transitions
    for i in range(len(breaches) - 1):
        if breaches[i] == False and breaches[i + 1] == False:
            n00 += 1  # Non-breach to Non-breach
        elif breaches[i] == False and breaches[i + 1] == True:
            n01 += 1  # Non-breach to Breach
        elif breaches[i] == True and breaches[i + 1] == False:
            n10 += 1  # Breach to Non-breach
        elif breaches[i] == True and breaches[i + 1] == True:
            n11 += 1  # Breach to Breach

    # Print the transition counts for verification
    print(f"n00 (Non-breach to Non-breach): {n00}")
    print(f"n01 (Non-breach to Breach): {n01}")
    print(f"n10 (Breach to Non-breach): {n10}")
    print(f"n11 (Breach to Breach): {n11}")

    # Transition probabilities
    pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if (n00 + n01 + n10 + n11) > 0 else 0

    # Check for valid transitions, return default values if none found
    if n00 + n01 + n10 + n11 == 0:
        print("Warning: No valid transitions found.")
        return {
            "Likelihood Ratio (Independence)": None,
            "P-Value (Independence)": None,
            "Test Passed (Independence)": None
        }

    # Calculate the likelihood ratio
    lr_ind = -2 * np.log(((1 - pi)**(n00 + n10)) * (pi**(n01 + n11)) /
                         ((1 - pi0)**n00 * (pi0**n01) * (1 - pi1)**n10 * (pi1**n11)))

    # Calculate the p-value
    p_value_ind = 1 - chi2.cdf(lr_ind, df=1)
    test_passed_ind = p_value_ind > 0.05

    return {
        "Likelihood Ratio (Independence)": lr_ind,
        "P-Value (Independence)": p_value_ind,
        "Test Passed (Independence)": test_passed_ind
    }


    return {
        "Likelihood Ratio (Independence)": lr_ind,
        "P-Value (Independence)": p_value_ind,
        "Test Passed (Independence)": test_passed_ind
    }

# ES Test "Exceedance Residual" (Sind tatsächliche außreiser "Werte über VaR" nahe am ES (Erwarteter Außreiser))

def exceedance_residual_test(returns, var_series, es_series, conditional_volatility=None):
    """
    Perform the Exceedance Residual Test for ES backtesting.
    
    Parameters:
    - returns: Series of returns.
    - var_series: Series of VaR values.
    - es_series: Series of ES values.
    - conditional_volatility: Series of conditional volatilities (if available, otherwise assumed to be 1).
    
    Returns:
    - Dictionary containing test results, including t-statistic, p-value, and whether the test is passed.
    """
    if conditional_volatility is None:
        conditional_volatility = 1  # Assume standard deviation is 1 if not provided
    
    # Identify exceedances (returns that exceed VaR)
    exceedances = returns[returns < var_series]
    es_exceedances = es_series[returns < var_series]
    vol_exceedances = conditional_volatility if isinstance(conditional_volatility, (int, float)) else conditional_volatility[returns < var_series]
    
    # Calculate exceedance residuals
    exceedance_residuals = (exceedances - es_exceedances) / vol_exceedances

    # Perform a one-sided t-test to check if the mean is significantly greater than zero
    t_stat, p_value = ttest_1samp(exceedance_residuals, popmean=0, alternative='greater')

    # Determine if the test is passed (high p-value indicates model validity)
    test_passed = p_value > 0.05

    return {
        "Mean Exceedance Residual": exceedance_residuals.mean(),
        "T-Statistic": t_stat,
        "P-Value": p_value,
        "Test Passed (Exceedance Residual)": test_passed
    }

# ES Test "Unconditional Expectation" Vergleich der Durchschnittlichen Außreiser und Verluste -> Long Term

def unconditional_expectation_test(returns, var_series, es_series, confidence_level):
    """
    Perform the Unconditional Expectation Test for ES backtesting.

    Parameters:
    - returns: Series of returns.
    - var_series: Series of VaR values.
    - es_series: Series of ES values.
    - confidence_level: Confidence level used for VaR/ES calculations (e.g., 0.99).

    Returns:
    - Dictionary containing the Z-statistic, mean of standardized exceedance residuals, 
      and whether the test is passed.
    """
    # Calculate alpha (probability of VaR failure)
    alpha = 1 - confidence_level

    # Identify exceedances (returns < -VaR)
    exceedances = returns < -var_series
    I_t = exceedances.astype(int)  # VaR failure indicator: 1 if exceedance, 0 otherwise

    # Calculate standardized exceedance residuals
    standardized_residuals = (returns * I_t) / (alpha * es_series)
    
    # Compute the test statistic Z
    Z = standardized_residuals.sum() / len(returns) + 1

    # Interpretation: E(Z) = 0 indicates the model is correctly specified
    test_passed = abs(Z) < 1.96  # Two-sided Z-test at 5% significance level

    return {
        "Z-Statistic": Z,
        "Mean Standardized Residuals": standardized_residuals.mean(),
        "Test Passed (Unconditional Expectation)": test_passed
    }

# Mean Root Square Test (Standalone)
def root_mean_square_test(returns, var_series):
    # Calculate the difference between returns and the VaR estimate for all observations
    diff = returns - var_series
    # Calculate the Root Mean Square of these differences
    rms = np.sqrt((diff ** 2).mean()) if not diff.empty else 0
    
    return {
        "Root Mean Square (RMS)": rms
    }

############## Root Mean Square test Comparison VaR and ES#########

# Root Mean Square Test

def calculate_rmse(observed, predicted):

    residuals = observed - predicted
    rmse = np.sqrt((residuals ** 2).mean())
    return rmse
# RMS Test VaR for breaches

def var_rmse_backtest(returns, var_series):

    breaches = returns < var_series
    rmse = calculate_rmse(returns[breaches], var_series[breaches])
    return {
        "VaR RMSE": rmse,
        "Number of Breaches": breaches.sum()
    }

# RMS Test ES for breaches

def es_rmse_backtest(returns, var_series, es_series):

    breaches = returns < var_series
    rmse = calculate_rmse(returns[breaches], es_series[breaches])
    return {
        "ES RMSE": rmse,
        "Number of Exceedances": breaches.sum()
    }

# Comparison of VaR and ES test

def compare_var_es_rmse(returns, var_series, es_series):

    var_results = var_rmse_backtest(returns, var_series)
    es_results = es_rmse_backtest(returns, var_series, es_series)

    comparison = {
        "VaR RMSE": var_results["VaR RMSE"],
        "ES RMSE": es_results["ES RMSE"],
        "Number of VaR Breaches": var_results["Number of Breaches"],
        "Number of ES Exceedances": es_results["Number of Exceedances"]
    }

    return comparison

# Combined VaR Backtest
def backtest_var(returns, var_series, confidence_level):
    kupiec_results = kupiec_test(returns, var_series, confidence_level)
    christoffersen_results = christoffersen_test(returns, var_series, confidence_level)
    mrs_results = root_mean_square_test(returns, var_series)
    rmse_results = var_rmse_backtest(returns, var_series)

    return {**kupiec_results, **christoffersen_results, **mrs_results, **rmse_results}


def backtest_es(returns, var_series, es_series, confidence_level, conditional_volatility=None):
    exceedance_results = exceedance_residual_test(returns, var_series, es_series, conditional_volatility)
    unconditional_results = unconditional_expectation_test(returns, var_series, es_series, confidence_level)
    mrs_results = root_mean_square_test(returns, es_series)
    rmse_results = es_rmse_backtest(returns, var_series, es_series)

    return {**exceedance_results, **mrs_results, **unconditional_results, **rmse_results}


# Full Backtest

def full_backtest(returns, var_series, es_series, confidence_level, conditional_volatility=None):
    var_results = backtest_var(returns, var_series, confidence_level)
    es_results = backtest_es(returns, var_series, es_series, confidence_level, conditional_volatility)
    rmse_comparison = compare_var_es_rmse(returns, var_series, es_series)

    return {
        "VaR Results": var_results,
        "ES Results": es_results,
        "RMSE Comparison": rmse_comparison
    }




