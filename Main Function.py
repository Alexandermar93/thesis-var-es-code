# main.py

# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 10:42:52 2024

@author: Alexa
"""

# Import necessary modules
import os
import pandas as pd
from config import CONFIG  # Configuration settings
from data_utils import download_and_preprocess_data, calculate_returns
from risk_metrics import compute_var_es, align_start_dates
from evt_model import rolling_window_var_es
from backtesting import backtest_var, backtest_es
from statistical_analysis import generate_analysis
import matplotlib.pyplot as plt

###############################################################################################
###################### VaR Computation Across Periods #########################################
###############################################################################################

# Initialize master DataFrames
master_stats_df = pd.DataFrame()
var_backtest_df = pd.DataFrame()
es_backtest_df = pd.DataFrame()
combined_results_df = pd.DataFrame()

# Initialize a DataFrame to store detailed VaR and ES results
export_df = pd.DataFrame()

# Define parameters for VaR and ES calculations
method = 'historical'  # Choose method (historical, volatility_weighted_historical (period must be adjusted), parametric, filtered_historical (rolling window must be at least 500 periods adjusted), extreme_value_theory (rolling window must be at least 500 periods adjusted), monte_carlo)
distribution = 't'  # Choose distribution (normal, t, skewed_t)
volatilitymodel = 'garch'  # Choose volatility model (std, ewma, historical, garch)

# Assumptions Overview
overview = {
    "Method": method,
    "Distribution": distribution,
    "Volatility Model": volatilitymodel,
    "Confidence Level": CONFIG['confidence_level'],
    "Rolling Window": CONFIG['window']
}

overview_df = pd.DataFrame([overview])  # Convert to DataFrame for Excel output

# Iterate over each period defined in CONFIG['periods']
for period_name, (start_date, end_date) in CONFIG['periods'].items():
    print(f"\nProcessing Period: {period_name} ({start_date} to {end_date})")
    
    # Iterate over each ticker in CONFIG['tickers']
    for ticker in CONFIG['tickers']:
        print(f"  Processing Ticker: {ticker}")

        # Step 1: Download and Preprocess Data for the Current Ticker and Period
        data = download_and_preprocess_data(ticker, start_date, end_date)

        # Step 2: Calculate Returns
        simple_returns, log_returns = calculate_returns(data)

        # Step 3: Perform Statistical Analysis and Generate Visualizations
        stats_df, _ = generate_analysis([log_returns], [ticker])

        # Add period and ticker as additional columns to the DataFrame
        stats_df['Period'] = period_name
        stats_df['Ticker'] = ticker

        # Append to the master DataFrame
        master_stats_df = pd.concat([master_stats_df, stats_df], ignore_index=True)

        # Perform VaR and ES Calculations
        var_dict = {}
        es_dict = {}
        if method == 'extreme_value_theory':
            var_df_evt, es_df_evt = rolling_window_var_es(
                returns=log_returns,
                window_size=500,
                confidence_level=CONFIG['confidence_level'],
                threshold_quantile=0.9
            )
            var_dict['EVT'] = var_df_evt
            es_dict['EVT'] = es_df_evt
        else:
            var_results, es_results = compute_var_es(
                returns=log_returns,
                confidence_level=CONFIG['confidence_level'],
                window=CONFIG['window'],
                method=method,
                distribution=distribution,
                volatility_model=volatilitymodel,
                df=5,
                lambda_=0.94,
                num_simulations=10000,
            )
            var_dict.update(var_results)
            es_dict.update(es_results)

        # Align Start Dates
        common_start_date = align_start_dates(var_dict)
        data_filtered = data[data.index >= common_start_date]
        log_returns_filtered = log_returns[log_returns.index >= common_start_date]

        # Extract VaR and ES values
        if method == 'extreme_value_theory':
            var_values = var_dict['EVT'].squeeze()  # Use the correct key 'EVT'
            es_values = es_dict['EVT'].squeeze()    # Use the correct key 'EVT'
        else:
            var_values = var_dict[method].squeeze()  # Use 'method' for other approaches
            es_values = es_dict[method].squeeze()    # Use 'method' for other approaches
        
        # Align indices
        log_returns_aligned, var_values_aligned = log_returns_filtered.align(var_values, join='inner')
        
        # Calculate breaches
        breaches = log_returns_aligned < var_values_aligned



        # Create the result DataFrame (ensure consistent lengths using align)
        result_df = pd.DataFrame({
            "Date": log_returns_aligned.index,  # Use the aligned index for consistency
            "Prices": data_filtered.loc[log_returns_aligned.index].values.squeeze(),
            "Simple Returns": simple_returns[simple_returns.index >= common_start_date].loc[log_returns_aligned.index],
            "Log Returns": log_returns_aligned.values,
            "VaR Values": var_values_aligned.values,
            "ES Values": es_values.loc[log_returns_aligned.index].values,  # Align ES values to the same index
            "Breaches": breaches.values
        })

        # Append ticker and period information
        result_df["Ticker"] = ticker
        result_df["Period"] = period_name

        # Append to the export DataFrame
        export_df = pd.concat([export_df, result_df], ignore_index=True)

        # Backtesting VaR and ES
        for method_name in var_dict:
            var_df = var_dict[method_name]
            es_df = es_dict[method_name]

            log_returns_aligned, var_aligned = log_returns_filtered.align(var_df, join='inner')
            var_aligned = var_aligned.squeeze()

            backtest_result = backtest_var(log_returns_aligned, var_aligned, CONFIG['confidence_level'])
            var_backtest_result = {
                'Ticker': ticker,
                'Period': period_name,
                'Method': method_name,
                **backtest_result
            }
            var_backtest_df = pd.concat([var_backtest_df, pd.DataFrame([var_backtest_result])], ignore_index=True)

            aligned_returns, aligned_es = log_returns_filtered.align(es_df, join='inner')
            aligned_var = var_aligned
            backtest_result_es = backtest_es(
                returns=aligned_returns,
                var_series=aligned_var,
                es_series=aligned_es.squeeze(),
                confidence_level=CONFIG['confidence_level']
            )
            es_backtest_result = {
                'Ticker': ticker,
                'Period': period_name,
                'Method': method_name,
                **backtest_result_es
            }
            es_backtest_df = pd.concat([es_backtest_df, pd.DataFrame([es_backtest_result])], ignore_index=True)

            # Combine results
            combined_result = {**var_backtest_result, **es_backtest_result}
            combined_results_df = pd.concat([combined_results_df, pd.DataFrame([combined_result])], ignore_index=True)

# Generate dynamic Excel file name for detailed VaR and ES results
output_file_path = f"var_es_results_{method}.xlsx"
export_df.to_excel(output_file_path, index=False, sheet_name="VaR_ES_Results")

# Save other DataFrames into an Excel file with separate sheets for better readability
output_summary_file_path = f"results_summary_{method}.xlsx"
with pd.ExcelWriter(output_summary_file_path) as writer:
    overview_df.to_excel(writer, sheet_name="Overview", index=False)  # Save overview first
    master_stats_df.to_excel(writer, sheet_name="Statistical Analysis", index=False)
    var_backtest_df.to_excel(writer, sheet_name="VaR Backtest", index=False)
    es_backtest_df.to_excel(writer, sheet_name="ES Backtest", index=False)
    combined_results_df.to_excel(writer, sheet_name="Combined Results", index=False)

print(f"\nVaR and ES results have been saved to {output_file_path}")
print(f"\nSummary results have been saved to {output_summary_file_path}")
