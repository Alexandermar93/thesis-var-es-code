import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis

# Function to calculate basic statistics for each dataset
def calculate_statistics(data):
    stats_list = []
    for log_ret in data:
        stats = {
            'Observations': len(log_ret),  # Number of data points
            'Mean': np.mean(log_ret),
            'Median': np.median(log_ret),
            'Standard Deviation': np.std(log_ret),
            'Skewness': skew(log_ret),
            'Kurtosis': kurtosis(log_ret),
            'Minimum': np.min(log_ret),
            'Maximum': np.max(log_ret)
        }
        stats_list.append(stats)
    
    return pd.DataFrame(stats_list)

# Function to plot time series, histogram, and box plot for the dataset
def plot_data_analysis(data, titles):
    fig, axes = plt.subplots(len(data), 3, figsize=(15, 5 * len(data)))
    if len(data) == 1:
        axes = [axes]  # Ensure axes are iterable when there's only one dataset

    for i, log_ret in enumerate(data):
        # Time Series Plot
        axes[i][0].plot(log_ret, color='blue')
        axes[i][0].set_title(f'Time Series of {titles[i]}')
        axes[i][0].set_xlabel('Time')
        axes[i][0].set_ylabel('Log Returns')
        
        # Histogram
        sns.histplot(log_ret, bins=30, kde=True, ax=axes[i][1], color='blue')
        axes[i][1].set_title(f'Histogram of {titles[i]}')
        axes[i][1].set_xlabel('Log Returns')
        axes[i][1].set_ylabel('Frequency')
        
        # Box Plot
        sns.boxplot(x=log_ret, ax=axes[i][2], color='blue')
        axes[i][2].set_title(f'Box Plot of {titles[i]}')
        axes[i][2].set_xlabel('Log Returns')

    plt.tight_layout()
    plt.show()

# Correlation matrix if more than one dataset is provided
def correlation_matrix(data, titles):
    combined_data = pd.DataFrame(data).T  # Transpose to match each dataset as a column
    combined_data.columns = titles
    correlation = combined_data.corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5)
    plt.title('Correlation Matrix')
    plt.show()
    return correlation

# Generate statistical analysis and visualizations
def generate_analysis(log_returns_data, titles):
    # Statistical Summary Table
    stats_df = calculate_statistics(log_returns_data)
    stats_df.index = titles
    print("\nStatistical Summary:")
    print(stats_df)
    
    # Plotting
    plot_data_analysis(log_returns_data, titles)
    
    # Correlation Matrix (only if more than one dataset)
    correlation_df = None
    if len(log_returns_data) > 1:
        print("\nCorrelation Matrix:")
        correlation_df = correlation_matrix(log_returns_data, titles)
        print(correlation_df)
    
    # Return stats_df and correlation for further use
    return stats_df, correlation_df if correlation_df is not None else stats_df


