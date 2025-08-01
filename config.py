# Configuration parameters are centralized here

CONFIG = {
    'tickers': ['EWQ', 'EWG', 'EWI', 'EWJ', 'EWC', 'EWU', '^GSPC'],  # List of tickers to analyze
    'start_date': '2002-01-01',  # Start date for the overall analysis
    'end_date': '2024-12-31',  # End date for the overall analysis
    'confidence_level': 0.999,  # Confidence level for VaR and ES calculations
    'window': 252,  # 1-year rolling window on daily basis for VaR calculations
    'periods': {  # Define analysis periods
        #'Overall Period': ('2002-01-01', '2024-12-31'),
        #'Global Financial Crisis': ('2003-01-01', '2008-12-31'),
        'COVID-19 Recession': ('2016-01-01', '2020-12-31'),
        'Non-Crisis Period': ('2009-01-01', '2019-12-31')  # Between GFC and COVID-19
    }
}
