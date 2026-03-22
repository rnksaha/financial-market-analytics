import pandas as pd
import numpy as np
import os
import logging
import argparse

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class FinancialDataProcessor:
    """
    A class to orchestrate the cleaning, transformation, and 
    feature engineering of financial stock data for analytical dashboards.
    """
    def __init__(self, input_path: str, output_path: str):
        self.input_path = input_path
        self.output_path = output_path
        self.df = None

    def load_and_clean_data(self):
        """
        Ingests the raw CSV file and performs structural data cleansing.
        - Drops any rows containing empty/null values to avoid calculation errors.
        - Casts the 'date' string column to proper pandas datetime objects for time-series handling.
        - Sorts the dataset first by Stock 'Name' (alphabetically) and then by 'date' (chronologically)
          to ensure all subsequent rolling calculations remain tightly bound to each individual stock's timeline.
        """
        logger.info(f"Loading data from {self.input_path}...")
        self.df = pd.read_csv(self.input_path)
        
        logger.info("Cleaning data...")
        # Drop rows with missing values
        self.df = self.df.dropna()
        
        # Convert 'date' to datetime format for proper temporal sorting
        self.df['date'] = pd.to_datetime(self.df['date'])
        
        # Sort by Stock Name and chronologically by date
        self.df = self.df.sort_values(by=['Name', 'date'])
        
    def add_time_intelligence(self):
        """
        Expands the base datetime object into hierarchical components (Year, Month, Quarter, etc.).
        These columns are critical for Business Intelligence tools, allowing users to instantly
        drag-and-drop time slicers onto their dashboard without writing complex DAX formulas.
        """
        logger.info("Adding time intelligence columns...")
        self.df['Year'] = self.df['date'].dt.year
        self.df['Month'] = self.df['date'].dt.month
        self.df['Quarter'] = self.df['date'].dt.quarter
        self.df['DayOfWeek'] = self.df['date'].dt.day_name()
        self.df['WeekOfYear'] = self.df['date'].dt.isocalendar().week
        
    def add_price_action_features(self):
        """
        Calculates foundational risk and performance metrics based entirely on raw price action.
        - Daily Return: The day-over-day percentage change in closing price.
        - Cumulative Return: The aggregate growth of the stock from the earliest recorded date in the dataset.
        - Daily Range & Spread: Evaluates intra-day volatility by observing the distance between the day's high and low.
        - Gap %: Evaluates overnight volatility by comparing today's open to yesterday's close.
        """
        logger.info("Calculating Price Action & Returns...")
        # Daily Return Percentage
        self.df['Daily_Return_%'] = self.df.groupby('Name')['close'].pct_change() * 100
        
        # Cumulative Return per stock over the historical period
        self.df['Cumulative_Return'] = (1 + self.df['Daily_Return_%'].fillna(0) / 100).groupby(self.df['Name']).cumprod() - 1
        
        # Daily price spread (Volatility indicator for intraday)
        self.df['Daily_Range'] = self.df['high'] - self.df['low']
        self.df['Daily_Spread_%'] = (self.df['Daily_Range'] / self.df['open']) * 100
        
        # Gap percent (Open today vs Close yesterday)
        self.df['Prev_Close'] = self.df.groupby('Name')['close'].shift(1)
        self.df['Gap_%'] = ((self.df['open'] - self.df['Prev_Close']) / self.df['Prev_Close']) * 100

    def add_technical_indicators(self):
        """
        Applies advanced quantitative transformations to build predictive and momentum-based indicators:
        - SMA (Simple Moving Averages): 10, 50, and 200 day baselines used to determine macro trends.
        - MACD (Moving Avg Convergence Divergence): A momentum oscillator calculated by subtracting the 26-day EMA from the 12-day EMA.
        - Bollinger Bands: Identifies overbought/oversold conditions by charting 2 standard deviations away from a 20-day SMA.
        - RSI (Relative Strength Index): A 14-day momentum oscillator measuring the speed and change of price movements.
        - ATR (Average True Range): A highly accurate measure of market volatility interpreting exact price-range sizes.
        """
        logger.info("Calculating Technical Indicators (MAs, Volatility, Bollinger Bands, RSI, OBV)...")
        # Simple Moving Averages
        self.df['SMA_10'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=10, min_periods=1).mean())
        self.df['SMA_50'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=50, min_periods=1).mean())
        self.df['SMA_200'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=200, min_periods=1).mean())
        
        # Exponential Moving Averages 
        self.df['EMA_12'] = self.df.groupby('Name')['close'].transform(lambda x: x.ewm(span=12, adjust=False).mean())
        self.df['EMA_26'] = self.df.groupby('Name')['close'].transform(lambda x: x.ewm(span=26, adjust=False).mean())
        
        # MACD
        self.df['MACD'] = self.df['EMA_12'] - self.df['EMA_26']
        self.df['MACD_Signal'] = self.df.groupby('Name')['MACD'].transform(lambda x: x.ewm(span=9, adjust=False).mean())
        self.df['MACD_Histogram'] = self.df['MACD'] - self.df['MACD_Signal']
        
        # Bollinger Bands
        self.df['SMA_20'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=20, min_periods=1).mean())
        self.df['Rolling_STD_20'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=20, min_periods=1).std())
        self.df['BB_Upper'] = self.df['SMA_20'] + (self.df['Rolling_STD_20'] * 2)
        self.df['BB_Lower'] = self.df['SMA_20'] - (self.df['Rolling_STD_20'] * 2)
        
        # Volatility
        self.df['Volatility_30d'] = self.df.groupby('Name')['close'].transform(lambda x: x.rolling(window=30, min_periods=1).std())
        self.df['Historical_Vol_30d'] = self.df.groupby('Name')['Daily_Return_%'].transform(lambda x: x.rolling(window=30).std() * np.sqrt(252))

        # Relative Strength Index (RSI - 14 Days)
        delta = self.df.groupby('Name')['close'].diff()
        gain = (delta.where(delta > 0, 0)).fillna(0)
        loss = (-delta.where(delta < 0, 0)).fillna(0)
        
        avg_gain = gain.groupby(self.df['Name']).transform(lambda x: x.rolling(window=14, min_periods=1).mean())
        avg_loss = loss.groupby(self.df['Name']).transform(lambda x: x.rolling(window=14, min_periods=1).mean())
        
        rs = avg_gain / avg_loss
        self.df['RSI_14'] = 100 - (100 / (1 + rs))
        self.df['RSI_14'] = self.df['RSI_14'].fillna(50)  # Neutral fill for infinite or NA
        
        # Average True Range (ATR - 14 Days) proxy for volatility
        high_low = self.df['high'] - self.df['low']
        high_close = np.abs(self.df['high'] - self.df['Prev_Close'])
        low_close = np.abs(self.df['low'] - self.df['Prev_Close'])
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        self.df['TR'] = true_range
        self.df['ATR_14'] = self.df.groupby('Name')['TR'].transform(lambda x: x.rolling(window=14, min_periods=1).mean())
        
        # Rate of Change (ROC - 10 Days)
        self.df['ROC_10'] = self.df.groupby('Name')['close'].transform(lambda x: x.pct_change(periods=10) * 100)

    def add_volume_analysis(self):
        """
        Engineers metrics specifically tracking the flow of capital (trading volume):
        - Volume MA: A 20-day smoothed baseline of typical trading volume.
        - Volume Spike: A binary (1/0) trigger marking any day the volume exceeds 2x the standard average.
        - OBV (On-Balance Volume): A cumulative tally of positive/negative volume flow predicting changes in institutional sentiment.
        """
        logger.info("Calculating Volume Analysis...")
        self.df['Volume_MA_20'] = self.df.groupby('Name')['volume'].transform(lambda x: x.rolling(window=20, min_periods=1).mean())
        self.df['Is_Volume_Spike'] = (self.df['volume'] > (2 * self.df['Volume_MA_20'])).astype(int)
        
        # On-Balance Volume (OBV)
        obv_changes = np.where(self.df['close'] > self.df['Prev_Close'], self.df['volume'], 
                      np.where(self.df['close'] < self.df['Prev_Close'], -self.df['volume'], 0))
        self.df['OBV_Change'] = obv_changes
        self.df['OBV'] = self.df.groupby('Name')['OBV_Change'].cumsum()

    def process_and_save(self):
        """
        The main pipeline execution method. 
        Orchestrates all transformation steps, drops temporary variables that are useless 
        to the final BI dashboard, and persists the fully enriched dataset back to the filesystem.
        """
        self.load_and_clean_data()
        self.add_time_intelligence()
        self.add_price_action_features()
        self.add_technical_indicators()
        self.add_volume_analysis()
        
        # Drop temporary columns used for calculations to keep the output clean
        cols_to_drop = ['Prev_Close', 'TR', 'OBV_Change']
        self.df = self.df.drop(columns=[col for col in cols_to_drop if col in self.df.columns])
        
        logger.info(f"Data processing complete. Final processed shape: {self.df.shape}")
        logger.info(f"Saving to {self.output_path}...")
        
        self.df.to_csv(self.output_path, index=False)
        logger.info("Success! Dataset is ready for visualization tool import.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process financial stock data for analytical dashboards.")
    
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    default_input = os.path.join(BASE_DIR, 'input_dataset', 'raw_historical_stock_prices.csv')
    default_output = os.path.join(BASE_DIR, 'output_dataset', 'enriched_stock_data.csv')

    parser.add_argument(
        '--input', 
        type=str, 
        default=default_input,
        help='Path to the raw input CSV file.'
    )
    parser.add_argument(
        '--output', 
        type=str, 
        default=default_output,
        help='Destination path for the processed output CSV file.'
    )
    
    args = parser.parse_args()
    
    if os.path.exists(args.input):
        processor = FinancialDataProcessor(args.input, args.output)
        processor.process_and_save()
    else:
        logger.error(f"Error: {args.input} not found.")
