# Financial Market Analytics (Power BI Project)

## Overview
This repository contains the data preparation pipeline for a comprehensive Power BI financial analytics dashboard. Rather than doing prediction directly in Python, the Python script primarily focuses on deep data cleansing, structuring, and complex feature engineering (like moving averages and volatility indicators). The final processed dataset is then consumed by Power BI to generate interactive visual insights.

## Project Structure
* `input_dataset/` : Contains the raw unstructured/semi-structured CSVs (e.g., `raw_historical_stock_prices.csv`).
* `output_dataset/` : The destination for the processed data ready for Power BI consumption.
* `src/` : Python scripts for data cleaning and transformation.
* `visualization/` : Folder designed to store your final `.pbix` Power BI reporting files.

## Power BI Dashboard Focus Areas
The parsed dataset exports various calculated fields that perfectly address the specified dashboard criteria:
1. **Stock Price Trend**: Uses the cleaned `close`, `high`, `low`, and `open` fields.
2. **Top Performing Companies**: Leverage `Daily_Return_%` to find top movers, or build cumulative return visuals.
3. **Trading Volume Analysis**: Evaluates `volume` against `Volume_MA_20` bounds.
4. **Moving Averages (MA)**: Seamlessly charts `MA_10` & `MA_50` to evaluate long/short term cross-overs.
5. **Volatility Comparison**: Utilizes the `Volatility_30d` field to pinpoint the most/least risky stock variants.

## How to run
1. Activate your virtual environment: `.\venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the Python data prep job: `python src\data_preprocessing.py`. 
    - You can also specify custom data locations by running: `python src\data_preprocessing.py --input path/to/input.csv --output path/to/output.csv`
4. Connect your BI tool to the resulting CSV output found in `output_dataset/enriched_stock_data.csv`.

Enjoy visualizing!
