# Crypto Prediction Project

This project predicts cryptocurrency prices using an ensemble of LSTM (Deep Learning) and Random Forest models. It fetches data from multiple sources (CoinGecko, Yahoo Finance) and includes market sentiment analysis.

## Setup

1.  **Install Dependencies:**
    ```bash
    pip install numpy pandas matplotlib seaborn scikit-learn tensorflow yfinance ta newsapi-python textblob pycoingecko ipywidgets requests
    ```

2.  **Run the Project:**
    Since this project uses `ipywidgets`, it is best run in a **Jupyter Notebook**.
    *   Open `crypto_prediction_.ipynb` (or convert the `.py` script to a notebook).
    *   Run all cells.
    *   Use the interactive UI to select a coin and run predictions.

3.  **Command Line:**
    You can also run the script directly, though the UI components won't be interactive:
    ```bash
    python crypto_prediction_.py
    ```

## Features
*   **Multi-source Data Fetching:** Robust handling of API limits.
*   **Ensemble Model:** 70% LSTM + 30% Random Forest.
*   **Sentiment Analysis:** Integrates news sentiment into predictions.
*   **Technical Analysis:** Uses over 15 technical indicators (RSI, MACD, etc.).
