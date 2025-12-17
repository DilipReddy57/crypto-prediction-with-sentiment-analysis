# Cryptocurrency Prediction Project - Interview Preparation Guide

## 1. Project Overview & Abstract
**Goal:** predicting future cryptocurrency prices (specifically Close Price in INR) using a hybrid Machine Learning ensemble approach.

**Tech Stack:**
*   **Language:** Python
*   **Data Analysis:** Pandas, NumPy
*   **Machine Learning:** Scikit-Learn (Random Forest, MinMaxScaler), TensorFlow/Keras (LSTM, Bidirectional layers)
*   **Data Sources:** CoinGecko API, Yahoo Finance (`yfinance`), CryptoCompare (fallback)
*   **Technical Analysis:** `ta` library (Technical Analysis Library in Python)
*   **Sentiment Analysis:** NewsAPI, TextBlob
*   **Visualization:** Matplotlib, Seaborn
*   **UI:** `ipywidgets` (Interactive Jupyter Notebook interface)

## 2. Architecture & Data Flow

1.  **Data Ingestion Layer**:
    *   Tries to fetch data from **CoinGecko** first.
    *   **Failover Strategy**: If CoinGecko fails (rate limit/coin not found), it falls back to **Yahoo Finance**, then **CryptoCompare**.
    *   **Macro Factors**: Fetches S&P 500, Gold, DXY (Dollar Index), VIX (Volatility), and Fear & Greed Index to provide market context.

2.  **Feature Engineering Layer**:
    *   **Technical Indicators**: Calculates RSI, MACD, Bollinger Bands, SMA/EMA (50, 200), ATR, OBV, etc.
    *   **Sentiment**: Fetches news articles -> uses TextBlob to assign a polarity score (-1 to 1).

3.  **Model Layer (The "Ensemble")**:
    *   **Model A: LSTM (Long Short-Term Memory)**: Deep learning model good for time-series sequences. Uses Bidirectional layers to look at past and future context in the training window.
    *   **Model B: Random Forest Regressor**: Ensemble of decision trees. Captures non-linear relationships in a simpler way than neural networks.
    *   **Weighted Average**: Final Prediction = `(0.7 * LSTM_Prediction) + (0.3 * RF_Prediction)`.

4.  **Prediction Layer**:
    *   Uses a "sliding window" approach.
    *   Predicts $t+1$, adds it to history, predicts $t+2$, and so on.

---

## 3. Detailed Approach & Key Functions

### A. Data Fetching (`fetch_crypto_data`, `fetch_crypto_data_multi_source`)
*   **Robustness**: The code explicitly handles `429` (Rate Limit) errors by sleeping and retrying with fewer days.
*   **Synthetic Data Generation (Critical Point)**:
    *   *Code snippet:* `df['High'] = df['Close'] * (1 + np.random.uniform(0, 0.01...))`
    *   *Explanation:* If OHLC (Open/High/Low) data is missing from an API, the code *synthetically generates it* by adding random noise to the Close price.
    *   *Interview Note:* This is a "hack" to keep the pipeline running. In a production financial system, this is risky because it invents data.

### B. Feature Engineering (`add_technical_indicators`)
*   Uses the `ta` library to add over 20 indicators.
*   **Handling NaNs**: Uses `bfill` (backward fill) and `ffill` (forward fill) to remove `NaN` values resulting from rolling windows (e.g., a 200-day moving average is NaN for the first 199 days).

### C. The Model (`train_ensemble_model`)
*   **Scaling**: Uses `MinMaxScaler(0, 1)`. Neural networks converge faster with scaled data.
*   **LSTM Architecture**:
    *   `Bidirectional(LSTM(64))` -> `Dropout(0.3)` -> `LSTM(32)` -> ...
    *   **Dropout**: Randomly ignores neurons during training to prevent **overfitting**.
    *   **Early Stopping**: Stops training if validation loss doesn't improve for 10 epochs.
*   **Random Forest**:
    *   Takes the flattened time-series window as input.
    *   Provides a "second opinion" to the LSTM.

### D. The Prediction Loop (`make_ensemble_prediction`)
*   **The "Recursive" Problem**: To predict price 5 days from now, you need the price 4 days from now.
*   **Solution**: The code predicts Day 1, then *assumes that prediction is fact*, feeds it back in to predict Day 2.
*   **Feature Estimation**: For features like RSI or SMA in the future, the code uses simple heuristics (e.g., "if price goes up, nudge RSI up").
    *   *Critique*: This leads to **error accumulation**. The further out you predict, the less reliable it becomes.

---

## 4. Common Errors & How to Tackle Them

| Error / Challenge | How the Code Tackles It | Conceptual Fix / Interview Answer |
| :--- | :--- | :--- |
| **API Rate Limits (429)** | `time.sleep(1)` and retries with fewer days (e.g., 90 instead of 365). | "Implement exponential backoff or use a paid API key with higher limits." |
| **Missing Data (NaN)** | Checks for missing columns; uses `bfill`/`ffill`. | "Interpolation is better than dropping data in time series. For financial data, forward fill (propagate last known price) is standard." |
| **Overfitting** | Uses `Dropout` layers and `EarlyStopping`. | "We can also use L1/L2 regularization or reduce model complexity (fewer layers/neurons)." |
| **Vanishing Gradient** | LSTM is specifically designed to solve this (vs standard RNNs). | "LSTMs use gates (input, forget, output) to maintain long-term dependencies." |
| **Look-ahead Bias** | Code carefully shifts data (`df['Open'] = df['Close'].shift(1)`). | "Ensure validation sets strictly follow chronological order (no random shuffling of time series)." |

---

## 5. Probable Interview Questions

### Conceptual / ML
**Q: Why use an Ensemble of LSTM and Random Forest?**
*   *A:* LSTM captures sequential, temporal patterns (time dependency). Random Forest is great at capturing complex, non-linear relationships between features at a specific snapshot. Combining them (Stacking/Blending) often reduces variance and improves generalization.

**Q: What is the risk of your "Recursive Prediction" strategy?**
*   *A:* Error accumulation. If the model is 1% off on Day 1, that wrong value is used to calculate features for Day 2, potentially leading to 2% error, and so on. For long-term forecasts, direct multi-step output (predicting vectors) might be better than recursive steps.

**Q: How do you handle Stationarity in time series?**
*   *A:* Financial data is non-stationary (trends change). The code uses `MinMaxScaler`, which helps, but doesn't fully solve it. A rigorous approach would be to predict *returns* (percentage change) or *differenced* data rather than raw absolute prices.

**Q: Explain the `Dropout` layer.**
*   *A:* It prevents overfitting by randomly setting a fraction of input units to 0 at each update during training time. It forces the network to learn redundant representations.

### Code / Python
**Q: Why do you use `warnings.filterwarnings`?**
*   *A:* To suppress `SettingWithCopyWarning` from Pandas. *Caveat:* In a professional setting, we should fix the code (use `.loc` or `.copy()`) rather than silencing the warning.

**Q: How would you deploy this?**
*   *A:* The current script uses `ipywidgets` (Jupyter). For production, I would wrap the `predict` function in a **FastAPI/Flask** backend and serve a React/Vue frontend. I'd set up a daily Cron job to retrain the model with the latest data.

### Domain / Crypto
**Q: Why include "Bitcoin Dominance" or "S&P 500"?**
*   *A:* Crypto markets don't exist in a vacuum. BTC Dominance indicates altcoin season vs. Bitcoin season. S&P 500 represents global risk appetite; when stocks fall, high-risk assets like crypto often fall too (correlation).

---

## 6. Critical Improvements (If asked "What would you change?")
1.  **Remove Synthetic Data**: If API lacks Open/High/Low, either pay for a better API or drop those features. Don't invent `High = Close * 1.01`.
2.  **Predict Returns, Not Price**: Predicting raw prices (e.g., 60,000 to 65,000) is harder for NNs than predicting +2% or -1%.
3.  **Better Sentiment**: `TextBlob` is too simple. Use **BERT** or **FinBERT** for context-aware sentiment analysis.
4.  **Backtesting**: The code splits Train/Test, but a true "Walk-Forward Validation" backtest would be more rigorous for a trading bot.
