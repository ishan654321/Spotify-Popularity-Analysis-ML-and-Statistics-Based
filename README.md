# Spotify Song Popularity Prediction: A Data Science Exploration

## Project Overview
In the modern music industry, what truly drives a song to the top of the Spotify charts? Is it the perfect tempo, a specific musical key, or simply the established fame of the artist? 

This project analyzes a dataset of over 400,000 Spotify tracks to uncover the actual drivers of streaming success. By pairing advanced machine learning techniques (**XGBoost**) with rigorous statistical validation (**OLS Linear Regression** and **Variance Inflation Factor** testing), this analysis separates persistent musical myths from the mathematical realities of modern listener behavior.

## Technical Stack
* **Language:** Python
* **Data Manipulation & Analysis:** `pandas`, `numpy`
* **Machine Learning:** `scikit-learn`, `xgboost`
* **Statistical Modeling:** `statsmodels` 

---

## Key Findings & Strategic Insights

### 1. Fame Outranks Audio Features
Our initial predictive modeling using XGBoost revealed a fascinating truth about modern streaming: intrinsic audio features—such as tempo, energy, or acousticness—are largely secondary when predicting a hit. The algorithm heavily prioritized metadata. An artist's existing popularity and the recency of the track's release were the undisputed drivers of streaming volume, demonstrating that an artist's established brand essentially guarantees a baseline of engagement regardless of the song's specific sound.

### 2. Navigating the Multicollinearity Trap
To mathematically validate our XGBoost findings, we applied traditional Ordinary Least Squares (OLS) regression. However, the initial statistical model produced contradictory results, such as suggesting that a high follower count negatively impacted a song's popularity. 

To diagnose this, we conducted a **Variance Inflation Factor (VIF)** test, which uncovered severe overlaps in our data:
* **Brand Redundancy:** "Artist Followers" and "Artist Popularity" were 93% correlated, confusing the model's coefficient assignment.
* **Audio Overlaps:** A track's "Energy" score heavily overlapped with both its "Loudness" and "Acousticness."

### 3. Cleaned Statistical Reality
By strategically dropping the redundant variables (Followers and Energy), we successfully stabilized the model without sacrificing its predictive power (maintaining an R-squared of 0.569). With a clean mathematical foundation, the model proved several key industry trends:
* **The Musical Key Myth:** The specific musical key of a song has absolutely no statistically significant impact on its popularity (p > 0.05).
* **Genre Preferences:** Modern streaming audiences heavily favor Rap and Hip-Hop (which receive a significant popularity boost in the model) while largely penalizing Classical music.
* **The "Speechiness" Penalty:** Tracks with high levels of spoken word, such as album interludes or audiobooks, receive a heavy mathematical penalty, confirming that listeners actively skip non-melodic tracks on music playlists.

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/spotify-popularity-prediction.git](https://github.com/yourusername/spotify-popularity-prediction.git)
cd spotify-popularity-prediction
```

### 2. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost statsmodels
```

### 3. Explore the Notebook
Open `Spotify_Popularity_Analysis.ipynb` in Jupyter Notebook or Google Colab. The notebook walks step-by-step through data cleaning, XGBoost predictive modeling, VIF multicollinearity diagnosis, and final OLS regression interpretation.

---

## Conclusion
This project highlights the importance of employing both predictive algorithms and traditional statistics in data science. While the **OLS model** successfully validated broad consumer behaviors—such as the rejection of spoken-word tracks—the **XGBoost model** proved vastly superior for real-world prediction. It gracefully navigated complex, overlapping variables to uncover the ultimate truth of the dataset: in the streaming era, an artist's brand is the strongest predictor of a hit.
