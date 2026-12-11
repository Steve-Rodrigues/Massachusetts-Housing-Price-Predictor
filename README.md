# Massachusetts House Price Prediction Model

A machine learning model that predicts sale prices for houses in Massachusetts from Zillow listing data. It combines property details, location, school, walkability and climate-risk features, and sale history.

The final model is a tuned gradient boosting regressor. On held-out homes, half its predictions land within **11.9%** of the true price, compared with 42.4% for a median-price baseline. It also gives each prediction an 80% confidence range.

## Results (held-out test set: 1,658 homes)

| Model | MAE | RMSE | Median abs. error | Median % off | R² |
|---|---|---|---|---|---|
| Dummy (median price) | $766,672 | $2,008,517 | $300,000 | 42.4% | -0.06 |
| Linear regression | $361,829 | $1,257,952 | $125,330 | 17.8% | 0.58 |
| Random forest | $310,459 | $1,044,153 | $92,366 | 13.0% | 0.71 |
| Gradient boosting (untuned) | $322,681 | $1,116,367 | $109,049 | 15.5% | 0.67 |
| Hist gradient boosting (untuned) | $297,979 | $1,047,089 | $93,027 | 13.2% | 0.71 |
| Hist gradient boosting (tuned) | $283,809 | $1,009,568 | $83,307 | 12.2% | 0.73 |
| **Gradient boosting (tuned)** | **$263,019** | **$919,046** | **$83,322** | **11.9%** | **0.78** |

- **66% lower MAE** than the median-price baseline.
- **Not overfit**: the cross-validation and test results match closely (12.6% vs. 11.9% median error, R² 0.78 in both).
- **70% of predictions fall within 20%** of the true price, compared with 35% for pricing every home at its town's median.

### Error by price range

| Price range | Homes | Median % off | Median abs. error |
|---|---|---|---|
| Under $500K | 429 | 12.6% | $42,533 |
| $500K – $1M | 725 | 9.9% | $68,329 |
| $1M – $2M | 289 | 13.1% | $183,814 |
| $2M – $5M | 163 | 19.6% | $481,685 |
| $5M+ | 52 | 24.1% | $1,863,757 |

The model is most accurate for typical homes. Most of the error comes from rare luxury properties, which it consistently underpredicts because the training data has few of them.

### Prediction interval

Each prediction comes with an 80% range of **±27.1%**, set from the 80th percentile of the out-of-fold percentage errors. On the test set, **81.5%** of true prices fell inside that range, so the range holds up on unseen data. The exception is the $5M+ segment, where coverage drops to about 60%.

### Most important features (permutation importance)

Square footage (21%) matters most, followed by bathrooms (10%) and region (8%). Five of the top ten features are location-based (region, latitude, longitude, distance to Boston, nearby cities), and together they matter about as much as square footage. Engineered features such as last sold price and distance to Boston rank in the top six.

## Data

- About 9,000 Massachusetts listings from a Zillow listings dataset (`housing.csv`), and 8,288 homes after cleaning (`housing_clean.csv`)
- Prices are capped at $30M, and implausibly low prices are dropped

## Approach

**Cleaning (`cleaning.py`).** Text fields such as walk, bike and transit scores, school distances and climate-risk ratings are parsed into numbers. Square footage, lot size, parking and year built are cleaned, and impossible values are removed.

**Feature engineering:**
- **Geocoding**: each address is converted to latitude and longitude with the [US Census Geocoder](https://geocoding.geo.census.gov/) batch API, and the results are cached in `census_*_results.csv` so the API doesn't need to be called again
- **Distances** to Boston and Worcester
- **Sale history**: last sold price and year, number of times sold, and number of price changes
- **Multi-hot encoding** of the most common interior features and appliances
- **Ratios** such as baths per bedroom and lot size per square foot

**Modeling pipeline.** A scikit-learn `Pipeline` with a `ColumnTransformer`:
- Median imputation for missing numeric values
- Log transforms for skewed features (square footage, lot size, last sold price, distances), then scaling
- Target encoding for high-cardinality fields: region, the three school names, and nearby cities
- One-hot encoding for property type

The model trains on log(price) to handle the heavy right skew, and predictions are converted back to dollars.

**Model selection.** All models were compared with 5-fold cross-validation, alongside two baselines: the overall median price and each region's median price. Tuning used `RandomizedSearchCV`. The tuned gradient boosting model did best in cross-validation and was chosen as the final model.

**Business value.** The notebook ends with an estimate of the model's value as a pricing tool. Using the share of predictions within 20% of the true price, it works out to about **$35K per year**, compared with a loss for the town-median rule. Break-even accuracy is 59%.

## Repository layout

| File | What it is |
|---|---|
| `eda_cleaning.ipynb` | Exploratory analysis, cleaning decisions and geocoding. Saves `housing_clean.csv` at the end |
| `house_price_notebook.ipynb` | Modeling: baselines, model comparison, tuning, test evaluation, error analysis, plots |
| `cleaning.py` | The full cleaning and feature engineering function (`clean_data`) |
| `housing.csv` | Raw Zillow listings |
| `housing_clean.csv` | Cleaned, model-ready data |
| `census_raw_results.csv`, `census_retry_results.csv` | Cached geocoding results |
| `gb_search_results.pkl` | Saved gradient boosting search results, so tuning doesn't have to rerun |

## How to run

1. Install Python 3.11+ and the libraries. `TargetEncoder` needs scikit-learn 1.4 or newer.
   ```
   pip install pandas numpy scikit-learn matplotlib requests jupyter
   ```
2. Optional: run `eda_cleaning.ipynb` to rebuild `housing_clean.csv`. It uses the cached geocoding results, so it doesn't call the Census API.
3. Run `house_price_notebook.ipynb` top to bottom. The gradient boosting search loads from `gb_search_results.pkl` if that file exists.

## Limitations

- Luxury homes ($5M+) are underrepresented, which leads to large dollar errors and weaker interval coverage in that range.
- The data is a single snapshot of Zillow listings. It doesn't model market trends over time.
- Listing data is less reliable than recorded sale prices, and some fields are entered by agents and may be inconsistent.
