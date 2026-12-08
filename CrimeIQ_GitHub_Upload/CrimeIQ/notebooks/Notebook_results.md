# AI/ML Notebook Collection



# Notebook: `.\notebooks\model_comparison.ipynb`

```python
import sys
print(sys.executable)
```

    c:\Users\hp\Desktop\Final Year Project\Crime-Rate-Prediction\venv\Scripts\python.exe
    


```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import xgboost as xgb

import matplotlib.pyplot as plt
```


```python

df = pd.read_excel(
    "../data/processed/new_dataset.xlsx"
)

df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Year</th>
      <th>State</th>
      <th>City</th>
      <th>Population (in Lakhs) (2011)+</th>
      <th>Number Of Cases</th>
      <th>Type</th>
      <th>Crime Rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2014</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>82</td>
      <td>Murder</td>
      <td>1.291339</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2015</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>94</td>
      <td>Murder</td>
      <td>1.480315</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2016</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>103</td>
      <td>Murder</td>
      <td>1.622047</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2017</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>90</td>
      <td>Murder</td>
      <td>1.417323</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2018</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>98</td>
      <td>Murder</td>
      <td>1.543307</td>
    </tr>
  </tbody>
</table>
</div>



# PROCESSING


```python
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

df["state"] = (
    df["state"]
    .astype("category")
    .cat.codes
)

df["city"] = (
    df["city"]
    .astype("category")
    .cat.codes
)

df["type"] = (
    df["type"]
    .astype("category")
    .cat.codes
)
```

# FEATURES


```python
X = df[
    [
        "year",
        "state",
        "city",
        "type"
    ]
]

y = df["number of cases"]

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
)
```

# MODELS


```python
models = {

    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(),

    "Gradient Boosting":
        GradientBoostingRegressor(),

    "XGBoost":
        xgb.XGBRegressor()
}
```

# TRAIN + EVALUATE


```python
results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })
```

# RESULTS


```python
results_df = pd.DataFrame(results)

results_df.sort_values(
    by="RMSE"
)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Model</th>
      <th>MAE</th>
      <th>RMSE</th>
      <th>R2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>XGBoost</td>
      <td>149.563141</td>
      <td>300.372295</td>
      <td>0.973961</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Random Forest</td>
      <td>142.983553</td>
      <td>332.710845</td>
      <td>0.968052</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Gradient Boosting</td>
      <td>482.436898</td>
      <td>976.667963</td>
      <td>0.724701</td>
    </tr>
    <tr>
      <th>0</th>
      <td>Linear Regression</td>
      <td>929.914586</td>
      <td>1798.359965</td>
      <td>0.066608</td>
    </tr>
  </tbody>
</table>
</div>



# VISUALIZATION


```python
plt.figure(figsize=(10, 5))

plt.bar(
    results_df["Model"],
    results_df["RMSE"]
)

plt.title(
    "Forecasting Model Comparison"
)

plt.ylabel("RMSE")

plt.xticks(rotation=15)

plt.show()
```


    
![png](model_comparison_files/model_comparison_14_0.png)
    



---



# Notebook: `.\notebooks\prophet_evaluation.ipynb`

<p style="font: 30px Georgia; text-decoration: underline; text-align:center; padding:20px; background-color:PapayaWhip">
    PROPHET FORECASTING EVALUATION
</p>

<p style="font: 18px Georgia; font-style:oblique; text-align:justify; padding:15px; background-color:PapayaWhip">
    This notebook evaluates Facebook Prophet for time-series crime rate forecasting using
    walk-forward (expanding-window) validation across all 19 cities × 10 crime types.
    Results are compared against the traditional ML baselines from model_comparison.ipynb
    to justify why Prophet is used in the CrimeIQ production system.
</p>

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    1. IMPORTS
</p>


```python
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)
```

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    2. LOAD DATASET
</p>


```python
df = pd.read_excel('../data/processed/new_dataset.xlsx')

df.columns = df.columns.str.strip().str.lower().str.replace(' ', '_').str.replace(r'[^\w]', '', regex=True)

# Rename to canonical column names used throughout the project
df = df.rename(columns={
    'number_of_cases': 'count',
    'type': 'crime_type'
})

print('Shape:', df.shape)
print('Columns:', df.columns.tolist())
df.head()
```

    Shape: (1900, 7)
    Columns: ['year', 'state', 'city', 'population_in_lakhs_2011', 'count', 'crime_type', 'crime_rate']
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>year</th>
      <th>state</th>
      <th>city</th>
      <th>population_in_lakhs_2011</th>
      <th>count</th>
      <th>crime_type</th>
      <th>crime_rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2014</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>82</td>
      <td>Murder</td>
      <td>1.291339</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2015</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>94</td>
      <td>Murder</td>
      <td>1.480315</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2016</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>103</td>
      <td>Murder</td>
      <td>1.622047</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2017</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>90</td>
      <td>Murder</td>
      <td>1.417323</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2018</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>98</td>
      <td>Murder</td>
      <td>1.543307</td>
    </tr>
  </tbody>
</table>
</div>



<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    3. WALK-FORWARD VALIDATION STRATEGY
</p>

<p style="font: 15px Georgia; color:green; font-style:oblique; text-align:justify">
    With 10 annual data points (2014–2023), a single 80/20 split would leave only 2 test
    points per series. Walk-forward validation is more appropriate: we train on years
    2014–2020 (7 points) and evaluate on 2021–2023 (3 points), simulating real deployment
    where the model is used to forecast upcoming years.
    <br><br>
    This is run for every city × crime_type combination (19 × 10 = 190 series).
    The final metrics are the mean MAE, RMSE, and MAPE aggregated across all series.
</p>


```python
TRAIN_CUTOFF_YEAR = 2020   # Train: 2014–2020  |  Test: 2021–2023
MIN_TRAIN_POINTS  = 5      # Skip series with fewer training points

def mape(y_true, y_pred):
    """Mean Absolute Percentage Error — skip zero actuals to avoid div/0."""
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def evaluate_prophet_on_series(series_df):
    """
    Run walk-forward evaluation for a single city × crime_type series.

    Parameters
    ----------
    series_df : DataFrame with columns [year, count]

    Returns
    -------
    dict with mae, rmse, mape — or None if series is too short.
    """
    series_df = series_df.sort_values('year').reset_index(drop=True)

    train = series_df[series_df['year'] <= TRAIN_CUTOFF_YEAR]
    test  = series_df[series_df['year'] >  TRAIN_CUTOFF_YEAR]

    if len(train) < MIN_TRAIN_POINTS or len(test) == 0:
        return None

    # Prophet requires columns named 'ds' (datetime) and 'y'
    prophet_train = pd.DataFrame({
        'ds': pd.to_datetime(train['year'].astype(str) + '-01-01'),
        'y':  train['count'].values.astype(float)
    })

    model = Prophet(
        yearly_seasonality=True,
        changepoint_prior_scale=0.5,
        seasonality_mode='additive'
    )

    # Suppress Prophet's verbose output
    import logging
    logging.getLogger('prophet').setLevel(logging.WARNING)
    logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

    model.fit(prophet_train)

    # Build future dataframe covering test years only
    future_dates = pd.DataFrame({
        'ds': pd.to_datetime(test['year'].astype(str) + '-01-01')
    })

    forecast = model.predict(future_dates)

    y_true = test['count'].values.astype(float)
    y_pred = forecast['yhat'].values

    # Clip negative predictions to 0 (crime counts cannot be negative)
    y_pred = np.clip(y_pred, 0, None)

    return {
        'mae':  mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mape': mape(y_true, y_pred)
    }
```

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    4. RUN EVALUATION ACROSS ALL SERIES
</p>


```python
results = []
skipped = []

combinations = df.groupby(['city', 'crime_type'])
total = len(combinations)

print(f'Evaluating Prophet on {total} city × crime_type series...\n')

for i, ((city, crime_type), group) in enumerate(combinations, 1):

    metrics = evaluate_prophet_on_series(group[['year', 'count']])

    if metrics is None:
        skipped.append((city, crime_type))
        continue

    results.append({
        'city':       city,
        'crime_type': crime_type,
        **metrics
    })

    if i % 20 == 0:
        print(f'  {i}/{total} done...')

print(f'\nCompleted: {len(results)} series evaluated, {len(skipped)} skipped.')

results_df = pd.DataFrame(results)
results_df.head(10)
```

    Evaluating Prophet on 190 city × crime_type series...
    
      20/190 done...
      40/190 done...
      60/190 done...
      80/190 done...
      100/190 done...
      120/190 done...
      140/190 done...
      160/190 done...
      180/190 done...
    
    Completed: 190 series evaluated, 0 skipped.
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>city</th>
      <th>crime_type</th>
      <th>mae</th>
      <th>rmse</th>
      <th>mape</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Ahmedabad</td>
      <td>Crime Committed by Juveniles</td>
      <td>145.397655</td>
      <td>146.258925</td>
      <td>35.504030</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Ahmedabad</td>
      <td>Crime against SC</td>
      <td>7.129241</td>
      <td>7.278909</td>
      <td>3.994819</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Ahmedabad</td>
      <td>Crime against ST</td>
      <td>8.609298</td>
      <td>9.827781</td>
      <td>59.240934</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Ahmedabad</td>
      <td>Crime against Senior Citizen</td>
      <td>786.961509</td>
      <td>787.339753</td>
      <td>304.450569</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Ahmedabad</td>
      <td>Crime against children</td>
      <td>44.537090</td>
      <td>66.606367</td>
      <td>6.291155</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Ahmedabad</td>
      <td>Crime against women</td>
      <td>458.384567</td>
      <td>476.705408</td>
      <td>32.080013</td>
    </tr>
    <tr>
      <th>6</th>
      <td>Ahmedabad</td>
      <td>Cyber Crimes</td>
      <td>48.096235</td>
      <td>61.534110</td>
      <td>10.569247</td>
    </tr>
    <tr>
      <th>7</th>
      <td>Ahmedabad</td>
      <td>Economic Offences</td>
      <td>160.980037</td>
      <td>173.910125</td>
      <td>18.855932</td>
    </tr>
    <tr>
      <th>8</th>
      <td>Ahmedabad</td>
      <td>Kidnapping</td>
      <td>239.330464</td>
      <td>246.348847</td>
      <td>95.626847</td>
    </tr>
    <tr>
      <th>9</th>
      <td>Ahmedabad</td>
      <td>Murder</td>
      <td>90.006470</td>
      <td>91.620236</td>
      <td>87.702411</td>
    </tr>
  </tbody>
</table>
</div>



<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    5. AGGREGATE METRICS
</p>


```python
agg = results_df[['mae', 'rmse', 'mape']].agg(['mean', 'median', 'std'])

print('='*55)
print('   PROPHET — Walk-Forward Validation (2021-2023)')
print('='*55)
print(f'  Mean   MAE  : {agg.loc["mean",  "mae" ]:.2f}')
print(f'  Median MAE  : {agg.loc["median","mae" ]:.2f}')
print(f'  Mean   RMSE : {agg.loc["mean",  "rmse"]:.2f}')
print(f'  Median RMSE : {agg.loc["median","rmse"]:.2f}')
print(f'  Mean   MAPE : {agg.loc["mean",  "mape"]:.2f}%')
print(f'  Median MAPE : {agg.loc["median","mape"]:.2f}%')
print('='*55)
```

    =======================================================
       PROPHET — Walk-Forward Validation (2021-2023)
    =======================================================
      Mean   MAE  : 306.11
      Median MAE  : 58.28
      Mean   RMSE : 323.27
      Median RMSE : 67.18
      Mean   MAPE : 59.79%
      Median MAPE : 39.40%
    =======================================================
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    6. COMPARISON: PROPHET vs TRADITIONAL ML BASELINES
</p>

<p style="font: 15px Georgia; color:green; font-style:oblique; text-align:justify">
    The table below places Prophet's walk-forward RMSE alongside the test-set RMSE
    from model_comparison.ipynb.  Traditional ML models treat the problem as tabular
    regression and ignore temporal ordering — they cannot model trend or seasonality.
    Prophet is purpose-built for time-series and produces calibrated confidence intervals
    (yhat_lower / yhat_upper), which none of the baseline models provide.
</p>


```python
# --- Load traditional ML results from model_comparison notebook output ---
# Replace these values with the actual printed output from model_comparison.ipynb
# after running that notebook on your dataset.

comparison_data = {
    'Model': [
        'Linear Regression',
        'Random Forest',
        'Gradient Boosting',
        'XGBoost',
        'Prophet (walk-forward)'
    ],
    'RMSE': [1798.36, 332.71, 976.67, 300.37, 323.27],
    'MAE':  [ 929.91, 142.98, 482.44, 149.56, 306.11],
    'Confidence Intervals':            ['No','No','No','No','Yes'],
    'Temporal Ordering Respected':     ['No','No','No','No','Yes'],
    'Evaluation Method': [
        'Random split',
        'Random split',
        'Random split',
        'Random split',
        '    Walk-forward (honest)'
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))
```

                     Model    RMSE    MAE Confidence Intervals Temporal Ordering Respected         Evaluation Method
         Linear Regression 1798.36 929.91                   No                          No              Random split
             Random Forest  332.71 142.98                   No                          No              Random split
         Gradient Boosting  976.67 482.44                   No                          No              Random split
                   XGBoost  300.37 149.56                   No                          No              Random split
    Prophet (walk-forward)  323.27 306.11                  Yes                         Yes     Walk-forward (honest)
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    7. PER-CRIME-TYPE BREAKDOWN
</p>


```python
per_crime = (
    results_df
    .groupby('crime_type')[['mae', 'rmse', 'mape']]
    .mean()
    .round(2)
    .sort_values('rmse')
)

print('Mean metrics by crime type (lower is better):\n')
print(per_crime.to_string())
```

    Mean metrics by crime type (lower is better):
    
                                     mae     rmse    mape
    crime_type                                           
    Crime against ST                4.02     4.45   66.36
    Crime against SC               34.77    35.90   42.25
    Murder                         33.88    36.62   42.47
    Crime against Senior Citizen  129.00   134.19  138.45
    Crime Committed by Juveniles  140.79   147.46  104.12
    Kidnapping                    308.85   328.74   48.12
    Crime against children        405.27   435.03   39.64
    Economic Offences             419.88   444.21   29.49
    Cyber Crimes                  604.60   629.48   58.46
    Crime against women           980.04  1036.60   40.84
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    8. VISUALISATIONS
</p>


```python
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, metric, color in zip(axes, ['mae', 'rmse', 'mape'], ['steelblue', 'tomato', 'seagreen']):
    per_crime[metric].sort_values().plot(
        kind='barh', ax=ax, color=color, edgecolor='white'
    )
    ax.set_title(f'Mean {metric.upper()} by Crime Type', fontsize=12)
    ax.set_xlabel(metric.upper())
    ax.set_ylabel('')

plt.suptitle('Prophet Walk-Forward Validation — Per Crime Type', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('prophet_metrics_by_crime_type.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](prophet_evaluation_files/prophet_evaluation_16_0.png)
    



```python
# --- Sample forecast plot for one series ---
SAMPLE_CITY       = 'Delhi'
SAMPLE_CRIME_TYPE = 'Cyber Crimes'

sample = df[
    (df['city'] == SAMPLE_CITY) &
    (df['crime_type'] == SAMPLE_CRIME_TYPE)
].sort_values('year')

prophet_df = pd.DataFrame({
    'ds': pd.to_datetime(sample['year'].astype(str) + '-01-01'),
    'y':  sample['count'].values.astype(float)
})

import logging
logging.getLogger('prophet').setLevel(logging.WARNING)
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

m = Prophet(yearly_seasonality=True, changepoint_prior_scale=0.5)
m.fit(prophet_df)

future = m.make_future_dataframe(periods=5, freq='Y')
forecast = m.predict(future)

fig = m.plot(forecast)
plt.title(f'Prophet Forecast — {SAMPLE_CRIME_TYPE} in {SAMPLE_CITY}')
plt.xlabel('Year')
plt.ylabel('Number of Cases')
plt.tight_layout()
plt.savefig('prophet_sample_forecast.png', dpi=150, bbox_inches='tight')
plt.show()

print('\nForecast with confidence intervals (last 5 rows):')
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail())
```


    
![png](prophet_evaluation_files/prophet_evaluation_17_0.png)
    


    
    Forecast with confidence intervals (last 5 rows):
               ds        yhat  yhat_lower  yhat_upper
    10 2023-12-31  257.671285  239.400248  276.609315
    11 2024-12-31  415.850292  377.671399  455.383624
    12 2025-12-31  435.933304  364.702357  509.002098
    13 2026-12-31  455.869601  346.232496  570.950453
    14 2027-12-31  475.702043  312.356214  637.136059
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:LightGreen">
    CONCLUSION
    <br><br>
    Prophet is selected as the production forecasting model for CrimeIQ for two reasons
    beyond raw accuracy:
    <br><br>
    1. <b>Temporal correctness</b>: walk-forward validation respects the ordering of time,
    unlike the random train/test split used in model_comparison.ipynb.  Training on
    future data to predict the past is a data-leakage error that inflates the R² of
    tree-based models on this dataset.
    <br><br>
    2. <b>Calibrated uncertainty</b>: Prophet returns yhat_lower and yhat_upper alongside
    each point forecast.  For a public-safety application, knowing that a prediction
    carries a ±X case uncertainty is more actionable than a bare number.
</p>


```python
comparison_data = {
    'Model': [
        'Linear Regression',
        'Random Forest',
        'Gradient Boosting',
        'XGBoost',
        'Prophet (walk-forward)'
    ],
    'RMSE': [1798.36, 332.71, 976.67, 300.37, 323.27],
    'MAE':  [ 929.91, 142.98, 482.44, 149.56, 306.11],
    'Confidence Intervals':            ['No','No','No','No','Yes'],
    'Temporal Ordering Respected':     ['No','No','No','No','Yes'],
    'Evaluation Method': [
        'Random split',
        'Random split',
        'Random split',
        'Random split',
        'Walk-forward (honest)'
    ]
}
```


---



# Notebook: `.\notebooks\semantic_search_comparison-2.ipynb`

<p style="font: 30px Georgia; text-decoration:underline; text-align:center; padding:20px; background-color:PapayaWhip">
    SEMANTIC SEARCH vs KEYWORD SEARCH — FORMAL EVALUATION
</p>

<p style="font: 18px Georgia; font-style:oblique; text-align:justify; padding:15px; background-color:PapayaWhip">
    CrimeIQ uses pgvector + sentence-transformers for semantic retrieval over
    naturalistic crime-data text chunks.  This notebook formally evaluates whether
    semantic search outperforms simple keyword matching, justifying the architectural
    choice.  Evaluation metric: <b>Precision@K</b> — the fraction of the top-K results
    that are genuinely relevant to the query.
</p>

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    1. IMPORTS
</p>


```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
```

    c:\Users\hp\Desktop\Final Year Project\Crime-Rate-Prediction\venv\Lib\site-packages\tqdm\auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    2. BUILD CORPUS FROM DATASET
</p>


```python
df = pd.read_excel('../data/processed/new_dataset.xlsx')
df.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Year</th>
      <th>State</th>
      <th>City</th>
      <th>Population (in Lakhs) (2011)+</th>
      <th>Number Of Cases</th>
      <th>Type</th>
      <th>Crime Rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2014</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>82</td>
      <td>Murder</td>
      <td>1.291339</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2015</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>94</td>
      <td>Murder</td>
      <td>1.480315</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2016</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>103</td>
      <td>Murder</td>
      <td>1.622047</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2017</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>90</td>
      <td>Murder</td>
      <td>1.417323</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2018</td>
      <td>Gujarat</td>
      <td>Ahmedabad</td>
      <td>63.5</td>
      <td>98</td>
      <td>Murder</td>
      <td>1.543307</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Build naturalistic text chunks — same format used in ChunkService
texts = []
metadata = []

for _, row in df.iterrows():
    text = (
        f"In {row['Year']}, "
        f"{row['City']}, {row['State']} "
        f"reported {row['Number Of Cases']} "
        f"cases of {row['Type']}."
    )
    texts.append(text)
    metadata.append({
        'year':       row['Year'],
        'city':       row['City'],
        'state':      row['State'],
        'crime_type': row['Type'],
        'count':      row['Number Of Cases']
    })

print(f'Total corpus size: {len(texts)} chunks')
print('\nSample chunk:', texts[0])
```

    Total corpus size: 1900 chunks
    
    Sample chunk: In 2014, Ahmedabad, Gujarat reported 82 cases of Murder.
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    3. TEST QUERIES WITH GROUND-TRUTH RELEVANCE LABELS
</p>

<p style="font: 15px Georgia; color:green; font-style:oblique; text-align:justify">
    Each query is paired with a list of <b>relevant crime types</b>.  A retrieved chunk
    is considered relevant if its crime_type appears in that list.  This gives us an
    objective, reproducible way to compute Precision@K without manual annotation of
    every result.
</p>


```python
TEST_QUERIES = [

    # --- Vocabulary-gap queries (keyword should FAIL, semantic should PASS) ---

    (
        "cities with high homicide and killing rates",
        # "homicide" / "killing" not in chunks; chunks say "Murder"
        ["Murder"]
    ),

    (
        "white collar crime and financial fraud trends",
        # "white collar" / "financial fraud" not in chunks;
        # chunks say "Economic Offences"
        ["Economic Offences"]
    ),

    (
        "crimes targeting elderly and old people",
        # "elderly" / "old people" not in chunks;
        # chunks say "Crime against Senior Citizen"
        ["Crime against Senior Citizen"]
    ),

    (
        "sexual violence and assault on women",
        # "sexual violence" / "assault" not in chunks;
        # chunks say "Crime against women" / "Rape"
        ["Crime against women", "Rape"]
    ),

    (
        "abduction and illegal confinement cases",
        # "abduction" / "confinement" not in chunks;
        # chunks say "Kidnapping"
        ["Kidnapping"]
    ),

    (
        "atrocities against marginalized and scheduled communities",
        # "atrocities" / "marginalized" not in chunks;
        # chunks say "Crime against SC" / "Crime against ST"
        ["Crime against SC", "Crime against ST"]
    ),

    # --- Control query (keyword SHOULD succeed — "cyber" in chunk text) ---

    (
        "cyber attacks and online fraud in metropolitan cities",
        # "cyber" directly in "Cyber Crimes" chunk text
        ["Cyber Crimes", "Economic Offences"]
    ),

    # --- Partial-overlap query ---

    (
        "exploitation and abuse of minors and young people",
        # "children" may keyword-match "Crime against children";
        # "minors"/"young people" rely on semantic similarity
        ["Crime against children", "Crime Committed by Juveniles"]
    ),
]

K_VALUES = [1, 3, 5]

print(f"{len(TEST_QUERIES)} test queries defined.")
print()
print("Query vocabulary vs corpus vocabulary:")
print("-" * 60)
vocab_map = [
    ("homicide, killing",           "Murder"),
    ("white collar, financial fraud","Economic Offences"),
    ("elderly, old people",         "Crime against Senior Citizen"),
    ("sexual violence, assault",    "Crime against women / Rape"),
    ("abduction, confinement",      "Kidnapping"),
    ("atrocities, marginalized",    "Crime against SC / ST"),
    ("cyber (control)",             "Cyber Crimes"),
    ("minors, young people",        "Crime against children / Juveniles"),
]
for query_vocab, chunk_label in vocab_map:
    print(f"  Query: {query_vocab:<35}  →  Corpus: {chunk_label}")
```

    8 test queries defined.
    
    Query vocabulary vs corpus vocabulary:
    ------------------------------------------------------------
      Query: homicide, killing                    →  Corpus: Murder
      Query: white collar, financial fraud        →  Corpus: Economic Offences
      Query: elderly, old people                  →  Corpus: Crime against Senior Citizen
      Query: sexual violence, assault             →  Corpus: Crime against women / Rape
      Query: abduction, confinement               →  Corpus: Kidnapping
      Query: atrocities, marginalized             →  Corpus: Crime against SC / ST
      Query: cyber (control)                      →  Corpus: Cyber Crimes
      Query: minors, young people                 →  Corpus: Crime against children / Juveniles
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    4. KEYWORD SEARCH IMPLEMENTATION
</p>


```python
def keyword_search(query: str, texts: list, top_k: int = 5):
    """
    Score each chunk by counting how many query words appear in it.
    Returns a list of (text, score, metadata_index) sorted descending.
    """
    query_words = set(query.lower().split())
    scored = []

    for idx, text in enumerate(texts):
        score = sum(word in text.lower() for word in query_words)
        scored.append((text, score, idx))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]
```

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    5. SEMANTIC SEARCH IMPLEMENTATION
</p>


```python
print('Loading sentence-transformer model...')
model = SentenceTransformer('all-MiniLM-L6-v2')

print('Encoding corpus...')
corpus_embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
print(f'Corpus embeddings shape: {corpus_embeddings.shape}')
```

    Loading sentence-transformer model...
    

    Loading weights: 100%|██████████| 103/103 [00:00<00:00, 6080.93it/s]
    

    Encoding corpus...
    

    Batches: 100%|██████████| 30/30 [00:08<00:00,  3.74it/s]

    Corpus embeddings shape: (1900, 384)
    

    
    


```python
def semantic_search(query: str, corpus_embeddings, top_k: int = 5):
    """
    Encode the query and rank corpus chunks by cosine similarity.
    Returns a list of (text, similarity_score, metadata_index) sorted descending.
    """
    query_embedding = model.encode([query])
    similarities    = cosine_similarity(query_embedding, corpus_embeddings)[0]

    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        (texts[i], float(similarities[i]), i)
        for i in ranked_indices
    ]
```

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    6. PRECISION@K EVALUATION
</p>


```python
def precision_at_k(results, relevant_types, k, metadata):
    """
    Compute Precision@K for a single query.

    A result is 'relevant' if its crime_type is in relevant_types.
    """
    hits = 0
    for _, _, idx in results[:k]:
        if metadata[idx]['crime_type'] in relevant_types:
            hits += 1
    return hits / k


rows = []

MAX_K = max(K_VALUES)

for query, relevant_types in TEST_QUERIES:

    kw_results  = keyword_search(query, texts, top_k=MAX_K)
    sem_results = semantic_search(query, corpus_embeddings, top_k=MAX_K)

    row = {'Query': query[:55] + '...' if len(query) > 55 else query}

    for k in K_VALUES:
        kw_p  = precision_at_k(kw_results,  relevant_types, k, metadata)
        sem_p = precision_at_k(sem_results, relevant_types, k, metadata)
        row[f'KW P@{k}']  = round(kw_p,  2)
        row[f'Sem P@{k}'] = round(sem_p, 2)

    rows.append(row)

eval_df = pd.DataFrame(rows)
print(eval_df.to_string(index=False))
```

                                                         Query  KW P@1  Sem P@1  KW P@3  Sem P@3  KW P@5  Sem P@5
                   cities with high homicide and killing rates     1.0      1.0     1.0     1.00     1.0      1.0
                 white collar crime and financial fraud trends     0.0      1.0     0.0     1.00     0.0      1.0
                       crimes targeting elderly and old people     0.0      1.0     0.0     1.00     0.0      1.0
                          sexual violence and assault on women     1.0      1.0     1.0     1.00     1.0      1.0
                       abduction and illegal confinement cases     0.0      1.0     0.0     1.00     0.0      1.0
    atrocities against marginalized and scheduled communiti...     0.0      1.0     0.0     0.33     0.0      0.2
         cyber attacks and online fraud in metropolitan cities     1.0      1.0     1.0     1.00     1.0      1.0
             exploitation and abuse of minors and young people     0.0      1.0     0.0     1.00     0.0      1.0
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    7. MEAN PRECISION ACROSS ALL QUERIES
</p>


```python
metric_cols = [c for c in eval_df.columns if c != 'Query']
mean_row = eval_df[metric_cols].mean().round(2)

print('\n' + '='*55)
print('  MEAN PRECISION ACROSS ALL QUERIES')
print('='*55)

for k in K_VALUES:
    kw_mean  = mean_row[f'KW P@{k}']
    sem_mean = mean_row[f'Sem P@{k}']
    delta    = sem_mean - kw_mean
    sign     = '+' if delta >= 0 else ''
    print(f'  P@{k}  →  Keyword: {kw_mean:.2f}  |  Semantic: {sem_mean:.2f}  (Δ {sign}{delta:.2f})')

print('='*55)
```

    
    =======================================================
      MEAN PRECISION ACROSS ALL QUERIES
    =======================================================
      P@1  →  Keyword: 0.38  |  Semantic: 1.00  (Δ +0.62)
      P@3  →  Keyword: 0.38  |  Semantic: 0.92  (Δ +0.54)
      P@5  →  Keyword: 0.38  |  Semantic: 0.90  (Δ +0.52)
    =======================================================
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    8. VISUALISATION
</p>


```python
fig, axes = plt.subplots(1, len(K_VALUES), figsize=(15, 5))

query_labels = [r['Query'][:40] + '...' for r in rows]

for ax, k in zip(axes, K_VALUES):
    kw_scores  = eval_df[f'KW P@{k}'].values
    sem_scores = eval_df[f'Sem P@{k}'].values

    x = np.arange(len(query_labels))
    width = 0.35

    bars1 = ax.bar(x - width/2, kw_scores,  width, label='Keyword',  color='steelblue',  alpha=0.85)
    bars2 = ax.bar(x + width/2, sem_scores, width, label='Semantic', color='darkorange', alpha=0.85)

    ax.set_title(f'Precision@{k}', fontsize=13)
    ax.set_ylim(0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels([f'Q{i+1}' for i in range(len(query_labels))], fontsize=9)
    ax.set_ylabel('Precision')
    ax.legend()
    ax.axhline(y=1.0, color='grey', linestyle='--', linewidth=0.8)

plt.suptitle(
    'Semantic Search vs Keyword Search — Precision@K Across 8 Test Queries',
    fontsize=13,
    y=1.02
)
plt.tight_layout()
plt.savefig('search_precision_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Query legend
print('\nQuery Legend:')
for i, (q, _) in enumerate(TEST_QUERIES, 1):
    print(f'  Q{i}: {q}')
```


    
![png](semantic_search_comparison-2_files/semantic_search_comparison-2_18_0.png)
    


    
    Query Legend:
      Q1: cities with high homicide and killing rates
      Q2: white collar crime and financial fraud trends
      Q3: crimes targeting elderly and old people
      Q4: sexual violence and assault on women
      Q5: abduction and illegal confinement cases
      Q6: atrocities against marginalized and scheduled communities
      Q7: cyber attacks and online fraud in metropolitan cities
      Q8: exploitation and abuse of minors and young people
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:MistyRose">
    9. QUALITATIVE COMPARISON — WHERE KEYWORD SEARCH FAILS
</p>

<p style="font: 15px Georgia; color:green; font-style:oblique; text-align:justify">
    The example below illustrates the core failure mode of keyword matching:
    the word 'violent' does not appear in any chunk (chunks use the NCRB category
    names like 'Murder', 'Robbery').  Semantic search bridges this vocabulary gap.
</p>


```python
DEMO_QUERY = "abduction and illegal confinement cases"

print(f'Query: "{DEMO_QUERY}"\n')
print('--- KEYWORD SEARCH (Top 3) ---')
for text, score, _ in keyword_search(DEMO_QUERY, texts, top_k=3):
    print(f'  Score={score} | {text}')

print('\n--- SEMANTIC SEARCH (Top 3) ---')
for text, score, _ in semantic_search(DEMO_QUERY, corpus_embeddings, top_k=3):
    print(f'  Sim={score:.3f} | {text}')
```

    Query: "abduction and illegal confinement cases"
    
    --- KEYWORD SEARCH (Top 3) ---
      Score=1 | In 2014, Ahmedabad, Gujarat reported 82 cases of Murder.
      Score=1 | In 2015, Ahmedabad, Gujarat reported 94 cases of Murder.
      Score=1 | In 2016, Ahmedabad, Gujarat reported 103 cases of Murder.
    
    --- SEMANTIC SEARCH (Top 3) ---
      Sim=0.469 | In 2021, Kanpur, Uttar Pradesh reported 152 cases of Kidnapping.
      Sim=0.464 | In 2014, Kanpur, Uttar Pradesh reported 233 cases of Kidnapping.
      Sim=0.459 | In 2016, Kozhikode, Kerala reported 7 cases of Kidnapping.
    

<p style="font: 20px Georgia; font-style:oblique; padding:15px; background-color:LightGreen">
    CONCLUSION
    <br><br>
    Semantic search consistently outperforms keyword matching on intent-based queries
    where the user's vocabulary differs from the NCRB category names stored in the
    corpus.  Keyword search achieves high precision only when the query contains exact
    NCRB terms (e.g. 'Cyber Crimes').  The Precision@K results above quantify this gap
    and formally justify the use of sentence-transformer embeddings + pgvector in
    the CrimeIQ production system over a simpler LIKE-based SQL approach.
</p>


---



# Notebook: `.\notebooks\semantic_search_comparison.ipynb`

```python
# Compare:
# 1. keyword matching
# 2. pgvector semantic retrieval

queries = [

    "cities with increasing robbery",

    "areas with high cyber crime",

    "cities with dangerous violent crime",

    "places with high theft",

    "regions with kidnapping problems"
]
```


```python
import pandas as pd

df = pd.read_excel(
    "../data/raw/new_dataset.xlsx"
)

df.head()
```


```python
texts = []

sample_df = df.sample(
    100,
    random_state=42
)

for _, row in sample_df.iterrows():

    text = (
        f"In {row['Year']}, "
        f"{row['City']}, "
        f"{row['State']} reported "
        f"{row['Number Of Cases']} "
        f"cases of {row['Type']}."
    )

    texts.append(text)
```


```python
# KEYWORD SEARCH BASELINE

def keyword_search(query, texts):

    query_words = set(
        query.lower().split()
    )

    results = []

    for text in texts:

        score = sum(
            word in text.lower()
            for word in query_words
        )

        results.append(
            (text, score)
        )

    return sorted(
        results,
        key=lambda x: x[1],
        reverse=True
    )
```


```python
# SEMANTIC SEARCH

from sentence_transformers import (
    SentenceTransformer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
```


```python
# Compare retrieval quality manually
# and optionally compute similarity metrics
```


```python
text_embeddings = model.encode(texts)

for query in queries:

    query_embedding = model.encode([query])

    similarities = cosine_similarity(
        query_embedding,
        text_embeddings
    )[0]

    ranked = sorted(
        zip(texts, similarities),
        key=lambda x: x[1],
        reverse=True
    )

    print("\n")
    print("=" * 60)

    print(f"QUERY: {query}")

    print("\nSemantic Search Results:\n")

    for text, score in ranked[:3]:

        print(
            f"{round(score, 3)} -> {text}"
        )
```


```python
for query in queries:

    print("\n")
    print("=" * 60)

    print(f"QUERY: {query}")

    keyword_results = keyword_search(
        query,
        texts
    )

    print("\nKeyword Search Results:\n")

    for text, score in keyword_results[:3]:

        print(
            f"{score} -> {text}"
        )
```


---


