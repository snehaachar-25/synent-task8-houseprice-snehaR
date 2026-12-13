# synent-task8-houseprice-snehaR
House price prediction using Linear Regression, Decision Tree and Random Forest (Synent Task 8)

# House Price Prediction (Synent Task 8)

## Problem Statement
Predict the sale price of a house from its features (size, quality, location, age)
using machine learning, and compare Linear Regression, Decision Tree and Random Forest.

## Dataset
- Source: Kaggle, "House Prices - Advanced Regression Techniques"
  https://www.kaggle.com/c/house-prices-advanced-regression-techniques
- 1460 rows, 81 columns, target: `SalePrice`
- Issues: missing values (e.g. Alley, PoolQC, Fence), skewed target

## Approach
1. **Preprocessing:** dropped `Id` and columns with over 80% missing values; median
   imputation for numbers, most-frequent for categories; one-hot encoding; scaling.
2. **Target:** log-transformed `SalePrice` because it is right-skewed.
3. **Feature selection:** correlation analysis, then Random Forest importance; kept the top 15 features.
4. **Split:** 80/20 train/test, `random_state=42`.
5. **Models:** Linear Regression, Decision Tree (max_depth=8), Random Forest (300 trees).

## Results
| Model | RMSE | R² |
|---|---|---|
| Linear Regression | ... | ... |
| Decision Tree | ... | ... |
| Random Forest | ... | ... |

Best model: **...**, which explains about ...% of price variation, with a typical
error of about $... . Accuracy is not used because this is a regression problem;
RMSE and R² are the correct metrics.

![Actual vs predicted](images/7_actual_vs_predicted.png)

## How to Run
pip install -r requirements.txt
Open notebook.ipynb and run all cells.

## Author
Sneha R
