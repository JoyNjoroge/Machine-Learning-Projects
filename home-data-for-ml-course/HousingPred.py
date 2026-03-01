import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Lasso, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
import xgboost as xgb

# Step 1: Loading data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
# See the shape
# print("The train shape is: ", train.shape)
# print("The test shape is: ", test.shape)
# print("SalePrice skew:", train["SalePrice"].skew())
#sns.histplot(train["SalePrice"], kde=True)
#plt.show()

# Step 2: Data Cleaning
#Its too skewed so i can now use log transformation to reduce the skewness
# train["SalePrice"] = np.log1p(train["SalePrice"])
# sns.histplot(train["SalePrice"], kde=True)
# plt.show()
# print("The new skew is ", train["SalePrice"].skew())

# Outlier Detection
# plt.figure(figsize=(8,6))
# plt.scatter(train["GrLivArea"], train["SalePrice"])
# plt.xlabel("GrLivArea")
# plt.ylabel("Log SalePrice")
# plt.show()

# To see correlation
# print(train.corr(numeric_only=True)["SalePrice"].sort_values(ascending=False))

# Outler removal
train = train[train["GrLivArea"] < 4000]
# print(train.shape)
# print(train.head())

# Finding missing values
# missing = train.isnull().sum()
# missing = missing[missing > 0].sort_values(ascending=False)
# print(missing)

# --- HANDLING MISSING VALUES ---

# 1. Categorical: NA means "None" (verified by data_description.txt)
feat_none = [
    'PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu', 
    'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
    'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
    'MasVnrType'
]
for col in feat_none:
    train[col] = train[col].fillna('None')
    test[col] = test[col].fillna('None')

# 2. Numerical: NA means 0 (e.g., if no garage, the area/cars must be 0)
feat_zero = [
    'GarageYrBlt', 'GarageArea', 'GarageCars', 'BsmtFinSF1', 
    'BsmtFinSF2', 'BsmtUnfSF','TotalBsmtSF', 'BsmtFullBath', 
    'BsmtHalfBath', 'MasVnrArea'
]
for col in feat_zero:
    train[col] = train[col].fillna(0)
    test[col] = test[col].fillna(0)

# 3. Statistical: LotFrontage 
# Instead of a flat mean, we use the median of the NEIGHBORHOOD
train["LotFrontage"] = train.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))
test["LotFrontage"] = test.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))

# 4. Mode Fill: For columns with only 1 or 2 missing values (like Electrical)
train['Electrical'] = train['Electrical'].fillna(train['Electrical'].mode()[0])
# Test set might have minor missing values in these too
test['MSZoning'] = test['MSZoning'].fillna(test['MSZoning'].mode()[0])
test['KitchenQual'] = test['KitchenQual'].fillna(test['KitchenQual'].mode()[0])
test['Exterior1st'] = test['Exterior1st'].fillna(test['Exterior1st'].mode()[0])
test['Exterior2nd'] = test['Exterior2nd'].fillna(test['Exterior2nd'].mode()[0])
test['SaleType'] = test['SaleType'].fillna(test['SaleType'].mode()[0])

# print("Total missing values left:", train.isnull().sum().sum())
# print(train.head())

# Creating a total storage feauture and not just messing with the first floor
# Create a 'TotalSF' feature
train['TotalSF'] = train['TotalBsmtSF'] + train['1stFlrSF'] + train['2ndFlrSF']
test['TotalSF'] = test['TotalBsmtSF'] + test['1stFlrSF'] + test['2ndFlrSF']

# Create an 'Age' feature
train['HouseAge'] = train['YrSold'] - train['YearBuilt']
test['HouseAge'] = test['YrSold'] - test['YearBuilt']

# Rank excellent, good, typical, fair so the model doesnt do generic prediction
# Mapping for quality/condition features
qual_map = {'Ex': 5, 'Gd': 4, 'TA': 3, 'Fa': 2, 'Po': 1, 'None': 0}

# List of columns that use this quality scale
qual_cols = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 
             'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond', 'PoolQC']

for col in qual_cols:
    train[col] = train[col].map(qual_map)
    test[col] = test[col].map(qual_map)

# Also handle BsmtExposure (different scale)
exposure_map = {'Gd': 4, 'Av': 3, 'Mn': 2, 'No': 1, 'None': 0}
train['BsmtExposure'] = train['BsmtExposure'].map(exposure_map)
test['BsmtExposure'] = test['BsmtExposure'].map(exposure_map)

# combining weak feautures to make them strong ones
# Total Square Footage
train['TotalSF'] = train['TotalBsmtSF'] + train['1stFlrSF'] + train['2ndFlrSF']
test['TotalSF'] = test['TotalBsmtSF'] + test['1stFlrSF'] + test['2ndFlrSF']

# Total Bathrooms (Full bath = 1, Half bath = 0.5)
train['TotalBath'] = (train['FullBath'] + (0.5 * train['HalfBath']) +
                      train['BsmtFullBath'] + (0.5 * train['BsmtHalfBath']))
test['TotalBath'] = (test['FullBath'] + (0.5 * test['HalfBath']) +
                     test['BsmtFullBath'] + (0.5 * test['BsmtHalfBath']))

# Age of the house when sold
train['Age'] = train['YrSold'] - train['YearBuilt']
test['Age'] = test['YrSold'] - test['YearBuilt']

# Was the house remodeled? (If YearBuilt != YearRemodAdd, then yes)
train['IsRemod'] = (train['YearBuilt'] != train['YearRemodAdd']).astype(int)
test['IsRemod'] = (test['YearBuilt'] != test['YearRemodAdd']).astype(int)

# Next I will turn stuff like Neighborhood and MsZoning to numbers to be able to predict well
# Save the ID column for submission later
test_ids = test['Id']

# Drop Id because it's useless for prediction
train.drop("Id", axis=1, inplace=True)
test.drop("Id", axis=1, inplace=True)

# One-hot encoding for all remaining categorical columns
train = pd.get_dummies(train)
test = pd.get_dummies(test)

# Align train and test (ensure they have the same columns)
train_labels = train['SalePrice']
train, test = train.align(test, join='left', axis=1)
train['SalePrice'] = train_labels
test.fillna(0, inplace=True) # Fill any columns missing in test with 0

# print("Final shape after encoding:", train.shape)

# 1. Ensure your target is log-transformed (you did this earlier, just double-check)
y = train['SalePrice'] 
X = train.drop('SalePrice', axis=1)

# 2. Define the Cross-Validation function properly
def rmsle_cv(model):
    kf = KFold(5, shuffle=True, random_state=42).get_n_splits(X.values)
    # This calculates the Root Mean Squared Error on the LOGS
    rmse = np.sqrt(-cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=kf))
    return rmse

# 3. The Pipeline (Scaling + Model)
# This handles the scale of your 263 features so they don't crash the math
lasso = make_pipeline(RobustScaler(), 
                      Lasso(alpha=0.0005, random_state=1, max_iter=10000))

# 4. Run it
score = rmsle_cv(lasso)
print("\nLasso score (This should be ~0.11): {:.4f} ({:.4f})\n".format(score.mean(), score.std()))