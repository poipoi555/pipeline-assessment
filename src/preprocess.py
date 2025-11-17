import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


def process(df: pd.DataFrame):
  """
    This module handles data transformation. It takes in a pd.DataFrame to process, and returns the full pipeline to be run on the dataframe. 
      1. Numeric attributes: imputes missing values using median, and scales them using StandardScaler
      2. Categorical attributes: one-hot encodes values 
  """
  cat_cols = ['Time of Day', 'CO_GasSensor', 'HVAC Operation Mode', 'Ambient Light Level']
  df_numeric = df.drop(columns=cat_cols + ['Activity Level'])
  num_cols = df_numeric.columns

  num_pipeline = Pipeline([
      ('imputer', SimpleImputer(strategy='median')),
      ('std_scaler', StandardScaler())
  ])

  cat_pipeline = Pipeline([
      ('encoder', OneHotEncoder())
  ])

  full_pipeline = ColumnTransformer([
      ('num', num_pipeline, num_cols),
      ('cat', cat_pipeline, cat_cols),
  ])
  
  return full_pipeline

