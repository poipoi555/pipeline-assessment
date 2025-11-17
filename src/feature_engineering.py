import pandas as pd

def add_features(df: pd.DataFrame):
  """
    From EDA, we found that: 
      ## 1. Metal oxide sensors are positively correlated --> Mean added as additional feature 
    This module handles this.
  """
  ## Adding metal oxide sensor mean values as a new column Mean_MetalOxideSensor
  metal_oxide_sensor_cols = ['MetalOxideSensor_Unit1', 'MetalOxideSensor_Unit2', 'MetalOxideSensor_Unit3', 'MetalOxideSensor_Unit4']
  df['Mean_MetalOxideSensor'] = df[metal_oxide_sensor_cols].mean(axis=1)
  return df

from sklearn.base import BaseEstimator, TransformerMixin

## class CombinedAttributesAdder(BaseEstimator, TransformerMixin):
