import numpy as np
import pandas as pd


def clean_data(df: pd.DataFrame):
  """
    From EDA, we found that: 
      ## 1. HVAC Operation Mode & Activity Level have spelling differences
      ## 2. Temperature & Humidity Level have impossible values
      ## 3. Session ID values are unecessary since it is just an identifier, hence not meaningfully correlated to activity level
      ## 4. There are blank values in categorical attributes
    This module fixes these issues. 
  """
  ## Handling 1. HVAC Operation Mode & Activity Level have spelling differences
  df['HVAC Operation Mode'] = df['HVAC Operation Mode'].str.lower()
  df['Activity Level'] = df['Activity Level'].str.lower().str.replace("_", "").str.replace(" ", "")
  mapping = {
      "lowactivity": "Low Activity",
      "moderateactivity": "Moderate Activity",
      "highactivity":"High Activity"
  }
  df["Activity Level"] = df["Activity Level"].map(mapping)

  ## Handling 2. Temperature & Humidity Level have impossible values
  df.loc[(df['Temperature'] > 60), 'Temperature'] = np.nan
  df.loc[(df['Humidity'] < 0) | (df['Humidity'] > 100), 'Humidity'] = np.nan

  ## Handling 3. Session ID values are unnecessary 
  df = df.drop(['Session ID'], axis=1)

  ## Handling 4. There are blank values in categorical attributes. Replace them with a new value 'unknown'. 
  cat_cols = ['Time of Day', 'CO_GasSensor', 'HVAC Operation Mode', 'Ambient Light Level']
  for col in cat_cols:
    if col in df.columns:
        df[col] = df[col].fillna('unknown')


  return df



