from .load_data import load_data
from .clean_data import clean_data
from .feature_engineering import add_features
from .preprocess import process
from .train_models import train_model

import pandas as pd
import os
from sklearn.model_selection import train_test_split


def split(df: pd.DataFrame):
  train_set, test_set = train_test_split(df, test_size=0.2, random_state=42, stratify=df['Activity Level'])
  return train_set, test_set


def main():
  """
    This function is the entry point for the pipeline. It handles: 
      ## 1. Loading data
      ## 2. Cleaning data
      ## 3. Adding features
      ## 4. Splitting data into train/test set
      ## 5. Finding the best model

  """
  # 1. Load data
  DB_PATH = os.getenv('DB_PATH', 'gas_monitoring.db')
  if not os.path.exists(DB_PATH):
      raise FileNotFoundError(
          f"DB file not found at {DB_PATH}. "
          "Place gas_monitoring.db in the project root or set DB_PATH."
      )
  df = load_data(DB_PATH, 'gas_monitoring')
  print("Data loaded:", df.shape)

  # 2. Clean data
  df = clean_data(df)
  print("Data cleaned:", df.shape)

  # 3. Add features
  df = add_features(df)
  print("Features engineered:", df.shape)

  # 4. Splitting 
  train_set, test_set = split(df)
  X_train = train_set.drop(['Activity Level'], axis=1)
  y_train = train_set['Activity Level']
  X_test = test_set.drop(['Activity Level'], axis=1)
  y_test = test_set['Activity Level']

  # 5. Finding best model
  preprocessor = process(df)
  best_model_name, best_acc, best_est, results = train_model(X_train, y_train, X_test, y_test, preprocessor)
  print(f"Best model: {best_model_name} \n Accuracy: {best_acc}")
  print(f"Results: {results}")




if __name__ == "__main__":
    main()


