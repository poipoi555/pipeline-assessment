import pandas as pd
import sqlite3


def load_data(path: str, table_name: str):
  """
    This function is for loading the data from gas_monitoring.db into a pandas dataframe.
    Function takes in the path to gas_monitoring.db and the name of the table containing data, and returns a pandas dataframe. 
  """
  conn = sqlite3.connect(path)
  try: 
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
  finally:
    conn.close()
  
  return df

