# README

## a. Overview
The purpose of this project is to build a predictive model for determining health of elderly residents. This is done by predicting residents' activity level, based on several environmental features. 


## b. Overview of submitted folder and folder structure
```
/
├── .github/
│   └── workflows
│       ├── github-actions.yml
├── src/
│   ├── clean_data.py
│   ├── feature_engineering.py
│   ├── load_data.py
│   ├── main.py
│   ├── preprocess.py
│   ├── train_models.py
└── eda.ipynb
└── requirements.txt
└── README.md
└── run.sh
```


## c. Instructions for executing the pipeline and modifying any parameters
### c.i. Running the pipeline
Use the run.sh script to execute the pipeline. This script enters the main file, which automatically loads and cleans the dataset, trains the selected models, and outputs evaluation metrics.

To run the pipeline: 
```bash
bash run.sh
```
Note: Before running the pipeline, the database gas_monitoring.db should be placed in the root directory. Otherwise, the exported path should be edited in run.sh, such that: 
```bash
## Current
export DB_PATH="gas_monitoring.db" 
## Edited
export DB_PATH="{path to the dataset}"
```

### c.ii. Modifying parameters
1. Modifying preprocessing parameters 
Navigate to ./src/preprocess.py. Here, the following parameters can be modified: 
- Impute strategy 
- Scaling method
- Encoding method
- Train-test split size

2. Modifying model hyperparameters
Navigate to ./src/train_models.py. Here, models and their hyperparameters can be modified.

Models can be changed by editing the code: 
```python
models = {
    'logistic_regression': LogisticRegression(class_weight="balanced"),
    'random_forest': RandomForestClassifier(class_weight="balanced", random_state=42),
    'gradient_boosting': GradientBoostingClassifier(random_state=42)
}
```
Hyperparameters can be changed by editing the code: 
```python
param_grid = {
  'logistic_regression': {
    "model__C": [0.001, 0.1, 1, 10, 100],
    "model__solver": ["lbfgs"] 
  },
  'random_forest': {
    "model__n_estimators": [100, 200],
    'model__max_features':["sqrt", None],
    "model__max_depth": [10, 20, None],
    "model__min_samples_split": [2, 5]
  },
  'gradient_boosting': {
    "model__n_estimators": [100, 200],
    "model__learning_rate": [0.05, 0.1],
    "model__max_depth": [2, 3, 4]
  }
}
```

## d. Description of logical steps/flow of the pipeline
**1. run.sh → main.py**
The pipeline starts with run.sh, which calls:
```bash
src/main.py
```
to enter the main script of the pipeline.

**2. main.py → load_data.py**
main.py loads the dataset by calling:
```python
df = load_data(path_to_database, table_name)
```
- Reads gas_monitoring.db
- Retrieves the gas_monitoring table
- Returns a pd.DataFrame

**3. main.py → clean_data.py**
main.py cleans the df returned from load_data.py by calling:
```python
df = clean_data(df)
```
This handles:
- Inconsistent casing in categorical columns
- Formatting errors
- Removal of unrealistic temperature/humidity values
- Dropping irrelevant columns (e.g. Session ID)
- Blank values in categorical columns by giving them a new 'unknown' value
- Returns a cleaned DataFrame.

**4. main.py → feature_engineering.py**
main.py adds additional useful features to the df returned from clean_data.py by calling:
```python
df = add_features(df)
```
This creates engineered features noted to be useful predictors from EDA:
- Mean metal oxide values
- Returns a DataFrame with new features added.

**5. main.py → split()**
main.py splits the df returned from feature_engineering.py into training and testing sets, using stratified sampling based on Activity Level to prevent class imbalance:
```python
train_set, test_set = split(df)
```
- Returns a training DataFrame & testing DataFrame.

**6. main.py → preprocess.py**
main.py builds a preprocessing pipeline:
```python
preprocessor = process(df)
```
Preprocessing includes:
- Numeric features: median imputation + scaling
- Categorical features: one-hot encoding
- Returns a sklearn ColumnTransformer pipeline.

**7. main.py → train_models.py** 
main.py trains and evaluates all machine learning models, using the test/train sets from Step 5 and the ColumnTransformer pipeline from Step 6:
```python
best_model_name, best_acc, best_est, results = train_model(X_train, y_train, X_test, y_test, preprocessor)
```
This step handles: 
- Logistic Regression, Random Forest, and Gradient Boosting model evaluation
- Hyperparameter tuning using GridSearchCV 
Returns:
- Best model name
- Best model’s accuracy
- Best estimator pipeline
- Results for all models

**8. Final output**
At the end of execution, the pipeline prints:
- Best model selected
- Test accuracy
- All model performance results


## e. Overview of key findings from the EDA conducted in Task 1 and the choices made in the pipeline based on these findings

### Inconsistencies & missing values in data
HVAC Operation Mode and Activity Level had inconsistent casing/spacing.
Some Temperature and Humidity readings were unrealistic (outside of plausible ranges).
#### Pipeline: clean_data.py - 
- Standardizes the category names in each attribute
- Replaces implausible sensor readings
- Drops non-informative identifiers (e.g. Session ID)
- Replaces missing values in categorical attributes with a new value 'unknown'

### Different ranges of feature distributions
Numeric attributes had different ranges (eg. Temperature 0-50 vs MetalOxideSensor_Unit2 550-900).
#### Choices made in pipeline: preprocess.py - 
- Standardizes the ranges of different numeric attributes using StandardScaler, so each attribute contributes equally to the final model.

### Multiple attributes for metal oxide and CO2 sensors
MetalOxideSensor units displayed positive correlations, indicating that they capture similar patterns. 
CO2 sensors displayed negative correlation, indicating that they behave differently and capture unique information independent of each other. As such, both CO2 sensor attributes were retained as separate attributes. 
#### Choices made in pipeline: feature_engineering.py - 
- Added a new attribute 'Mean_MetalOxideSensor' to represent the metal oxide sensors as a whole.


### Target variable (Activity Level) not perfectly balanced 
Low Activity makes up around 50% of total Activity Level records, while High Activity makes up about 10%. This might bias the models towards predicting Low Activity. 
#### Choices made in pipeline: train_models.py -
- Logistic Regression and Random Forest are trained with class_weight="balanced".
- f1_macro is used as the main metric to weigh all classes in Activity Level equally.


## f. Table summary of how features in the dataset are processed

```
| Feature Group / Feature                        | Processing                                                                 |
|------------------------------------------------|----------------------------------------------------------------------------|
| Time of Day, CO_GasSensor, Ambient Light Level | One-Hot Encoded                                                            |
| Temperature                                    | Unrealistic values set to NaN, Median imputation, StandardScaler           |
| Humidity                                       | Unrealistic values set to NaN, Median imputation, StandardScaler           |
| CO2_InfraredSensor, CO2_ElectroChemicalSensor  | Median imputation, StandardScaler                                          |
| MetalOxideSensor_Unit1–4                       | Median imputation, StandardScaler, Engineered feature Mean_MetalOxideSensor |
| Session ID                                     | Dropped                                                                    |
| HVAC Operation Mode                            | Naming cleaned, One-Hot Encoded                                            |
| Activity Level (target)                        | Naming cleaned, used as labels (no transformation)                         |
```

## g. Explanation of choice of models  

Since the target variable (Activity Level) is a categorical attribute and the data is structured, models suited for structured data and are able to predict a categorical outcome were selected. 3 models were selected for the pipeline:

1. Logistic Regression: 
Serves as a simple, interpretable baseline. class_weight="balanced" was used to handle imbalances in Activity Level's categories, to prevent models from skewing towards predicting the majority class.

2. Random Forest Classifier: 
Better at handling outliers and noise, which was present in the sensor data. Like the logistic regression model, it used class_weight="balanced" to prevent bias towards Activity Level's majority category. 

3. Gradient Boosting Classifier: 
Higher predictive accuracy, but more sensitive to outliers as compared to Random Forest. However, stronger predictive accuracy could make it outperform Random Forest, hence it was included. 

These models cover a spectrum from simple and interpretable models (Logistic Regression) to more powerful and non-linear models that can handle messier patterns (Random Forest & Gradient Boosting). GridSearchCV was also used for all three to ensure a fair comparison with tuned hyperparameters.


## h. Evaluation of the models developed

Out of the 3 models chosen, the Random Forest model had the highest accuracy score at 0.6965. Gradient Boosting was at 0.6690 and Logistic Regression was at 0.5965.
Best Random Forest model's parameters:
- 'max_depth': 20
- 'max_features': None
- 'min_samples_split': 5
- 'n_estimators': 200

This Random Forest model is able to correctly predict 69.7% of cases, and is the best model for predicting residents' activity level in this dataset. 

Each model was wrapped in a Pipeline including 1. the preprocessing pipeline from preprocess.py, 2. the model. 
GridSearchCV was then used to evaluate each model and find the best hyperparameters, using:
- 5-fold cross validation: To ensure the model is not overly dependent on a single split of the data.
- f1-macro scoring metric: The target attribute, Activity Level, is imbalanced, with each category taking up varying proportions of the total. Hence, f1-macro is used to make the overall evaluation fairer across all categories in Activity Level.
- Hyperparameter grid: Tested different combinations of parameters for each model to find the best model and combination. 

After GridSearchCV identifies the best estimator for each model, the selected model was evaluated on the test set, using accuracy_score to allow for straightforward interpretation: 
```python
accuracy_score(y_test, predictions)
```

The model with the highest accuracy score was then selected as the best model for predicting Activity Level for residents.


