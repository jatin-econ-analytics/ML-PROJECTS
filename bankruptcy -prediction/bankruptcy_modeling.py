# Databricks notebook source

# DATA LOAD — Bankruptcy Prediction
# File path from volume
file_path = "/Volumes/fraud_databricks_ws/default/bankruptcy_data/data.csv"

# Load CSV
df = spark.read.option("header", "true") \
    .option("inferSchema", "true") \
    .csv(file_path)

# Basic info
print(f"Total rows: {df.count():,}")
print(f"Total columns: {len(df.columns)}")
display(df.limit(5))

# COMMAND ----------


# TARGET DISTRIBUTION CHECK
# Target column ka naam check karein
print("Columns in dataset:")
print(df.columns)

# Target distribution
display(df.groupBy('Bankrupt?').count())

# COMMAND ----------

# DATA CLEANING
# PYSPARK STYLE — MISSING VALUES CHECK


from pyspark.sql.functions import col, isnan, isnull, when

# 1. Total rows
total_rows = df.count()
print("Total rows:", total_rows)

# 2. Empty list 
columns_with_missing = []
missing_counts = []

# 3.Loop runs for wvery column
for col_name in df.columns:
    # Null count nikaalein
    null_count = df.filter(col(col_name).isNull()).count()
    
    if null_count > 0:
        columns_with_missing.append(col_name)
        missing_counts.append(null_count)

print("\nColumns with missing values:", len(columns_with_missing))

if len(columns_with_missing) == 0:
    print("✅ No missing values in any column!")
else:
    print("Columns with missing values:")
    for i in range(len(columns_with_missing)):
        print(f"   - {columns_with_missing[i]}: {missing_counts[i]} missing")

# COMMAND ----------


# STEP 1: SEPERATE MAJORITY AUR MINORITY CLASSES

# Healthy companies
majority_df = df.filter(df['Bankrupt?'] == 0)

# Bankrupt companies
minority_df = df.filter(df['Bankrupt?'] == 1)

#count 
majority_count = majority_df.count()
minority_count = minority_df.count()

print("="*50)
print("CLASS DISTRIBUTION")
print("="*50)
print(f"Healthy companies (0): {majority_count:,}")
print(f"Bankrupt companies (1): {minority_count:,}")
print(f"Imbalance Ratio: {majority_count / minority_count:.2f}:1")

# COMMAND ----------


# STEP 2: MINORITY CLASS OVERSAMPLE
#  Duplicate the Bankrupt companies 3 times
oversample_factor = 3.0 

minority_oversampled = minority_df.sample(withReplacement=True, fraction=oversample_factor, seed=42)

# Ab kitni bankrupt companies hain?
new_minority_count = minority_oversampled.count()
print("\n" + "="*50)
print("OVERSAMPLING")
print("="*50)
print(f"count of bankrupt companies before: {minority_count:,}")
print(f"bankrupt companies now: {new_minority_count:,}")

# COMMAND ----------


# STEP 3: MAJORITY CLASS UNDERSAMPLE
# Healthy companies sampled to bankrupt (bankrupt ke barabar)
sample_fraction = new_minority_count / majority_count

majority_sampled = majority_df.sample(withReplacement=False, fraction=sample_fraction, seed=42)

new_majority_count = majority_sampled.count()
print("\n" + "="*50)
print("UNDERSAMPLING")
print("="*50)
print(f"count of healthy companies before: {majority_count:,}")
print(f"healthy companies now: {new_majority_count:,}")

# COMMAND ----------

# STEP 4: BALANCED DATASET
# both groups merged
df_balanced = majority_sampled.union(minority_oversampled)

print("\n" + "="*50)
print("FINAL BALANCED DATASET")
print("="*50)
print(f"Total rows in balanced dataset: {df_balanced.count():,}")
print("\nClass distribution:")
display(df_balanced.groupBy('Bankrupt?').count())

# COMMAND ----------

# STEP 5: FEATURE COLUMNS LIST
# 1. list of all columns except target column
feature_cols = []

for col_name in df_balanced.columns:
    if col_name != 'Bankrupt?':
        feature_cols.append(col_name)

print("Total columns:", len(df_balanced.columns))
print("Feature columns:", len(feature_cols))
print("Target column: Bankrupt?")

# 2. name of 1st 5 features
print("\nfirst 5 feature names:")
for i in range(5):
    print(f"   {i+1}. {feature_cols[i]}")

# COMMAND ----------


# BORUTA FEATURE SELECTION
# 1. Boruta installing command
%pip install boruta
# 2. Import libraries
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
import pandas as pd
import numpy as np

# 3. Data ko Pandas mein convert karo
X = df_balanced.select(feature_cols).toPandas().values
y = df_balanced.select('Bankrupt?').toPandas().values.ravel()

print(f"X shape: {X.shape} (rows, features)")
print(f"y shape: {y.shape} (rows)")

# 4. Random Forest model (Boruta internally uses this)
rf = RandomForestClassifier(
    n_jobs=-1,           # All CPU cores use karo
    class_weight='balanced',
    max_depth=5,
    random_state=42
)

# 5. Boruta selector define karo
feat_selector = BorutaPy(
    rf,
    n_estimators='auto',  # Automatically selects number of trees
    verbose=2,            # Progress dikhao
    random_state=42,
    perc=100              # Max shadow importance as threshold
)

# 6. Boruta fit
print("⏳ Boruta running... (2-5 minutes)")
feat_selector.fit(X, y)

# 7. Results
selected_mask = feat_selector.support_
selected_features = [feature_cols[i] for i in range(len(feature_cols)) if selected_mask[i]]
rejected_features = [feature_cols[i] for i in range(len(feature_cols)) if not selected_mask[i]]

print(f"\nOriginal features: {len(feature_cols)}")
print(f"Selected features: {len(selected_features)}")
print(f"Rejected features: {len(rejected_features)}")

print("\nSelected features:")
for i, feat in enumerate(selected_features[:10]):
    print(f"   {i+1}. {feat}")

if len(selected_features) > 10:
    print(f"   ... and {len(selected_features)-10} more")

# COMMAND ----------

# XGBOOST MODEL — TRAIN + TEST 
from pyspark.sql.functions import col
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# 1. Feature columns ki list (target ko chhodkar)
feature_cols = []
for col_name in df_balanced.columns:
    if col_name != 'Bankrupt?':
        feature_cols.append(col_name)

print("Total columns:", len(df_balanced.columns))
print("Feature columns:", len(feature_cols))
print("Target column: Bankrupt?")

# 2. Selected features (jo Boruta se aaye)
selected_features = []
for i in range(len(feature_cols)):
    if feat_selector.support_[i]:
        selected_features.append(feature_cols[i])

print("\nSelected features count:", len(selected_features))
print("Selected features (pehle 5):", selected_features[:5])
# 3. Feature vector assemble
assembler = VectorAssembler(inputCols=selected_features, outputCol='features')
df_processed = assembler.transform(df_balanced)

print("✅ Feature vector ready!")

# 4. Train-Test Split
train, test = df_processed.randomSplit([0.8, 0.2], seed=42)

print("Training rows:", train.count())
print("Test rows:", test.count())

# 5. XGBoost model (GBT)
xgb = GBTClassifier(
    labelCol='Bankrupt?',
    featuresCol='features',
    maxIter=50,
    maxDepth=6,
    stepSize=0.1,
    seed=42
)

print("⏳ Training XGBoost model...")
model_xgb = xgb.fit(train)
print("✅ Model training complete!")

# 6. Predictions
predictions = model_xgb.transform(test)

# 7. Evaluation
evaluator = BinaryClassificationEvaluator(
    labelCol='Bankrupt?',
    metricName='areaUnderROC'
)

auc = evaluator.evaluate(predictions)
print(f"XGBoost AUC-ROC: {auc:.4f}")

# 8. Confusion Matrix
print("\n📊 Confusion Matrix:")
confusion = predictions.groupBy('Bankrupt?', 'prediction').count()
confusion_rows = confusion.collect()

tp = tn = fp = fn = 0
for row in confusion_rows:
    actual = row['Bankrupt?']
    predicted = row['prediction']
    count = row['count']
    
    if actual == 0 and predicted == 0:
        tn = count
    elif actual == 0 and predicted == 1:
        fp = count
    elif actual == 1 and predicted == 0:
        fn = count
    elif actual == 1 and predicted == 1:
        tp = count

print(f"              Predicted")
print(f"             0       1")
print(f"Actual 0    {tn}     {fp}")
print(f"       1    {fn}     {tp}")

# 9. Performance Metrics
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0

print("\n📊 Performance Metrics:")
print(f"   Precision: {precision:.4f}")
print(f"   Recall: {recall:.4f}")
print(f"   F1-Score: {f1:.4f}")
print(f"   Accuracy: {accuracy:.4f}")

# COMMAND ----------

# ==========================================
# PROJECT 3: SAVE PYSPARK MODEL (MLFLOW)
# ==========================================

import mlflow
import mlflow.spark
import os

# 1. UC Volume path (temporary directory)
os.environ['MLFLOW_DFS_TMP'] = '/Volumes/fraud_databricks_ws/default/bankruptcy_data/tmp'

# 2. Model path (where to save)
model_path = "/Volumes/fraud_databricks_ws/default/bankruptcy_data/bankruptcy_model_xgb"

# 3. Save model with dfs_tmpdir
mlflow.spark.save_model(
    model_xgb, 
    model_path,
    dfs_tmpdir='/Volumes/fraud_databricks_ws/default/bankruptcy_data/tmp'
)

print(f"✅ Model saved at: {model_path}")

# 4. Check karein ki file save hui hai
print("\n📁 Files in model folder:")
display(dbutils.fs.ls(model_path))

# COMMAND ----------

