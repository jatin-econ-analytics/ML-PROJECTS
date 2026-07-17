# Databricks notebook source
# ==========================================
# LOAD DATA
# ==========================================

from pyspark.sql.functions import when, col

# 1. Data load
df = spark.sql("SELECT * FROM fraud_databricks_ws.default.loan_status_2007_2020_q_3")

# 2. Basic checks
df.count()
len(df.columns)

# 3. Preview
display(df.limit(5))

# 4. Schema
df.printSchema()

# COMMAND ----------

# NULL COLUMNS COUNT — CLEAN CHECK
from pyspark.sql.functions import col, count as _count

# 1. Total rows
total_rows = df.count()

# 2. Columns with null aur without null count
null_cols = 0
not_null_cols = 0

for c in df.columns:
    null_count = df.filter(col(c).isNull()).count()
    if null_count > 0:
        null_cols += 1
    else:
        not_null_cols += 1

print("Columns with null:", null_cols)
print("Columns without null:", not_null_cols)

# COMMAND ----------

# NULL PERCENTAGE — TABLE FORMAT
from pyspark.sql.functions import col, count as _count

total_rows = df.count()
null_data = []

for c in df.columns:
    null_count = df.filter(col(c).isNull()).count()
    if null_count > 0:
        pct = (null_count / total_rows) * 100
        null_data.append((c, null_count, round(pct, 2)))

# Sort by percentage (highest first)
null_data.sort(key=lambda x: x[2], reverse=True)

print(f"{'Column Name':<45} {'Null Count':<15} {'Percentage':<10}")
print("-" * 75)

for col_name, count, pct in null_data:
    print(f"{col_name:<45} {count:<15,} {pct:<10}%")

# COMMAND ----------

# DROP COLUMNS WITH > 60% NULL (AUTOMATED)
from pyspark.sql.functions import col, count as _count

total_rows = df.count()
drop_cols = []

for c in df.columns:
    null_count = df.filter(col(c).isNull()).count()
    pct = (null_count / total_rows) * 100
    if pct > 60:
        drop_cols.append(c)
        print(f"{c}: {round(pct, 2)}% null → Drop")

if drop_cols:
    df = df.drop(*drop_cols)
    print(f"\nDropped {len(drop_cols)} columns")
else:
    print("\nNo columns > 60% null")

print("Remaining columns:", len(df.columns))

# COMMAND ----------

# FILL REMAINING NULLS (MEDIAN / MODE)
# 1. Numeric columns — median se fill
for c, t in df.dtypes:
    if t in ['int', 'bigint', 'double', 'float']:
        median = df.approxQuantile(c, [0.5], 0.05)[0]
        if median is not None:
            df = df.fillna({c: median})

# 2. String columns — mode se fill
for c, t in df.dtypes:
    if t == 'string':
        mode = df.groupBy(c).count().orderBy('count', ascending=False).first()
        if mode and mode[0] is not None:
            df = df.fillna({c: mode[0]})
        else:
            df = df.fillna({c: 'Unknown'})

# COMMAND ----------

# check if any null remains
remaining = []
for c in df.columns:
    n = df.filter(col(c).isNull()).count()
    if n > 0:
        remaining.append(c)

if remaining:
    print("columns with null:", len(remaining))
else:
    print("no null values left")

# COMMAND ----------

from pyspark.sql.functions import when

df = df.withColumn('default', 
    when(col('loan_status').isin(['Charged Off', 'Default']), 1).otherwise(0))

df.groupBy('default').count().show()

# COMMAND ----------

# categorical columns ki list
categorical_cols = []
for c, t in df.dtypes:
    if t == 'string':
        categorical_cols.append(c)

print("Total categorical columns:", len(categorical_cols))

# COMMAND ----------

# count numeric columns
numeric_cols = []
for c, t in df.dtypes:
    if t in ['int', 'bigint', 'double', 'float'] and c != 'default':
        numeric_cols.append(c)

print("Total numeric columns:", len(numeric_cols))
print(numeric_cols[:10])

# COMMAND ----------

# XGBoost — All 82 Numeric Columns
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql.functions import col

# all numeric columns (82)
numeric_cols = []
for c, t in df.dtypes:
    if t in ['int', 'bigint', 'double', 'float'] and c != 'default':
        numeric_cols.append(c)

print("Total numeric features:", len(numeric_cols))

# feature vector
assembler = VectorAssembler(inputCols=numeric_cols, outputCol='features')
df_processed = assembler.transform(df)

# train-test split
train, test = df_processed.randomSplit([0.8, 0.2], seed=42)
print("Training rows:", train.count())
print("Test rows:", test.count())

# xgboost (gbt classifier)
xgb = GBTClassifier(
    labelCol='default',
    featuresCol='features',
    maxIter=50,
    maxDepth=6,
    stepSize=0.1,
    seed=42
)

print("Training XGBoost with 82 features...")
model_xgb = xgb.fit(train)
print("Done")

# predictions
pred = model_xgb.transform(test)

# auc
evaluator = BinaryClassificationEvaluator(
    labelCol='default',
    metricName='areaUnderROC'
)
auc = evaluator.evaluate(pred)
print("AUC-ROC:", auc)

# confusion matrix
pred.groupBy('default', 'prediction').count().show()

# COMMAND ----------

# ==========================================
# SAVE PYSPARK MODEL
# ==========================================

# save model using PySpark's built-in method
model_path = "/Volumes/fraud_databricks_ws/default/lending_club_data/loan_default_xgb_model"

model_xgb.save(model_path)
print("Model saved at:", model_path)

# COMMAND ----------

