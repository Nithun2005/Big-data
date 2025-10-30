from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, DoubleType, IntegerType
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
import sys # To potentially get command line args if needed later

print("Starting Spark Application: Fraud Model Training...")

# --- 1. Initialize Spark Session ---
# Running on YARN, SparkSession will connect automatically
spark = SparkSession.builder \
    .appName("FraudModelTraining") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN") # Reduce log verbosity

print("SparkSession Initialized.")

# --- 2. Define Schema ---
# Essential for reading CSV correctly and efficiently
schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("timestamp", StringType(), True), # Read as string first
    StructField("customer_id", StringType(), True),
    StructField("terminal_id", StringType(), True),
    StructField("amount", DoubleType(), True),
    StructField("home_city", StringType(), True),
    StructField("city", StringType(), True), # Terminal city
    StructField("merchant_category", StringType(), True),
    StructField("is_fraud", IntegerType(), True)
])

# --- 3. Load Data from HDFS ---
hdfs_path = "hdfs://namenode:9000/project/bronze/transactions_realistic.csv"
print(f"Loading data from HDFS: {hdfs_path}")
try:
    raw_df = spark.read.csv(hdfs_path, header=True, schema=schema)
    print("Data loaded successfully.")
    raw_df.printSchema()
    print(f"Raw data count: {raw_df.count()}")
except Exception as e:
    print(f"Error loading data from HDFS: {e}")
    spark.stop()
    sys.exit(1)


# --- 4. Data Cleaning & Feature Engineering ---
print("Starting Cleaning and Feature Engineering...")

# Convert timestamp string to actual timestamp
# Using format 'yyyy-MM-dd HH:mm:ss' based on generator
df = raw_df.withColumn("timestamp", F.to_timestamp("timestamp", "yyyy-MM-dd HH:mm:ss"))

# Handle potential nulls (though generator shouldn't create many)
df = df.dropna()

# Feature Engineering
df = df.withColumn("hour_of_day", F.hour("timestamp"))
df = df.withColumn("day_of_week", F.dayofweek("timestamp")) # 1=Sun, 7=Sat
df = df.withColumn("is_weekend", F.when(F.col("day_of_week").isin([1, 7]), 1).otherwise(0))
df = df.withColumn("is_night", F.when((F.col("hour_of_day") >= 22) | (F.col("hour_of_day") <= 5), 1).otherwise(0))
df = df.withColumn("is_remote_tx", F.when(F.col("city") != F.col("home_city"), 1).otherwise(0))

# Create numerical representations for categorical features
# StringIndexer converts string columns to numeric indices
category_indexer = StringIndexer(inputCol="merchant_category", outputCol="category_index", handleInvalid="keep") # handleInvalid needed if new categories appear
city_indexer = StringIndexer(inputCol="city", outputCol="city_index", handleInvalid="keep")

# Apply indexers
indexer_pipeline = Pipeline(stages=[category_indexer, city_indexer])
df = indexer_pipeline.fit(df).transform(df)

print("Feature Engineering Complete. Schema after engineering:")
df.printSchema()
df.show(5, truncate=False)

# --- 5. Handle Class Imbalance (Under-sampling) ---
print("Handling Class Imbalance...")
major_df = df.filter(F.col("is_fraud") == 0)
minor_df = df.filter(F.col("is_fraud") == 1)

# Calculate ratio for sampling
major_count = major_df.count()
minor_count = minor_df.count()

if minor_count == 0:
    print("Error: No fraud instances found in the dataset!")
    spark.stop()
    sys.exit(1)

# Aim for a 1:1 ratio (or adjust if needed, e.g., 2:1, 3:1)
sample_ratio = minor_count / major_count
print(f"Fraud instances: {minor_count}, Non-fraud instances: {major_count}")
print(f"Calculated sample ratio for under-sampling: {sample_ratio:.4f}")

# Sample the majority class - use a fixed seed for reproducibility
sampled_major_df = major_df.sample(withReplacement=False, fraction=sample_ratio, seed=42)

# Combine minority and sampled majority data
balanced_df = minor_df.unionAll(sampled_major_df)

print(f"Balanced dataset counts: Fraud={minor_df.count()}, Non-Fraud={sampled_major_df.count()}")
print("Class distribution in balanced dataset:")
balanced_df.groupBy("is_fraud").count().show()


# --- 6. Prepare Features for MLlib ---
# Select relevant feature columns
feature_cols = ["amount", "hour_of_day", "day_of_week", "is_weekend",
                "is_night", "is_remote_tx", "category_index", "city_index"]

# VectorAssembler combines features into a single vector column
assembler = VectorAssembler(inputCols=feature_cols, outputCol="unscaled_features")

# StandardScaler scales features to have zero mean and unit variance
scaler = StandardScaler(inputCol="unscaled_features", outputCol="features", withStd=True, withMean=True)


# --- 7. Split Data ---
print("Splitting data into training and test sets (80/20)...")
(train_data, test_data) = balanced_df.randomSplit([0.8, 0.2], seed=42)
print(f"Training data count: {train_data.count()}")
print(f"Test data count: {test_data.count()}")

# --- 8. Define and Train Random Forest Model ---
print("Defining Random Forest Classifier...")
rf = RandomForestClassifier(labelCol="is_fraud", featuresCol="features",
                            numTrees=100, # Number of trees
                            maxDepth=10,  # Max depth of trees
                            seed=42)

# Create the full pipeline including assembler, scaler, and model
pipeline = Pipeline(stages=[assembler, scaler, rf])

print("Training the Random Forest model...")
model = pipeline.fit(train_data)
print("Model training complete.")

# --- 9. Save the Trained Model to HDFS ---
model_path = "hdfs://namenode:9000/project/models/fraud_detector_rf_v1"
print(f"Saving the trained pipeline model to: {model_path}")
try:
    model.write().overwrite().save(model_path)
    print("Model saved successfully.")
except Exception as e:
     print(f"Error saving model: {e}")


# --- 10. (Optional) Evaluate Model ---
print("Evaluating model on the test set...")
predictions = model.transform(test_data)

# Use BinaryClassificationEvaluator for metrics like AUC
evaluator_auc = BinaryClassificationEvaluator(labelCol="is_fraud", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
auc = evaluator_auc.evaluate(predictions)
print(f"Area Under ROC (AUC) on test data = {auc:.4f}")

# Calculate Accuracy, Precision, Recall
tp = predictions.filter((F.col('is_fraud') == 1) & (F.col('prediction') == 1)).count()
fp = predictions.filter((F.col('is_fraud') == 0) & (F.col('prediction') == 1)).count()
tn = predictions.filter((F.col('is_fraud') == 0) & (F.col('prediction') == 0)).count()
fn = predictions.filter((F.col('is_fraud') == 1) & (F.col('prediction') == 0)).count()

accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0

print(f"Accuracy on test data = {accuracy:.4f}")
print(f"Precision on test data = {precision:.4f}")
print(f"Recall on test data = {recall:.4f}")


# --- 11. Stop Spark Session ---
print("Stopping SparkSession.")
spark.stop()

print("Fraud Model Training Application Finished.")