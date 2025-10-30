from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, DoubleType, IntegerType
# Import specific stages
from pyspark.ml import PipelineModel
from pyspark.ml.feature import StringIndexer, StringIndexerModel, VectorAssembler, StandardScalerModel
from pyspark.ml.classification import RandomForestClassificationModel
import sys

print("Starting Spark Streaming Application: Real-Time Fraud Detection...")

# --- 1. Initialize Spark Session ---
spark = SparkSession.builder \
    .appName("RealTimeFraudDetection") \
    .config("spark.sql.hive.metastore.uris", "thrift://hive-metastore:9083") \
    .config("spark.sql.warehouse.dir", "hdfs://namenode:9000/user/hive/warehouse") \
    .enableHiveSupport() \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("SparkSession Initialized with Kafka and Hive support.")

# --- 2. Load the Pre-Trained PipelineModel Stages ---
pipeline_model_path = "hdfs://namenode:9000/project/models/fraud_detector_rf_v1"
print(f"Loading pre-trained PipelineModel stages from: {pipeline_model_path}")
try:
    loaded_pipeline_model = PipelineModel.load(pipeline_model_path)
    print("PipelineModel loaded successfully.")

    print("Extracting fitted stages from the pipeline...")
    # Indices based on actual saved model: 0=Assembler, 1=Scaler, 2=RF
    assembler = loaded_pipeline_model.stages[0]
    scaler_model = loaded_pipeline_model.stages[1]
    rf_model = loaded_pipeline_model.stages[2]
    print("Individual stages extracted.")

except Exception as e:
    print(f"Error loading or extracting model stages: {e}")
    spark.stop()
    sys.exit(1)


# --- 3. Define Schema for Incoming Kafka Messages ---
schema = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("terminal_id", StringType(), True),
    StructField("amount", DoubleType(), True),
    StructField("home_city", StringType(), True),
    StructField("city", StringType(), True),
    StructField("merchant_category", StringType(), True),
    StructField("is_fraud", IntegerType(), True),
    StructField("timestamp_dt", StringType(), True)
])

# --- 4. Read from Kafka Stream ---
kafka_topic = "transactions_stream"
# ** FIX: Use the INTERNAL listener address for Kafka **
kafka_broker = "kafka:29092"
print(f"Reading from Kafka topic: {kafka_topic} via broker {kafka_broker}")

kafka_df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", kafka_broker) \
    .option("subscribe", kafka_topic) \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

# --- 5. Parse JSON Messages & Basic Feature Engineering ---
# Only do stateless operations here
parsed_df = kafka_df.select(F.from_json(F.col("value").cast("string"), schema).alias("data")) \
                    .select("data.*")

df_engineered = parsed_df.withColumn("transaction_time", F.to_timestamp(F.col("timestamp_dt")))
df_engineered = df_engineered.withColumn("hour_of_day", F.hour("transaction_time"))
df_engineered = df_engineered.withColumn("day_of_week", F.dayofweek("transaction_time"))
df_engineered = df_engineered.withColumn("is_weekend", F.when(F.col("day_of_week").isin([1, 7]), 1).otherwise(0))
df_engineered = df_engineered.withColumn("is_night", F.when((F.col("hour_of_day") >= 22) | (F.col("hour_of_day") <= 5), 1).otherwise(0))
df_engineered = df_engineered.withColumn("is_remote_tx", F.when(F.col("city") != F.col("home_city"), 1).otherwise(0))

# --- 6. Define foreachBatch Function (Handles Indexing, Prediction, Writing) ---
hive_table_name = "fraud_alerts_gold"
checkpoint_location = "hdfs://namenode:9000/project/checkpoints/fraud_alerts"

# Create indexers outside the function (reused)
category_indexer = StringIndexer(inputCol="merchant_category", outputCol="category_index", handleInvalid="keep")
city_indexer = StringIndexer(inputCol="city", outputCol="city_index", handleInvalid="keep")

def process_batch(batch_df, batch_id):
    print(f"--- Processing Batch {batch_id} ---")
    if batch_df.rdd.isEmpty():
        print(f"Batch {batch_id} is empty. Skipping.")
        return

    # --- Step 6.1: Manual String Indexing (Inside Batch) ---
    print(f"Applying StringIndexing for Batch {batch_id}...")
    # Fit and transform indexers *within the batch*
    category_model = category_indexer.fit(batch_df) # Fit on this batch's data
    df_indexed = category_model.transform(batch_df)

    city_model = city_indexer.fit(df_indexed) # Fit on this batch's data
    df_indexed = city_model.transform(df_indexed)

    # --- Step 6.2: Apply Saved Stages Sequentially (Inside Batch) ---
    print(f"Applying Assembler, Scaler, RF Model for Batch {batch_id}...")
    df_assembled = assembler.transform(df_indexed)
    df_scaled = scaler_model.transform(df_assembled)
    predictions_df = rf_model.transform(df_scaled)

    # --- Step 6.3: Filter and Prepare Alerts (Inside Batch) ---
    fraud_alerts = predictions_df.filter(F.col("prediction") == 1.0) \
        .select(
            F.col("transaction_id"),
            F.col("transaction_time"),
            F.col("customer_id"),
            F.col("terminal_id"),
            F.col("amount"),
            F.col("city").alias("transaction_city"),
            F.col("home_city"),
            F.col("merchant_category"),
            F.col("is_remote_tx"),
            F.col("is_night"),
            F.col("prediction").cast(IntegerType())
        )

    # --- Step 6.4: Write Alerts to Hive (Inside Batch) ---
    if fraud_alerts.rdd.isEmpty():
        print(f"No fraud detected in Batch {batch_id}.")
        return

    print(f"--- Fraud Alert Batch {batch_id} Detected ---")
    # Ensure table exists (safer to do outside loop, but ok here for demo)
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {hive_table_name} (
            transaction_id STRING,
            transaction_time TIMESTAMP,
            customer_id STRING,
            terminal_id STRING,
            amount DOUBLE,
            transaction_city STRING,
            home_city STRING,
            merchant_category STRING,
            is_remote_tx INT,
            is_night INT,
            prediction INT
        ) STORED AS PARQUET
    """)

    try:
        fraud_alerts.write \
            .mode("append") \
            .format("hive") \
            .saveAsTable(hive_table_name)

        print(f"Batch {batch_id} successfully written to {hive_table_name}.")
        fraud_alerts.show(5, truncate=False)
    except Exception as e:
        print(f"ERROR writing batch {batch_id} to Hive: {e}")


# --- 7. Start the Streaming Query ---
query = df_engineered.writeStream \
    .foreachBatch(process_batch) \
    .outputMode("update") \
    .option("checkpointLocation", checkpoint_location) \
    .start()

print("Streaming query started. Waiting for data (Ctrl+C to stop)...")
query.awaitTermination()

print("Streaming query terminated.")
spark.stop()