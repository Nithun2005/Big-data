import pandas as pd
from kafka import KafkaProducer
import json
import time
from datetime import datetime
import sys

# --- Configuration ---
KAFKA_BROKER = 'localhost:9092' # Use localhost and mapped port
KAFKA_TOPIC = 'transactions_stream'
DATA_FILE = 'transactions_realistic_time_ordered.csv'

# Calculate sleep time for 150 messages per second
TARGET_RATE_HZ = 150
SEND_INTERVAL_SECONDS = 1.0 / TARGET_RATE_HZ

# --- Connect to Kafka ---
print(f"Connecting to Kafka broker at {KAFKA_BROKER}...")
try:
    producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        linger_ms=0, # Send messages immediately
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    print("Kafka Producer connected successfully.")
except Exception as e:
    print(f"Error connecting to Kafka: {e}")
    sys.exit(1)

# --- Load Data ---
print(f"Loading data from {DATA_FILE}...")
try:
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded {len(df)} transaction templates.")
except FileNotFoundError:
    print(f"Error: Data file '{DATA_FILE}' not found.")
    sys.exit(1)
except Exception as e:
    print(f"Error processing data file: {e}")
    sys.exit(1)

# --- Send Data ---
print(f"Starting to send transactions to topic '{KAFKA_TOPIC}' at ~{TARGET_RATE_HZ} messages/second...")
print("Using current system time for each message.")
print("Press Ctrl+C to stop.")

start_time = time.time()
sent_count = 0

try:
    while True: # Loop indefinitely
        for index, row in df.iterrows():
            current_timestamp_dt = datetime.now()
            current_timestamp_iso = current_timestamp_dt.isoformat(sep=' ', timespec='seconds')

            message = row.to_dict()
            message['timestamp'] = current_timestamp_iso
            message['timestamp_dt'] = current_timestamp_iso

            producer.send(KAFKA_TOPIC, value=message)
            sent_count += 1

            time.sleep(SEND_INTERVAL_SECONDS)

            if sent_count % 1500 == 0:
                elapsed_time = time.time() - start_time
                rate = sent_count / elapsed_time if elapsed_time > 0 else 0
                print(f"Sent {sent_count} messages... Current Rate: {rate:.1f} msg/sec")

except KeyboardInterrupt:
    print("\nStopping producer...")
except Exception as e:
    print(f"\nAn error occurred while sending messages: {e}")
finally:
    print("Flushing remaining messages...")
    producer.flush()
    print("Closing Kafka producer.")
    producer.close()