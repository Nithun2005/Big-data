import pandas as pd
import numpy as np
from faker import Faker
import random, time, uuid

N_ROWS = 100_000
OUTPUT_FILE = 'dataset_100k.csv'
FRAUD_RATIO = 0.003
N_FRAUD = int(N_ROWS * FRAUD_RATIO)
N_NORMAL = N_ROWS - N_FRAUD

categories = ['online_retail', 'gaming', 'travel', 'food_delivery', 'electronics', 'grocery', 'utility_bill', 'other']
country_codes = ['US', 'GB', 'IN', 'AU', 'DE', 'FR', 'CA', 'SG']

print(f"Generating {N_ROWS:,} rows for {OUTPUT_FILE}...")
fake_gen = Faker()

data = {
    'timestamp': np.random.uniform(time.time() - 3600*24*30, time.time(), N_ROWS),
    'merchant_category': np.random.choice(categories, N_ROWS),
    'country_code': np.random.choice(country_codes, N_ROWS),
}
data['is_fraud'] = np.concatenate([np.ones(N_FRAUD), np.zeros(N_NORMAL)]).astype(int)
data['amount'] = np.concatenate([
    np.random.uniform(500, 4000, N_FRAUD),
    np.random.lognormal(3.5, 1, N_NORMAL)
]).round(2)
data['merchant_category'][:N_FRAUD] = np.random.choice(
    ['gaming', 'electronics', 'travel'], N_FRAUD
)
df = pd.DataFrame(data)

print("Generating UUIDs...")
df['transaction_id'] = [str(uuid.uuid4()) for _ in range(N_ROWS)]
df['user_id'] = [str(uuid.uuid4()) for _ in range(N_ROWS)]
df['merchant_id'] = [str(uuid.uuid4()) for _ in range(N_ROWS)]
df['txnID'] = np.arange(1, N_ROWS + 1)

final_cols = ['txnID', 'transaction_id', 'user_id', 'timestamp', 'amount', 
              'merchant_id', 'merchant_category', 'country_code', 'is_fraud']
df = df.sample(frac=1).reset_index(drop=True)[final_cols]

print(f"Saving to {OUTPUT_FILE}...")
df.to_csv(OUTPUT_FILE, index=False)
print("--- CSV Generation Complete ---")