
import pandas as pd
import random

# File paths
train_path = "train-00000-of-00001-b1700331af6d3576.parquet"
test_path = "test-00000-of-00001-460abe60f17dbc1c.parquet"
merged_train_path = "merged_train.parquet"
merged_test_path = "merged_test.parquet"

# Load datasets
train_df = pd.read_parquet(train_path)
test_df = pd.read_parquet(test_path)

# Randomly select 100 samples from test to move to train
random.seed(42)
move_count = min(100, len(test_df))
move_indices = random.sample(range(len(test_df)), move_count)
move_samples = test_df.iloc[move_indices]

# Remove selected samples from test
test_df = test_df.drop(test_df.index[move_indices])

# Add moved samples to train
train_df = pd.concat([train_df, move_samples], ignore_index=True)

# Save merged datasets
train_df.to_parquet(merged_train_path, index=False)
test_df.to_parquet(merged_test_path, index=False)

print(f"Merged train size: {len(train_df)}")
print(f"Merged test size: {len(test_df)}")