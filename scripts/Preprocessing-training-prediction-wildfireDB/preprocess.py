import pandas as pd
import numpy as np
import time
import os
import tempfile
from shapely import wkt

print("="*80)
print("WILDFIRE DATASET PREPROCESSING PIPELINE")
print("="*80)

# Configuration
INPUT_PATH = r"d:\Downloads\wildfireDB\wildfireDB\features_array.csv"
OUTPUT_DIR = r"d:\Downloads\wildfireDB"
TRAINING_OUTPUT = os.path.join(OUTPUT_DIR, "features_array_2016-2017_training.csv")
VALIDATION_OUTPUT = os.path.join(OUTPUT_DIR, "features_array_2016-2017_validation.csv")
TEST_OUTPUT = os.path.join(OUTPUT_DIR, "features_array_2016-2017_test.csv")

RANDOM_SEED = 42
TRAINING_SPREAD = 40000
TRAINING_NO_SPREAD = 40000
VALIDATION_SPREAD = 10000
VALIDATION_NO_SPREAD = 10000
CHUNKSIZE = 100000

print(f"\nInput: {INPUT_PATH}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"\nTarget datasets:")
print(f"  Training:   {TRAINING_SPREAD + TRAINING_NO_SPREAD:,} rows")
print(f"  Validation: {VALIDATION_SPREAD + VALIDATION_NO_SPREAD:,} rows")
print(f"  Test:       Remaining rows")

start_time = time.time()

# ============================================================================
# STEP 1: REMOVE 149TH USELESS COLUMN
# ============================================================================
print("\n" + "="*80)
print("STEP 1: REMOVE 149TH USELESS COLUMN")
print("="*80)

temp_step1 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step1_path = temp_step1.name
temp_step1.close()

total_rows = 0
first_chunk = True

print("\nKeeping only first 148 columns...")

for chunk in pd.read_csv(INPUT_PATH, sep="\t", chunksize=CHUNKSIZE, iterator=True, index_col=False, low_memory=False, header=0):
    # Keep only the first 148 columns
    chunk_cleaned = chunk.iloc[:, :148]
    
    # Write to output file
    # First chunk writes header, subsequent chunks append without header
    if first_chunk:
        chunk_cleaned.to_csv(temp_step1_path, sep="\t", index=False, mode='w')
        first_chunk = False
    else:
        chunk_cleaned.to_csv(temp_step1_path, sep="\t", index=False, mode='a', header=False)
    
    total_rows += len(chunk)

print(f"Processed {total_rows:,} rows")

# ============================================================================
# STEP 2: SPLIT BY YEAR (KEEP 2016-2017 ONLY)
# ============================================================================
print("\n" + "="*80)
print("STEP 2: SPLIT BY YEAR (KEEP 2016-2017 ONLY)")
print("="*80)

temp_step2 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step2_path = temp_step2.name
temp_step2.close()

total_rows = 0
testing_rows = 0
first_testing_chunk = True

print("\nExtracting 2016-2017 data...")

for chunk in pd.read_csv(temp_step1_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, index_col=False, low_memory=False):
    # Parse the acq_date column to extract the year
    chunk['year'] = pd.to_datetime(chunk['acq_date'], format="%Y-%m-%d", errors='coerce').dt.year
    
    # Extract and write 2016-2017 only row data
    chunk_2016_2017 = chunk[chunk['year'].between(2016, 2017, inclusive='both')].copy()
    
    # Drop the temporary 'year' column before saving
    chunk_2016_2017 = chunk_2016_2017.drop(columns=['year'])
    
    # Write testing data
    if len(chunk_2016_2017) > 0:
        if first_testing_chunk:
            chunk_2016_2017.to_csv(temp_step2_path, sep="\t", index=False, mode='w')
            first_testing_chunk = False
        else:
            chunk_2016_2017.to_csv(temp_step2_path, sep="\t", index=False, mode='a', header=False)
        testing_rows += len(chunk_2016_2017)
    
    total_rows += len(chunk)

os.remove(temp_step1_path)
print(f"Extracted {testing_rows:,} rows from 2016-2017")

# ============================================================================
# STEP 3: COLUMN REMOVAL AND CLASS ATTRIBUTE CONVERSION
# ============================================================================
print("\n" + "="*80)
print("STEP 3: COLUMN REMOVAL AND CLASS ATTRIBUTE CONVERSION")
print("="*80)

temp_step3 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step3_path = temp_step3.name
temp_step3.close()

total_rows = 0
first_chunk = True

print("\nRemoving TEMP_ave and Neighbour_acq_time, creating fire_spread...")

for chunk in pd.read_csv(temp_step2_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    # Remove TEMP_ave column
    if 'TEMP_ave' in chunk.columns:
        chunk = chunk.drop(columns=['TEMP_ave'])
    
    # Create fire_spread from Neighbour_frp
    chunk['fire_spread'] = chunk['Neighbour_frp'].notna().astype(int)
    chunk = chunk.drop(columns=['Neighbour_frp'])
    
    # Remove Neighbour_acq_time column
    if 'Neighbour_acq_time' in chunk.columns:
        chunk = chunk.drop(columns=['Neighbour_acq_time'])
    
    chunk.to_csv(temp_step3_path, sep="\t", index=False, mode='w' if first_chunk else 'a', header=first_chunk)
    first_chunk = False
    total_rows += len(chunk)

os.remove(temp_step2_path)
print(f"Processed {total_rows:,} rows")

# ============================================================================
# STEP 4: REMOVE INCOMPLETE ROWS
# ============================================================================
print("\n" + "="*80)
print("STEP 4: REMOVE INCOMPLETE ROWS")
print("="*80)

temp_step4 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step4_path = temp_step4.name
temp_step4.close()

total_rows_kept = 0
total_rows_removed = 0
first_chunk = True

print("\nRemoving rows with any NaN values...")

for chunk in pd.read_csv(temp_step3_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    rows_before = len(chunk)
    chunk_clean = chunk.dropna()
    rows_after = len(chunk_clean)
    
    total_rows_kept += rows_after
    total_rows_removed += (rows_before - rows_after)
    
    if len(chunk_clean) > 0:
        chunk_clean.to_csv(temp_step4_path, sep="\t", index=False, mode='w' if first_chunk else 'a', header=first_chunk)
        first_chunk = False

os.remove(temp_step3_path)
print(f"Kept {total_rows_kept:,} rows, removed {total_rows_removed:,} rows")

# ============================================================================
# STEP 5: PROCESS MULTI-VALUE COLUMNS
# ============================================================================
print("\n" + "="*80)
print("STEP 5: PROCESS MULTI-VALUE COLUMNS")
print("="*80)

temp_step5 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step5_path = temp_step5.name
temp_step5.close()

def process_multi_value_frp(frp_value):
    """Take the highest FRP value from comma-separated values."""
    if pd.isna(frp_value):
        return np.nan
    
    frp_str = str(frp_value)
    if ',' in frp_str:
        # Split by comma and convert to float, then take max
        values = [float(v.strip()) for v in frp_str.split(',') if v.strip()]
        return max(values) if values else np.nan
    else:
        try:
            return float(frp_str)
        except:
            return np.nan

def process_multi_value_acq_time(time_value):
    """Take the average time from comma-separated time values."""
    if pd.isna(time_value):
        return np.nan
    
    time_str = str(time_value)
    if ',' in time_str:
        # Split by comma and convert to float (assuming HHMM format), then take average
        values = [float(v.strip()) for v in time_str.split(',') if v.strip()]
        return np.mean(values) if values else np.nan
    else:
        try:
            return float(time_str)
        except:
            return np.nan

def calculate_shape_area(shape_wkt):
    """Calculate area from WKT string."""
    if pd.isna(shape_wkt):
        return np.nan
    
    try:
        polygon = wkt.loads(str(shape_wkt))
        return polygon.area
    except Exception as e:
        # If parsing fails, return NaN
        return np.nan

total_rows = 0
first_chunk = True

print("\nProcessing frp, acq_time, Shape, and Neighbour_Shape...")

for chunk in pd.read_csv(temp_step4_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    # Process frp
    if 'frp' in chunk.columns:
        chunk['frp'] = chunk['frp'].apply(process_multi_value_frp)
    
    # Process acq_time
    if 'acq_time' in chunk.columns:
        chunk['acq_time'] = chunk['acq_time'].apply(process_multi_value_acq_time)
    
    # Process Shape -> Shape_area
    if 'Shape' in chunk.columns:
        chunk['Shape_area'] = chunk['Shape'].apply(calculate_shape_area)
        chunk = chunk.drop(columns=['Shape'])
    
    # Process Neighbour_Shape -> Neighbour_Shape_area
    if 'Neighbour_Shape' in chunk.columns:
        chunk['Neighbour_Shape_area'] = chunk['Neighbour_Shape'].apply(calculate_shape_area)
        chunk = chunk.drop(columns=['Neighbour_Shape'])
    
    chunk.to_csv(temp_step5_path, sep="\t", index=False, mode='w' if first_chunk else 'a', header=first_chunk)
    first_chunk = False
    total_rows += len(chunk)

os.remove(temp_step4_path)
print(f"Processed {total_rows:,} rows")

# ============================================================================
# STEP 6: SPLIT DATE COLUMN
# ============================================================================
print("\n" + "="*80)
print("STEP 6: SPLIT DATE COLUMN")
print("="*80)

temp_step6 = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
temp_step6_path = temp_step6.name
temp_step6.close()

total_rows = 0
first_chunk = True

print("\nConverting acq_date to year, month, day, dayofyear...")

for chunk in pd.read_csv(temp_step5_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    if 'acq_date' in chunk.columns:
        chunk['acq_date'] = pd.to_datetime(chunk['acq_date'], errors='coerce')
        chunk['acq_date_year'] = chunk['acq_date'].dt.year
        chunk['acq_date_month'] = chunk['acq_date'].dt.month
        chunk['acq_date_day'] = chunk['acq_date'].dt.day
        chunk['acq_date_dayofyear'] = chunk['acq_date'].dt.dayofyear
        chunk = chunk.drop(columns=['acq_date'])
    
    chunk.to_csv(temp_step6_path, sep="\t", index=False, mode='w' if first_chunk else 'a', header=first_chunk)
    first_chunk = False
    total_rows += len(chunk)

os.remove(temp_step5_path)
print(f"Processed {total_rows:,} rows")

# ============================================================================
# STEP 7: COLLECT SAMPLES FOR TRAIN/VAL SPLIT
# ============================================================================
print("\n" + "="*80)
print("STEP 7: COLLECT SAMPLES FOR TRAIN/VAL SPLIT")
print("="*80)

# Configuration for chunk processing
total_rows = 0
spread_count = 0
no_spread_count = 0

# Lists to store sampled indices for each category
spread_indices = []
no_spread_indices = []

# Total needed for training + validation
total_spread_needed = TRAINING_SPREAD + VALIDATION_SPREAD
total_no_spread_needed = TRAINING_NO_SPREAD + VALIDATION_NO_SPREAD

# Set random seed
np.random.seed(RANDOM_SEED)

print("\nScanning dataset for balanced sampling...")

# First pass: Collect samples for training and validation
chunk_num = 0
for chunk in pd.read_csv(temp_step6_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    chunk_num += 1
    total_rows += len(chunk)
    
    # Count spread and no-spread in this chunk
    chunk_spread = chunk[chunk['fire_spread'] == 1]
    chunk_no_spread = chunk[chunk['fire_spread'] == 0]
    
    spread_count += len(chunk_spread)
    no_spread_count += len(chunk_no_spread)
    
    # Collect spread samples if we still need more
    if len(spread_indices) < total_spread_needed and len(chunk_spread) > 0:
        needed = total_spread_needed - len(spread_indices)
        to_sample = min(needed, len(chunk_spread))
        sampled = chunk_spread.sample(n=to_sample, random_state=RANDOM_SEED + chunk_num)
        spread_indices.extend(sampled.index.tolist())
    
    # Collect no-spread samples if we still need more
    if len(no_spread_indices) < total_no_spread_needed and len(chunk_no_spread) > 0:
        needed = total_no_spread_needed - len(no_spread_indices)
        to_sample = min(needed, len(chunk_no_spread))
        sampled = chunk_no_spread.sample(n=to_sample, random_state=RANDOM_SEED + chunk_num)
        no_spread_indices.extend(sampled.index.tolist())
    
    # Stop early if we've collected enough samples
    if len(spread_indices) >= total_spread_needed and len(no_spread_indices) >= total_no_spread_needed:
        # Continue reading to get total counts
        for remaining_chunk in pd.read_csv(temp_step6_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False, skiprows=range(1, total_rows + 1)):
            chunk_num += 1
            total_rows += len(remaining_chunk)
            spread_count += (remaining_chunk['fire_spread'] == 1).sum()
            no_spread_count += (remaining_chunk['fire_spread'] == 0).sum()
        break

print(f"Total rows: {total_rows:,}")
print(f"Collected {len(spread_indices):,} spread, {len(no_spread_indices):,} no-spread samples")

# Verify we have enough data
if len(spread_indices) < total_spread_needed:
    print(f"\nERROR: Not enough 'spread' samples.")
    print(f"  Required: {total_spread_needed:,}")
    print(f"  Available: {spread_count:,}")
    print(f"  Collected: {len(spread_indices):,}")
    exit(1)

if len(no_spread_indices) < total_no_spread_needed:
    print(f"\nERROR: Not enough 'no-spread' samples.")
    print(f"  Required: {total_no_spread_needed:,}")
    print(f"  Available: {no_spread_count:,}")
    print(f"  Collected: {len(no_spread_indices):,}")
    exit(1)

# ============================================================================
# STEP 8: SPLIT INDICES
# ============================================================================
print("\n" + "="*80)
print("STEP 8: SPLIT INDICES")
print("="*80)

# Shuffle the collected indices
np.random.shuffle(spread_indices)
np.random.shuffle(no_spread_indices)

# Split into training and validation
training_spread_indices = set(spread_indices[:TRAINING_SPREAD])
validation_spread_indices = set(spread_indices[TRAINING_SPREAD:TRAINING_SPREAD + VALIDATION_SPREAD])

training_no_spread_indices = set(no_spread_indices[:TRAINING_NO_SPREAD])
validation_no_spread_indices = set(no_spread_indices[TRAINING_NO_SPREAD:TRAINING_NO_SPREAD + VALIDATION_NO_SPREAD])

print(f"Training indices:   {len(training_spread_indices) + len(training_no_spread_indices):,}")
print(f"Validation indices: {len(validation_spread_indices) + len(validation_no_spread_indices):,}")

# ============================================================================
# STEP 9: EXTRACT AND WRITE DATASETS
# ============================================================================
print("\n" + "="*80)
print("STEP 9: EXTRACT AND WRITE DATASETS")
print("="*80)

print("\nExtracting training, validation, and test sets...")

# Initialize temporary lists to collect small batches
training_batch = []
validation_batch = []
test_batch = []

# Counters
training_rows_collected = 0
validation_rows_collected = 0
test_rows_collected = 0
training_spread_count = 0
training_no_spread_count = 0
validation_spread_count = 0
validation_no_spread_count = 0
test_spread_count = 0
test_no_spread_count = 0

# File initialization flags
first_training_write = True
first_validation_write = True
first_test_write = True

# Write every N chunks
WRITE_EVERY_N_CHUNKS = 10

chunk_num = 0
for chunk in pd.read_csv(temp_step6_path, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    chunk_num += 1
    
    # Separate chunk into the three datasets based on indices
    training_mask = chunk.index.isin(training_spread_indices) | chunk.index.isin(training_no_spread_indices)
    validation_mask = chunk.index.isin(validation_spread_indices) | chunk.index.isin(validation_no_spread_indices)
    
    training_chunk = chunk[training_mask]
    validation_chunk = chunk[validation_mask]
    test_chunk = chunk[~training_mask & ~validation_mask]
    
    # Add to batches
    if len(training_chunk) > 0:
        training_batch.append(training_chunk)
        training_rows_collected += len(training_chunk)
        training_spread_count += (training_chunk['fire_spread'] == 1).sum()
        training_no_spread_count += (training_chunk['fire_spread'] == 0).sum()
    
    if len(validation_chunk) > 0:
        validation_batch.append(validation_chunk)
        validation_rows_collected += len(validation_chunk)
        validation_spread_count += (validation_chunk['fire_spread'] == 1).sum()
        validation_no_spread_count += (validation_chunk['fire_spread'] == 0).sum()
    
    if len(test_chunk) > 0:
        test_batch.append(test_chunk)
        test_rows_collected += len(test_chunk)
        test_spread_count += (test_chunk['fire_spread'] == 1).sum()
        test_no_spread_count += (test_chunk['fire_spread'] == 0).sum()
    
    # Write to files every N chunks to avoid memory overflow
    if chunk_num % WRITE_EVERY_N_CHUNKS == 0:
        # Write training batch
        if len(training_batch) > 0:
            batch_df = pd.concat(training_batch, ignore_index=True)
            batch_df.to_csv(TRAINING_OUTPUT, sep="\t", index=False, mode='w' if first_training_write else 'a', header=first_training_write)
            first_training_write = False
            training_batch = []  # Clear batch
        
        # Write validation batch
        if len(validation_batch) > 0:
            batch_df = pd.concat(validation_batch, ignore_index=True)
            batch_df.to_csv(VALIDATION_OUTPUT, sep="\t", index=False, mode='w' if first_validation_write else 'a', header=first_validation_write)
            first_validation_write = False
            validation_batch = []  # Clear batch
        
        # Write test batch
        if len(test_batch) > 0:
            batch_df = pd.concat(test_batch, ignore_index=True)
            batch_df.to_csv(TEST_OUTPUT, sep="\t", index=False, mode='w' if first_test_write else 'a', header=first_test_write)
            first_test_write = False
            test_batch = []  # Clear batch

# Write any remaining data in the batches
if len(training_batch) > 0:
    batch_df = pd.concat(training_batch, ignore_index=True)
    batch_df.to_csv(TRAINING_OUTPUT, sep="\t", index=False, mode='w' if first_training_write else 'a', header=first_training_write)
    training_batch = []

if len(validation_batch) > 0:
    batch_df = pd.concat(validation_batch, ignore_index=True)
    batch_df.to_csv(VALIDATION_OUTPUT, sep="\t", index=False, mode='w' if first_validation_write else 'a', header=first_validation_write)
    validation_batch = []

if len(test_batch) > 0:
    batch_df = pd.concat(test_batch, ignore_index=True)
    batch_df.to_csv(TEST_OUTPUT, sep="\t", index=False, mode='w' if first_test_write else 'a', header=first_test_write)
    test_batch = []

os.remove(temp_step6_path)
print("Extraction complete")

# ============================================================================
# STEP 10: SHUFFLE DATASETS
# ============================================================================
print("\n" + "="*80)
print("STEP 10: SHUFFLE DATASETS")
print("="*80)

# Shuffle training set
print("\nShuffling training set...")
training_set = pd.read_csv(TRAINING_OUTPUT, sep="\t", low_memory=False)
training_set = training_set.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
training_set.to_csv(TRAINING_OUTPUT, sep="\t", index=False)
print(f"Training: {len(training_set):,} rows")
del training_set

# Shuffle validation set
print("Shuffling validation set...")
validation_set = pd.read_csv(VALIDATION_OUTPUT, sep="\t", low_memory=False)
validation_set = validation_set.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
validation_set.to_csv(VALIDATION_OUTPUT, sep="\t", index=False)
print(f"Validation: {len(validation_set):,} rows")
del validation_set

# Shuffle test set (disk-based for large files)
print("Shuffling test set (disk-based)...")

# Create temporary directory for chunk files
temp_dir = tempfile.mkdtemp()

# Split test set into numbered chunk files
chunk_files = []
chunk_num = 0

for chunk in pd.read_csv(TEST_OUTPUT, sep="\t", chunksize=CHUNKSIZE, iterator=True, low_memory=False):
    chunk_file = os.path.join(temp_dir, f"chunk_{chunk_num:04d}.csv")
    chunk.to_csv(chunk_file, sep="\t", index=False)
    chunk_files.append(chunk_file)
    chunk_num += 1

# Shuffle the order of chunk files
np.random.seed(RANDOM_SEED)
np.random.shuffle(chunk_files)

# Shuffle rows within each chunk and write to final file
TEST_PATH_SHUFFLED = TEST_OUTPUT.replace('.csv', '_shuffled.csv')
first_write = True

for i, chunk_file in enumerate(chunk_files):
    # Read chunk
    chunk = pd.read_csv(chunk_file, sep="\t", low_memory=False)
    
    # Shuffle rows within this chunk
    chunk = chunk.sample(frac=1, random_state=RANDOM_SEED + i).reset_index(drop=True)
    
    # Write to output file
    chunk.to_csv(TEST_PATH_SHUFFLED, sep="\t", index=False, mode='w' if first_write else 'a', header=first_write)
    first_write = False
    
    # Delete temporary chunk file
    os.remove(chunk_file)

# Replace original test file with shuffled version
if os.path.exists(TEST_OUTPUT):
    os.remove(TEST_OUTPUT)
os.rename(TEST_PATH_SHUFFLED, TEST_OUTPUT)

# Clean up temporary directory
os.rmdir(temp_dir)

print(f"Test: {test_rows_collected:,} rows")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "="*80)
print("PREPROCESSING COMPLETE")
print("="*80)

total_time = time.time() - start_time
print(f"\nTotal processing time: {total_time:.2f} seconds")
print(f"\nOutput files:")
print(f"  Training:   {TRAINING_OUTPUT}")
print(f"  Validation: {VALIDATION_OUTPUT}")
print(f"  Test:       {TEST_OUTPUT}")
print("\n" + "="*80)
