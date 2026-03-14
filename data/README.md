# Cover Letter Data Augmentation

This repository contains data processing and augmentation scripts for improving cover letter generation models.

## Problem Statement

The current F1 score plateaus at 0.75-0.77 without overfitting, but the target is ~0.8. Data augmentation can help by:
- Creating more diverse training examples
- Improving model generalization
- Handling entity variations better

## Data Augmentation Strategy

The `data_augmentation.py` script implements intelligent entity swapping that:

### 1. **Swap Types**
- **Company Names**: Swaps hiring companies and updates all mentions in cover letters
- **Qualifications**: Swaps degree requirements (BSc, MSc, PhD) and updates cover letters
- **Years of Experience**: Swaps experience requirements (e.g., "5+ years" ↔ "3 years")
- **Past Experience**: Swaps previous job history and company mentions
- **Current Experience**: Swaps current job positions
- **Skillsets**: Swaps technical skills (Python, SQL, etc.)

### 2. **Key Features**
- ✅ **Intelligent Replacement**: Uses regex and fuzzy matching to find entity mentions
- ✅ **Sentence Structure Preservation**: Only replaces entities, not sentence structure
- ✅ **Context-Aware**: Pairs samples with same job title for coherent augmentation
- ✅ **Validation**: Only includes augmented samples where cover letter actually changed
- ✅ **Fallback Mode**: Works without spaCy (using regex only)

### 3. **How It Works**

```
Original Sample 1:               Original Sample 2:
- Company: XYZ Corp             - Company: ABC Tech
- Qualification: BSc in CS      - Qualification: MSc in AI
- Experience: 5+ years          - Experience: 3 years
- Cover Letter: "...at XYZ      - Cover Letter: "...at ABC
  Corp...BSc...5+ years..."       Tech...MSc...3 years..."

                    ↓ Augmentation ↓

Augmented Sample 1:              Augmented Sample 2:
- Company: ABC Tech              - Company: XYZ Corp
- Qualification: MSc in AI       - Qualification: BSc in CS
- Experience: 3 years            - Experience: 5+ years
- Cover Letter: "...at ABC       - Cover Letter: "...at XYZ
  Tech...MSc...3 years..."         Corp...BSc...5+ years..."
```

## Installation

### Step 1: Install Dependencies

```bash
# Install Python packages
pip install -e .

# Or with uv
uv sync
```

### Step 2: Install spaCy Model (Optional but Recommended)

```bash
python -m spacy download en_core_web_sm
```

Note: The script will work without spaCy but may have reduced accuracy in entity extraction.

## Usage

### Basic Usage

```bash
python data_augmentation.py
```

This will:
1. Load training data from `train-00000-of-00001-b1700331af6d3576.parquet`
2. Perform all augmentation types
3. Save augmented dataset to `processed_data/augmented_train.parquet`

### Advanced Usage

You can customize the augmentation in the script:

```python
from data_augmentation import CoverLetterAugmenter
import pandas as pd

# Load your data
df = pd.read_parquet("train.parquet")

# Initialize augmenter
augmenter = CoverLetterAugmenter(seed=42)

# Customize augmentation
augmented_df = augmenter.augment_dataset(
    df,
    augmentation_types=['companies', 'qualifications', 'years'],
    samples_per_type=50,  # Number of augmented samples per type
    min_similarity=0.3
)

# Save results
augmented_df.to_parquet("augmented_output.parquet")
```

### Augmentation Types

You can select specific augmentation types:

```python
AUGMENTATION_TYPES = [
    'companies',           # Swap hiring companies
    'qualifications',      # Swap degree requirements
    'years',              # Swap years of experience
    'past_experience',    # Swap past job history
    'current_experience', # Swap current positions
    'skills'              # Swap skillsets
]
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `samples_per_type` | 30 | Number of augmented samples per augmentation type |
| `min_similarity` | 0.3 | Minimum similarity for pairing samples |
| `seed` | 42 | Random seed for reproducibility |

## Expected Results

With default settings (6 augmentation types × 30 samples):
- Original dataset: ~200 samples
- Augmented samples: ~180-360 samples (depending on valid swaps)
- Final dataset: ~380-560 samples
- **Augmentation ratio: ~1.9-2.8x**

This should help push your F1 score from 0.75-0.77 → 0.80+

## File Structure

```
data/
├── data_augmentation.py          # Main augmentation script
├── data_processing.py             # Data preprocessing utilities
├── train-00000-of-00001-*.parquet # Original training data
├── test-00000-of-00001-*.parquet  # Original test data
├── processed_data/                # Output directory
│   └── augmented_train.parquet    # Augmented training data
├── pyproject.toml                 # Dependencies
└── README.md                      # This file
```

## Validation

To verify the augmentation quality:

```python
import pandas as pd

# Load augmented data
df = pd.read_parquet("processed_data/augmented_train.parquet")

# Check a sample
sample = df.iloc[200]  # First augmented sample
print(f"Company: {sample['Hiring Company']}")
print(f"Qualifications: {sample['Qualifications']}")
print(f"\nCover Letter:\n{sample['Cover Letter'][:500]}")
```

Verify that:
- ✅ Entity mentions in cover letter match the swapped values
- ✅ Sentence structure is preserved
- ✅ Cover letter reads naturally
- ✅ No data corruption or invalid swaps

## Troubleshooting

### Issue: Low augmentation count

**Solution**: Increase `samples_per_type` or ensure your dataset has sufficient variety

### Issue: spaCy not found warning

**Solution**: Install spaCy model:
```bash
python -m spacy download en_core_web_sm
```

### Issue: Entities not being replaced

**Solution**: Check if entities exist in the cover letter. The script uses fuzzy matching but exact entity mentions work best.

## Next Steps

After augmentation:

1. **Train your model** on the augmented dataset
2. **Monitor F1 score** - target is 0.80+
3. **Adjust parameters** if needed:
   - Increase `samples_per_type` for more data
   - Modify augmentation types based on what helps most
   - Experiment with different combinations

4. **Fine-tune further**:
   - Add more augmentation types (e.g., job titles, applicant names)
   - Implement back-translation for paraphrasing
   - Use synonym replacement for skills

## License

MIT License

## Contact

For questions or issues, please open an issue in the repository.
