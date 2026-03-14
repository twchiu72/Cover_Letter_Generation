import pandas as pd
import re

def audit_dataset_quality(file_path):
    # Load your augmented data
    df = pd.read_parquet(file_path)
    
    def calculate_skill_recall(row):
        # 1. Clean and tokenize the skills from your input column
        skills_input = str(row['Skillsets']).lower()
        # Split by commas and strip whitespace
        skills_list = [s.strip() for s in re.split(r',|;', skills_input) if s.strip()]
        
        if not skills_list: return 0.0
        
        # 2. Check how many of these skills appear in the target Cover Letter
        cover_letter = str(row['Cover Letter']).lower()
        found_count = sum(1 for skill in skills_list if skill in cover_letter)
        
        return found_count / len(skills_list)

    # Apply the audit
    df['skill_recall'] = df.apply(calculate_skill_recall, axis=1)
    
    # 3. Calculate Global Statistics
    avg_recall = df['skill_recall'].mean()
    perfect_rows = (df['skill_recall'] == 1.0).sum()
    poor_rows = (df['skill_recall'] < 0.5).sum()
    
    print(f"--- Dataset Audit Results (BEFORE Filtering) ---")
    print(f"Total Rows: {len(df)}")
    print(f"Average Skill Recall: {avg_recall:.2%} (Target: >85%)")
    print(f"Rows with 100% Skill Usage: {perfect_rows}")
    print(f"Rows ignoring most skills (<30%): {poor_rows}")
    
    # Show examples of 'lazy' training data
    if poor_rows > 0:
        print("\nExample of a 'Lazy' Row (Low Recall):")
        lazy_row = df[df['skill_recall'] < 0.5].iloc[0]
        print(f"Skills Provided: {lazy_row['Skillsets']}")
        print(f"Letter Preview: {lazy_row['Cover Letter'][:200]}")
    
    # Filter out rows with skill_recall < 0.5
    df_filtered = df[df['skill_recall'] >= 0.5].copy()
    
    # Remove the skill_recall column before saving
    df_filtered = df_filtered.drop('skill_recall', axis=1)
    
    # Save the filtered dataset
    output_path = file_path.replace('.parquet', '_filtered.parquet')
    df_filtered.to_parquet(output_path, index=False)
    
    # Print results after filtering
    print(f"\n--- Dataset After Filtering ---")
    print(f"Remaining Rows: {len(df_filtered)}")
    print(f"Removed Rows: {len(df) - len(df_filtered)}")
    print(f"Saved filtered dataset to: {output_path}")

# Run the audit on your training file
audit_dataset_quality("processed_data/final_filtered.parquet")