"""
Data Augmentation Script for Cover Letter Generation Dataset

This script performs intelligent data augmentation by:
1. Swapping preferred qualifications, years of experience, companies, skillsets, etc.
2. Updating corresponding parts in cover letters while preserving sentence structure
3. Creating diverse training examples to improve model performance
"""

import pandas as pd
import numpy as np
import re
import random
from typing import Dict, List, Tuple, Optional
from copy import deepcopy
import spacy
from collections import defaultdict


class CoverLetterAugmenter:
    """Augment cover letter dataset by swapping entities and updating cover letters accordingly."""
    
    def __init__(self, seed: int = 42):
        """
        Initialize the augmenter.
        
        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        np.random.seed(seed)
        
        # Try to load spaCy model, fallback to regex-only mode if not available
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.use_spacy = True
        except:
            print("Warning: spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            print("Falling back to regex-based mode.")
            self.use_spacy = False
            self.nlp = None
    
    def extract_years_from_text(self, text: str) -> List[str]:
        """Extract year mentions from text (e.g., '5+ years', '3 years', '10-12 years')."""
        if pd.isna(text):
            return []
        
        patterns = [
            r'\d+\+?\s*(?:to|-)\s*\d+\s*years?',  # "3-5 years", "10 to 12 years"
            r'\d+\+\s*years?',  # "5+ years"
            r'\d+\s*years?',  # "3 years"
        ]
        
        matches = []
        for pattern in patterns:
            matches.extend(re.findall(pattern, text, re.IGNORECASE))
        
        return matches
    
    def extract_degree_mentions(self, text: str) -> List[str]:
        """Extract degree mentions (BSc, MSc, PhD, Bachelor's, Master's, etc.)."""
        if pd.isna(text):
            return []
        
        patterns = [
            r"(?:Bachelor'?s?|BSc|B\.S\.?)\s+(?:degree\s+)?(?:in\s+)?[\w\s,&/-]+",
            r"(?:Master'?s?|MSc|M\.S\.?)\s+(?:degree\s+)?(?:in\s+)?[\w\s,&/-]+",
            r"(?:PhD|Ph\.D\.?|Doctorate)\s+(?:degree\s+)?(?:in\s+)?[\w\s,&/-]*",
            r"(?:Bachelor'?s?|BSc|B\.S\.?)",
            r"(?:Master'?s?|MSc|M\.S\.?)",
            r"(?:PhD|Ph\.D\.?|Doctorate)",
        ]
        
        matches = []
        for pattern in patterns:
            matches.extend(re.findall(pattern, text, re.IGNORECASE))
        
        return list(set(matches))  # Remove duplicates
    
    def extract_company_names(self, text: str) -> List[str]:
        """Extract company names from experience text."""
        if pd.isna(text) or not text:
            return []
        
        # Pattern: "at [Company Name]" or "[Position] at [Company Name]"
        pattern = r'at\s+([A-Z][\w\s&.,()-]+?)(?:\s+for|\s+\(|$)'
        matches = re.findall(pattern, text)
        
        return [m.strip() for m in matches if len(m.strip()) > 1]
    
    def extract_skills(self, skillsets: str) -> List[str]:
        """Extract individual skills from skillsets string."""
        if pd.isna(skillsets) or not skillsets:
            return []
        
        # Split by comma and clean
        skills = [s.strip() for s in str(skillsets).split(',')]
        return [s for s in skills if s]
    
    def replace_in_cover_letter(self, cover_letter: str, old_text: str, new_text: str, 
                                fuzzy: bool = True) -> str:
        """
        Replace text in cover letter with intelligent matching.
        
        Args:
            cover_letter: Original cover letter text
            old_text: Text to find and replace
            new_text: Replacement text
            fuzzy: Whether to use fuzzy matching (case-insensitive, flexible whitespace)
        
        Returns:
            Updated cover letter
        """
        if pd.isna(cover_letter) or not cover_letter or pd.isna(old_text) or not old_text:
            return cover_letter
        
        # Direct replacement
        if old_text in cover_letter:
            return cover_letter.replace(old_text, new_text)
        
        if fuzzy:
            # Case-insensitive replacement
            pattern = re.escape(old_text)
            cover_letter = re.sub(pattern, new_text, cover_letter, flags=re.IGNORECASE)
        
        return cover_letter
    
    def swap_companies(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap hiring companies and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        company1 = row1['Hiring Company']
        company2 = row2['Hiring Company']
        
        if pd.notna(company1) and pd.notna(company2):
            # Swap hiring companies
            aug_row1['Hiring Company'] = company2
            aug_row2['Hiring Company'] = company1
            
            # Update cover letters
            if pd.notna(row1['Cover Letter']):
                aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                    row1['Cover Letter'], company1, company2, fuzzy=True
                )
            
            if pd.notna(row2['Cover Letter']):
                aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                    row2['Cover Letter'], company2, company1, fuzzy=True
                )
        
        return aug_row1, aug_row2
    
    def swap_qualifications(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap qualifications and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        qual1 = row1.get('Qualifications', '')
        qual2 = row2.get('Qualifications', '')
        pref_qual1 = row1.get('Preferred Qualifications', '')
        pref_qual2 = row2.get('Preferred Qualifications', '')
        
        if pd.notna(qual1) and pd.notna(qual2):
            # Extract degrees from qualifications
            degrees1 = self.extract_degree_mentions(str(qual1))
            degrees2 = self.extract_degree_mentions(str(qual2))
            
            # Swap qualifications
            aug_row1['Qualifications'] = qual2
            aug_row2['Qualifications'] = qual1
            
            # Update cover letters with degree mentions
            if degrees1 and degrees2:
                for deg1 in degrees1:
                    # Find similar degree in qual2
                    deg2_candidates = [d for d in degrees2 if d.split()[0].lower() == deg1.split()[0].lower()]
                    if deg2_candidates:
                        deg2 = deg2_candidates[0]
                        aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row1['Cover Letter'], deg1, deg2, fuzzy=True
                        )
                
                for deg2 in degrees2:
                    deg1_candidates = [d for d in degrees1 if d.split()[0].lower() == deg2.split()[0].lower()]
                    if deg1_candidates:
                        deg1 = deg1_candidates[0]
                        aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row2['Cover Letter'], deg2, deg1, fuzzy=True
                        )
        
        # Swap preferred qualifications
        if pd.notna(pref_qual1) and pd.notna(pref_qual2):
            aug_row1['Preferred Qualifications'] = pref_qual2
            aug_row2['Preferred Qualifications'] = pref_qual1
        
        return aug_row1, aug_row2
    
    def swap_years_experience(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap years of experience mentions in qualifications and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        # Extract years from preferred qualifications and qualifications
        qual1 = str(row1.get('Preferred Qualifications', '')) + ' ' + str(row1.get('Qualifications', ''))
        qual2 = str(row2.get('Preferred Qualifications', '')) + ' ' + str(row2.get('Qualifications', ''))
        
        years1 = self.extract_years_from_text(qual1)
        years2 = self.extract_years_from_text(qual2)
        
        if years1 and years2:
            # Take the first (usually most prominent) year mention
            year1 = years1[0]
            year2 = years2[0]
            
            # Update cover letters
            aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                row1['Cover Letter'], year1, year2, fuzzy=True
            )
            aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                row2['Cover Letter'], year2, year1, fuzzy=True
            )
            
            # Update preferred qualifications
            if pd.notna(row1.get('Preferred Qualifications')):
                aug_row1['Preferred Qualifications'] = self.replace_in_cover_letter(
                    row1['Preferred Qualifications'], year1, year2, fuzzy=True
                )
            if pd.notna(row2.get('Preferred Qualifications')):
                aug_row2['Preferred Qualifications'] = self.replace_in_cover_letter(
                    row2['Preferred Qualifications'], year2, year1, fuzzy=True
                )
        
        return aug_row1, aug_row2
    
    def swap_past_experience(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap past working experience and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        past1 = row1.get('Past Working Experience', '')
        past2 = row2.get('Past Working Experience', '')
        
        if pd.notna(past1) and pd.notna(past2):
            # Extract company names
            companies1 = self.extract_company_names(past1)
            companies2 = self.extract_company_names(past2)
            
            # Swap past experience
            aug_row1['Past Working Experience'] = past2
            aug_row2['Past Working Experience'] = past1
            
            # Update cover letters with company mentions
            if companies1:
                for comp1 in companies1:
                    if companies2:
                        aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row1['Cover Letter'], comp1, companies2[0], fuzzy=True
                        )
            
            if companies2:
                for comp2 in companies2:
                    if companies1:
                        aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row2['Cover Letter'], comp2, companies1[0], fuzzy=True
                        )
        
        return aug_row1, aug_row2
    
    def swap_current_experience(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap current working experience and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        current1 = row1.get('Current Working Experience', '')
        current2 = row2.get('Current Working Experience', '')
        
        if pd.notna(current1) and pd.notna(current2):
            # Extract company names
            companies1 = self.extract_company_names(current1)
            companies2 = self.extract_company_names(current2)
            
            # Swap current experience
            aug_row1['Current Working Experience'] = current2
            aug_row2['Current Working Experience'] = current1
            
            # Update cover letters
            if companies1:
                for comp1 in companies1:
                    if companies2:
                        aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row1['Cover Letter'], comp1, companies2[0], fuzzy=True
                        )
            
            if companies2:
                for comp2 in companies2:
                    if companies1:
                        aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                            aug_row2['Cover Letter'], comp2, companies1[0], fuzzy=True
                        )
        
        return aug_row1, aug_row2
    
    def swap_skills(self, row1: pd.Series, row2: pd.Series) -> Tuple[pd.Series, pd.Series]:
        """Swap skillsets and update cover letters."""
        aug_row1 = row1.copy()
        aug_row2 = row2.copy()
        
        skills1 = row1.get('Skillsets', '')
        skills2 = row2.get('Skillsets', '')
        
        if pd.notna(skills1) and pd.notna(skills2):
            skill_list1 = self.extract_skills(skills1)
            skill_list2 = self.extract_skills(skills2)
            
            # Swap skillsets
            aug_row1['Skillsets'] = skills2
            aug_row2['Skillsets'] = skills1
            
            # Update cover letters with skill mentions
            for skill1 in skill_list1[:3]:  # Update top 3 skills to avoid over-replacement
                if skill_list2:
                    # Find a similar skill or use first one
                    replacement = skill_list2[0]
                    aug_row1['Cover Letter'] = self.replace_in_cover_letter(
                        aug_row1['Cover Letter'], skill1, replacement, fuzzy=True
                    )
            
            for skill2 in skill_list2[:3]:
                if skill_list1:
                    replacement = skill_list1[0]
                    aug_row2['Cover Letter'] = self.replace_in_cover_letter(
                        aug_row2['Cover Letter'], skill2, replacement, fuzzy=True
                    )
        
        return aug_row1, aug_row2
    
    def augment_pair(self, row1: pd.Series, row2: pd.Series, 
                     augmentation_type: str) -> Tuple[pd.Series, pd.Series]:
        """
        Perform a specific type of augmentation on a pair of rows.
        
        Args:
            row1: First row
            row2: Second row
            augmentation_type: Type of augmentation to perform
            
        Returns:
            Tuple of augmented rows
        """
        if augmentation_type == 'companies':
            return self.swap_companies(row1, row2)
        elif augmentation_type == 'qualifications':
            return self.swap_qualifications(row1, row2)
        elif augmentation_type == 'years':
            return self.swap_years_experience(row1, row2)
        elif augmentation_type == 'past_experience':
            return self.swap_past_experience(row1, row2)
        elif augmentation_type == 'current_experience':
            return self.swap_current_experience(row1, row2)
        elif augmentation_type == 'skills':
            return self.swap_skills(row1, row2)
        else:
            raise ValueError(f"Unknown augmentation type: {augmentation_type}")
    
    def augment_dataset(self, df: pd.DataFrame, 
                       augmentation_types: List[str] = None,
                       samples_per_type: int = 50,
                       min_similarity: float = 0.3) -> pd.DataFrame:
        """
        Augment the dataset with multiple augmentation strategies.
        
        Args:
            df: Original dataframe
            augmentation_types: List of augmentation types to apply
            samples_per_type: Number of augmented samples per augmentation type
            min_similarity: Minimum similarity for pairing (based on job title similarity)
            
        Returns:
            Augmented dataframe with original + augmented samples
        """
        if augmentation_types is None:
            augmentation_types = [
                'companies', 
                'qualifications', 
                'years',
                'past_experience',
                'current_experience',
                'skills'
            ]
        
        augmented_rows = []
        
        # Group by job title for better matching
        job_title_groups = df.groupby('Job Title')
        
        for aug_type in augmentation_types:
            print(f"\nPerforming {aug_type} augmentation...")
            samples_created = 0
            attempts = 0
            
            # First try within job title groups
            for job_title, group in job_title_groups:
                if len(group) < 2:
                    continue
                
                # Create pairs within same job title for better coherence
                num_pairs = min(samples_per_type // max(1, len(job_title_groups)), len(group) // 2)
                if num_pairs == 0:
                    num_pairs = min(5, len(group) // 2)  # At least try a few pairs
                
                for _ in range(num_pairs):
                    # Randomly select two different samples
                    indices = random.sample(range(len(group)), 2)
                    row1 = group.iloc[indices[0]]
                    row2 = group.iloc[indices[1]]
                    
                    attempts += 1
                    try:
                        aug_row1, aug_row2 = self.augment_pair(row1, row2, aug_type)
                        
                        # Add augmented samples (swap happened so they're different by definition)
                        # Just ensure the cover letter field exists
                        if pd.notna(aug_row1.get('Cover Letter')):
                            augmented_rows.append(aug_row1)
                            samples_created += 1
                        
                        if pd.notna(aug_row2.get('Cover Letter')):
                            augmented_rows.append(aug_row2)
                            samples_created += 1
                    except Exception as e:
                        print(f"Warning: Error during {aug_type} augmentation: {str(e)}")
                        continue
            
            # If we haven't created enough samples, try random pairs across job titles
            if samples_created < samples_per_type:
                additional_needed = samples_per_type - samples_created
                print(f"  Creating {additional_needed} more samples across job titles...")
                
                for _ in range(additional_needed // 2):
                    if len(df) < 2:
                        break
                    
                    indices = random.sample(range(len(df)), 2)
                    row1 = df.iloc[indices[0]]
                    row2 = df.iloc[indices[1]]
                    
                    attempts += 1
                    try:
                        aug_row1, aug_row2 = self.augment_pair(row1, row2, aug_type)
                        
                        if pd.notna(aug_row1.get('Cover Letter')):
                            augmented_rows.append(aug_row1)
                            samples_created += 1
                        
                        if pd.notna(aug_row2.get('Cover Letter')):
                            augmented_rows.append(aug_row2)
                            samples_created += 1
                    except Exception as e:
                        continue
            
            print(f"Created {samples_created} samples from {attempts} attempts for {aug_type} augmentation")
        
        # Combine original and augmented data
        augmented_df = pd.concat([df] + [pd.DataFrame([row]) for row in augmented_rows], 
                                 ignore_index=True)
        
        print(f"\nOriginal dataset size: {len(df)}")
        print(f"Augmented samples: {len(augmented_rows)}")
        print(f"Total dataset size: {len(augmented_df)}")
        
        return augmented_df


def main():
    """Main function to run data augmentation."""
    
    # Configuration
    TRAIN_PATH = "processed_data/augmented_train_filtered.parquet"
    OUTPUT_PATH = "processed_data/final.parquet"
    SEED = 42
    
    # Augmentation parameters
    AUGMENTATION_TYPES = [
        'companies',
        'qualifications', 
        'years',
        'past_experience',
        'current_experience',
        'skills'
    ]
    SAMPLES_PER_TYPE = 100  # Adjust based on your needs - aim for ~100 per type
    
    print("="*60)
    print("Cover Letter Data Augmentation")
    print("="*60)
    
    # Load training data
    print(f"\nLoading training data from {TRAIN_PATH}...")
    train_df = pd.read_parquet(TRAIN_PATH)
    print(f"Loaded {len(train_df)} samples")
    print(f"Columns: {train_df.columns.tolist()}")
    
    # Initialize augmenter
    print("\nInitializing augmenter...")
    augmenter = CoverLetterAugmenter(seed=SEED)
    
    # Perform augmentation
    print("\nStarting augmentation process...")
    augmented_df = augmenter.augment_dataset(
        train_df,
        augmentation_types=AUGMENTATION_TYPES,
        samples_per_type=SAMPLES_PER_TYPE
    )
    
    # Save augmented dataset
    print(f"\nSaving augmented dataset to {OUTPUT_PATH}...")
    augmented_df.to_parquet(OUTPUT_PATH, index=False)
    
    # Print statistics
    print("\n" + "="*60)
    print("Augmentation Complete!")
    print("="*60)
    print(f"Final dataset size: {len(augmented_df)}")
    print(f"Augmentation ratio: {len(augmented_df) / len(train_df):.2f}x")
    print(f"Additional samples: {len(augmented_df) - len(train_df)}")
    
    # Show sample
    print("\n" + "="*60)
    print("Sample Augmented Entry:")
    print("="*60)
    if len(augmented_df) > len(train_df):
        sample = augmented_df.iloc[len(train_df)]
        print(f"\nJob Title: {sample['Job Title']}")
        print(f"Applicant Name: {sample.get('Applicant Name', 'N/A')}")
        print(f"Hiring Company: {sample['Hiring Company']}")
        print(f"\nPast Working Experience: {sample.get('Past Working Experience', 'N/A')}")
        print(f"Current Working Experience: {sample.get('Current Working Experience', 'N/A')}")
        print(f"\nSkillsets: {sample.get('Skillsets', 'N/A')}")
        print(f"Qualifications: {sample.get('Qualifications', 'N/A')[:150]}...")
        print(f"\nCover Letter (first 400 chars):\n{sample['Cover Letter'][:400]}...")


if __name__ == "__main__":
    main()
    
    # Quick validation
    print("\n" + "="*60)
    print("Validation Check")
    print("="*60)
    
    import pandas as pd
    aug_df = pd.read_parquet("processed_data/final.parquet")
    orig_df = pd.read_parquet("processed_data/augmented_train_filtered.parquet")
    
    print(f"\nOriginal samples: {len(orig_df)}")
    print(f"Augmented total: {len(aug_df)}")
    print(f"New samples created: {len(aug_df) - len(orig_df)}")
    
    if len(aug_df) > len(orig_df):
        print("\n✓ Augmentation successful!")
        
        # Show a comparison
        print("\n" + "-"*60)
        print("Example Augmented Sample (Full Details):")
        print("-"*60)
        
        # Find first augmented sample
        aug_sample = aug_df.iloc[len(orig_df)]
        print(f"\n[Augmented Sample #{len(orig_df)+1}]")
        print(f"\nJob Title: {aug_sample['Job Title']}")
        print(f"Applicant Name: {aug_sample.get('Applicant Name', 'N/A')}")
        print(f"Hiring Company: {aug_sample['Hiring Company']}")
        
        print(f"\nPast Working Experience: {aug_sample.get('Past Working Experience', 'N/A')}")
        print(f"Current Working Experience: {aug_sample.get('Current Working Experience', 'N/A')}")
        
        print(f"\nSkillsets: {aug_sample.get('Skillsets', 'N/A')}")
        print(f"\nQualifications: {aug_sample.get('Qualifications', 'N/A')}")
        
        if pd.notna(aug_sample.get('Preferred Qualifications')):
            pref_qual = str(aug_sample['Preferred Qualifications'])
            print(f"\nPreferred Qualifications: {pref_qual}")
        else:
            print(f"\nPreferred Qualifications: N/A")
        
        print(f"\n{'-'*60}")
        print("Cover Letter:")
        print(f"{'-'*60}")
        print(f"{aug_sample['Cover Letter']}")
    else:
        print("\nWarning: No new samples created. Check the data compatibility.")
