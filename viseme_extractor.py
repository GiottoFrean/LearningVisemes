#!/usr/bin/env python3
"""
Simple Viseme Extractor

Usage:
    python viseme_extractor.py input.wav
    
This will create:
    - input_visemes.csv (timecodes with visemes)
    - median_faces/ folder with cartoon reference images
"""

import os
import sys
import pandas as pd
import numpy as np
from allosaurus.app import read_recognizer
from pathlib import Path

class VisemeExtractor:
    def __init__(self):
        self.silence_threshold = 0.15
        self.model = None
        self.load_mappings()
    
    def load_mappings(self):
        """Load IPA and viseme mapping tables"""
        try:
            # Load IPA to ARPABET mapping
            ipa_df = pd.read_csv('IPA_mappings.csv')
            self.ipa_to_arpabet = dict(zip(ipa_df["IPA"], ipa_df["ARPABET"]))
            
            # Load ARPABET to Viseme mapping
            viseme_df = pd.read_csv("Viseme_mappings.csv")
            self.arpabet_to_viseme = dict(zip(viseme_df["ARPABET"], viseme_df["Viseme"]))
            
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Missing mapping file: {e}")
    
    def load_model(self):
        """Lazy load the recognition model"""
        if self.model is None:
            print("Loading phoneme recognition model...")
            self.model = read_recognizer()
    
    def extract_phonemes(self, wav_path):
        """Extract phonemes with timestamps from audio file"""
        self.load_model()
        
        print(f"Analyzing audio: {wav_path}")
        token = self.model.recognize(wav_path, lang_id='eng', timestamp=True, topk=1)
        raw_data = [tok.split(" ") for tok in token.split('\n')]

        if len(raw_data[0][0]) == 0:
            raise ValueError("No phonemes detected in audio file")

        # Create DataFrame with phoneme data
        df = pd.DataFrame(raw_data, columns=['start', 'duration', 'IPA'])
        df["start"] = df["start"].astype(float)
        df["duration"] = df["duration"].astype(float)
        
        # Map IPA to ARPABET
        df["ARPABET"] = df["IPA"].map(self.ipa_to_arpabet)
        
        # Handle unmapped phonemes
        unmapped = df["ARPABET"].isna()
        if unmapped.any():
            print(f"Warning: {unmapped.sum()} unmapped phonemes found")
            df.loc[unmapped, "ARPABET"] = "SIL"  # Default to silence
        
        return df
    
    def add_silence_markers(self, df):
        """Add silence markers between phonemes"""
        start_times = df["start"].to_numpy()
        durations = df["duration"].to_numpy()
        
        # Add initial silence
        silence_entries = [{'start': 0, 'duration': 0, 'IPA': '-', 'ARPABET': 'SIL'}]
        
        # Add silence gaps
        for i in range(len(start_times)):
            if i == len(start_times) - 1:
                # Add final silence
                silence_entries.append({
                    'start': start_times[i] + durations[i] + self.silence_threshold/2, 
                    'duration': 0, 
                    'IPA': '-', 
                    'ARPABET': 'SIL'
                })
            else:
                gap = start_times[i+1] - (start_times[i] + durations[i])
                if gap > self.silence_threshold:
                    silence_entries.append({
                        'start': start_times[i] + durations[i] + self.silence_threshold/2,
                        'duration': 0,
                        'IPA': '-',
                        'ARPABET': 'SIL'
                    })
        
        # Add silence entries and sort
        silence_df = pd.DataFrame(silence_entries)
        df = pd.concat([df, silence_df], ignore_index=True)
        return df.sort_values(by='start').reset_index(drop=True)
    
    def map_to_visemes(self, df):
        """Convert ARPABET phonemes to viseme numbers"""
        df["Viseme"] = df["ARPABET"].map(self.arpabet_to_viseme)
        
        # Handle unmapped visemes
        unmapped = df["Viseme"].isna()
        if unmapped.any():
            print(f"Warning: {unmapped.sum()} unmapped visemes found")
            df.loc[unmapped, "Viseme"] = 14  # Default to silence viseme
        
        return df
    
    def process_wav_file(self, wav_path, output_csv=None):
        """
        Main function: Extract visemes from WAV file and save to CSV
        
        Args:
            wav_path: Path to input .wav file
            output_csv: Optional output CSV path (defaults to input_visemes.csv)
        
        Returns:
            DataFrame with columns: start, Viseme
        """
        wav_path = Path(wav_path)
        if not wav_path.exists():
            raise FileNotFoundError(f"WAV file not found: {wav_path}")
        
        if output_csv is None:
            output_csv = wav_path.with_suffix('').with_suffix('_visemes.csv')
        
        # Extract and process phonemes
        print("Extracting phonemes...")
        df = self.extract_phonemes(str(wav_path))
        
        print("Adding silence markers...")
        df = self.add_silence_markers(df)
        
        print("Mapping to visemes...")
        df = self.map_to_visemes(df)
        
        # Create output DataFrame with just the essentials
        output_df = df[['start', 'Viseme']].copy()
        
        # Save to CSV
        output_df.to_csv(output_csv, index=False)
        print(f"✅ Visemes saved to: {output_csv}")
        
        # Print summary
        print(f"\nSummary:")
        print(f"Total phonemes: {len(df)}")
        print(f"Unique visemes: {sorted(df['Viseme'].unique())}")
        print(f"Duration: {df['start'].max():.2f} seconds")
        
        return output_df
    
    def show_median_faces(self):
        """Display available median face images for cartoon reference"""
        median_dir = Path("outputs/visemes_median")
        
        if not median_dir.exists():
            print("❌ No median faces found.")
            print("You need to train the system first with video data.")
            print("Use learn_visemes.py to process videos and generate median faces.")
            return False
        
        face_files = list(median_dir.glob("median_face_*.png"))
        if not face_files:
            print("❌ No median face images found.")
            return False
        
        print(f"✅ Found {len(face_files)} median face references for cartoon creation:")
        print(f"📁 Location: {median_dir}")
        
        for face_file in sorted(face_files):
            # Extract viseme number and phonemes from filename
            parts = face_file.stem.split('_')
            if len(parts) >= 3:
                viseme_num = parts[2]
                phonemes = parts[3] if len(parts) > 3 else ""
                print(f"  Viseme {viseme_num}: {face_file.name}")
                if phonemes:
                    print(f"    (Phonemes: {phonemes.replace(' ', ', ')})")
        
        return True


def main():
    if len(sys.argv) != 2:
        print("Usage: python viseme_extractor.py <input.wav>")
        print("Example: python viseme_extractor.py my_speech.wav")
        sys.exit(1)
    
    wav_file = sys.argv[1]
    
    try:
        extractor = VisemeExtractor()
        
        # Extract visemes from WAV file
        print(f"🎵 Processing audio file: {wav_file}")
        result = extractor.process_wav_file(wav_file)
        
        print(f"\n🎯 Extraction complete!")
        print(f"You can now use the CSV file for lip-sync animation.")
        
        # Check if training data exists (but don't show it - that's for learning phase)
        print(f"\n📚 Training data status:")
        has_faces = extractor.show_median_faces()
        
        if not has_faces:
            print("\n💡 To generate median face references for cartoon creation:")
            print("   1. Add videos to raw_recordings/ folder")
            print("   2. Run: python learn_visemes.py")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()