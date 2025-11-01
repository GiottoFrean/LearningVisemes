#!/usr/bin/env python3
"""
Simple Batch Viseme Extractor

Usage:
    python batch_viseme_extractor.py folder_with_wav_files

This will process all .wav files in the folder and create .json files
with viseme timing data in the same folder.
"""

import sys
import json
import pandas as pd
import numpy as np
from allosaurus.app import read_recognizer
from pathlib import Path


class BatchVisemeExtractor:
    def __init__(self):
        self.pre_silence = 0.3
        self.post_silence = 0.5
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
            
            # Create viseme info lookup
            self.viseme_info = {}
            for _, row in viseme_df.iterrows():
                viseme_num = row["Viseme"]
                if viseme_num not in self.viseme_info:
                    self.viseme_info[viseme_num] = {
                        'phonemes': [],
                        'description': row.get('Description', ''),
                        'mouth_shape': row.get('MouthShape', '')
                    }
                self.viseme_info[viseme_num]['phonemes'].append(row["ARPABET"])
            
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
        
        print(f"  Analyzing audio...")
        token = self.model.recognize(wav_path, lang_id='eng', timestamp=True, topk=1)
        
        # Parse the token output more robustly
        lines = [line.strip() for line in token.split('\n') if line.strip()]
        raw_data = []
        
        for line in lines:
            parts = line.split()
            if len(parts) >= 3:
                raw_data.append(parts)
        
        if not raw_data:
            raise ValueError("No phonemes detected in audio file")
        
        # Create DataFrame with phoneme data
        df = pd.DataFrame(raw_data, columns=['start', 'duration', 'IPA'])
        df["start"] = df["start"].astype(float)
        df["duration"] = df["duration"].astype(float)
        
        # Map IPA to ARPABET
        df["ARPABET"] = df["IPA"].map(self.ipa_to_arpabet)
        
        # Clean up ARPABET (remove stress digits)
        df["ARPABET"] = df["ARPABET"].astype(str).str.upper().str.replace(r"\d", "", regex=True)
        
        # Handle unmapped phonemes
        unmapped = df["ARPABET"].isna() | (df["ARPABET"] == "NAN")
        if unmapped.any():
            df.loc[unmapped, "ARPABET"] = "SIL"  # Default to silence
        
        return df
    
    def add_silence_transitions(self, df):
        """Add proper silence transitions for smooth animation"""
        start_times = df["start"].to_numpy()
        durations = df["duration"].to_numpy()
        end_times = start_times + durations
        
        # Calculate speech boundaries
        speech_start = start_times[0]
        speech_end = end_times[-1]
        
        silence_entries = []
        
        # Add pre-speech silence (mouth starts closed)
        pre_silence_time = max(0, speech_start - self.pre_silence)
        silence_entries.append({
            'start': pre_silence_time,
            'duration': self.pre_silence,
            'IPA': '-',
            'ARPABET': 'SIL',
            'type': 'pre_speech'
        })
        
        # Add gap silences (during speech pauses)
        for i in range(len(start_times) - 1):
            gap_start = end_times[i]
            gap_end = start_times[i + 1]
            gap_duration = gap_end - gap_start
            
            if gap_duration > self.silence_threshold:
                # Add silence in the middle of larger gaps
                silence_time = gap_start + gap_duration * 0.3  # 30% into the gap
                silence_entries.append({
                    'start': silence_time,
                    'duration': gap_duration * 0.4,  # 40% of gap duration
                    'IPA': '-',
                    'ARPABET': 'SIL',
                    'type': 'gap'
                })
        
        # Add post-speech silence (mouth closes)
        silence_entries.append({
            'start': speech_end + 0.1,  # Small delay before closing
            'duration': self.post_silence,
            'IPA': '-',
            'ARPABET': 'SIL',
            'type': 'post_speech'
        })
        
        # Add type column to original data
        df['type'] = 'speech'
        
        # Add silence entries
        if silence_entries:
            silence_df = pd.DataFrame(silence_entries)
            df = pd.concat([df, silence_df], ignore_index=True)
        
        return df.sort_values(by='start').reset_index(drop=True)
    
    def map_to_visemes(self, df):
        """Convert ARPABET phonemes to viseme numbers with confidence"""
        df["Viseme"] = df["ARPABET"].map(self.arpabet_to_viseme)
        
        # Handle unmapped visemes
        unmapped = df["Viseme"].isna()
        if unmapped.any():
            df.loc[unmapped, "Viseme"] = 14  # Default to silence viseme
        
        # Add confidence scores
        df["confidence"] = 1.0  # Default high confidence
        
        # Lower confidence for very short phonemes
        short_phonemes = df["duration"] < 0.05
        df.loc[short_phonemes, "confidence"] = 0.7
        
        return df
    
    def create_animation_keyframes(self, df):
        """Create smooth keyframes for Unity animation"""
        keyframes = []
        
        for i, row in df.iterrows():
            start_time = float(row["start"])
            duration = float(row["duration"])
            viseme = int(row["Viseme"])
            confidence = float(row["confidence"])
            phoneme_type = row.get("type", "speech")
            
            # Create keyframe data
            keyframe = {
                "time": start_time,
                "viseme": viseme,
                "duration": duration,
                "confidence": confidence,
                "type": phoneme_type,
                "phoneme": row["ARPABET"]
            }
            
            # Add transition hints for smoother animation
            if i > 0:
                prev_viseme = int(df.iloc[i-1]["Viseme"])
                keyframe["from_viseme"] = prev_viseme
            else:
                keyframe["from_viseme"] = 14  # Start from silence
            
            if i < len(df) - 1:
                next_viseme = int(df.iloc[i+1]["Viseme"])
                keyframe["to_viseme"] = next_viseme
            else:
                keyframe["to_viseme"] = 14  # End with silence
            
            keyframes.append(keyframe)
        
        return keyframes
    
    def create_unity_animation_data(self, keyframes, wav_path):
        """Create complete animation data for Unity"""
        wav_path = Path(wav_path)
        
        # Calculate total duration
        total_duration = 0
        if keyframes:
            last_keyframe = keyframes[-1]
            total_duration = last_keyframe["time"] + last_keyframe["duration"] + self.post_silence
        
        # Get unique visemes used
        unique_visemes = sorted(set(kf["viseme"] for kf in keyframes))
        
        # Create animation metadata
        animation_data = {
            "metadata": {
                "source_file": wav_path.name,
                "total_duration": round(total_duration, 3),
                "total_keyframes": len(keyframes),
                "unique_visemes": unique_visemes,
                "created_with": "Batch Viseme Extractor v1.0"
            },
            "viseme_info": self.viseme_info,
            "keyframes": keyframes
        }
        
        return animation_data
    
    def process_wav_file(self, wav_path):
        """Process a single WAV file and save JSON in same folder"""
        wav_path = Path(wav_path)
        
        # Create output JSON path in same folder
        output_json = wav_path.with_suffix('.json')
        
        try:
            print(f"Processing: {wav_path.name}")
            
            # Extract and process phonemes
            df = self.extract_phonemes(str(wav_path))
            df = self.add_silence_transitions(df)
            df = self.map_to_visemes(df)
            
            # Create animation data
            keyframes = self.create_animation_keyframes(df)
            animation_data = self.create_unity_animation_data(keyframes, wav_path)
            
            # Save to JSON
            with open(output_json, 'w') as f:
                json.dump(animation_data, f, indent=2)
            
            print(f"  Saved: {output_json.name}")
            print(f"  Duration: {animation_data['metadata']['total_duration']}s")
            print(f"  Keyframes: {animation_data['metadata']['total_keyframes']}")
            
            return True
            
        except Exception as e:
            print(f"  Error: {e}")
            return False
    
    def process_folder(self, folder_path):
        """Process all WAV files in a folder"""
        folder_path = Path(folder_path)
        
        if not folder_path.exists():
            print(f"Folder not found: {folder_path}")
            return
        
        # Find all WAV files
        wav_files = list(folder_path.glob("*.wav"))
        
        if not wav_files:
            print(f"No .wav files found in: {folder_path}")
            return
        
        print(f"Found {len(wav_files)} WAV files in {folder_path}")
        print("=" * 50)
        
        successful = 0
        failed = 0
        
        for wav_file in sorted(wav_files):
            if self.process_wav_file(wav_file):
                successful += 1
            else:
                failed += 1
            print()
        
        print("=" * 50)
        print(f"Processing complete!")
        print(f"  Successful: {successful}")
        print(f"  Failed: {failed}")
        print(f"  Output location: {folder_path}")


def main():
    if len(sys.argv) != 2:
        print("Usage: python batch_viseme_extractor.py <folder_with_wav_files>")
        print("Example: python batch_viseme_extractor.py AudioFiles/")
        sys.exit(1)
    
    folder_path = sys.argv[1]
    
    try:
        extractor = BatchVisemeExtractor()
        extractor.process_folder(folder_path)
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()