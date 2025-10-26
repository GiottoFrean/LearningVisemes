#!/usr/bin/env python3
"""
Viseme Learning System

This script processes video files to learn what each viseme looks like
by extracting face frames and creating median face references.

Usage:
    python viseme_learner.py
    
Requirements:
    - Put video files in raw_recordings/ folder
    - Videos should show clear facial expressions while speaking
"""

import ffmpeg
import os
from allosaurus.app import read_recognizer
import numpy as np
import pandas as pd
from moviepy import VideoFileClip
import time
import imageio
from batch_face import RetinaFace
import matplotlib.pyplot as plt
from skimage.transform import resize
from deepface import DeepFace
from pathlib import Path

class VisemeLearner:
    def __init__(self, output_folder="outputs", silence_threshold=0.5, time_offset=0.05):
        self.output_folder = Path(output_folder)
        # Silence threshold: Gap duration (in seconds) to consider as meaningful silence
        # Research suggests 0.3-0.7s is typical for inter-word pauses in speech
        self.silence_threshold = silence_threshold
        # Time offset: Delay to account for articulatory timing (visual lag after acoustic onset)
        # Typical phoneme articulation takes 50-150ms, so 50ms offset is phonetically motivated
        self.time_offset = time_offset
        self.model = None
        self.load_mappings()
    
    def load_mappings(self):
        """Load phoneme and viseme mappings"""
        # Load IPA to ARPABET mapping
        ipa_df = pd.read_csv('IPA_mappings.csv')
        self.ipa_to_arpabet = dict(zip(ipa_df["IPA"], ipa_df["ARPABET"]))
        
        # Load ARPABET to Viseme mapping
        viseme_df = pd.read_csv("Viseme_mappings.csv")
        self.arpabet_to_viseme = dict(zip(viseme_df["ARPABET"], viseme_df["Viseme"]))
    
    def load_model(self):
        """Lazy load the recognition model"""
        if self.model is None:
            print("📡 Loading phoneme recognition model...")
            self.model = read_recognizer()
    
    def extract_audio_video(self, input_file, output_dir):
        """Extract audio and video from input file"""
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        
        wav_file = output_dir / "original_audio.wav"
        mp4_file = output_dir / "original_video.mp4"
        
        print(f"  📄 Extracting audio to: {wav_file.name}")
        ffmpeg.input(input_file).output(str(wav_file), format='wav', loglevel="quiet").run(overwrite_output=True)
        
        print(f"  🎬 Extracting video to: {mp4_file.name}")
        ffmpeg.input(input_file).output(str(mp4_file), format='mp4', vcodec='copy', acodec='aac', loglevel="quiet").run(overwrite_output=True)
        
        return wav_file, mp4_file
    
    def extract_phonemes(self, wav_file):
        """Extract phonemes with timestamps"""
        self.load_model()
        
        print(f"  🔍 Analyzing phonemes...")
        token = self.model.recognize(str(wav_file), lang_id='eng', timestamp=True, topk=1)
        raw_data = [tok.split(" ") for tok in token.split('\n')]
        
        if len(raw_data[0][0]) == 0:
            raise ValueError("No phonemes detected")
        
        df = pd.DataFrame(raw_data, columns=['start', 'duration', 'IPA'])
        df["ARPABET"] = df["IPA"].map(self.ipa_to_arpabet)
        df["start"] = df["start"].astype(float)
        df["duration"] = df["duration"].astype(float)
        
        # Add silence markers
        df = self.add_silence_markers(df)
        
        print(f"  ✅ Found {len(df)} phonemes")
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

    def extract_frames_for_phonemes(self, video_file, phoneme_df, output_dir):
        """Extract video frames at phoneme timestamps"""
        print(f"  🎞️ Extracting frames for phonemes...")
        
        video = VideoFileClip(str(video_file))
        phoneme_counts = {}
        extracted_frames = []
        
        frames_dir = output_dir / "frames"
        frames_dir.mkdir(exist_ok=True)
        
        for _, row in phoneme_df.iterrows():
            phoneme = row["ARPABET"]
            phoneme_counts[phoneme] = phoneme_counts.get(phoneme, 0) + 1
            
            # Extract frame at phoneme timestamp + offset
            time_to_extract = float(row["start"]) + self.time_offset
            if time_to_extract < video.duration:
                frame = video.get_frame(time_to_extract)
                extracted_frames.append(frame)
                
                # Save frame
                phoneme_dir = frames_dir / phoneme
                phoneme_dir.mkdir(exist_ok=True)
                frame_file = phoneme_dir / f"{phoneme_counts[phoneme]}.png"
                imageio.imwrite(str(frame_file), frame)
        
        video.close()
        print(f"  ✅ Extracted {len(extracted_frames)} frames")
        return extracted_frames
    
    def extract_face_regions(self, video_session_dir):
        """Extract face regions from all frames in a video session"""
        print(f"  👤 Extracting face regions...")
        
        frames_dir = video_session_dir / "frames"
        face_frames_dir = video_session_dir / "face_frames"
        face_frames_dir.mkdir(exist_ok=True)
        
        # Collect all frame files
        all_files = []
        for phoneme_dir in frames_dir.iterdir():
            if phoneme_dir.is_dir():
                for frame_file in phoneme_dir.glob("*.png"):
                    all_files.append((phoneme_dir.name, frame_file))
        
        if not all_files:
            print("  ⚠️ No frames found to process")
            return
        
        print(f"  📸 Processing {len(all_files)} frames...")
        
        # Process in batches
        batch_size = 50
        detector = RetinaFace()
        
        for i in range(0, len(all_files), batch_size):
            batch = all_files[i:i+batch_size]
            print(f"    Batch {i//batch_size + 1}/{(len(all_files) + batch_size - 1)//batch_size}")
            
            # Load batch images
            images = []
            for phoneme, frame_file in batch:
                img = imageio.v2.imread(str(frame_file))
                images.append(img)
            
            # Detect faces
            try:
                faces_results = detector(images, return_dict=True)
                
                for j, face_result in enumerate(faces_results):
                    if face_result:  # Face detected
                        phoneme, frame_file = batch[j]
                        
                        # Extract face region
                        left, top, right, bottom = face_result[0]["box"]
                        img = images[j]
                        face_img = img[int(top):int(bottom), int(left):int(right)]
                        
                        # Save face
                        face_phoneme_dir = face_frames_dir / phoneme
                        face_phoneme_dir.mkdir(exist_ok=True)
                        face_file = face_phoneme_dir / frame_file.name
                        
                        plt.imsave(str(face_file), face_img)
            
            except Exception as e:
                print(f"    ⚠️ Error in batch processing: {e}")
                continue
        
        print(f"  ✅ Face extraction complete")
    
    def generate_median_faces(self):
        """Generate median face for each viseme"""
        print(f"🎭 Generating median faces for visemes...")
        
        videos_dir = self.output_folder / "videos"
        median_dir = self.output_folder / "visemes_median"
        median_dir.mkdir(exist_ok=True)
        
        # Group phonemes by viseme
        viseme_df = pd.read_csv("Viseme_mappings.csv")
        
        for viseme_num in viseme_df["Viseme"].unique():
            phonemes_for_viseme = viseme_df[viseme_df["Viseme"] == viseme_num]["ARPABET"].tolist()
            
            print(f"  Processing viseme {viseme_num} (phonemes: {phonemes_for_viseme})")
            
            # Collect all face images for this viseme
            face_images = []
            face_embeddings = []
            face_files = []
            
            for session_dir in videos_dir.iterdir():
                if session_dir.is_dir():
                    face_frames_dir = session_dir / "face_frames"
                    if face_frames_dir.exists():
                        for phoneme in phonemes_for_viseme:
                            phoneme_dir = face_frames_dir / phoneme
                            if phoneme_dir.exists():
                                for face_file in phoneme_dir.glob("*.png"):
                                    try:
                                        # Load image
                                        img = plt.imread(str(face_file))
                                        
                                        # Make square and resize
                                        height, width = img.shape[:2]
                                        size = min(width, height)
                                        img_square = img[:size, :size]
                                        img_resized = resize(img_square, (256, 256))
                                        
                                        # Get embedding
                                        embedding_result = DeepFace.represent(
                                            img_path=str(face_file),
                                            enforce_detection=False
                                        )
                                        embedding = np.array(embedding_result[0]["embedding"])
                                        
                                        face_images.append(img_resized)
                                        face_embeddings.append(embedding)
                                        face_files.append(str(face_file))
                                        
                                    except Exception as e:
                                        print(f"    ⚠️ Error processing {face_file}: {e}")
                                        continue
            
            if face_images:
                print(f"    Found {len(face_images)} face images")
                
                # Find median face (closest to mean embedding)
                mean_embedding = np.mean(face_embeddings, axis=0)
                distances = [np.linalg.norm(emb - mean_embedding) for emb in face_embeddings]
                median_idx = np.argmin(distances)
                
                median_face = face_images[median_idx]
                
                # Save median face
                phoneme_names = "_".join(phonemes_for_viseme)
                filename = f"median_face_{viseme_num}_{phoneme_names}.png"
                output_file = median_dir / filename
                
                plt.imsave(str(output_file), median_face)
                print(f"    ✅ Saved: {filename}")
            else:
                print(f"    ⚠️ No face images found for viseme {viseme_num}")
        
        print(f"🎭 Median face generation complete!")
    
    def process_video_file(self, input_file):
        """Process a single video file"""
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")
        
        # Create session directory
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        session_dir = self.output_folder / "videos" / f"{timestamp}_{input_path.stem}"
        session_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🎬 Processing: {input_path.name}")
        print(f"📁 Session: {session_dir.name}")
        
        try:
            # Extract audio and video
            wav_file, mp4_file = self.extract_audio_video(input_file, session_dir)
            
            # Extract phonemes
            phoneme_df = self.extract_phonemes(wav_file)
            
            # Extract frames
            self.extract_frames_for_phonemes(mp4_file, phoneme_df, session_dir)
            
            # Extract face regions
            self.extract_face_regions(session_dir)
            
            print(f"✅ Video processing complete: {input_path.name}")
            
        except Exception as e:
            print(f"❌ Error processing {input_path.name}: {e}")
            raise
    
    def learn_from_videos(self, input_folder="raw_recordings"):
        """Process all videos in input folder and generate median faces"""
        input_path = Path(input_folder)
        
        if not input_path.exists():
            input_path.mkdir()
            print(f"📁 Created input folder: {input_path}")
            print(f"Please add video files to this folder and run again.")
            return
        
        # Find video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm']
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_path.glob(f"*{ext}"))
        
        if not video_files:
            print(f"❌ No video files found in {input_path}")
            print(f"Supported formats: {', '.join(video_extensions)}")
            return
        
        print(f"🎬 Found {len(video_files)} video files to process")
        
        # Process each video
        for i, video_file in enumerate(video_files, 1):
            print(f"\n{'='*50}")
            print(f"Processing video {i}/{len(video_files)}")
            self.process_video_file(video_file)
        
        print(f"\n{'='*50}")
        print(f"🎬 Video processing complete!")
        
        # Generate median faces
        print(f"\n{'='*50}")
        self.generate_median_faces()
        
        print(f"\n🎉 Learning complete!")
        print(f"📁 Median faces saved to: {self.output_folder / 'visemes_median'}")
        print(f"💡 You can now use viseme_extractor.py to extract visemes from WAV files")


def main():
    print("🎓 VISEME LEARNING SYSTEM")
    print("=" * 50)
    
    learner = VisemeLearner()
    
    try:
        learner.learn_from_videos()
    except KeyboardInterrupt:
        print(f"\n⏹️ Process interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()