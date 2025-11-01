#!/usr/bin/env python3
"""
Viseme Learning System

This script processes video files to learn what each viseme looks like
by extracting face frames and creating representative face references.

IMPROVED TIMING FEATURES:
- Adaptive timing based on phoneme characteristics
- Principled silence detection using speech pattern analysis
- Timing validation and debugging output
- Command-line control over all timing parameters
- Analysis tools for optimizing timing across sessions

Usage:
    python viseme_learner.py                       # Process videos and generate representatives
    python viseme_learner.py --input-folder path/to/videos  # Specify custom input folder
    python viseme_learner.py --frames-only         # Only extract frames from videos
    python viseme_learner.py --faces-only          # Only extract faces from existing frames
    python viseme_learner.py --visemes-only        # Only create viseme representatives from existing face data
    python viseme_learner.py --analyze-timing      # Analyze timing patterns across all sessions
    
Requirements:
    - Put video files in raw_recordings/ folder (or specify custom folder with --input-folder)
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
from deepface import DeepFace
from pathlib import Path
import argparse

class VisemeLearner:
    def __init__(self, output_folder="outputs", silence_threshold=0.5, time_offset=0.05, face_padding=0.3,
                 adaptive_timing=True, min_phoneme_duration=0.03):
        self.output_folder = Path(output_folder)
        self.silence_threshold = silence_threshold
        self.time_offset = time_offset
        self.face_padding = face_padding
        self.adaptive_timing = adaptive_timing
        self.min_phoneme_duration = min_phoneme_duration
        self.model = None
        self.timing_stats = {}  # Track timing accuracy stats
        self.load_mappings()
    
    def load_mappings(self):
        """Load phoneme and viseme mappings"""
        # Load IPA to ARPABET mapping
        ipa_df = pd.read_csv('IPA_mappings.csv')
        self.ipa_to_arpabet = dict(zip(ipa_df["IPA"], ipa_df["ARPABET"]))
        
        # Load ARPABET to Viseme mapping
        viseme_df = pd.read_csv("Viseme_mappings.csv")
        self.arpabet_to_viseme = dict(zip(viseme_df["ARPABET"], viseme_df["Viseme"]))
    
    def analyze_timing_patterns(self, phoneme_df):
        """Analyze phoneme timing patterns to optimize extraction parameters"""
        durations = phoneme_df["duration"].values
        start_times = phoneme_df["start"].values
        
        # Calculate gaps between phonemes
        gaps = []
        for i in range(len(start_times) - 1):
            gap = start_times[i+1] - (start_times[i] + durations[i])
            gaps.append(gap)
        
        stats = {
            'mean_duration': np.mean(durations),
            'median_duration': np.median(durations),
            'min_duration': np.min(durations),
            'max_duration': np.max(durations),
            'mean_gap': np.mean(gaps) if gaps else 0,
            'median_gap': np.median(gaps) if gaps else 0,
            'large_gaps': [g for g in gaps if g > self.silence_threshold],
            'short_phonemes': len(durations[durations < self.min_phoneme_duration]),
            'total_phonemes': len(durations)
        }
        
        print(f"    Timing Analysis:")
        print(f"      Duration: {stats['mean_duration']:.3f}s ± {np.std(durations):.3f}s")
        print(f"      Gaps: {stats['mean_gap']:.3f}s avg, {len(stats['large_gaps'])} silence gaps")
        print(f"      Short phonemes: {stats['short_phonemes']}/{stats['total_phonemes']}")
        
        return stats
    
    def calculate_adaptive_offset(self, phoneme_data):
        """Calculate adaptive time offset based on phoneme characteristics and articulation physics"""
        duration = phoneme_data["duration"]
        phoneme = phoneme_data["ARPABET"]
        
        if not self.adaptive_timing:
            # Use fixed offset, but cap it at phoneme duration
            return min(self.time_offset, duration * 0.5)
        
        # Silence: extract from the beginning (already at rest position)
        if phoneme == "SIL":
            return 0.01
        
        # Plosives (P, B, T, D, K, G): Extract during CLOSURE phase (before release)
        # The visible mouth shape is the buildup, not the release
        if phoneme in ["P", "B", "T", "D", "K", "G"]:
            return duration * 0.3  # 30% through = during closure
        
        # Vowels: Extract from middle (steady state)
        # Vowels have a stable target configuration
        if phoneme in ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"]:
            return duration * 0.5  # 50% through = middle of vowel
        
        # Fricatives (F, V, TH, DH, S, Z, SH, ZH, H): Extract from middle
        # Continuous constriction sound - stable throughout
        if phoneme in ["F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH"]:
            return duration * 0.5
        
        # Nasals (M, N, NG): Extract from middle
        # Stable resonant configuration
        if phoneme in ["M", "N", "NG"]:
            return duration * 0.5
        
        # Liquids and Glides (L, R, W, Y): Extract from middle
        # Continuous approximants with stable target
        if phoneme in ["L", "R", "W", "Y"]:
            return duration * 0.5
        
        # Affricates (CH, JH): Extract early like plosives (they have a stop component)
        if phoneme in ["CH", "JH"]:
            return duration * 0.3
        
        # Default: extract from middle, ensuring we don't exceed duration
        return min(duration * 0.5, duration - 0.01)
    
    def load_model(self):
        """Lazy load the recognition model"""
        if self.model is None:
            print("Loading phoneme recognition model...")
            self.model = read_recognizer()
    
    def extract_audio_video(self, input_file, output_dir):
        """Extract audio and video from input file"""
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        
        wav_file = output_dir / "original_audio.wav"
        mp4_file = output_dir / "original_video.mp4"
        
        print(f"  Extracting audio to: {wav_file.name}")
        ffmpeg.input(input_file).output(str(wav_file), format='wav', loglevel="quiet").run(overwrite_output=True)
        
        # Re-encode video to a consistent, seek-friendly format (H.264/AAC in MP4)
        # Using vcodec='copy' often fails for MPEG sources inside MP4 containers and may break random access
        print(f"  Extracting video to: {mp4_file.name}")
        (
            ffmpeg
            .input(input_file)
            .output(
                str(mp4_file),
                format='mp4',
                vcodec='libx264',
                acodec='aac',
                preset='veryfast',
                movflags='faststart',
                loglevel="quiet"
            )
            .run(overwrite_output=True)
        )
        
        return wav_file, mp4_file
    
    def extract_phonemes(self, wav_file):
        """Extract phonemes with timestamps"""
        self.load_model()
        
        print(f"  Analyzing phonemes...")
        token = self.model.recognize(str(wav_file), lang_id='eng', timestamp=True, topk=1)
        # Robust parsing: drop empty lines and malformed rows
        lines = [ln.strip() for ln in token.split('\n') if ln.strip()]
        raw_rows = [ln.split() for ln in lines]
        raw_rows = [r for r in raw_rows if len(r) >= 3]

        if not raw_rows:
            raise ValueError("No phonemes detected")

        df = pd.DataFrame(raw_rows, columns=['start', 'duration', 'IPA'])
        # Map IPA -> ARPABET and normalize (strip stress digits); mark unknowns
        df["ARPABET"] = df["IPA"].map(self.ipa_to_arpabet)
        df["start"] = df["start"].astype(float)
        df["duration"] = df["duration"].astype(float)
        # Normalize ARPABET symbols (remove stress digits like AH0) and uppercase
        df["ARPABET"] = df["ARPABET"].astype(str).str.upper().str.replace(r"\d", "", regex=True)
        # Drop very short phonemes (likely mis-timed) and unknowns
        before = len(df)
        df = df[(df["duration"] >= self.min_phoneme_duration) & (df["ARPABET"] != "NAN") & (df["ARPABET"] != "UNK")]
        dropped = before - len(df)
        if dropped > 0:
            print(f"    Dropped {dropped} very short or unmapped phoneme(s)")
        
        # Analyze timing patterns before adding silence
        timing_stats = self.analyze_timing_patterns(df)
        
        # Add silence markers with adaptive thresholds
        df = self.add_silence_markers_adaptive(df, timing_stats)
        
        print(f"  Found {len(df)} phonemes (including silence)")
        return df

    def add_silence_markers_adaptive(self, df, timing_stats):
        """Add silence markers from truly silent periods (well before/after speech)"""
        start_times = df["start"].to_numpy()
        durations = df["duration"].to_numpy()
        
        # Compute gaps and choose a dynamic threshold: top 10% gaps or user threshold
        gaps = []
        for i in range(len(start_times) - 1):
            gap = start_times[i+1] - (start_times[i] + durations[i])
            gaps.append(max(0.0, gap))
        if gaps:
            q90 = float(np.quantile(gaps, 0.9))
        else:
            q90 = 0.0
        # Only treat unusually large pauses as mid-speech silence
        large_gap_threshold = max(self.silence_threshold, q90)
        
        print(f"    Large gap threshold for mid-speech silence: {large_gap_threshold:.3f}s")
        
        silence_entries = []
        
        # Initial silence: Extract well BEFORE speech starts (not halfway)
        first_phoneme_start = start_times[0]
        if first_phoneme_start >= 0.3:
            # If we have at least 300ms before speech, extract early in that period
            # Use ~1/3 of the available time, or max 200ms into the video
            silence_time = min(0.2, first_phoneme_start * 0.33)
            silence_entries.append({
                'start': silence_time,
                'duration': 0,
                'IPA': '-',
                'ARPABET': 'SIL'
            })
            print(f"    Initial silence at {silence_time:.3f}s (speech starts at {first_phoneme_start:.3f}s)")
        else:
            print(f"    Skipping initial silence (speech starts too early at {first_phoneme_start:.3f}s)")
        
        # Mid-speech silence: Only from very large gaps where mouth has time to return to rest
        for i in range(len(start_times) - 1):
            gap_start = start_times[i] + durations[i]
            gap_end = start_times[i+1]
            gap = gap_end - gap_start
            
            if gap > large_gap_threshold:
                # Extract from middle of the gap (mouth has time to settle)
                silence_time = gap_start + gap / 2
                silence_entries.append({
                    'start': silence_time,
                    'duration': 0,
                    'IPA': '-',
                    'ARPABET': 'SIL'
                })
                print(f"    Mid-speech silence at {silence_time:.3f}s (gap: {gap:.3f}s)")
        
        # Final silence: Extract well AFTER speech ends (give mouth time to close)
        last_phoneme_end = start_times[-1] + durations[-1]
        # Extract 500ms after the last phoneme (enough time for mouth to return to rest)
        final_silence_time = last_phoneme_end + 0.5
        silence_entries.append({
            'start': final_silence_time,
            'duration': 0,
            'IPA': '-',
            'ARPABET': 'SIL'
        })
        print(f"    Final silence at {final_silence_time:.3f}s (speech ends at {last_phoneme_end:.3f}s)")
        
        # Add silence entries and sort
        if silence_entries:
            silence_df = pd.DataFrame(silence_entries)
            df = pd.concat([df, silence_df], ignore_index=True)
        
        return df.sort_values(by='start').reset_index(drop=True)

    def extract_frames_for_phonemes(self, video_file, phoneme_df, output_dir):
        """Extract video frames at phoneme timestamps with adaptive timing"""
        print(f"  Extracting frames for phonemes...")
        
        video = VideoFileClip(str(video_file))
        phoneme_counts = {}
        extracted_frames = []
        timing_debug = []
        skipped_silence = 0
        max_silence_frames = 2  # prevent over-sampling silence in short videos
        emitted_silence = 0
        
        frames_dir = output_dir / "frames"
        frames_dir.mkdir(exist_ok=True)
        
        for _, row in phoneme_df.iterrows():
            phoneme = row["ARPABET"]
            # Skip unknowns defensively
            if phoneme in (None, "", "NAN", "UNK"):
                continue
            # Limit how many SIL frames we emit
            if phoneme == "SIL" and emitted_silence >= max_silence_frames:
                continue
            phoneme_counts[phoneme] = phoneme_counts.get(phoneme, 0) + 1
            
            # Calculate adaptive time offset
            adaptive_offset = self.calculate_adaptive_offset(row)
            base_time = float(row["start"]) + adaptive_offset
            # Clamp to valid range
            target_time = max(0.0, min(base_time, max(0.0, video.duration - 1e-3)))
            
            # Multi-sample around target to pick a sharper, more stable frame (non-silence only)
            sample_times = [target_time]
            if phoneme != "SIL":
                dt = 0.02
                for delta in (-dt, dt):
                    t = max(0.0, min(target_time + delta, max(0.0, video.duration - 1e-3)))
                    sample_times.append(t)

            # Simple sharpness proxy using image gradients
            def sharpness_score(img):
                arr = img.astype(np.float32)
                # convert to luma if RGB
                if arr.ndim == 3:
                    if arr.shape[2] == 3:
                        # Rec. 601 luma approx
                        y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
                    else:
                        y = arr[:, :, 0]
                else:
                    y = arr
                gx = np.abs(np.gradient(y, axis=1))
                gy = np.abs(np.gradient(y, axis=0))
                return float(np.mean(gx) + np.mean(gy))

            best_frame = None
            best_time = None
            best_score = -1.0
            for t in sample_times:
                if 0.0 <= t < video.duration:
                    img = video.get_frame(t)
                    score = sharpness_score(img)
                    if score > best_score:
                        best_score = score
                        best_frame = img
                        best_time = t
            
            if best_frame is not None:
                frame = best_frame
                extracted_frames.append(frame)
                
                # Save frame
                phoneme_dir = frames_dir / phoneme
                phoneme_dir.mkdir(exist_ok=True)
                frame_file = phoneme_dir / f"{phoneme_counts[phoneme]}.png"
                imageio.imwrite(str(frame_file), frame)
                
                # Track timing for debugging
                timing_debug.append({
                    'phoneme': phoneme,
                    'original_start': row["start"],
                    'duration': row["duration"],
                    'offset_used': adaptive_offset,
                    'extraction_time': best_time,
                    'frame_file': str(frame_file)
                })
                if phoneme == "SIL":
                    emitted_silence += 1
            else:
                if phoneme == "SIL":
                    skipped_silence += 1
                    # Don't print for each silence - we'll summarize at the end
                else:
                    print(f"    Skipping {phoneme} at {target_time:.3f}s (beyond video duration)")
        
        video.close()
        
        if skipped_silence > 0:
            print(f"    Skipped {skipped_silence} silence frame(s) beyond video duration")
        
        # Save timing debug info
        if timing_debug:
            timing_df = pd.DataFrame(timing_debug)
            debug_file = output_dir / "timing_debug.csv"
            timing_df.to_csv(debug_file, index=False)
            print(f"    Timing debug saved to: {debug_file.name}")
        
        print(f"  Extracted {len(extracted_frames)} frames with adaptive timing")
        return extracted_frames
    
    def validate_timing_accuracy(self, session_dir):
        """Analyze timing accuracy and suggest improvements"""
        timing_file = session_dir / "timing_debug.csv"
        if not timing_file.exists():
            return
        
        timing_df = pd.read_csv(timing_file)
        
        # Analyze offset patterns
        offset_by_phoneme = timing_df.groupby('phoneme')['offset_used'].agg(['mean', 'std', 'count'])
        
        print(f"    Timing Validation:")
        problematic_phonemes = []
        
        for phoneme, stats in offset_by_phoneme.iterrows():
            if stats['count'] >= 3:  # Only analyze phonemes with multiple samples
                if stats['std'] > 0.05:  # High variance in timing
                    problematic_phonemes.append(phoneme)
                    print(f"      {phoneme}: High timing variance ({stats['std']:.3f}s)")
        
        if problematic_phonemes:
            print(f"    Consider manual review of: {', '.join(problematic_phonemes)}")
        else:
            print(f"    Timing appears consistent across phonemes")
    
    def extract_face_regions(self, video_session_dir):
        """Extract face regions from all frames in a video session"""
        print(f"  Extracting face regions...")
        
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
            print("  No frames found to process")
            return
        
        print(f"  Processing {len(all_files)} frames...")
        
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
                        
                        # Extract face region and add padding to all sides
                        # Support both 'box' = [x1,y1,x2,y2] and 'facial_area' = [x,y,w,h]
                        box = None
                        try:
                            box = face_result[0].get("box")
                        except Exception:
                            box = None
                        if box is None and isinstance(face_result, list) and face_result:
                            # some versions use 'facial_area'
                            fa = face_result[0].get("facial_area") if isinstance(face_result[0], dict) else None
                            if fa is not None:
                                x, y, w, h = fa
                                box = [x, y, x + w, y + h]
                        if box is None:
                            # Cannot parse this detection
                            continue
                        left, top, right, bottom = box
                        img = images[j]
                        img_height, img_width = img.shape[:2]
                        
                        # Calculate face dimensions and padding
                        face_width = int(right - left)
                        face_height = int(bottom - top)
                        
                        # Add padding to all sides
                        padding_x = int(face_width * self.face_padding)
                        padding_y = int(face_height * self.face_padding)
                        
                        left = max(0, int(left - padding_x))
                        right = min(img_width, int(right + padding_x))
                        top = max(0, int(top - padding_y))
                        bottom = min(img_height, int(bottom + padding_y))
                        
                        # Recalculate dimensions after padding
                        face_width = right - left
                        face_height = bottom - top
                        
                        # Make it square by expanding the smaller dimension
                        if face_width > face_height:
                            # Wide face - add padding to top/bottom
                            diff = face_width - face_height
                            top = max(0, int(top - diff // 2))
                            bottom = min(img_height, int(bottom + diff // 2))
                        else:
                            # Tall face - add padding to left/right
                            diff = face_height - face_width
                            left = max(0, int(left - diff // 2))
                            right = min(img_width, int(right + diff // 2))
                        
                        # Extract the square face region
                        face_img = img[int(top):int(bottom), int(left):int(right)]
                        
                        # Save face
                        face_phoneme_dir = face_frames_dir / phoneme
                        face_phoneme_dir.mkdir(exist_ok=True)
                        face_file = face_phoneme_dir / frame_file.name
                        
                        plt.imsave(str(face_file), face_img)
            
            except Exception as e:
                print(f"    Error in batch processing: {e}")
                continue
        
        print(f"  Face extraction complete")
    
    def generate_representative_faces(self):
        """Generate representative face for each viseme"""
        print(f"Generating representative faces for visemes...")
        
        videos_dir = self.output_folder / "videos"
        representative_dir = self.output_folder / "visemes_representative"
        representative_dir.mkdir(exist_ok=True)
        
        # Group phonemes by viseme
        viseme_df = pd.read_csv("Viseme_mappings.csv")
        
        for viseme_num in viseme_df["Viseme"].unique():
            phonemes_for_viseme = viseme_df[viseme_df["Viseme"] == viseme_num]["ARPABET"].tolist()
            
            print(f"  Processing viseme {viseme_num} (phonemes: {phonemes_for_viseme})")
            
            # Collect all face images for this viseme
            face_images = []
            face_embeddings = []
            
            for session_dir in videos_dir.iterdir():
                if session_dir.is_dir():
                    face_frames_dir = session_dir / "face_frames"
                    if face_frames_dir.exists():
                        for phoneme in phonemes_for_viseme:
                            phoneme_dir = face_frames_dir / phoneme
                            if phoneme_dir.exists():
                                for face_file in phoneme_dir.glob("*.png"):
                                    try:
                                        # Get embedding from original file (DeepFace handles its own resizing)
                                        embedding_result = DeepFace.represent(
                                            img_path=str(face_file),
                                            enforce_detection=False
                                        )
                                        embedding = np.array(embedding_result[0]["embedding"])
                                        
                                        # Store the file path instead of loading/resizing the image
                                        face_images.append(str(face_file))
                                        face_embeddings.append(embedding)
                                        
                                    except Exception as e:
                                        print(f"    Error processing {face_file}: {e}")
                                        continue
            
            if face_images:
                print(f"    Found {len(face_images)} face images")
                
                if len(face_images) == 1:
                    # Only one image, use it
                    median_idx = 0
                elif len(face_images) <= 3:
                    # Few images, use the middle one by similarity to others
                    distances_matrix = []
                    for i, emb1 in enumerate(face_embeddings):
                        total_distance = sum(np.linalg.norm(emb1 - emb2) for j, emb2 in enumerate(face_embeddings) if i != j)
                        distances_matrix.append(total_distance)
                    median_idx = np.argmin(distances_matrix)
                else:
                    # Many images, use medoid (most central point in the actual data)
                    # Compute pairwise distances
                    n = len(face_embeddings)
                    distance_matrix = np.zeros((n, n))
                    
                    for i in range(n):
                        for j in range(i+1, n):
                            dist = np.linalg.norm(face_embeddings[i] - face_embeddings[j])
                            distance_matrix[i][j] = dist
                            distance_matrix[j][i] = dist
                    
                    # Find medoid (point with minimum sum of distances to all other points)
                    total_distances = np.sum(distance_matrix, axis=1)
                    median_idx = np.argmin(total_distances)
                
                print(f"    Selected image {median_idx + 1}/{len(face_images)} as most representative")
                
                # Get the representative face file path and copy it
                representative_face_file = face_images[median_idx]
                
                # Save representative face by copying the original file
                phoneme_names = "_".join(phonemes_for_viseme)
                filename = f"representative_face_{viseme_num}_{phoneme_names}.png"
                output_file = representative_dir / filename
                
                # Copy the original face file (no resizing bullshit)
                import shutil
                shutil.copy2(representative_face_file, str(output_file))
                print(f"    Saved: {filename}")
            else:
                print(f"    No face images found for viseme {viseme_num}")
        
        print(f"Representative face generation complete!")
    
    def analyze_all_timing_data(self):
        """Analyze timing patterns across all video sessions"""
        print(f"Analyzing timing patterns across all sessions...")
        
        videos_dir = self.output_folder / "videos"
        if not videos_dir.exists():
            print(f"No video sessions found")
            return
        
        all_timing_data = []
        all_phoneme_data = []
        
        for session_dir in videos_dir.iterdir():
            if session_dir.is_dir():
                # Load timing debug data
                timing_file = session_dir / "timing_debug.csv"
                if timing_file.exists():
                    timing_df = pd.read_csv(timing_file)
                    timing_df['session'] = session_dir.name
                    all_timing_data.append(timing_df)
                
                # Load phoneme data
                phoneme_file = session_dir / "phonemes.csv"
                if phoneme_file.exists():
                    phoneme_df = pd.read_csv(phoneme_file)
                    phoneme_df['session'] = session_dir.name
                    all_phoneme_data.append(phoneme_df)
        
        if not all_timing_data:
            print(f"No timing data found")
            return
        
        # Combine all data
        combined_timing = pd.concat(all_timing_data, ignore_index=True)
        combined_phonemes = pd.concat(all_phoneme_data, ignore_index=True) if all_phoneme_data else None
        
        # Analyze patterns
        print(f"\nGlobal Timing Analysis:")
        print(f"   Total sessions: {len(all_timing_data)}")
        print(f"   Total frames extracted: {len(combined_timing)}")
        
        # Offset analysis by phoneme
        offset_stats = combined_timing.groupby('phoneme')['offset_used'].agg(['mean', 'std', 'count'])
        offset_stats = offset_stats[offset_stats['count'] >= 5]  # Only phonemes with enough samples
        
        print(f"\nRecommended offset adjustments:")
        for phoneme, stats in offset_stats.iterrows():
            if stats['std'] > 0.03:  # High variance
                print(f"   {phoneme}: Consider fixed offset of {stats['mean']:.3f}s (current variance: {stats['std']:.3f}s)")
        
        # Duration analysis
        if combined_phonemes is not None:
            duration_stats = combined_phonemes.groupby('ARPABET')['duration'].agg(['mean', 'std'])
            short_phonemes = duration_stats[duration_stats['mean'] < self.min_phoneme_duration]
            if not short_phonemes.empty:
                print(f"\nVery short phonemes (may need special handling):")
                for phoneme, stats in short_phonemes.iterrows():
                    print(f"   {phoneme}: {stats['mean']:.3f}s ± {stats['std']:.3f}s")
        
        # Save analysis
        analysis_file = self.output_folder / "timing_analysis.csv"
        offset_stats.to_csv(analysis_file)
        print(f"\nDetailed analysis saved to: {analysis_file}")

    def extract_all_frames(self, input_folder="raw_recordings"):
        """Extract frames from ALL videos in the specified input folder"""
        input_path = Path(input_folder)
        
        if not input_path.exists():
            print(f"Input folder not found: {input_folder}")
            return
        
        # Find video files
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.webm', '.mpg', '.mpeg']
        video_files = []
        for ext in video_extensions:
            video_files.extend(input_path.glob(f"*{ext}"))
        
        if not video_files:
            print(f"No video files found in {input_path}")
            return
        
        print(f"Extracting frames from {len(video_files)} videos...")
        
        for i, video_file in enumerate(video_files, 1):
            print(f"\n{'='*30}")
            print(f"Processing video {i}/{len(video_files)}")
            self.extract_frames_from_video(video_file)
        
        print(f"Frame extraction complete for all videos!")

    def extract_all_faces(self):
        """Extract faces from ALL existing frames across all sessions"""
        print(f"Extracting faces from all existing frames...")
        
        videos_dir = self.output_folder / "videos"
        
        if not videos_dir.exists():
            print(f"No video sessions found in {videos_dir}")
            return
        
        session_dirs = [d for d in videos_dir.iterdir() if d.is_dir()]
        if not session_dirs:
            print(f"No video sessions found")
            return
        
        print(f"Found {len(session_dirs)} video sessions")
        
        for session_dir in session_dirs:
            frames_dir = session_dir / "frames"
            if frames_dir.exists():
                print(f"  Processing faces for: {session_dir.name}")
                self.extract_face_regions(session_dir)
            else:
                print(f"  No frames found in: {session_dir.name}")
        
        print(f"Face extraction complete for all sessions!")

    def extract_frames_from_video(self, input_file):
        """Extract frames from a single video file (no face extraction)"""
        input_path = Path(input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Video file not found: {input_path}")
        
        # Create session directory using just the video filename (no timestamp)
        session_dir = self.output_folder / "videos" / input_path.stem
        session_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Processing: {input_path.name}")
        print(f"Session: {session_dir.name}")
        
        try:
            # Extract audio and video
            wav_file, mp4_file = self.extract_audio_video(input_file, session_dir)
            
            # Extract phonemes
            phoneme_df = self.extract_phonemes(wav_file)
            
            # Save phoneme data for analysis
            phoneme_file = session_dir / "phonemes.csv"
            phoneme_df.to_csv(phoneme_file, index=False)
            print(f"  Phoneme data saved to: {phoneme_file.name}")
            
            # Extract frames only (no face extraction)
            self.extract_frames_for_phonemes(mp4_file, phoneme_df, session_dir)
            
            # Validate timing accuracy
            self.validate_timing_accuracy(session_dir)
            
            print(f"Frame extraction complete: {input_path.name}")
            
        except Exception as e:
            print(f"Error processing {input_path.name}: {e}")
            raise

    def learn_from_videos(self, input_folder="raw_recordings"):
        """Process all videos in input folder and generate representatives"""
        print(f"Starting full learning pipeline...")
        
        # Phase 1: Extract frames from all videos
        print(f"\n{'='*50}")
        print(f"Phase 1: Frame extraction")
        self.extract_all_frames(input_folder)
        
        # Phase 2: Extract faces from all frames
        print(f"\n{'='*50}")
        print(f"Phase 2: Face extraction")
        self.extract_all_faces()
        
        # Phase 3: Generate representatives
        print(f"\n{'='*50}")
        print(f"Phase 3: Representative generation")
        self.generate_representative_faces()
        
        print(f"\nLearning complete!")
        print(f"Representative faces saved to: {self.output_folder / 'visemes_representative'}")
        print(f"You can now use batch_viseme_extractor.py to extract visemes from WAV files")


def main():
    print("VISEME LEARNING SYSTEM")
    print("=" * 50)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Viseme Learning System')
    parser.add_argument('--frames-only', action='store_true',
                       help='Only extract frames from videos')
    parser.add_argument('--faces-only', action='store_true',
                       help='Only extract faces from existing frames')
    parser.add_argument('--visemes-only', action='store_true', 
                       help='Only create viseme representatives from existing face data')
    parser.add_argument('--analyze-timing', action='store_true',
                       help='Analyze timing patterns across all existing sessions')
    
    # Timing parameters
    parser.add_argument('--input-folder', type=str, default='raw_recordings',
                       help='Input folder containing video files (default: raw_recordings)')
    parser.add_argument('--time-offset', type=float, default=0.05,
                       help='Base time offset for frame extraction (seconds)')
    parser.add_argument('--silence-threshold', type=float, default=0.5,
                       help='Minimum gap duration to consider as silence (seconds)')
    parser.add_argument('--no-adaptive-timing', action='store_true',
                       help='Disable adaptive timing based on phoneme characteristics')
    parser.add_argument('--min-phoneme-duration', type=float, default=0.03,
                       help='Minimum duration to consider a valid phoneme (seconds)')
    parser.add_argument('--face-padding', type=float, default=0.3,
                       help='Padding around detected faces (proportion of face size)')
    
    args = parser.parse_args()
    
    # Create learner with custom parameters
    learner = VisemeLearner(
        time_offset=args.time_offset,
        silence_threshold=args.silence_threshold,
        adaptive_timing=not args.no_adaptive_timing,
        min_phoneme_duration=args.min_phoneme_duration,
        face_padding=args.face_padding
    )
    
    print(f"Configuration:")
    print(f"   Input folder: {args.input_folder}")
    print(f"   Time offset: {args.time_offset}s")
    print(f"   Silence threshold: {args.silence_threshold}s")
    print(f"   Adaptive timing: {'Enabled' if not args.no_adaptive_timing else 'Disabled'}")
    print(f"   Min phoneme duration: {args.min_phoneme_duration}s")
    print(f"   Face padding: {args.face_padding}")
    print()
    
    try:
        if args.frames_only:
            print("Extracting frames from videos only...")
            learner.extract_all_frames(args.input_folder)
        elif args.faces_only:
            print("Extracting faces from video frames only...")
            learner.extract_all_faces()
        elif args.visemes_only:
            print("Creating viseme representatives only...")
            learner.generate_representative_faces()
        elif args.analyze_timing:
            print("Analyzing timing patterns...")
            learner.analyze_all_timing_data()
        else:
            print("Running full video processing pipeline...")
            learner.learn_from_videos(args.input_folder)
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()