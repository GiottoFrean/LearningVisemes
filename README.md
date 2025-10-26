# Viseme Extraction System

A simple system for extracting visemes (mouth shapes) from audio for lip-sync animation.

## Workflow

### 1. Learning Phase (One-time setup)
Learn what each viseme looks like by analyzing video recordings:

```bash
# 1. Add video files to raw_recordings/ folder
#    (videos should show clear facial expressions while speaking)

# 2. Run the learning process
python viseme_learner.py
```

This will:
- Extract phonemes from audio tracks
- Capture face frames at each phoneme timestamp
- Do an embedding of the faces in some latent 'face-space'
- Choose images for each viseme by using the closest to the viseme mean in 'face-space'
- Save reference images to `outputs/visemes_median/`
- Those can then be used as a reference when making cartoon lips

### 2. Extraction Phase (Repeated use)
Extract visemes from any WAV file:

```bash
python viseme_extractor.py my_audio.wav
```

This will:
- Analyze the audio file
- Extract phonemes with timestamps
- Map phonemes to viseme numbers
- Save results to `my_audio_visemes.csv`

## Output Format

The CSV contains two columns:
- `start`: Timestamp in seconds
- `Viseme`: Viseme number (1-14)

Example:
```csv
start,Viseme
0.0,14
0.1,6
0.2,8
0.35,3
...
```

### Configuration
- `IPA_mappings.csv` - IPA to ARPABET phoneme mappings
- `Viseme_mappings.csv` - ARPABET to viseme number mappings
