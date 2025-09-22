#!/usr/bin/env python3
# Script to analyze Arabic speech data diversity in training dataset

import argparse
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
import librosa
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torchaudio
from tqdm import tqdm
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s -- %(name)s: %(message)s",
)

logger = logging.getLogger("analyze_dataset")

def calculate_audio_features(audio_path, sr=16000):
    """Extract basic audio features for analysis"""
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=sr)
        
        # Basic properties
        duration = librosa.get_duration(y=y, sr=sr)
        energy = np.mean(y**2)
        zero_crossings = np.sum(librosa.zero_crossings(y))
        zero_crossing_rate = zero_crossings / len(y)
        
        # Spectral features
        spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spec_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        spec_contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr))
        
        # MFCC features (useful for speech characteristics)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        mfcc_means = np.mean(mfccs, axis=1)
        mfcc_vars = np.var(mfccs, axis=1)
        
        return {
            "duration": duration,
            "energy": float(energy),
            "zero_crossing_rate": float(zero_crossing_rate),
            "spectral_centroid": float(spec_centroid),
            "spectral_bandwidth": float(spec_bandwidth),
            "spectral_contrast": float(spec_contrast),
            "mfcc_means": mfcc_means.tolist(),
            "mfcc_vars": mfcc_vars.tolist(),
        }
    except Exception as e:
        logger.error(f"Error processing {audio_path}: {e}")
        return None

def analyze_manifest(manifest_path, audio_root=None, sample_limit=None):
    """Analyze audio files and text in a manifest file"""
    logger.info(f"Analyzing manifest: {manifest_path}")
    
    with open(manifest_path, "r") as f:
        data = [json.loads(line) for line in f]
    
    if sample_limit and len(data) > sample_limit:
        logger.info(f"Limiting analysis to {sample_limit} samples (from {len(data)} total)")
        import random
        random.shuffle(data)
        data = data[:sample_limit]
    
    # Collect stats
    stats = {
        "total_samples": len(data),
        "source_langs": Counter(),
        "target_langs": Counter(),
        "source_text_lengths": [],
        "target_text_lengths": [],
        "audio_durations": [],
        "audio_features": [],
    }
    
    # Arabic text specific analysis
    arabic_stats = {
        "sample_count": 0,
        "avg_text_length": 0,
        "total_text_length": 0,
        "char_diversity": Counter(),
        "word_diversity": Counter(),
        "audio_durations": [],
    }
    
    # Speaker diversity analysis
    speaker_stats = defaultdict(int)
    
    # Process each item
    for idx, item in enumerate(tqdm(data, desc="Processing samples")):
        try:
            # Source language
            src_lang = item["source"]["lang"]
            stats["source_langs"][src_lang] += 1
            
            # Target language
            tgt_lang = item["target"]["lang"]
            stats["target_langs"][tgt_lang] += 1
            
            # Text lengths
            if "text" in item["source"]:
                stats["source_text_lengths"].append(len(item["source"]["text"]))
            
            if "text" in item["target"]:
                target_text = item["target"]["text"]
                text_len = len(target_text)
                stats["target_text_lengths"].append(text_len)
                
                # Arabic specific analysis
                if tgt_lang == "arb":
                    arabic_stats["sample_count"] += 1
                    arabic_stats["total_text_length"] += text_len
                    
                    # Character diversity
                    for char in target_text:
                        arabic_stats["char_diversity"][char] += 1
                    
                    # Word diversity
                    for word in target_text.split():
                        arabic_stats["word_diversity"][word] += 1
            
            # Audio analysis
            if "audio_local_path" in item["source"]:
                audio_path = item["source"]["audio_local_path"]
                if audio_root:
                    audio_path = os.path.join(audio_root, audio_path)
                
                # Speaker ID if available
                speaker_id = item["source"].get("speaker_id", "unknown")
                speaker_stats[speaker_id] += 1
                
                if os.path.exists(audio_path):
                    # Get audio duration
                    info = torchaudio.info(audio_path)
                    duration = info.num_frames / info.sample_rate
                    stats["audio_durations"].append(duration)
                    
                    # For Arabic target, also track separately
                    if tgt_lang == "arb":
                        arabic_stats["audio_durations"].append(duration)
                    
                    # Get detailed audio features for a subsample
                    if idx % 10 == 0:  # Process every 10th file to avoid too much computation
                        features = calculate_audio_features(audio_path)
                        if features:
                            features["source_lang"] = src_lang
                            features["target_lang"] = tgt_lang
                            features["speaker_id"] = speaker_id
                            stats["audio_features"].append(features)
            
            # Target audio if available (for TEXT_TO_SPEECH data)
            if "audio_local_path" in item.get("target", {}):
                audio_path = item["target"]["audio_local_path"]
                if audio_root:
                    audio_path = os.path.join(audio_root, audio_path)
                
                if os.path.exists(audio_path):
                    # For Arabic target, also analyze the target audio
                    if tgt_lang == "arb":
                        info = torchaudio.info(audio_path)
                        duration = info.num_frames / info.sample_rate
                        arabic_stats["audio_durations"].append(duration)
        
        except Exception as e:
            logger.error(f"Error processing item {idx}: {e}")
    
    # Calculate Arabic averages
    if arabic_stats["sample_count"] > 0:
        arabic_stats["avg_text_length"] = arabic_stats["total_text_length"] / arabic_stats["sample_count"]
    
    return stats, arabic_stats, speaker_stats

def generate_report(stats, arabic_stats, speaker_stats, output_dir):
    """Generate analysis reports and visualizations"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save full stats as JSON
    with open(output_dir / "full_stats.json", "w") as f:
        json.dump({
            "general_stats": {
                "total_samples": stats["total_samples"],
                "source_langs": {k: v for k, v in stats["source_langs"].items()},
                "target_langs": {k: v for k, v in stats["target_langs"].items()},
            },
            "arabic_stats": {
                "sample_count": arabic_stats["sample_count"],
                "avg_text_length": arabic_stats["avg_text_length"],
                "total_text_length": arabic_stats["total_text_length"],
                "unique_chars": len(arabic_stats["char_diversity"]),
                "unique_words": len(arabic_stats["word_diversity"]),
            },
            "speaker_diversity": {
                "total_speakers": len(speaker_stats),
                "speaker_counts": {k: v for k, v in speaker_stats.items()},
            }
        }, f, indent=2)
    
    # Generate plots
    plt.figure(figsize=(10, 6))
    
    # Source language distribution
    plt.subplot(2, 2, 1)
    src_langs = pd.Series(stats["source_langs"]).sort_values(ascending=False)
    src_langs.plot(kind='bar')
    plt.title('Source Language Distribution')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    
    # Target language distribution
    plt.subplot(2, 2, 2)
    tgt_langs = pd.Series(stats["target_langs"]).sort_values(ascending=False)
    tgt_langs.plot(kind='bar')
    plt.title('Target Language Distribution')
    plt.xticks(rotation=45)
    
    # Audio duration distribution
    plt.subplot(2, 2, 3)
    if stats["audio_durations"]:
        sns.histplot(stats["audio_durations"], bins=30)
        plt.title('Audio Duration Distribution')
        plt.xlabel('Duration (seconds)')
    
    # Arabic audio duration distribution
    plt.subplot(2, 2, 4)
    if arabic_stats["audio_durations"]:
        sns.histplot(arabic_stats["audio_durations"], bins=30, color='orange')
        plt.title('Arabic Audio Duration Distribution')
        plt.xlabel('Duration (seconds)')
    
    plt.tight_layout()
    plt.savefig(output_dir / "distribution_plots.png")
    
    # Save top Arabic words and chars
    if arabic_stats["char_diversity"]:
        plt.figure(figsize=(12, 6))
        top_chars = pd.Series(arabic_stats["char_diversity"]).sort_values(ascending=False).head(30)
        top_chars.plot(kind='bar')
        plt.title('Top 30 Arabic Characters')
        plt.tight_layout()
        plt.savefig(output_dir / "top_arabic_chars.png")
    
    if arabic_stats["word_diversity"]:
        plt.figure(figsize=(14, 8))
        top_words = pd.Series(arabic_stats["word_diversity"]).sort_values(ascending=False).head(50)
        top_words.plot(kind='bar')
        plt.title('Top 50 Arabic Words')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / "top_arabic_words.png")
    
    # Speaker diversity
    plt.figure(figsize=(12, 6))
    speaker_counts = pd.Series(speaker_stats).sort_values(ascending=False)
    if len(speaker_counts) > 30:
        speaker_counts = speaker_counts.head(30)
    speaker_counts.plot(kind='bar')
    plt.title(f'Speaker Distribution (Top {len(speaker_counts)} of {len(speaker_stats)})')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "speaker_distribution.png")
    
    # Save plots
    plt.close('all')
    
    # Generate a text report
    with open(output_dir / "analysis_report.txt", "w") as f:
        f.write("Dataset Analysis Report\n")
        f.write("=====================\n\n")
        
        f.write(f"Total samples: {stats['total_samples']}\n")
        f.write(f"Number of source languages: {len(stats['source_langs'])}\n")
        f.write(f"Number of target languages: {len(stats['target_langs'])}\n\n")
        
        f.write("Arabic Content Analysis\n")
        f.write("---------------------\n")
        f.write(f"Arabic samples: {arabic_stats['sample_count']}\n")
        f.write(f"Arabic percentage: {arabic_stats['sample_count']/stats['total_samples']*100:.2f}%\n")
        f.write(f"Average Arabic text length: {arabic_stats['avg_text_length']:.2f} characters\n")
        f.write(f"Unique Arabic characters: {len(arabic_stats['char_diversity'])}\n")
        f.write(f"Unique Arabic words: {len(arabic_stats['word_diversity'])}\n\n")
        
        if arabic_stats["audio_durations"]:
            f.write(f"Arabic audio duration statistics:\n")
            f.write(f"  - Min: {min(arabic_stats['audio_durations']):.2f}s\n")
            f.write(f"  - Max: {max(arabic_stats['audio_durations']):.2f}s\n")
            f.write(f"  - Mean: {np.mean(arabic_stats['audio_durations']):.2f}s\n")
            f.write(f"  - Median: {np.median(arabic_stats['audio_durations']):.2f}s\n")
            f.write(f"  - Total: {sum(arabic_stats['audio_durations']):.2f}s "
                    f"({sum(arabic_stats['audio_durations'])/3600:.2f} hours)\n\n")
        
        f.write("Speaker Diversity Analysis\n")
        f.write("------------------------\n")
        f.write(f"Total unique speakers: {len(speaker_stats)}\n")
        
        if len(speaker_stats) > 0:
            top_speakers = sorted(speaker_stats.items(), key=lambda x: x[1], reverse=True)[:10]
            f.write("Top 10 speakers by sample count:\n")
            for speaker, count in top_speakers:
                f.write(f"  - {speaker}: {count} samples\n")
        
        f.write("\nRecommendations based on analysis:\n")
        f.write("--------------------------------\n")
        
        # Add recommendations based on findings
        if arabic_stats["sample_count"] < 0.1 * stats["total_samples"]:
            f.write("- Consider increasing the Arabic data percentage in your dataset\n")
        
        if len(speaker_stats) < 20:
            f.write("- Your dataset may have limited speaker diversity, consider adding more speakers\n")
        
        if arabic_stats["audio_durations"] and np.median(arabic_stats["audio_durations"]) < 3.0:
            f.write("- Arabic audio samples are relatively short, consider adding longer utterances\n")
        
        # Vocabulary/character diversity check
        if arabic_stats["sample_count"] > 0:
            word_ratio = len(arabic_stats["word_diversity"]) / arabic_stats["total_text_length"]
            if word_ratio < 0.1:
                f.write("- Arabic vocabulary diversity is low, consider enriching with more varied text\n")
    
    logger.info(f"Analysis results saved to {output_dir}")
    logger.info(f"See {output_dir/'analysis_report.txt'} for a summary")


def main():
    parser = argparse.ArgumentParser(description="Analyze M4T dataset with focus on Arabic content")
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to manifest file to analyze",
    )
    parser.add_argument(
        "--audio_root",
        type=str,
        default=None,
        help="Root path to audio files (if different from manifest paths)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset_analysis",
        help="Directory to save analysis results",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=None,
        help="Limit analysis to N samples (randomly selected)",
    )
    
    args = parser.parse_args()
    
    # Run analysis
    stats, arabic_stats, speaker_stats = analyze_manifest(
        args.manifest, 
        args.audio_root,
        args.sample_limit
    )
    
    # Generate report
    generate_report(stats, arabic_stats, speaker_stats, args.output_dir)


if __name__ == "__main__":
    main()
