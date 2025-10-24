#!/usr/bin/env python3
"""
Gemini-based Audio Transcript Generator

This script:
1. Splits an audio file into 5-minute chunks
2. Transcribes each chunk using Google's Gemini 2.5 Pro multimodal API
3. Uses parallel processing (default: 8 concurrent workers) for faster transcription
4. Saves progress to JSON file for auto-recovery on interruption
5. Concatenates the transcriptions into a single text file
"""

import os
import math
import argparse
import base64
import json
import time
import hashlib
import threading
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dotenv import load_dotenv
from tqdm import tqdm
import concurrent.futures

# Audio processing
from pydub import AudioSegment

# HTTP requests
import requests

# Load environment variables
load_dotenv()

# API configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"

# 5 minutes in milliseconds
CHUNK_DURATION_MS = 5 * 60 * 1000

# Thread-safe lock for progress updates
progress_lock = threading.Lock()


def get_audio_file_hash(audio_path: str) -> str:
    """
    Calculate SHA256 hash of the audio file for identification
    
    Args:
        audio_path: Path to the audio file
        
    Returns:
        SHA256 hash string
    """
    sha256_hash = hashlib.sha256()
    with open(audio_path, "rb") as f:
        # Read in chunks to handle large files
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def load_progress(progress_file: str, audio_hash: str) -> Optional[Dict[str, Any]]:
    """
    Load progress from JSON file if it matches the current audio file
    
    Args:
        progress_file: Path to the progress file
        audio_hash: Hash of the current audio file
        
    Returns:
        Progress data if file matches, None otherwise
    """
    if not progress_file or not os.path.exists(progress_file):
        return None
    
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            progress_data = json.load(f)
            
        # Check if the progress file matches the current audio file
        if progress_data.get('audio_hash') == audio_hash:
            print(f"Found matching progress file for this audio file")
            if 'transcriptions' in progress_data:
                completed = sum(1 for t in progress_data['transcriptions'] if t)
                total = len(progress_data['transcriptions'])
                print(f"Resuming from progress: {completed}/{total} chunks already transcribed")
            return progress_data
        else:
            print("Progress file exists but is for a different audio file")
            return None
            
    except Exception as e:
        print(f"Error loading progress file: {e}")
        return None


def save_progress(progress_file: str, progress_data: Dict[str, Any]):
    """
    Save progress to JSON file (thread-safe)
    
    Args:
        progress_file: Path to the progress file
        progress_data: Progress data to save
    """
    if not progress_file:
        return
    
    with progress_lock:
        try:
            with open(progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving progress: {e}")


def split_audio_into_chunks(audio_path: str, chunk_duration_ms: int = CHUNK_DURATION_MS) -> List[AudioSegment]:
    """
    Split audio file into chunks of specified duration
    
    Args:
        audio_path: Path to the audio file
        chunk_duration_ms: Duration of each chunk in milliseconds (default: 5 minutes)
        
    Returns:
        List of AudioSegment chunks
    """
    print(f"Loading audio file: {audio_path}")
    audio = AudioSegment.from_file(audio_path)
    
    total_duration_ms = len(audio)
    num_chunks = math.ceil(total_duration_ms / chunk_duration_ms)
    
    print(f"Audio duration: {total_duration_ms/1000:.2f} seconds")
    print(f"Splitting into {num_chunks} chunks of {chunk_duration_ms/1000:.0f} seconds each")
    
    chunks = []
    for i in range(0, total_duration_ms, chunk_duration_ms):
        chunk = audio[i:i + chunk_duration_ms]
        chunks.append(chunk)
    
    return chunks


def transcribe_audio_chunk(audio_chunk: AudioSegment, chunk_index: int) -> str:
    """
    Transcribe an audio chunk using Gemini 2.5 Pro API
    
    Args:
        audio_chunk: AudioSegment to transcribe
        chunk_index: Index of the chunk for logging
        
    Returns:
        Transcribed text
    """
    try:
        # Export audio chunk to bytes and encode as base64
        audio_bytes = audio_chunk.export(format="mp3").read()
        audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
        
        # Prepare API request
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY
        }
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": "Please transcribe the following audio accurately. Provide only the transcription text without any additional commentary."
                        },
                        {
                            "inline_data": {
                                "mime_type": "audio/mp3",
                                "data": audio_base64
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 8192
            }
        }
        
        # Send request to Gemini API
        response = requests.post(GEMINI_API_URL, headers=headers, json=payload)
        
        if response.status_code == 200:
            response_data = response.json()
            transcription = response_data["candidates"][0]["content"]["parts"][0]["text"]
            return transcription
        else:
            print(f"\nError transcribing chunk {chunk_index + 1}: {response.status_code}")
            print(f"Response: {response.text}")
            return ""
            
    except Exception as e:
        print(f"\nException while transcribing chunk {chunk_index + 1}: {e}")
        return ""


def transcribe_chunk_wrapper(args: Tuple[int, AudioSegment]) -> Tuple[int, str]:
    """
    Wrapper function for parallel transcription
    
    Args:
        args: Tuple containing (chunk_index, audio_chunk)
        
    Returns:
        Tuple of (chunk_index, transcribed_text)
    """
    chunk_index, audio_chunk = args
    transcription = transcribe_audio_chunk(audio_chunk, chunk_index)
    return chunk_index, transcription


def transcribe_audio_file(audio_path: str, output_path: str, max_workers: int = 8, 
                          progress_file: Optional[str] = None):
    """
    Main function to transcribe an entire audio file using parallel processing
    
    Args:
        audio_path: Path to the input audio file
        output_path: Path to save the transcription
        max_workers: Number of parallel workers for transcription (default: 8)
        progress_file: Path to save/load progress (optional)
    """
    # Validate API key
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY environment variable is not set. Please set it in your .env file.")
    
    # Calculate audio file hash for identification
    print("Calculating audio file hash...")
    audio_hash = get_audio_file_hash(audio_path)
    
    # Try to load existing progress
    progress_data = load_progress(progress_file, audio_hash)
    
    # Split audio into chunks
    chunks = split_audio_into_chunks(audio_path)
    
    # Initialize transcriptions array
    transcriptions = [""] * len(chunks)
    
    # Load existing transcriptions if available
    if progress_data and 'transcriptions' in progress_data:
        existing_transcriptions = progress_data['transcriptions']
        for i, trans in enumerate(existing_transcriptions):
            if i < len(transcriptions):
                transcriptions[i] = trans
    
    # Initialize progress data structure
    if not progress_data:
        progress_data = {
            'audio_hash': audio_hash,
            'audio_path': audio_path,
            'num_chunks': len(chunks),
            'transcriptions': transcriptions
        }
    
    # Find which chunks still need processing
    tasks = []
    for i, chunk in enumerate(chunks):
        if not transcriptions[i]:  # Only process chunks that haven't been transcribed
            tasks.append((i, chunk))
    
    # Transcribe remaining chunks in parallel
    if tasks:
        print(f"\nTranscribing {len(tasks)} remaining chunks using Gemini 2.5 Pro with {max_workers} parallel workers...")
        print(f"(Skipping {len(chunks) - len(tasks)} already completed chunks)")
        
        # Use ThreadPoolExecutor for parallel API calls
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            futures = [executor.submit(transcribe_chunk_wrapper, task) for task in tasks]
            
            # Process results as they complete with a progress bar
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Transcribing"):
                try:
                    chunk_index, transcription = future.result()
                    transcriptions[chunk_index] = transcription
                    
                    # Update progress data
                    progress_data['transcriptions'] = transcriptions
                    save_progress(progress_file, progress_data)
                    
                    if transcription:
                        print(f"\n✓ Chunk {chunk_index + 1}/{len(chunks)} transcribed ({len(transcription)} characters)")
                    else:
                        print(f"\n✗ Chunk {chunk_index + 1}/{len(chunks)} failed to transcribe")
                        
                except Exception as e:
                    print(f"\nError processing chunk: {e}")
    else:
        print(f"\nAll {len(chunks)} chunks already transcribed! Loading from progress file...")
    
    # Filter out empty transcriptions and concatenate
    transcriptions = [t for t in transcriptions if t]
    full_transcript = " ".join(transcriptions)
    
    # Save to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_transcript)
    
    print(f"\n✓ Transcription completed!")
    print(f"Total characters: {len(full_transcript)}")
    print(f"Output saved to: {output_path}")
    
    # Clean up progress file on successful completion if requested
    if progress_file and os.path.exists(progress_file):
        print(f"Progress file saved at: {progress_file} (you can delete it if transcription is complete)")


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio files using Google Gemini 2.5 Pro with parallel processing"
    )
    parser.add_argument(
        "audio_path",
        help="Path to the audio file (MP3, WAV, etc.)"
    )
    parser.add_argument(
        "--output", "-o",
        default="transcript.txt",
        help="Output file path (default: transcript.txt)"
    )
    parser.add_argument(
        "--chunk-duration",
        type=int,
        default=5,
        help="Duration of each chunk in minutes (default: 5)"
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=8,
        help="Number of parallel workers for transcription (default: 8)"
    )
    parser.add_argument(
        "--progress-file",
        default="gemini_transcript_progress.json",
        help="File to save/load progress for auto-recovery (default: gemini_transcript_progress.json)"
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress saving (progress file will not be created)"
    )
    
    args = parser.parse_args()
    
    # Convert chunk duration to milliseconds
    global CHUNK_DURATION_MS
    CHUNK_DURATION_MS = args.chunk_duration * 60 * 1000
    
    # Check if input file exists
    if not os.path.exists(args.audio_path):
        print(f"Error: Audio file not found: {args.audio_path}")
        return
    
    # Determine progress file path
    progress_file = None if args.no_progress else args.progress_file
    
    # Start transcription
    start_time = time.time()
    transcribe_audio_file(
        args.audio_path, 
        args.output, 
        max_workers=args.workers,
        progress_file=progress_file
    )
    elapsed_time = time.time() - start_time
    
    print(f"\nTotal processing time: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    main()

