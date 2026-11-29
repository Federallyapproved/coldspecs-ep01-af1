#!/usr/bin/env python3
"""
Step 1.1 & Step 2: Voiceover discovery, trailing-silence trim (0.12s after "which is why"),
exact ffprobe duration, faster-whisper word timestamps, and 5-beat + sub-beat mapping -> timing.json.
"""
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import wave
import struct
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel


WORKSPACE = Path("/home/antigravity")
VOICEOVER_MP3 = WORKSPACE / "voiceover.mp3"
TIMING_JSON = WORKSPACE / "timing.json"
FPS = 30


def run_cmd(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def ffprobe_duration(path: Path) -> float:
    out = run_cmd([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(path),
    ])
    return float(out)


def decode_16k_mono_float32(audio_path: Path) -> np.ndarray:
    """Decode any audio file via ffmpeg into a 16kHz mono float32 numpy array in [-1, 1]."""
    tmp_wav = Path(f"/tmp/vo_16k_{os.getpid()}.wav")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(audio_path),
        "-ac", "1", "-ar", "16000", str(tmp_wav)
    ], check=True)
    with wave.open(str(tmp_wav), "rb") as wf:
        raw = wf.readframes(wf.getnframes())
    tmp_wav.unlink(missing_ok=True)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def find_speech_end_rms(samples_f32: np.ndarray, approx_last_word_start: float) -> float:
    """Find exact last moment of speech energy above noise floor from 16kHz float32 samples."""
    win = 160  # 10ms windows at 16kHz
    n_wins = len(samples_f32) // win
    trimmed = samples_f32[:n_wins * win].reshape(n_wins, win)
    rms_vals = np.sqrt(np.mean(trimmed * trimmed, axis=1))

    peak_rms = float(np.max(rms_vals)) if len(rms_vals) else 0.1
    thresh = max(0.004, peak_rms * 0.008)

    start_idx = max(0, int((approx_last_word_start - 0.2) * 100))
    # Ignore final 30ms MP3 encoder frame boundary blip and require 2 consecutive voiced 10ms windows
    end_search = max(start_idx + 1, len(rms_vals) - 3)
    last_active_idx = end_search - 1
    for idx in range(end_search - 1, start_idx, -1):
        if rms_vals[idx] > thresh and rms_vals[idx - 1] > thresh:
            last_active_idx = idx
            break

    return (last_active_idx + 1) * 0.01


def discover_and_prepare_voiceover(model: WhisperModel) -> Path:
    candidates = sorted(
        [p for p in WORKSPACE.glob("*.mp3") if p.name != "voiceover.mp3"],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    src = candidates[0] if candidates else VOICEOVER_MP3
    if not src.exists():
        raise FileNotFoundError("No MP3 file found in workspace!")

    print(f"[1/4] Source voiceover: {src.name} (raw duration: {ffprobe_duration(src):.3f}s)")

    # Transcribe raw source first to find exact end of "which is why"
    src_audio = decode_16k_mono_float32(src)
    segments, _ = model.transcribe(src_audio, word_timestamps=True, vad_filter=False)
    raw_words = []
    for seg in segments:
        for w in (seg.words or []):
            raw_words.append({
                "word": w.word.strip(),
                "start": float(w.start),
                "end": float(w.end),
            })

    if not raw_words:
        raise RuntimeError("Whisper detected zero words in source MP3!")

    last_w = raw_words[-1]
    rms_end = find_speech_end_rms(src_audio, last_w["start"])
    # Use whichever is slightly safer so we never clip "why", then add exact +0.12s tail
    speech_end = max(rms_end, last_w["end"] - 0.04)
    raw_dur = ffprobe_duration(src)
    trim_end = min(raw_dur, speech_end + 0.12)

    print(f"      Last words: {' '.join(w['word'] for w in raw_words[-4:])!r}")
    print(f"      Whisper end={last_w['end']:.3f}s, RMS speech_end={rms_end:.3f}s -> trimming at {trim_end:.3f}s (+0.12s tail)")

    tmp_out = Path("/tmp/voiceover_trimmed.mp3")
    # Normalize cleanly to -16 LUFS / -1.5 dBTP and apply a 25ms micro fade-out at the very end so loop has zero click
    fade_start = max(0.0, trim_end - 0.03)
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src),
        "-t", f"{trim_end:.4f}",
        "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,afade=t=out:st={fade_start:.4f}:d=0.03",
        "-ar", "44100", "-ac", "2", "-c:a", "libmp3lame", "-b:a", "192k",
        str(tmp_out),
    ], check=True)
    shutil.move(str(tmp_out), str(VOICEOVER_MP3))
    print(f"      Wrote normalized & trimmed {VOICEOVER_MP3} (duration: {ffprobe_duration(VOICEOVER_MP3):.3f}s)")
    return VOICEOVER_MP3


def norm_token(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", t.lower())


def find_phrase_start(words, phrase_tokens, min_time=0.0, max_time=9999.0):
    n = len(phrase_tokens)
    norm_words = [norm_token(w["word"]) for w in words]
    for i in range(len(words) - n + 1):
        t0 = words[i]["start"]
        if t0 < min_time or t0 > max_time:
            continue
        if norm_words[i:i + n] == phrase_tokens:
            return t0
    return None


def find_word_time(words, target, min_time=0.0, max_time=9999.0):
    target_n = norm_token(target)
    for w in words:
        if min_time <= w["start"] <= max_time and target_n in norm_token(w["word"]):
            return w["start"]
    return None


def main():
    print("[0/4] Loading faster-whisper ('small.en') on CPU (int8)...")
    model = WhisperModel("small.en", device="cpu", compute_type="int8")

    discover_and_prepare_voiceover(model)

    duration = ffprobe_duration(VOICEOVER_MP3)
    print(f"[2/4] Transcribing final {VOICEOVER_MP3.name} ({duration:.4f}s) for exact word timestamps...")
    final_audio = decode_16k_mono_float32(VOICEOVER_MP3)
    segments, info = model.transcribe(final_audio, word_timestamps=True, vad_filter=False)

    words = []
    full_text_parts = []
    for seg in segments:
        full_text_parts.append(seg.text.strip())
        for w in (seg.words or []):
            tok = w.word.strip()
            if tok:
                words.append({
                    "word": tok,
                    "start": round(float(w.start), 4),
                    "end": round(min(duration, float(w.end)), 4),
                })

    # Fix common unstressed 'and' -> 'in' homophone in 'engines and glass'
    for idx_w in range(1, len(words) - 1):
        if (
            norm_token(words[idx_w - 1]["word"]) == "engines"
            and norm_token(words[idx_w]["word"]) == "in"
            and norm_token(words[idx_w + 1]["word"]).startswith("glass")
        ):
            words[idx_w]["word"] = "and"

    transcript = " ".join(w["word"] for w in words)
    print(f"[3/4] Extracted {len(words)} words. Transcript:\n      {transcript}")

    # Map the 5 exact narrative beats with phrase search + proportional fallbacks
    b1_intro = 0.0

    b2_mojave = (
        find_phrase_start(words, ["when", "the", "air", "force"], min_time=duration * 0.10)
        or find_phrase_start(words, ["when", "the"], min_time=duration * 0.10)
        or round(duration * 0.20, 4)
    )

    b3_hangar = (
        find_phrase_start(words, ["on", "paper"], min_time=b2_mojave + 2.0)
        or find_word_time(words, "hangar", min_time=b2_mojave + 3.0)
        or round(duration * 0.38, 4)
    )

    b4_qatar = (
        find_phrase_start(words, ["too", "impatient"], min_time=b3_hangar + 2.0)
        or find_phrase_start(words, ["to", "impatient"], min_time=b3_hangar + 2.0)
        or find_word_time(words, "impatient", min_time=b3_hangar + 2.0)
        or round(duration * 0.62, 4)
    )

    b5_lufthansa = (
        find_phrase_start(words, ["and", "because", "boeing"], min_time=b4_qatar + 2.0)
        or find_phrase_start(words, ["because", "boeing"], min_time=b4_qatar + 2.0)
        or find_word_time(words, "lufthansa", min_time=b4_qatar + 2.0)
        or round(duration * 0.82, 4)
    )

    b3_cracks_t = find_word_time(words, "crack", b3_hangar, b4_qatar) or (b3_hangar + (b4_qatar - b3_hangar) * 0.62)
    b5_engines_t = find_word_time(words, "engine", b5_lufthansa, duration) or find_word_time(words, "strip", b5_lufthansa, duration) or (b5_lufthansa + (duration - b5_lufthansa) * 0.45)

    # Also extract helpful sub-cue timestamps inside each beat for ultra-tight visual choreography
    cues = {
        "b1_two_russian": find_phrase_start(words, ["two", "of", "them"], 0.0, b2_mojave) or (b2_mojave * 0.32),
        "b1_one_qatari": find_phrase_start(words, ["one", "was", "built"], 0.0, b2_mojave) or (b2_mojave * 0.56),
        "b1_two_germany": find_phrase_start(words, ["two", "more"], 0.0, b2_mojave) or (b2_mojave * 0.75),
        "b2_transaero": find_word_time(words, "buying", b2_mojave, b3_hangar) or find_word_time(words, "transaero", b2_mojave, b3_hangar) or (b2_mojave + (b3_hangar - b2_mojave) * 0.55),
        "b3_gutting": find_word_time(words, "gut", b3_hangar, b4_qatar) or find_word_time(words, "nightmare", b3_hangar, b4_qatar) or (b3_hangar + 4.0),
        "b3_doors": find_word_time(words, "door", b3_hangar, b4_qatar) or find_word_time(words, "belly", b3_hangar, b4_qatar) or (b3_hangar + (b4_qatar - b3_hangar) * 0.42),
        "b3_cracks": b3_cracks_t,
        "b3_wiring": find_word_time(words, "wir", b3_cracks_t, b4_qatar) or find_word_time(words, "wir", b3_hangar, b4_qatar) or (b3_cracks_t + 1.2),
        "b4_retrofit": find_word_time(words, "retrofit", b4_qatar, b5_lufthansa) or find_word_time(words, "palace", b4_qatar, b5_lufthansa) or (b4_qatar + 3.0),
        "b4_defenses": find_word_time(words, "missile", b4_qatar, b5_lufthansa) or find_word_time(words, "defense", b4_qatar, b5_lufthansa) or (b4_qatar + (b5_lufthansa - b4_qatar) * 0.65),
        "b4_hangar": find_word_time(words, "texas", b4_qatar, b5_lufthansa) or find_word_time(words, "hangar", b4_qatar, b5_lufthansa) or (b4_qatar + (b5_lufthansa - b4_qatar) * 0.82),
        "b5_400m": find_word_time(words, "400", b5_lufthansa, duration) or (b5_lufthansa + 4.0),
        "b5_engines": b5_engines_t,
        "b5_cockpit": find_word_time(words, "glass", b5_engines_t, duration) or find_word_time(words, "cockpit", b5_lufthansa, duration) or (b5_engines_t + 0.5),
        "b5_which_is_why": find_phrase_start(words, ["which", "is", "why"], b5_lufthansa, duration) or (duration - 0.8),
    }

    total_frames = max(60, int(round(duration * FPS)))

    beats = {
        "b1_intro": round(b1_intro, 4),
        "b2_mojave": round(b2_mojave, 4),
        "b3_hangar": round(b3_hangar, 4),
        "b4_qatar": round(b4_qatar, 4),
        "b5_lufthansa": round(b5_lufthansa, 4),
    }
    beat_frames = {
        k: max(1, int(round(v * FPS)) + 1) for k, v in beats.items()
    }
    beat_frames["b1_intro"] = 1

    data = {
        "fps": FPS,
        "duration": round(duration, 4),
        "start_frame": 1,
        "end_frame": total_frames,
        "beats": beats,
        "beat_frames": beat_frames,
        "cues": {k: round(float(v), 4) for k, v in cues.items()},
        "cue_frames": {k: max(1, int(round(float(v) * FPS)) + 1) for k, v in cues.items()},
        "transcript": transcript,
        "words": words,
    }

    with TIMING_JSON.open("w") as f:
        json.dump(data, f, indent=2)

    print("[4/4] Saved timing.json:")
    print(f"      Duration: {duration:.4f}s | Frames: 1..{total_frames} @ {FPS}fps")
    for k, v in beats.items():
        print(f"      {k:14s}: {v:7.3f}s (frame {beat_frames[k]})")


if __name__ == "__main__":
    main()
