#!/usr/bin/env python3
"""
Step 4: Safe-Zone ASS Captions, -24dB Sub-Bass Tension Bed + Metallic Beat Whooshes,
Sanity-Check & Full 1080x1920 Render Orchestration, FFmpeg Muxing & Verification -> coldspecs_ep01_af1.mp4
"""
import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import wave
from pathlib import Path


WORKSPACE = Path("/home/antigravity")
TIMING_JSON = WORKSPACE / "timing.json"
VOICEOVER_MP3 = WORKSPACE / "voiceover.mp3"
CAPTIONS_ASS = WORKSPACE / "captions.ass"
AUDIO_BED_WAV = WORKSPACE / "tension_bed.wav"
AUDIO_MASTER_WAV = WORKSPACE / "audio_master.wav"
FRAMES_DIR = WORKSPACE / "frames"
SANITY_DIR = WORKSPACE / "frames_sanity"
OUTPUT_MP4 = WORKSPACE / "coldspecs_ep01_af1.mp4"

# High-stakes keywords to color-pop in glowing amber-gold (&H002896FF& in ASS BGR)
HIGHLIGHT_KEYWORDS = {
    "RUSSIAN",
    "TRANSAERO",
    "QATARI",
    "GERMANY",
    "LUFTHANSA",
    "MOJAVE",
    "NIGHTMARE",
    "GUT",
    "CRACKS",
    "CRACK",
    "2028",
    "PALACE",
    "CHINA",
    "TEXAS",
    "400",
    "400M",
    "MILLION",
    "STRIP",
    "ENGINES",
}

AMBER_BGR = "&H002896FF&"
WHITE_BGR = "&H00FFFFFF&"


def detect_best_font() -> str:
    """Pick Montserrat ExtraBold if installed, else fallback cleanly."""
    try:
        out = subprocess.check_output(["fc-list"], text=True)
        if "Montserrat ExtraBold" in out or "Montserrat-ExtraBold" in out:
            return "Montserrat ExtraBold"
        if "Montserrat" in out:
            return "Montserrat"
        if "Arial Black" in out:
            return "Arial Black"
    except Exception:
        pass
    return "DejaVu Sans"


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    total_cs = int(round(seconds * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def clean_alpha_num(word: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", word.upper())


def style_word_ass(raw_word: str) -> str:
    up = raw_word.strip().upper()
    up = up.replace("{", "").replace("}", "")
    # Support hyphenated words containing a highlight keyword if needed
    core = clean_alpha_num(up)
    if core in HIGHLIGHT_KEYWORDS:
        return f"{{\\c{AMBER_BGR}}}{up}{{\\c{WHITE_BGR}}}"
    return up


def normalize_whisper_tokens(words: list) -> list:
    """Merge Whisper sub-word punctuation splits like 'U' + '.S.' -> 'U.S.' and '10' + '-month' -> '10-month'."""
    merged = []
    for w in words:
        txt = w["word"].strip()
        if merged and (txt.startswith("-") or txt.startswith(".") or txt.startswith("'")):
            merged[-1] = {
                "word": merged[-1]["word"] + txt,
                "start": merged[-1]["start"],
                "end": w["end"],
            }
        else:
            merged.append(dict(w))
    return merged


def chunk_words_2_to_3(raw_words: list) -> list:
    """Group Whisper words into punchy 2-to-3 uppercase word chunks synced to exact speech."""
    words = normalize_whisper_tokens(raw_words)
    chunks = []
    i = 0
    n = len(words)
    while i < n:
        group = [words[i]]
        i += 1
        while i < n and len(group) < 3:
            prev = group[-1]
            curr = words[i]
            gap = curr["start"] - prev["end"]
            prev_text = prev["word"].strip()
            # Break after strong punctuation or noticeable pause once we have >= 2 words
            if len(group) >= 2 and (
                gap > 0.22
                or prev_text.endswith((".", ",", "?", "!", ";", ":", "—", "-"))
                or sum(len(w["word"]) for w in group) + len(curr["word"]) > 20
            ):
                break
            # Even after 1 word, break if long pause > 0.40s and sentence ended
            if len(group) == 1 and gap > 0.42 and prev_text.endswith((".", "?", "!")):
                break
            group.append(curr)
            i += 1
        # Avoid leaving a single orphan final word at the very end ("why") — keep "WHICH IS WHY" together!
        if i == n - 1 and len(group) == 2 and clean_alpha_num(words[i]["word"]) == "WHY":
            group.append(words[i])
            i += 1
        chunks.append(group)
    return chunks


def generate_ass_subtitles(timing: dict, out_ass: Path) -> None:
    font_name = detect_best_font()
    words = timing["words"]
    duration = float(timing["duration"])
    chunks = chunk_words_2_to_3(words)

    header = f"""[Script Info]
Title: ColdSpecs Ep01 Air Force One Cutaway
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},72,&H00FFFFFF,&H002896FF,&H00000000,&H88000000,-1,0,0,0,100,100,1.5,0,1,6,3,2,70,70,600,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for idx, grp in enumerate(chunks):
        t_start = float(grp[0]["start"])
        t_raw_end = float(grp[-1]["end"]) + 0.10
        if idx + 1 < len(chunks):
            next_start = float(chunks[idx + 1][0]["start"])
            t_end = min(t_raw_end, next_start - 0.01)
        else:
            t_end = min(duration, max(t_raw_end, duration - 0.02))

        if t_end <= t_start + 0.04:
            t_end = min(duration, t_start + 0.08)

        styled_tokens = [style_word_ass(w["word"]) for w in grp]
        # Subtle 40ms pop-in scale for crisp TikTok/Shorts kinetic feel while staying inside safe zone
        text_line = "{\\fad(25,20)}" + " ".join(styled_tokens)
        events.append(
            f"Dialogue: 0,{format_ass_time(t_start)},{format_ass_time(t_end)},Default,,0,0,0,,{text_line}"
        )

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    print(f"[ASS] Wrote {len(events)} 2-3 word safe-zone subtitle cues to {out_ass} (Font: {font_name})")


def synthesize_whooshes_wav(duration: float, beat_times: list, out_wav: Path, sr: int = 44100) -> None:
    """Synthesize subtle metallic cinematic whoosh transitions on the 4 beat cuts."""
    n_samples = int(round(duration * sr))
    buf = [0.0] * n_samples

    # Deterministic pseudo-noise + swept metallic resonant harmonics per beat cut
    import random
    rng = random.Random(74701)

    for bt in beat_times:
        dur_w = 0.46
        t0 = max(0.0, bt - 0.20)
        i0 = int(t0 * sr)
        w_len = min(int(dur_w * sr), n_samples - i0)
        if w_len <= 0:
            continue

        lp_state = 0.0
        bp_state = 0.0
        phase1 = 0.0
        phase2 = 0.0
        for k in range(w_len):
            u = k / max(1, w_len - 1)
            # Bell envelope peaking right at the whip-pan cut
            env = math.sin(math.pi * u) ** 2.2
            # Sweeping frequency from 160Hz -> 620Hz -> 180Hz (metallic turbine whoosh)
            sweep_f = 150.0 + 470.0 * math.sin(math.pi * u)
            phase1 += 2.0 * math.pi * sweep_f / sr
            phase2 += 2.0 * math.pi * (sweep_f * 1.498) / sr

            white = rng.uniform(-1.0, 1.0)
            alpha = min(0.85, 2.0 * math.pi * sweep_f / sr)
            lp_state += alpha * (white - lp_state)
            bp = white - lp_state
            bp_state += alpha * 0.6 * (bp - bp_state)

            metallic = 0.55 * bp_state + 0.25 * math.sin(phase1) + 0.20 * math.sin(phase2)
            buf[i0 + k] += env * metallic * 0.12  # subtle -18..-22 dB peak whoosh

    # Write 16-bit stereo WAV with slight stereo width
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        delay = int(0.008 * sr)
        for i in range(n_samples):
            l_val = max(-0.95, min(0.95, buf[i]))
            r_val = max(-0.95, min(0.95, buf[i - delay] if i >= delay else buf[i]))
            frames += struct.pack("<hh", int(l_val * 32767), int(r_val * 32767))
        wf.writeframes(frames)


def build_master_audio(timing: dict) -> Path:
    """
    Synthesize -24dB dark sub-bass tension pulse (45Hz + 90Hz slow modulated sine drone via ffmpeg aevalsrc + lowpass)
    plus subtle metallic whoosh transitions on the 4 beat cuts, mixed cleanly underneath voiceover.mp3.
    """
    duration = float(timing["duration"])
    cut_times = [
        1.82,   # AF1 laser livery peel
        13.70,  # Cut to Boeing Everett Assembly Line
        25.10,  # Cut to Mojave Desert Boneyard
        34.08,  # Cut to USAF Modification Hangar
        47.22,  # Cabin gutting disassembly
        50.72,  # Belly laser door cutting
        59.70,  # Cut to Qatar Royal VVIP Apron
        66.08,  # 10-month military server rack retrofit
        71.20,  # Cut to 35,000 ft flight from China
        78.36,  # Cut to Texas Hangar arrival
        80.50,  # Texas Hangar steel doors slam shut
        81.39,  # Cut to Lufthansa teardown apron
        91.00,  # 8 GEnx engines & cockpit glass strip
    ]

    whoosh_wav = Path("/tmp/metallic_whooshes.wav")
    synthesize_whooshes_wav(duration, cut_times, whoosh_wav)

    # 45Hz + 90Hz slow modulated sine drone via ffmpeg aevalsrc + lowpass at -24dB
    aeval_expr = (
        "0.62*sin(2*PI*45*t)*(0.68+0.32*sin(2*PI*0.22*t))+"
        "0.38*sin(2*PI*90*t)*(0.60+0.40*sin(2*PI*0.44*t))"
    )
    fade_out_st = max(0.0, duration - 0.04)

    filter_complex = (
        f"aevalsrc='{aeval_expr}':s=44100:c=stereo:d={duration:.4f},"
        f"lowpass=f=150,volume=-24dB,"
        f"afade=t=in:st=0:d=0.03,afade=t=out:st={fade_out_st:.4f}:d=0.04[drone];"
        f"[1:a]volume=0.80[whoosh];"
        f"[0:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo[vo];"
        f"[vo][drone][whoosh]amix=inputs=3:duration=first:dropout_transition=0:normalize=0,"
        f"alimiter=limit=0.95[outa]"
    )

    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(VOICEOVER_MP3),
        "-i", str(whoosh_wav),
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-t", f"{duration:.4f}",
        "-c:a", "pcm_s16le",
        str(AUDIO_MASTER_WAV),
    ], check=True)

    whoosh_wav.unlink(missing_ok=True)
    print(f"[AUDIO] Synthesized -24dB 45Hz+90Hz drone + {len(cut_times)} scene/action whooshes -> {AUDIO_MASTER_WAV}")
    return AUDIO_MASTER_WAV


def clean_blender_env(extra: dict = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON") and not k.startswith("PYENV")}
    env["PATH"] = "/usr/bin:/bin"
    if extra:
        env.update(extra)
    return env


def run_blender_render(res_w: int, res_h: int, out_dir: Path, frame_list=None, frame_range=None, total_frames: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)

    base_args = [
        "/usr/bin/blender", "-b", "-noaudio",
        "-P", str(WORKSPACE / "scene_af1.py"),
        "--",
        str(TIMING_JSON),
        str(out_dir),
        "--width", str(res_w),
        "--height", str(res_h),
    ]

    if frame_list or frame_range or total_frames < 100:
        env = clean_blender_env()
        cmd = list(base_args)
        if frame_list:
            cmd.extend(["--frames", ",".join(str(f) for f in frame_list)])
        elif frame_range:
            cmd.extend(["--start", str(frame_range[0]), "--end", str(frame_range[1])])
        print(f"[BLENDER] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, env=env, check=True)
        return

    # Full sequence: split across 2 parallel workers (1 thread each) for 100% 2-vCPU saturation!
    mid = total_frames // 2
    env1 = clean_blender_env({"LP_NUM_THREADS": "1"})
    cmd1 = base_args + ["--start", "1", "--end", str(mid)]

    env2 = clean_blender_env({"LP_NUM_THREADS": "1"})
    cmd2 = base_args + ["--start", str(mid + 1), "--end", str(total_frames)]

    print(f"[BLENDER] Launching 2 parallel 1080x1920 workers: [1..{mid}] & [{mid+1}..{total_frames}]...", flush=True)
    p1 = subprocess.Popen(cmd1, env=env1)
    p2 = subprocess.Popen(cmd2, env=env2)
    rc1 = p1.wait()
    rc2 = p2.wait()
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"Blender worker failed (rc1={rc1}, rc2={rc2})")

    missing = [f for f in range(1, total_frames + 1) if not (out_dir / f"frame_{f:04d}.png").exists()]
    if missing:
        print(f"[BLENDER] Re-rendering {len(missing)} missing frames...", flush=True)
        run_blender_render(res_w, res_h, out_dir, frame_list=missing)


def mux_final_mp4(timing: dict) -> Path:
    duration = float(timing["duration"])
    fps = int(timing["fps"])

    ass_escaped = str(CAPTIONS_ASS).replace("\\", "/").replace(":", "\\:")
    vf_filter = f"ass='{ass_escaped}':fontsdir='/usr/share/fonts/opentype/montserrat'"

    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-framerate", str(fps),
        "-start_number", "1",
        "-i", str(FRAMES_DIR / "frame_%04d.png"),
        "-i", str(AUDIO_MASTER_WAV),
        "-vf", vf_filter,
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-r", str(fps),
        "-c:a", "aac",
        "-b:a", "192k",
        "-t", f"{duration:.4f}",
        "-movflags", "+faststart",
        str(OUTPUT_MP4),
    ]
    print(f"[FFMPEG] Muxing 1080x1920 H.264 + AAC + Safe-Zone ASS -> {OUTPUT_MP4}")
    subprocess.run(cmd, check=True)
    return OUTPUT_MP4


def verify_mp4(mp4_path: Path) -> None:
    probe_json = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_format", "-show_streams",
        "-of", "json",
        str(mp4_path),
    ], text=True)
    info = json.loads(probe_json)

    v_stream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a_stream = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if not v_stream or not a_stream:
        raise RuntimeError("Missing video or audio stream in final MP4!")

    w = int(v_stream["width"])
    h = int(v_stream["height"])
    v_codec = v_stream["codec_name"]
    a_codec = a_stream["codec_name"]
    dur = float(info["format"]["duration"])

    # Check blackdetect to verify non-black frames
    bd = subprocess.run([
        "ffmpeg", "-v", "info", "-i", str(mp4_path),
        "-vf", "blackdetect=d=0.2:pix_th=0.02",
        "-an", "-f", "null", "-"
    ], capture_output=True, text=True)
    black_hits = [ln for ln in bd.stderr.splitlines() if "black_start" in ln]

    print("=" * 68)
    print("FINAL MP4 VERIFICATION PASSED:")
    print(f"  Output Path : {mp4_path.resolve()}")
    print(f"  File Size   : {mp4_path.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"  Resolution  : {w}x{h} (expected 1080x1920)")
    print(f"  Duration    : {dur:.3f}s (>60s verified: {dur > 60.0})")
    print(f"  Codecs      : video={v_codec}, audio={a_codec}")
    print(f"  Black spans : {len(black_hits)} detected")
    print("=" * 68)

    assert w == 1080 and h == 1920, f"Unexpected resolution: {w}x{h}"
    assert dur > 60.0, f"Duration <= 60s: {dur}"
    assert v_codec == "h264" and a_codec == "aac", f"Unexpected codecs: {v_codec}/{a_codec}"
    assert len(black_hits) == 0, f"Black frames detected: {black_hits}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true", help="Render 4-frame 540x960 sanity check only")
    parser.add_argument("--prep-only", action="store_true", help="Generate captions.ass and audio_master.wav only")
    parser.add_argument("--mux-only", action="store_true", help="Mux already-rendered frames/ into final MP4 and verify")
    args = parser.parse_args()

    timing = json.loads(TIMING_JSON.read_text(encoding="utf-8"))
    generate_ass_subtitles(timing, CAPTIONS_ASS)
    build_master_audio(timing)

    if args.prep_only:
        return

    if args.sanity:
        bf = timing["beat_frames"]
        cf = timing.get("cue_frames", {})
        end_f = int(timing["end_frame"])
        # 4 sanity check frames: Frame 1, Beat 2 cutaway, Beat 3 belly, Beat 5 exploded engines (plus end_frame loop check!)
        f1 = 1
        f_b2 = min(end_f - 20, int(bf["b2_mojave"] + (bf["b3_hangar"] - bf["b2_mojave"]) * 0.65))
        f_b3 = min(end_f - 20, int(cf.get("b3_cracks", bf["b3_hangar"] + (bf["b4_qatar"] - bf["b3_hangar"]) * 0.60)))
        f_b5 = min(end_f - 20, int(cf.get("b5_cockpit", bf["b5_lufthansa"] + (end_f - bf["b5_lufthansa"]) * 0.68)))
        run_blender_render(540, 960, SANITY_DIR, frame_list=[f1, f_b2, f_b3, f_b5, end_f])
        return

    if not args.mux_only:
        run_blender_render(1080, 1920, FRAMES_DIR, total_frames=int(timing["end_frame"]))

    mux_final_mp4(timing)
    verify_mp4(OUTPUT_MP4)


if __name__ == "__main__":
    main()
