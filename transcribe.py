"""V4: Silero + Whisper/GigaAM; words and timestamps without diarization."""

from __future__ import annotations

import argparse
import ctypes
import datetime
import json
import os
import re
import subprocess
import sys
import time
import wave
from pathlib import Path

from project_config import configure_runtime, load_config

sys.dont_write_bytecode = True

BASE = Path(__file__).resolve().parent
RATE = 16000


def save_json(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def inside_project(path):
    path = Path(path).resolve()
    if not path.is_relative_to(BASE):
        raise ValueError("All output directories must be inside v4")
    return path


def configure_environment(run_dir):
    for name, folder in {
        "TEMP": "tmp",
        "TMP": "tmp",
        "HF_HOME": "hf_cache",
        "TORCH_HOME": "torch_cache",
        "XDG_CACHE_HOME": "cache",
        "NUMBA_CACHE_DIR": "numba_cache",
    }.items():
        target = run_dir / folder
        target.mkdir(exist_ok=True)
        os.environ[name] = str(target)
    os.environ.update(
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_XET="1",
        OMP_NUM_THREADS="8",
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def short_path(path):
    """Some native Windows audio libraries cannot open Cyrillic filenames."""
    path = Path(path).resolve()
    if os.name != "nt":
        return str(path)
    buffer = ctypes.create_unicode_buffer(32768)
    if not ctypes.windll.kernel32.GetShortPathNameW(
        str(path), buffer, len(buffer)
    ):
        raise OSError(f"Cannot obtain Windows short path: {path}")
    return buffer.value


def read_audio(path):
    import numpy as np

    with wave.open(str(path), "rb") as wav:
        assert wav.getframerate() == RATE and wav.getnchannels() == 1
        return (
            np.frombuffer(
                wav.readframes(wav.getnframes()), dtype=np.int16
            ).astype(np.float32)
            / 32768
        )


def detect_speech(audio):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        audio,
        VadOptions(
            max_speech_duration_s=21,
            min_speech_duration_ms=80,
            min_silence_duration_ms=300,
            speech_pad_ms=200,
        ),
    )
    # GigaAM uses these cuts. Whisper ignores them.
    chunks = []
    for span in spans:
        if chunks and span["end"] - chunks[-1]["start"] <= 22 * RATE:
            chunks[-1]["end"] = span["end"]
        else:
            chunks.append(dict(span))
    return chunks


def whisper_options(language):
    return {
        "language": language,
        "beam_size": 5,
        "temperature": 0.0,
        "word_timestamps": True,
        "vad_filter": False,
        "condition_on_previous_text": True,
    }


def recognize_whisper(config, audio, chunks, language, run_dir):
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(config["whisper_model"]),
        device="cpu",
        compute_type="int8",
        cpu_threads=8,
        local_files_only=True,
    )
    options = whisper_options(language)
    save_json(
        run_dir / "asr_options.json",
        {
            **options,
            "input": "entire_normalized_audio",
            "external_clipping": False,
            "audio_context_seconds": 30,
            "text_context": ("recent previous tokens retained "
                             "internally by faster-whisper"),
        },
    )
    # A single call retains text history across internal windows.
    segments, _info = model.transcribe(audio, **options)
    words, raw_segments = [], []
    with (run_dir / "asr_progress.jsonl").open(
        "w", encoding="utf-8"
    ) as progress:
        for segment in segments:
            row = {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
            }
            raw_segments.append(row)
            progress.write(json.dumps(row, ensure_ascii=False) + "\n")
            progress.flush()
            for word in segment.words or []:
                words.append(
                    {
                        "start": word.start,
                        "end": word.end,
                        "text": word.word.strip(),
                        "probability": word.probability,
                    }
                )
            print(
                f"  Whisper: {segment.end:.1f}s / {len(audio) / RATE:.1f}s",
                flush=True,
            )
    save_json(run_dir / "asr_segments.json", raw_segments)
    return words


def recognize_gigaam(config, audio, chunks, language, run_dir):
    if language != "ru":
        raise ValueError(
            "This GigaAM v3 checkpoint is for Russian; use --language ru"
        )
    import gigaam
    import torch

    save_json(
        run_dir / "asr_options.json",
        {
            "input": "speech_pause_chunks",
            "max_chunk_seconds": 22,
            "word_timestamps": True,
            "previous_text": False,
            "reason": ("The installed GigaAM API has no "
                       "previous-text prompt option"),
        },
    )
    save_json(
        run_dir / "asr_chunks.json",
        [
            {"id": i, "start": c["start"] / RATE, "end": c["end"] / RATE}
            for i, c in enumerate(chunks)
        ],
    )
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    # Require existing assets to avoid downloads or changes to old files.
    folder = config["gigaam_models"]
    for name in ("v3_e2e_rnnt.ckpt", "v3_e2e_rnnt_tokenizer.model"):
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    model = gigaam.load_model(
        "v3_e2e_rnnt",
        device="cpu",
        fp16_encoder=False,
        download_root=short_path(folder),
    )
    words, raw_segments = [], []
    chunk_dir = run_dir / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    with (
        torch.inference_mode(),
        (run_dir / "asr_progress.jsonl").open(
            "w", encoding="utf-8"
        ) as progress,
    ):
        for index, chunk in enumerate(chunks):
            samples = audio[slice(chunk["start"], chunk["end"])]
            with wave.open(str(chunk_dir / f"{index:04d}.wav"), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(RATE)
                wav.writeframes((samples * 32768).astype("int16").tobytes())
            tensor = torch.from_numpy(samples.copy()).unsqueeze(0)
            length = torch.tensor([len(samples)])
            encoded, encoded_len = model.forward(tensor, length)
            text, timed_words = model._decode(
                encoded, encoded_len, length, True
            )[0]
            offset = chunk["start"] / RATE
            raw_segments.append(
                {"start": offset, "end": chunk["end"] / RATE, "text": text}
            )
            for word in timed_words or []:
                words.append(
                    {
                        "start": offset + word.start,
                        "end": offset + word.end,
                        "text": word.text,
                    }
                )
            progress.write(
                json.dumps(raw_segments[-1], ensure_ascii=False) + "\n"
            )
            progress.flush()
            print(f"  GigaAM: {index + 1}/{len(chunks)} chunks", flush=True)
    save_json(run_dir / "asr_segments.json", raw_segments)
    return words


def join_words(words):
    text = " ".join(w["text"].strip() for w in words if w["text"].strip())
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    # Whisper can return a suffix as a separate token: 'всё', '-таки'.
    return re.sub(r"(?<=\w)\s+([-‑])(?=[^\W\d_])", r"\1", text)


def timestamp(seconds):
    milliseconds = round(max(0, seconds) * 1000)
    sec, ms = divmod(milliseconds, 1000)
    minutes, sec = divmod(sec, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{sec:02}.{ms:03}"


def normalize_words(words, duration):
    output = []
    for raw in words:
        if not raw["text"].strip():
            continue
        word = dict(raw)
        word["start"] = min(duration, max(0, float(word["start"])))
        word["end"] = min(duration, max(word["start"], float(word["end"])))
        output.append(word)
    return output


def write_results(run_dir, words, manifest):
    text = join_words(words)
    segments_path = run_dir / "asr_segments.json"
    segments = (
        json.loads(segments_path.read_text(encoding="utf-8"))
        if segments_path.exists()
        else []
    )
    blocks = "\n".join(
        f"[{timestamp(s['start'])} – {timestamp(s['end'])}]\t"
        f"{s['text'].strip()}"
        for s in segments
        if s["text"].strip()
    )
    if blocks:
        timed = blocks + "\n"
    elif words:
        start = timestamp(words[0]["start"])
        end = timestamp(max(w["end"] for w in words))
        timed = f"[{start} – {end}]\t{text}\n"
    else:
        timed = "Речь не обнаружена.\n"
    (run_dir / "transcript.txt").write_text(timed, encoding="utf-8-sig")
    (run_dir / "text.txt").write_text(text + "\n", encoding="utf-8-sig")
    (run_dir / "segments.txt").write_text(
        "\n\n".join(
            f"[{timestamp(s['start'])} – {timestamp(s['end'])}]\n"
            f"{s['text'].strip()}"
            for s in segments
        )
        + "\n",
        encoding="utf-8-sig",
    )
    save_json(
        run_dir / "transcript.json",
        {
            "metadata": manifest,
            "words": words,
            "segments": segments,
            "text": text,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Any audio/video file supported by FFmpeg"
    )
    parser.add_argument(
        "--backend", choices=("whisper", "gigaam"), default="whisper"
    )
    parser.add_argument("--language", default="ru")
    parser.add_argument(
        "--limit-seconds", type=float, default=0, help="0 = entire input"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="New or resumable directory inside this project",
    )
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    if not source.is_file() or args.limit_seconds < 0:
        parser.error(
            "Input must be a file and limit-seconds must be nonnegative"
        )
    name = (
        datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + "_"
        + args.backend
    )
    run_dir = inside_project(args.run_dir or BASE / "runs" / name)
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_environment(run_dir)
    packages = configure_runtime()
    if packages:
        sys.path.insert(0, packages)
    config_data = load_config()
    config = {k: (BASE / v).resolve() for k, v in config_data.items()}
    for key in (
        "whisper_model" if args.backend == "whisper" else "gigaam_models",
    ):
        if not config[key].exists():
            raise FileNotFoundError(
                f"Missing configured asset: {key}: {config[key]}"
            )
    signature = {
        "pipeline_version": 4,
        "whisper_previous_text": args.backend == "whisper",
        "input": str(source),
        "input_size": source.stat().st_size,
        "input_mtime_ns": source.stat().st_mtime_ns,
        "backend": args.backend,
        "language": args.language,
        "limit_seconds": args.limit_seconds,
    }
    old_manifest = run_dir / "input.json"
    if (
        old_manifest.exists()
        and json.loads(old_manifest.read_text(encoding="utf-8")) != signature
    ):
        raise ValueError(
            "Run directory belongs to a different input or configuration"
        )
    save_json(old_manifest, signature)
    print(f"Output directory: {run_dir}", flush=True)
    started = time.perf_counter()
    times = {}
    audio_path = run_dir / "audio_16k.wav"
    print("1/4 Decode to 16kHz mono PCM", flush=True)
    if not audio_path.exists():
        import imageio_ffmpeg

        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(source),
        ]
        if args.limit_seconds:
            command += ["-t", str(args.limit_seconds)]
        command += [
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ]
        save_json(run_dir / "decode_command.json", command)
        with (run_dir / "decode.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, stderr=log, check=True)
    audio = read_audio(audio_path)
    times["decode_seconds"] = time.perf_counter() - started
    duration = len(audio) / RATE
    tick = time.perf_counter()
    print("2/4 Silero VAD", flush=True)
    chunks = detect_speech(audio) if len(audio) else []
    save_json(
        run_dir / "vad.json",
        [{"start": c["start"] / RATE, "end": c["end"] / RATE} for c in chunks],
    )
    times["vad_seconds"] = time.perf_counter() - tick
    tick = time.perf_counter()
    print(f"3/4 Speech recognition: {args.backend}", flush=True)
    raw_words_path = run_dir / "asr_words.json"
    if raw_words_path.exists():
        words = json.loads(raw_words_path.read_text(encoding="utf-8"))
    elif chunks:
        recognize = (
            recognize_whisper
            if args.backend == "whisper"
            else recognize_gigaam
        )
        words = recognize(config, audio, chunks, args.language, run_dir)
        save_json(raw_words_path, words)
    else:
        words = []
    times["asr_seconds"] = time.perf_counter() - tick
    print("4/4 Save text and word timestamps", flush=True)
    normalized = normalize_words(words, duration)
    manifest = {
        **signature,
        "duration_seconds": duration,
        "timings": times,
        "total_seconds": time.perf_counter() - started,
        "whisper_previous_text": args.backend == "whisper",
        "asr_input": "whole_file_internal_30s_windows"
        if args.backend == "whisper"
        else "speech_pause_chunks_up_to_22s",
        "output_grouping": "original_asr_segments",
        "notes": ("Whisper uses the whole audio with previous text. "
                  "GigaAM uses speech/pause chunks up to 22s."),
    }
    write_results(run_dir, normalized, manifest)
    save_json(run_dir / "run_info.json", manifest)
    print(f"DONE: {len(normalized)} words", flush=True)
    print(f"Transcript: {run_dir / 'transcript.txt'}", flush=True)


if __name__ == "__main__":
    main()
