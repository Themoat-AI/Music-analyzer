"""Everything that touches ffmpeg."""
import json
import subprocess

import numpy as np

SR = 22050
MAX_SECONDS = 180


class MediaError(ValueError):
    """The file cannot be analysed; the message is safe to show the player."""


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", path],
        capture_output=True, text=True)
    if out.returncode:
        raise MediaError("I couldn't open that file. Try an MP4, MOV or WebM video.")
    kinds = {s.get("codec_type") for s in json.loads(out.stdout).get("streams", [])}
    if "audio" not in kinds:
        raise MediaError("That video has no sound, so there is no playing to analyse. "
                         "Check that the microphone was on.")
    return {"video": "video" in kinds}


def load_audio(path):
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-t", str(MAX_SECONDS), "-vn", "-ac", "1",
         "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    y = np.frombuffer(out.stdout, dtype=np.float32).copy()
    if out.returncode or len(y) < SR * 3:
        raise MediaError("I need at least 3 seconds of playing. 20 seconds or more works best.")
    return y
