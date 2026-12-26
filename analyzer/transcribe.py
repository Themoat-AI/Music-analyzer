"""Audio to notes with Spotify's Basic Pitch network (Apache-2.0), run on onnxruntime.

The decoding follows basic_pitch.note_creation, without its TensorFlow dependency.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import argrelmax

SR, HOP, FPS = 22050, 256, 86
WINDOW = SR * 2 - HOP
OVERLAP = 30  # frames
MODEL = Path(__file__).parent / "models" / "basic_pitch.onnx"


@dataclass
class Note:
    start: float
    end: float
    midi: int
    strength: float


@lru_cache(1)
def _session():
    import onnxruntime as ort
    return ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])


def _activations(y):
    lead = OVERLAP * HOP // 2
    step = WINDOW - OVERLAP * HOP
    padded = np.concatenate([np.zeros(lead, np.float32), y])
    starts = range(0, len(padded), step)
    batch = np.zeros((len(starts), WINDOW, 1), np.float32)
    for row, s in zip(batch, starts):
        chunk = padded[s:s + WINDOW]
        row[:len(chunk), 0] = chunk
    names = ["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"]  # notes, onsets
    parts = [_session().run(names, {"serving_default_input_2:0": batch[i:i + 16]})
             for i in range(0, len(batch), 16)]
    n = int(len(y) * FPS / SR)
    half = OVERLAP // 2
    return [np.concatenate([p[k] for p in parts])[:, half:-half].reshape(-1, 88)[:n]
            for k in (0, 1)]


def _frame_times(n):
    frames = np.arange(n)
    per_window = 2 * FPS
    offset = HOP / SR * (per_window - WINDOW / HOP) + 0.0018
    return frames * HOP / SR - offset * (frames // per_window)


def transcribe(y, fmin, fmax, onset_thresh=0.5, frame_thresh=0.3, min_len=8, tol=11):
    frames, onsets = _activations(y)
    n = len(frames)
    if n < 10:
        return []
    midi = np.arange(88) + 21
    hz = 440 * 2 ** ((midi - 69) / 12)
    outside = (hz < fmin * 0.97) | (hz > fmax * 1.03)
    frames[:, outside] = onsets[:, outside] = 0

    # Repeated notes show up as jumps in the note activation as well as onsets.
    jumps = np.minimum(np.diff(frames, axis=0, prepend=0),
                       frames - np.vstack([np.zeros((2, 88)), frames[:-2]]))
    jumps[jumps < 0] = 0
    jumps[:2] = 0
    if jumps.max() > 0:
        onsets = np.maximum(onsets, jumps * onsets.max() / jumps.max())

    times, energy, notes = _frame_times(n), frames.copy(), []
    peak_t, peak_f = argrelmax(onsets, axis=0)
    keep = onsets[peak_t, peak_f] >= onset_thresh
    for t, f in sorted(zip(peak_t[keep], peak_f[keep]), reverse=True):
        end, quiet = t + 1, 0
        while end < n - 1 and quiet < tol:
            quiet = quiet + 1 if energy[end, f] < frame_thresh else 0
            end += 1
        end -= quiet
        if end - t <= min_len:
            continue
        energy[t:end, max(0, f - 1):f + 2] = 0
        notes.append(Note(float(times[t]), float(times[end]), int(midi[f]),
                          float(frames[t:end, f].mean())))
    return sorted(notes, key=lambda x: (x.start, x.midi))
