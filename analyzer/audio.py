"""Listening: rhythm, tuning, dynamics and tone, measured from the sound."""
from dataclasses import dataclass, field

import librosa
import numpy as np

from .media import SR

NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def note_name(midi):
    return f"{NAMES[int(midi) % 12]}{int(midi) // 12 - 1}"


# ---------- recording quality ----------

def recording_quality(y):
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    db = 20 * np.log10(rms + 1e-7)
    return {
        "clipped_pct": float(np.mean(np.abs(y) > 0.985) * 100),
        "loud_db": float(np.percentile(db, 95)),
        "noise_gap_db": float(np.percentile(db, 95) - np.percentile(db, 5)),
    }


# ---------- onsets ----------

def onset_times(y, notes, pitched):
    """One time per musical event: a chord counts once."""
    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=128)
    detected = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=128, units="time")
    if not pitched:
        return detected
    events = []
    for n in notes:
        if not events or n.start - events[-1] > 0.05:
            events.append(n.start)
    # The network's frames are 12 ms apart; snap to the finer attack when one is close.
    snapped = []
    for t in events:
        if len(detected):
            near = detected[np.argmin(np.abs(detected - t))]
            t = near if abs(near - t) < 0.05 else t
        if not snapped or t - snapped[-1] > 0.03:
            snapped.append(float(t))
    return np.array(snapped)


# ---------- rhythm ----------

@dataclass
class Timing:
    bpm: float
    times: np.ndarray
    error_ms: np.ndarray  # + is late, - is early
    local_bpm: np.ndarray
    drift_pct: float
    pauses: list


def _count_positions(times, bpm, div):
    """Place each onset on a 1/div-beat grid while following gradual tempo change."""
    period, pos, errs, breaks = 60 / bpm, [0.0], [], []
    for gap in np.diff(times):
        beats = gap / period
        step = max(1, round(beats * div)) / div
        pos.append(pos[-1] + step)
        if beats > 4.5:
            breaks.append(len(pos) - 1)
            errs.append(np.nan)
            continue
        errs.append((beats - step) * div)  # in grid steps, uniform noise has rms 0.29
        if abs(beats - step) < 0.2 * step:
            period += 0.12 * (gap / step - period)
    return np.array(pos), np.array(errs), breaks


def analyse_timing(y, times, target_bpm=None):
    """Returns Timing, or None when no steady pulse can be found."""
    if len(times) < 10:
        return None
    if target_bpm:
        candidates = [float(target_bpm)]
    else:
        guess = float(np.atleast_1d(librosa.feature.tempo(y=y, sr=SR))[0])
        gap = 60 / float(np.median(np.diff(times)))
        raw = [guess * k for k in (0.5, 1, 2)] + [gap * k for k in (0.25, 1 / 3, 0.5, 1, 2)]
        candidates = [b for b in raw if 50 <= b <= 170] or [guess]
    best = None
    for bpm in candidates:
        for div in (1, 2, 3, 4):
            pos, errs, breaks = _count_positions(times, bpm, div)
            if np.all(np.isnan(errs)):
                continue
            score = np.sqrt(np.nanmean(errs ** 2)) / 0.289
            score += 0.03 * div + 0.12 * abs(np.log2(bpm / 100))
            if best is None or score < best[0]:
                best = (score, np.sqrt(np.nanmean(errs ** 2)) / 0.289, pos, breaks)
    if best is None or best[1] > 0.75:
        return None
    _, _, pos, breaks = best

    # Compare every onset with a locally straight line through its neighbours, so
    # expressive tempo change is not mistaken for unevenness.
    error, period = np.zeros(len(times)), np.full(len(times), np.nan)
    edges = [0, *breaks, len(times)]
    for a, b in zip(edges, edges[1:]):
        for i in range(a, b):
            w = np.exp(-0.5 * ((pos[a:b] - pos[i]) / 3.0) ** 2)
            if (w > 0.1).sum() < 4:
                continue
            slope, icept = np.polyfit(pos[a:b] - pos[i], times[a:b], 1, w=np.sqrt(w))
            if slope > 0:
                error[i], period[i] = (times[i] - icept) * 1000, slope
    ok = ~np.isnan(period)
    if ok.sum() < 8:
        return None
    local = 60 / period[ok]
    third = max(3, len(local) // 3)
    start, end = np.median(local[:third]), np.median(local[-third:])
    return Timing(
        bpm=float(np.median(local)), times=times[ok], error_ms=error[ok], local_bpm=local,
        drift_pct=float((end - start) / start * 100),
        pauses=[(float(times[i - 1]), float(times[i])) for i in breaks])


def worst_moments(times, badness, k=3, width=2.0):
    """The k most problematic, non-overlapping moments as timestamps."""
    times, badness = np.asarray(times), np.asarray(badness)
    if not len(times):
        return []
    level = np.array([badness[np.abs(times - t) <= width / 2].mean() for t in times])
    picked = []
    for i in np.argsort(-level):
        near = np.abs(times - times[i]) <= width / 2
        worst = float(times[near][badness[near].argmax()])  # point at the note, not the window
        if all(abs(worst - p) > width * 1.5 for p in picked):
            picked.append(worst)
        if len(picked) == k:
            break
    return sorted(picked)


# ---------- tuning ----------

@dataclass
class HeldNote:
    start: float
    end: float
    midi: int
    cents: float  # from the player's own overall tuning
    wobble: float
    vibrato_hz: float


@dataclass
class Tuning:
    offset_cents: float  # the whole performance against A=440
    notes: list
    by_name: dict = field(default_factory=dict)


def analyse_tuning(y, notes, inst):
    hop = 256
    # The note model already says roughly which pitch sounds when, so plain YIN is enough
    # to measure it finely; octave slips are folded away below.
    f0 = librosa.yin(y, fmin=max(30, inst.fmin * 0.9), fmax=min(inst.fmax * 1.1, 5000), sr=SR,
                     frame_length=4096 if inst.fmin < 80 else 2048, hop_length=hop)
    midi = librosa.hz_to_midi(f0)
    raw = []
    for n in notes:
        a, b = int(n.start * SR / hop), int(n.end * SR / hop)
        trim = max(2, int((b - a) * 0.2))  # ignore the attack and release
        away = (midi[a + trim:b - trim] - n.midi + 6) % 12 - 6
        seg = n.midi + away[np.abs(away) < 0.8]
        # Two melodies at once confuse a single-pitch tracker: keep agreeing notes only.
        if len(seg) < 6 or len(seg) < 0.6 * len(away):
            continue
        raw.append((n, float(np.median(seg)), seg))
    if len(raw) < 5:
        return None
    turns = np.exp(2j * np.pi * np.array([c for _, c, _ in raw]))
    offset = float(np.angle(turns.mean()) / (2 * np.pi))
    # A few badly tuned notes drag the mean, so settle on the median note.
    offset += float(np.median([(c - offset + 0.5) % 1 - 0.5 for _, c, _ in raw]))
    held = []
    for n, centre, seg in raw:
        target = round(centre - offset)
        cents = (centre - offset - target) * 100
        x = np.arange(len(seg))
        curve = (seg - np.polyval(np.polyfit(x, seg, 1), x)) * 100
        rate = 0.0
        if len(seg) * hop / SR > 0.4 and curve.std() > 5:
            spec = np.abs(np.fft.rfft(curve * np.hanning(len(curve)), 512))
            freq = np.fft.rfftfreq(512, hop / SR)
            peak = freq[spec.argmax()]
            if 3.5 <= peak <= 9 and spec.max() > 5 * np.median(spec):
                rate = float(peak)
        held.append(HeldNote(n.start, n.end, target, float(cents), float(curve.std()), rate))
    by_name = {}
    for h in held:
        by_name.setdefault(NAMES[h.midi % 12], []).append(h.cents)
    by_name = {k: (float(np.median(v)), len(v)) for k, v in by_name.items() if len(v) >= 2}
    return Tuning(offset * 100, held, by_name)


# ---------- loudness and tone ----------

def note_loudness(y, times):
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6)
    ends = np.append(times[1:], times[-1] + 0.3)
    out = []
    for t, e in zip(times, ends):
        a = int(t * SR / 256)
        b = max(a + 2, int(min(e, t + 0.2) * SR / 256))
        out.append(db[min(a, len(db) - 1):b].max())
    return np.array(out)


def loudness_bumps(db):
    """Difference between each note and its neighbours, in dB."""
    half = 3
    return np.array([db[i] - np.median(db[max(0, i - half):i + half + 1]) for i in range(len(db))])


def tone_steadiness(y, notes):
    """How much each long note's volume wavers, after removing its overall swell or fade."""
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=256)[0]
    db = 20 * np.log10(rms + 1e-6)
    out = []
    for n in notes:
        if n.end - n.start < 0.6:
            continue
        a, b = int(n.start * SR / 256), int(n.end * SR / 256)
        trim = int((b - a) * 0.2)
        seg = db[a + trim:b - trim]
        x = np.arange(len(seg))
        out.append((n.start, float((seg - np.polyval(np.polyfit(x, seg, 2), x)).std())))
    return out


def find_key(notes):
    hist = np.zeros(12)
    for n in notes:
        hist[n.midi % 12] += n.end - n.start
    if np.count_nonzero(hist) < 5:
        return None
    fits = [(np.corrcoef(hist, np.roll(profile, k))[0, 1], f"{NAMES[k]} {mode}")
            for k in range(12) for profile, mode in ((_MAJOR, "major"), (_MINOR, "minor"))]
    return max(fits)[1]
