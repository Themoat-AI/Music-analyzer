"""Optional: check the notes played against a MIDI file of the piece."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Comparison:
    accuracy: float  # % of written notes heard
    missed: list  # (time in the performance, midi)
    extra: list


def _group(pairs, gap=0.05):
    groups = []
    for t, m in sorted(pairs):
        if groups and t - groups[-1][0] <= gap:
            groups[-1][1].add(m)
        else:
            groups.append((t, {m}))
    return groups


def read_midi(path):
    import mido
    now, pairs = 0.0, []
    for msg in mido.MidiFile(path):
        now += msg.time
        if msg.type == "note_on" and msg.velocity and msg.channel != 9:
            pairs.append((now, msg.note))
    return _group(pairs)


def compare(notes, midi_path):
    written, played = read_midi(midi_path), _group([(n.start, n.midi) for n in notes])
    if not written or not played:
        return None
    n, m = len(written), len(played)
    # Edit distance; ends of the written piece are free so an excerpt still lines up.
    cost = np.zeros((n + 1, m + 1))
    cost[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        w = written[i - 1][1]
        for j in range(1, m + 1):
            p = played[j - 1][1]
            swap = 1.6 * len(w ^ p) / len(w | p)
            cost[i, j] = min(cost[i - 1, j - 1] + swap, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    i, j = int(cost[:, m].argmin()), m
    missed, extra, total = [], [], 0
    while i > 0 and j > 0:
        w, (t, p) = written[i - 1][1], played[j - 1]
        if np.isclose(cost[i, j], cost[i - 1, j - 1] + 1.6 * len(w ^ p) / len(w | p)):
            missed += [(t, x) for x in w - p]
            extra += [(t, x) for x in p - w]
            total += len(w)
            i, j = i - 1, j - 1
        elif np.isclose(cost[i, j], cost[i - 1, j] + 1):
            missed += [(t, x) for x in w]
            total += len(w)
            i -= 1
        else:
            extra += [(t, x) for x in p]
            j -= 1
    extra += [(t, x) for t, p in played[:j] for x in p]
    if not total:
        return None
    return Comparison(100 * (1 - len(missed) / total), sorted(missed), sorted(extra))
