"""What "good" means for each instrument.

Thresholds are practice heuristics, not clinical or exam standards. Each pair is
(value that scores 100, value that scores 0).
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Instrument:
    name: str
    family: str  # keys | plucked | bowed | wind | voice | drums
    fmin: float = 60.0
    fmax: float = 1500.0
    pitched: bool = True
    intonation: bool = False  # does the player control tuning note by note?
    sustained: bool = False  # does the player shape the note after it starts?
    timing_ms: tuple = (12, 75)
    wrist_deg: tuple = (20, 60)
    labels: tuple = field(default=())  # AudioSet label fragments


_ALL = [
    Instrument("Piano / keyboard", "keys", 27, 4200, wrist_deg=(15, 45),
               labels=("piano", "keyboard (musical)", "organ", "harpsichord", "synthesizer")),
    Instrument("Guitar", "plucked", 75, 1300, wrist_deg=(25, 65),
               labels=("acoustic guitar", "electric guitar", "guitar", "strum", "banjo", "mandolin")),
    Instrument("Bass guitar", "plucked", 38, 500, wrist_deg=(25, 65), labels=("bass guitar",)),
    Instrument("Ukulele", "plucked", 190, 1200, wrist_deg=(25, 65), labels=("ukulele",)),
    Instrument("Violin / viola", "bowed", 125, 3000, intonation=True, sustained=True,
               timing_ms=(20, 100), wrist_deg=(25, 65), labels=("violin, fiddle", "bowed string")),
    Instrument("Cello / double bass", "bowed", 38, 1000, intonation=True, sustained=True,
               timing_ms=(20, 100), wrist_deg=(25, 65), labels=("cello", "double bass")),
    Instrument("Flute", "wind", 240, 2500, intonation=True, sustained=True,
               timing_ms=(18, 90), labels=("flute",)),
    Instrument("Clarinet", "wind", 140, 2000, intonation=True, sustained=True,
               timing_ms=(18, 90), labels=("clarinet",)),
    Instrument("Saxophone", "wind", 100, 1500, intonation=True, sustained=True,
               timing_ms=(18, 90), labels=("saxophone",)),
    Instrument("Trumpet", "wind", 150, 1500, intonation=True, sustained=True,
               timing_ms=(18, 90), labels=("trumpet",)),
    Instrument("Trombone / low brass", "wind", 50, 700, intonation=True, sustained=True,
               timing_ms=(18, 90), labels=("trombone", "french horn", "brass")),
    Instrument("Voice", "voice", 75, 1100, intonation=True, sustained=True,
               timing_ms=(25, 120), labels=("singing", "choir", "vocal")),
    Instrument("Drums / percussion", "drums", pitched=False, timing_ms=(8, 55),
               wrist_deg=(25, 65), labels=("drum", "cymbal", "hi-hat", "percussion")),
]
INSTRUMENTS = {i.name: i for i in _ALL}


def from_audioset(label: str):
    """Map an AudioSet label such as 'Violin, fiddle' to an Instrument, or None."""
    text = label.lower()
    hits = [(len(frag), inst) for inst in _ALL for frag in inst.labels if frag in text]
    return max(hits, key=lambda h: h[0])[1] if hits else None
