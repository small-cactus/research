from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class MidiTokenizerConfig:
    time_step: float = 0.01
    max_time_shift: float = 1.0
    velocity_bins: int = 32
    vocab_size: int = 4096


@dataclass(frozen=True)
class MidiVocab:
    note_on_base: int
    note_off_base: int
    velocity_base: int
    time_shift_base: int
    max_time_shift_steps: int
    eos_token: int
    vocab_size: int


def build_vocab(cfg: MidiTokenizerConfig) -> MidiVocab:
    max_time_shift_steps = max(1, int(math.ceil(cfg.max_time_shift / cfg.time_step)))
    note_on_base = 0
    note_off_base = note_on_base + 128
    velocity_base = note_off_base + 128
    time_shift_base = velocity_base + cfg.velocity_bins
    eos_token = time_shift_base + max_time_shift_steps
    required = eos_token + 1
    if required > cfg.vocab_size:
        raise ValueError(
            f"vocab_size={cfg.vocab_size} is too small for MIDI tokenization; need at least {required}."
        )
    return MidiVocab(
        note_on_base=note_on_base,
        note_off_base=note_off_base,
        velocity_base=velocity_base,
        time_shift_base=time_shift_base,
        max_time_shift_steps=max_time_shift_steps,
        eos_token=eos_token,
        vocab_size=cfg.vocab_size,
    )


def _velocity_bin(velocity: int, bins: int) -> int:
    if bins <= 1:
        return 0
    scaled = int(round((max(1, min(velocity, 127)) - 1) / 126 * (bins - 1)))
    return max(0, min(scaled, bins - 1))


def tokenize_midi_file(midi_path: str, cfg: MidiTokenizerConfig) -> list[int]:
    try:
        import pretty_midi
    except ImportError as exc:
        raise ImportError("pretty_midi is required for MIDI tokenization.") from exc

    midi = pretty_midi.PrettyMIDI(midi_path)
    vocab = build_vocab(cfg)

    events: list[tuple[float, int, int, int]] = []
    for instrument in midi.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            velocity_bin = _velocity_bin(note.velocity, cfg.velocity_bins)
            events.append((float(note.start), 0, int(note.pitch), velocity_bin))
            events.append((float(note.end), 1, int(note.pitch), velocity_bin))

    events.sort(key=lambda item: (item[0], item[1], item[2]))
    tokens: list[int] = []
    current_time = 0.0
    current_velocity_bin: int | None = None

    for event_time, event_type, pitch, velocity_bin in events:
        delta = max(0.0, event_time - current_time)
        remaining_steps = int(round(delta / cfg.time_step))
        while remaining_steps > 0:
            step = min(remaining_steps, vocab.max_time_shift_steps)
            tokens.append(vocab.time_shift_base + step - 1)
            current_time += step * cfg.time_step
            remaining_steps -= step

        if event_type == 0:
            if current_velocity_bin != velocity_bin:
                tokens.append(vocab.velocity_base + velocity_bin)
                current_velocity_bin = velocity_bin
            tokens.append(vocab.note_on_base + pitch)
        else:
            tokens.append(vocab.note_off_base + pitch)

    tokens.append(vocab.eos_token)
    return tokens
