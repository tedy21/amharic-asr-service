"""One interface for every speech model (requirements, section 11).

The worker, the tests and the evaluation script only ever see `Transcriber`,
so changing models is a config change: TRANSCRIBER=whisper:small, mms, fake ...
Heavy libraries are imported lazily so the API and tests never need them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.audio import SAMPLE_RATE, load_wav


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    segments: list[Segment] = field(default_factory=list)
    model: str = ""


class Transcriber(Protocol):
    name: str

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        """Transcribe a 16 kHz mono WAV file."""
        ...


class FakeTranscriber:
    """Returns fixed text instantly. Used in tests so CI never loads a model."""

    def __init__(self, text: str = "ሰላም ለዓለም") -> None:
        self.name = "fake"
        self._text = text

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        seconds = len(load_wav(wav_path)) / SAMPLE_RATE
        return TranscriptResult(
            text=self._text, segments=[Segment(0.0, round(seconds, 2), self._text)], model=self.name
        )


class WhisperTranscriber:
    """Whisper through faster-whisper (CTranslate2). `model` is a size ("small") or a
    path / Hugging Face id of a CTranslate2-converted checkpoint."""

    def __init__(self, model: str = "small", compute_type: str = "int8", beam_size: int = 5):
        from faster_whisper import WhisperModel  # lazy: only installed with the "whisper" extra

        self.name = f"whisper:{model}"
        self._beam_size = beam_size
        self._model = WhisperModel(model, device="cpu", compute_type=compute_type)

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        # Pass samples, not a path: we already have 16 kHz mono audio, and this skips
        # faster-whisper's PyAV decoder (some PyAV versions break its decode_audio call).
        segments, _info = self._model.transcribe(
            load_wav(wav_path), language="am", beam_size=self._beam_size, vad_filter=True
        )
        segs = [Segment(round(s.start, 2), round(s.end, 2), s.text.strip()) for s in segments]
        return TranscriptResult(
            text=" ".join(s.text for s in segs if s.text), segments=segs, model=self.name
        )


class MMSTranscriber:
    """Meta MMS (wav2vec2 + CTC) with the Amharic adapter. faster-whisper cannot run
    this architecture, which is why the Transcriber interface exists."""

    CHUNK_SECONDS = 30  # CTC models take the whole input at once; chunk to bound memory

    def __init__(self, model_id: str = "facebook/mms-1b-all", lang: str = "amh") -> None:
        import torch  # lazy: only installed with the "mms" extra
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.name = f"mms:{model_id.split('/')[-1]}:{lang}"
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(model_id, target_lang=lang)
        self._model = Wav2Vec2ForCTC.from_pretrained(
            model_id, target_lang=lang, ignore_mismatched_sizes=True
        )
        self._model.eval()

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        audio = load_wav(wav_path)
        step = self.CHUNK_SECONDS * SAMPLE_RATE
        segs: list[Segment] = []
        for offset in range(0, len(audio), step):
            chunk = audio[offset : offset + step]
            inputs = self._processor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            with self._torch.inference_mode():
                logits = self._model(**inputs).logits
            ids = self._torch.argmax(logits, dim=-1)[0]
            text = self._processor.decode(ids).strip()
            if text:
                start = offset / SAMPLE_RATE
                end = start + len(chunk) / SAMPLE_RATE
                segs.append(Segment(round(start, 2), round(end, 2), text))
        return TranscriptResult(text=" ".join(s.text for s in segs), segments=segs, model=self.name)


def get_transcriber(spec: str) -> Transcriber:
    """Build a transcriber from a spec string.

    fake                      -> FakeTranscriber
    whisper                   -> Whisper small, int8
    whisper:<size|id|path>    -> that Whisper checkpoint
    mms                       -> facebook/mms-1b-all, Amharic adapter
    mms:<hf model id>         -> another MMS checkpoint
    """
    kind, _, arg = spec.partition(":")
    if kind == "fake":
        return FakeTranscriber()
    if kind == "whisper":
        return WhisperTranscriber(arg or "small")
    if kind == "mms":
        return MMSTranscriber(arg or "facebook/mms-1b-all")
    raise ValueError(f"Unknown transcriber {spec!r}; expected fake, whisper[:model] or mms[:model]")
