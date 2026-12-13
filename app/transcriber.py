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
    """Transcribes what it is given in one go. Long audio is split by the caller, in one
    place for every model: app.chunking.transcribe_in_chunks."""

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
    this architecture, which is why the Transcriber interface exists.

    CTC models take the whole input at once: on a 128 s file one pass gave CER 41%, ~20 s
    chunks cut at quiet points 9.0% (see decisions.md). So always call it through
    app.chunking.transcribe_in_chunks, as the worker, the CLI and the evaluation do.
    """

    def __init__(
        self, model_id: str = "facebook/mms-1b-all", lang: str = "amh", int8: bool = False
    ) -> None:
        import torch  # lazy: only installed with the "mms" extra
        from transformers import AutoConfig, AutoProcessor, Wav2Vec2ForCTC

        self.name = f"mms{'-int8' if int8 else ''}:{model_id.split('/')[-1]}:{lang}"
        self._torch = torch
        checkpoint = Path(model_id)
        prequantized = int8 and (checkpoint / "int8_state.pt").is_file()
        self._processor = AutoProcessor.from_pretrained(
            model_id, **({} if prequantized else {"target_lang": lang})
        )
        if prequantized:
            # The bundle contains config + quantized state only. Build the module structure
            # from config so no fp32 checkpoint is downloaded or loaded into memory.
            self._model = Wav2Vec2ForCTC(AutoConfig.from_pretrained(model_id))
        else:
            self._model = Wav2Vec2ForCTC.from_pretrained(
                model_id,
                target_lang=lang,
                ignore_mismatched_sizes=True,
                low_cpu_mem_usage=True,  # load weights once instead of twice (~4 GB saved at peak)
            )
        self._model.eval()
        if int8:
            # Dynamic quantization: Linear-layer weights stored as 8-bit ints (4x smaller),
            # activations quantized on the fly. Most of wav2vec2's compute is in Linear
            # layers, so this is where the CPU speed-up comes from.
            from torch.ao.quantization import quantize_dynamic

            quantize_dynamic(self._model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True)
            if prequantized:
                state = torch.load(
                    checkpoint / "int8_state.pt", map_location="cpu", weights_only=True
                )
                self._model.load_state_dict(state)

    def transcribe(self, wav_path: Path) -> TranscriptResult:
        audio = load_wav(wav_path)
        inputs = self._processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self._torch.inference_mode():
            logits = self._model(**inputs).logits
        ids = self._torch.argmax(logits, dim=-1)[0]
        text = self._processor.decode(ids).strip()
        segs = [Segment(0.0, round(len(audio) / SAMPLE_RATE, 2), text)] if text else []
        return TranscriptResult(text=text, segments=segs, model=self.name)


def get_transcriber(spec: str) -> Transcriber:
    """Build a transcriber from a spec string.

    fake                      -> FakeTranscriber
    whisper                   -> Whisper small, int8
    whisper:<size|id|path>    -> that Whisper checkpoint
    mms                       -> facebook/mms-1b-all, Amharic adapter
    mms:<hf model id>         -> another MMS checkpoint
    mms-int8[:<hf model id>]  -> MMS with int8 dynamic quantization
    """
    kind, _, arg = spec.partition(":")
    if kind == "fake":
        return FakeTranscriber()
    if kind == "whisper":
        return WhisperTranscriber(arg or "small")
    if kind in ("mms", "mms-int8"):
        return MMSTranscriber(arg or "facebook/mms-1b-all", int8=kind == "mms-int8")
    raise ValueError(
        f"Unknown transcriber {spec!r}; expected fake, whisper[:model], mms[:model] or mms-int8"
    )
