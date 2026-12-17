"""FastAPI 路由层公共请求模型与依赖解析辅助函数。"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ..jobs import GpuCoordinator
    from ..studio import StudioManager

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class AnalyzeBody(BaseModel):
    detect: str = "algorithm"


class FixBody(BaseModel):
    issue_ids: List[str] = Field(default_factory=list)


class TechniqueBody(BaseModel):
    start: float
    end: float
    technique: str
    mode: Optional[str] = None
    strength: float = Field(default=0.65, ge=0.05, le=1.0)
    rate_hz: float = Field(default=5.4, ge=3.0, le=8.5)
    semitones: float = Field(default=1.8, ge=0.3, le=5.0)


class StretchBody(BaseModel):
    start: float
    end: float
    delta_beats: Optional[float] = Field(default=None, ge=-8.0, le=16.0)
    delta_sec: Optional[float] = Field(default=None, ge=-10.0, le=20.0)
    bpm: Optional[float] = Field(default=None, ge=30.0, le=300.0)
    sync_accompaniment: bool = True
    protect_consonant: bool = True
    word_text: Optional[str] = None


class MelodyBody(BaseModel):
    start: float
    end: float
    mode: str = "transpose"
    transpose: Optional[int] = Field(default=None, ge=-24, le=24)
    notes: Optional[List[int]] = None
    backend: Optional[str] = None


class MixParamsBody(BaseModel):
    vocal_gain: float = Field(default=0.0, ge=-24.0, le=24.0)
    accomp_gain: float = Field(default=0.0, ge=-24.0, le=24.0)


class WordTimingPatch(BaseModel):
    sentence_index: int
    word_index: int
    start: float
    end: float


class UpdateSegmentsBody(BaseModel):
    variant: str = "orig"
    updates: List[WordTimingPatch] = Field(default_factory=list)


class MidiNoteItem(BaseModel):
    start: float = Field(ge=0.0)
    end: float
    midi: int = Field(ge=0, le=127)
    velocity: int = Field(default=84, ge=1, le=127)


class SaveStemMidiBody(BaseModel):
    notes: List[MidiNoteItem] = Field(default_factory=list)
    instrument: Optional[str] = None


class RenderMidiBody(BaseModel):
    instrument: str = "piano"
    pattern: Optional[str] = None
    notes: Optional[List[MidiNoteItem]] = None
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    stem_id: Optional[str] = None
    blend_mode: str = "layer"
    gain_db: float = Field(default=-3.0, ge=-24.0, le=12.0)
    reverb: float = Field(default=0.2, ge=0.0, le=1.0)


class PreviewMidiBody(BaseModel):
    instrument: str = "piano"
    notes: List[MidiNoteItem] = Field(default_factory=list)
    start: float = Field(default=0.0, ge=0.0)
    end: Optional[float] = None
    reverb: float = Field(default=0.2, ge=0.0, le=1.0)


class ChordSegmentItem(BaseModel):
    bar: int = 1
    start: float = Field(ge=0.0)
    end: float
    chord: str = "N"


class SaveArrangeChordsBody(BaseModel):
    segments: List[ChordSegmentItem] = Field(default_factory=list)
    key: Optional[str] = None
    mode: Optional[str] = None


class AnalyzeStructureBody(BaseModel):
    revision: Optional[str] = None
    audio_only: bool = False


class StructureItem(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    editStart: float = Field(ge=0, allow_inf_nan=False)
    label: str


class SaveStructureBody(BaseModel):
    revision: str
    segments: List[StructureItem]


class ArrangeBeatsBody(BaseModel):
    input_kind: str = "auto"


class ArrangeHarmonizeBody(BaseModel):
    chord_style: str = "POP_STANDARD"
    key: str = "auto"
    mode: str = "major"
    chords_per_bar: int = Field(default=1, ge=1, le=2)


class ArrangeGenerateBody(BaseModel):
    structure_revision: Optional[str] = None
    prompt: str = "pop_ballad"
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    use_prefix_context: bool = True
    snap_to_bars: bool = True
    steps: int = Field(default=50, ge=10, le=100)
    seed: int = 42


class ArrangeRestyleBody(BaseModel):
    prompt: str = "cinematic_strings"
    model: str = "medium"
    noise_level: float = Field(default=0.45, ge=0.10, le=0.85)
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    snap_to_bars: bool = True
    seed: int = 42


class ChatBody(BaseModel):
    message: str
    history: List[Dict[str, Any]] = Field(default_factory=list)
    selection: Optional[List[float]] = None
    gpu: Optional[int] = None


def _parse_detect_mode(raw: Optional[str]) -> str:
    text = str(raw or "algorithm").strip().lower()
    if text in {"model", "musicbert"}:
        return "model"
    if text in {"algorithm", "algo", "pipeline", ""}:
        return "algorithm"
    raise HTTPException(400, "detect 只能是 algorithm 或 model")


def _get_studio(request: Request) -> StudioManager:
    return request.app.state.studio


def _get_gpu_coordinator(request: Request) -> GpuCoordinator:
    return request.app.state.gpu_coordinator


def _get_agent_runner(
    request: Request,
) -> Callable[[dict[str, Any], Callable[[dict[str, Any]], None]], dict[str, Any]]:
    return request.app.state.agent_runner


def _song_or_404(studio: StudioManager, song_id: str) -> Dict[str, Any]:
    song = studio.get_song(song_id)
    if song is None:
        raise HTTPException(404, "song not found")
    return song
