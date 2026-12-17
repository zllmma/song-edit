import { jsonHeaders, request, songUrl } from './http'

// ------------------------------------------------------------------
// 端到端伴奏编辑（Beat This! + 可编辑和弦轨 + MIDI-SAG / Stable Audio 3）
// ------------------------------------------------------------------
export interface BeatGridInfo {
  source: string
  input?: string
  duration_s?: number
  bpm: number
  beats: number[]
  downbeats: number[]
  elapsed_s?: number
}

export interface ChordSegment {
  bar: number
  start: number
  end: number
  chord: string
  display?: string
}

export interface ChordsData {
  key: string
  mode: string
  source: string
  segments: ChordSegment[]
}

export interface ArrangePreset {
  id: string
  label: string
  desc: string
  prompt?: string
}

export interface StructureSegment {
  start: number
  editStart: number
  label: string
  confidence: string
  reason: string
  source: string
  alignment: string
  cue: number | null
  labels?: string[]
}

export interface StructureTrack {
  duration: number
  revision: string
  mode: 'fusion' | 'audio'
  manual: boolean
  segments: StructureSegment[]
}

export interface ArrangeState {
  structure: StructureTrack | null
  beatGrid: BeatGridInfo | null
  chords: ChordsData
  hasAccompaniment: boolean
  stylePresets: ArrangePreset[]
  chordStylePresets: ArrangePreset[]
}

export interface ArrangeGenerateRequest {
  structure_revision?: string
  prompt: string
  start?: number | null
  end?: number | null
  use_prefix_context?: boolean
  snap_to_bars?: boolean
  steps?: number
  seed?: number
}

export interface ArrangeRestyleRequest {
  prompt: string
  model?: 'small-music' | 'medium'
  noise_level?: number
  start?: number | null
  end?: number | null
  snap_to_bars?: boolean
  seed?: number
}

export async function startStructure(
  songId: string,
  revision: string | null,
  audioOnly: boolean,
  signal?: AbortSignal,
) {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/structure'), {
    method: 'POST',
    headers: jsonHeaders,
    signal,
    body: JSON.stringify({ revision, audio_only: audioOnly }),
  })
  return data.job_id
}

export function saveStructure(songId: string, revision: string, rows: StructureSegment[]) {
  return request<StructureTrack>(songUrl(songId, '/arrange/structure'), {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify({
      revision,
      segments: rows.map(({ start, editStart, label }) => ({ start, editStart, label })),
    }),
  })
}

export async function fetchArrangeState(songId: string): Promise<ArrangeState> {
  return request<ArrangeState>(songUrl(songId, '/arrange/state'))
}

export async function saveArrangeChords(
  songId: string,
  segments: ChordSegment[],
  key?: string,
  mode?: string,
): Promise<ChordsData> {
  return request<ChordsData>(songUrl(songId, '/arrange/chords'), {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify({ segments, key, mode }),
  })
}

export async function startArrangeBeats(
  songId: string,
  inputKind: 'auto' | 'mix' | 'vocals' = 'auto',
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/beats'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify({ input_kind: inputKind }),
    signal,
  })
  return data.job_id
}

export async function startArrangeHarmonize(
  songId: string,
  payload: { chord_style?: string; key?: string; mode?: string; chords_per_bar?: number },
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/harmonize'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export async function startArrangeGenerate(
  songId: string,
  payload: ArrangeGenerateRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/generate'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export async function startArrangeRestyle(
  songId: string,
  payload: ArrangeRestyleRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/arrange/restyle'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}
