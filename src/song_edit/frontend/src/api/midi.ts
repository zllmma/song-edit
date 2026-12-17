import { ApiError, jsonHeaders, readError, request, songUrl } from './http'
import type { MidiNote, StemMidiData } from './types'

export type MidiInstrument =
  | 'piano'
  | 'epiano'
  | 'strings'
  | 'bass'
  | 'guitar'
  | 'eguitar_clean'
  | 'eguitar_dist'
  | 'drums'

export type MidiBlendMode = 'layer' | 'replace_region' | 'replace_stem'

export type MidiPattern =
  | 'piano_chords'
  | 'piano_arp'
  | 'strings_pad'
  | 'bass_root'
  | 'guitar_strum'
  | 'eguitar_arp'
  | 'eguitar_power'
  | 'drums_pop'

export interface RenderMidiRequest {
  instrument: MidiInstrument
  pattern?: MidiPattern
  notes?: MidiNote[]
  start?: number
  end?: number
  stem_id?: string
  blend_mode?: MidiBlendMode
  gain_db?: number
  reverb?: number
}

export interface PreviewMidiRequest {
  instrument: MidiInstrument
  notes: MidiNote[]
  start: number
  end: number
  reverb?: number
}

export async function fetchStemMidi(
  songId: string,
  stemId: string,
  variant: 'orig' | 'fixed' = 'orig',
  version?: string,
): Promise<StemMidiData | null> {
  try {
    const q = variant === 'fixed' ? `?variant=fixed&v=${encodeURIComponent(version || 'orig')}` : ''
    return await request<StemMidiData>(
      songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi${q}`),
    )
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null
    throw e
  }
}

export async function fetchMidiPreviewAudio(
  payload: PreviewMidiRequest,
  signal?: AbortSignal,
): Promise<{ blob: Blob; engine: string; fxEngine: string }> {
  const res = await fetch('/api/midi/preview', {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  if (!res.ok) {
    const { message, info } = await readError(res)
    throw new ApiError(res.status, message, info)
  }
  return {
    blob: await res.blob(),
    engine: res.headers.get('X-Midi-Engine') || 'unknown',
    fxEngine: res.headers.get('X-Midi-Fx-Engine') || 'unknown',
  }
}

export async function fetchMidiInstruments() {
  return request<{
    instruments: Array<{ id: MidiInstrument; label: string; program: number; is_drum: boolean }>
    patterns: Array<{ id: MidiPattern; label: string; instrument: MidiInstrument }>
    blend_modes: Array<{ id: MidiBlendMode; label: string }>
    has_pysfizz: boolean
    has_pedalboard: boolean
  }>('/api/midi/instruments')
}

export async function saveStemMidi(
  songId: string,
  stemId: string,
  notes: MidiNote[],
  instrument?: MidiInstrument,
  variant: 'orig' | 'fixed' = 'orig',
): Promise<StemMidiData> {
  const q = variant === 'fixed' ? '?variant=fixed' : ''
  return request<StemMidiData>(songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi${q}`), {
    method: 'PUT',
    headers: jsonHeaders,
    body: JSON.stringify({ notes, instrument }),
  })
}

export async function renderMidiAccompaniment(
  songId: string,
  payload: RenderMidiRequest,
  signal?: AbortSignal,
): Promise<string> {
  const data = await request<{ job_id: string }>(songUrl(songId, '/midi/render'), {
    method: 'POST',
    headers: jsonHeaders,
    body: JSON.stringify(payload),
    signal,
  })
  return data.job_id
}

export function stemMidiDownloadUrl(
  songId: string,
  stemId: string,
  variant: 'orig' | 'fixed' = 'orig',
  version?: string,
): string {
  const q = variant === 'fixed' ? `?variant=fixed&v=${encodeURIComponent(version || 'orig')}` : ''
  return songUrl(songId, `/stems/${encodeURIComponent(stemId)}/midi/download${q}`)
}
