// Pure helpers for the remote's tap-to-cycle duet singer color editor.
export const VOICE_CYCLE = [null, 'v1', 'v2', 'both'];

export function cycleVoice(voice) {
  const idx = VOICE_CYCLE.indexOf(voice ?? null);
  return VOICE_CYCLE[(idx + 1) % VOICE_CYCLE.length];
}

export function swapVoices(voices) {
  return voices.map(v => (v === 'v1' ? 'v2' : v === 'v2' ? 'v1' : v ?? null));
}
