import test from 'node:test';
import assert from 'node:assert/strict';

import {VOICE_CYCLE, cycleVoice, swapVoices} from '../static/voice-edit.js';

test('cycleVoice walks Off -> Singer 1 -> Singer 2 -> Both -> Off', () => {
  assert.deepEqual(VOICE_CYCLE, [null, 'v1', 'v2', 'both']);
  assert.equal(cycleVoice(null), 'v1');
  assert.equal(cycleVoice(undefined), 'v1');
  assert.equal(cycleVoice('v1'), 'v2');
  assert.equal(cycleVoice('v2'), 'both');
  assert.equal(cycleVoice('both'), null);
});

test('swapVoices flips v1 and v2 while keeping both and uncolored lines', () => {
  assert.deepEqual(
    swapVoices(['v1', 'v2', 'both', null, undefined, 'v1']),
    ['v2', 'v1', 'both', null, null, 'v2'],
  );
});
