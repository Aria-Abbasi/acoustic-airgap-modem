/** Browser side of the near-ultrasonic format: framing, Gray-mapped 8-FSK and tone sensing. */

export const SAMPLE_RATE = 48_000;
export const BAND_LOW = 18_100;
export const TONE_SPACING = 320;
export const TONE_COUNT = 8;
export const SYMBOL_SAMPLES = 300;
export const GUARD_SAMPLES = 48;
export const MAGIC = "AIRGAP01";
const GRAY = [0, 1, 3, 2, 6, 7, 5, 4];

export function toneFrequency(index: number): number {
  if (!Number.isInteger(index) || index < 0 || index >= TONE_COUNT) {
    throw new RangeError("tone index must be 0..7");
  }
  return BAND_LOW + index * TONE_SPACING;
}

export function bitsToTones(bits: number[]): number[] {
  const tones: number[] = [];
  for (let offset = 0; offset + 3 <= bits.length; offset += 3) {
    const value = ((bits[offset] ?? 0) << 2) | ((bits[offset + 1] ?? 0) << 1) | (bits[offset + 2] ?? 0);
    tones.push(GRAY[value] ?? 0);
  }
  return tones;
}

export function tonesToBits(tones: number[]): number[] {
  const bits: number[] = [];
  for (const tone of tones) {
    const index = GRAY.indexOf(tone);
    if (index < 0) {
      throw new RangeError("tone outside the 8-FSK alphabet");
    }
    bits.push((index >> 2) & 1, (index >> 1) & 1, index & 1);
  }
  return bits;
}

export function bytesToBits(bytes: Uint8Array): number[] {
  const bits: number[] = [];
  for (const byte of bytes) {
    for (let shift = 7; shift >= 0; shift -= 1) {
      bits.push((byte >> shift) & 1);
    }
  }
  return bits;
}

export function bitsToBytes(bits: number[]): Uint8Array {
  const out = new Uint8Array(Math.floor(bits.length / 8));
  for (let index = 0; index < out.length; index += 1) {
    let value = 0;
    for (let bit = 0; bit < 8; bit += 1) {
      value = (value << 1) | (bits[index * 8 + bit] ?? 0);
    }
    out[index] = value;
  }
  return out;
}

export function crc32(data: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of data) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) {
      crc = crc & 1 ? (crc >>> 1) ^ 0xedb88320 : crc >>> 1;
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/** Header is magic + version + flags + 32-bit length; the trailer carries the CRC-32. */
export function packFrame(payload: Uint8Array, flags = 0): Uint8Array {
  const magic = new TextEncoder().encode(MAGIC);
  const frame = new Uint8Array(magic.length + 1 + 1 + 4 + payload.length + 4);
  frame.set(magic, 0);
  frame[magic.length] = 1;
  frame[magic.length + 1] = flags;
  new DataView(frame.buffer).setUint32(magic.length + 2, payload.length, false);
  frame.set(payload, magic.length + 6);
  const checksum = crc32(frame.subarray(0, frame.length - 4));
  new DataView(frame.buffer).setUint32(frame.length - 4, checksum, false);
  return frame;
}

export interface UnpackedFrame {
  payload: Uint8Array;
  flags: number;
  crcOk: boolean;
}

export function unpackFrame(frame: Uint8Array): UnpackedFrame {
  const magic = new TextEncoder().encode(MAGIC);
  if (frame.length < magic.length + 10) {
    throw new RangeError("frame is too short");
  }
  for (let index = 0; index < magic.length; index += 1) {
    if (frame[index] !== magic[index]) {
      throw new RangeError("frame magic does not match");
    }
  }
  const view = new DataView(frame.buffer, frame.byteOffset, frame.byteLength);
  const flags = frame[magic.length + 1] ?? 0;
  const length = view.getUint32(magic.length + 2, false);
  const expected = frame.length - magic.length - 10;
  if (length !== expected) {
    throw new RangeError(`declared length ${length} does not match ${expected} bytes present`);
  }
  const payload = frame.slice(magic.length + 6, frame.length - 4);
  const stored = view.getUint32(frame.length - 4, false);
  return { payload, flags, crcOk: crc32(frame.subarray(0, frame.length - 4)) === stored };
}

/** Goertzel magnitude of one frequency inside a window of samples. */
export function goertzel(samples: Float32Array, frequency: number, sampleRate = SAMPLE_RATE): number {
  const omega = (2 * Math.PI * frequency) / sampleRate;
  const coefficient = 2 * Math.cos(omega);
  let previous = 0;
  let beforePrevious = 0;
  for (const sample of samples) {
    const current = sample + coefficient * previous - beforePrevious;
    beforePrevious = previous;
    previous = current;
  }
  return Math.sqrt(previous * previous + beforePrevious * beforePrevious - coefficient * previous * beforePrevious);
}

export function detectTone(window: Float32Array): { index: number; energies: number[] } {
  const energies = Array.from({ length: TONE_COUNT }, (_, index) => goertzel(window, toneFrequency(index)));
  let best = 0;
  for (let index = 1; index < energies.length; index += 1) {
    if ((energies[index] ?? 0) > (energies[best] ?? 0)) {
      best = index;
    }
  }
  return { index: best, energies };
}

/** The fixed eight-tone permutation the Python modulator emits, repeated per burst. */
export const PREAMBLE = [2, 6, 7, 3, 1, 5, 4, 0];

/** Synthesise one burst: preamble tones, framed bytes, and a trailing guard. */
export function synthesise(frame: Uint8Array, preambleRepeats = 2): Float32Array {
  const preamble = PREAMBLE;
  const tones: number[] = [];
  for (let repeat = 0; repeat < preambleRepeats; repeat += 1) {
    tones.push(...preamble);
  }
  tones.push(...bitsToTones(bytesToBits(frame)));
  const total = tones.length * (SYMBOL_SAMPLES + GUARD_SAMPLES);
  const samples = new Float32Array(total);
  tones.forEach((tone, slot) => {
    const frequency = toneFrequency(tone);
    const start = slot * (SYMBOL_SAMPLES + GUARD_SAMPLES);
    for (let index = 0; index < SYMBOL_SAMPLES; index += 1) {
      const window = 0.5 - 0.5 * Math.cos((2 * Math.PI * index) / (SYMBOL_SAMPLES - 1));
      samples[start + index] = 0.7 * window * Math.sin((2 * Math.PI * frequency * index) / SAMPLE_RATE);
    }
  });
  return samples;
}

export function encodeWav(samples: Float32Array, sampleRate = SAMPLE_RATE): Uint8Array {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeAscii = (offset: number, text: string) => {
    for (let index = 0; index < text.length; index += 1) {
      view.setUint8(offset + index, text.charCodeAt(index));
    }
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, index) => {
    const clamped = Math.max(-1, Math.min(1, sample));
    view.setInt16(44 + index * 2, Math.round(clamped * 32767), true);
  });
  return new Uint8Array(buffer);
}
