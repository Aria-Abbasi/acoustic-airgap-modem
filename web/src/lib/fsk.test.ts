import { describe, expect, it } from "vitest";

import {
  bitsToBytes, bitsToTones, bytesToBits, crc32, detectTone, goertzel, packFrame,
  synthesise, toneFrequency, tonesToBits, unpackFrame, encodeWav,
} from "./fsk";

describe("tone plan", () => {
  it("keeps every tone inside the near-ultrasonic band", () => {
    expect(toneFrequency(0)).toBe(18100);
    expect(toneFrequency(7)).toBe(20340);
    expect(() => toneFrequency(8)).toThrow(RangeError);
  });
});

describe("bit packing", () => {
  it("round-trips bytes through bits", () => {
    const bytes = new Uint8Array([0, 1, 127, 128, 255]);
    expect(Array.from(bitsToBytes(bytesToBits(bytes)))).toEqual(Array.from(bytes));
  });

  it("round-trips through Gray mapped tones", () => {
    const bits = [1, 0, 1, 1, 0, 0, 0, 1, 1];
    expect(tonesToBits(bitsToTones(bits))).toEqual(bits);
  });
});

describe("framing", () => {
  it("packs and unpacks with a valid crc", () => {
    const payload = new TextEncoder().encode("secret.key");
    const frame = packFrame(payload, 2);
    const parsed = unpackFrame(frame);
    expect(Array.from(parsed.payload)).toEqual(Array.from(payload));
    expect(parsed.flags).toBe(2);
    expect(parsed.crcOk).toBe(true);
  });

  it("detects a corrupted trailer", () => {
    const frame = packFrame(new TextEncoder().encode("abc"));
    frame[frame.length - 5] = (frame[frame.length - 5] ?? 0) ^ 0xff;
    const parsed = unpackFrame(frame);
    expect(parsed.crcOk).toBe(false);
  });

  it("rejects a bad magic and a mismatched length", () => {
    expect(() => unpackFrame(new Uint8Array(20))).toThrow(RangeError);
    const frame = packFrame(new TextEncoder().encode("abc"));
    const broken = frame.slice(0, frame.length - 2);
    expect(() => unpackFrame(broken)).toThrow(RangeError);
  });

  it("computes the standard crc32 vector", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
  });
});

describe("tone detection", () => {
  it("finds the strongest tone in a synthesised window", () => {
    const samples = synthesise(packFrame(new TextEncoder().encode("a")), 1);
    const window = samples.slice(0, 300);
    const detected = detectTone(window);
    expect(detected.index).toBe(2);
    expect(goertzel(window, toneFrequency(2))).toBeGreaterThan(goertzel(window, toneFrequency(5)));
  });

  it("produces a WAV container with the documented header", () => {
    const wav = encodeWav(new Float32Array(10));
    expect(new TextDecoder().decode(wav.slice(0, 4))).toBe("RIFF");
    expect(new TextDecoder().decode(wav.slice(8, 12))).toBe("WAVE");
    expect(wav.length).toBe(44 + 20);
  });
});
