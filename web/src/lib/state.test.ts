import { describe, expect, it } from "vitest";

import { confidenceFromTones, type CaptureState } from "../App";
import { PREAMBLE } from "./fsk";

describe("sync confidence reducer", () => {
  it("scores a full preamble as certain", () => {
    expect(confidenceFromTones([...PREAMBLE])).toBe(1);
  });

  it("scores a repeated preamble the same as a single one", () => {
    expect(confidenceFromTones([...PREAMBLE, ...PREAMBLE])).toBe(1);
  });

  it("scores a scrambled sequence below the lock threshold", () => {
    const scrambled = [...PREAMBLE].reverse();
    expect(confidenceFromTones(scrambled)).toBeLessThan(0.75);
  });

  it("returns zero when there is not enough history", () => {
    expect(confidenceFromTones([2, 6])).toBe(0);
    expect(confidenceFromTones([])).toBe(0);
  });

  it("finds a preamble that starts after unrelated tones", () => {
    expect(confidenceFromTones([4, 0, ...PREAMBLE])).toBe(1);
  });

  it("keeps the documented capture states", () => {
    const states: CaptureState[] = ["idle", "capturing", "syncing", "receiving", "done", "error"];
    expect(new Set(states).size).toBe(6);
  });
});
