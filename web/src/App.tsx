import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { packFrame, PREAMBLE, SAMPLE_RATE, TONE_COUNT, toneFrequency } from "./lib/fsk";

const API_BASE = (import.meta.env.VITE_API_BASE ?? "").replace(/\/+$/, "");
const PARITY = 32;
const REPEAT = 2;
const DECODE_LIMIT = 4 * 1024 * 1024;

export type CaptureState = "idle" | "capturing" | "syncing" | "receiving" | "done" | "error";

export interface ModemDebug {
  state: CaptureState;
  confidence: number;
  decoded: string | null;
}

export function confidenceFromTones(tones: number[]): number {
  if (tones.length < PREAMBLE.length) {
    return 0;
  }
  let best = 0;
  for (let offset = 0; offset + PREAMBLE.length <= tones.length; offset += 1) {
    let hits = 0;
    for (let index = 0; index < PREAMBLE.length; index += 1) {
      if (tones[offset + index] === PREAMBLE[index]) {
        hits += 1;
      }
    }
    best = Math.max(best, hits / PREAMBLE.length);
  }
  return best;
}

export function App(): JSX.Element {
  const [text, setText] = useState("field-rotation-key-2021");
  const [status, setStatus] = useState("");
  const [state, setState] = useState<CaptureState>("idle");
  const [confidence, setConfidence] = useState(0);
  const [decoded, setDecoded] = useState<string | null>(null);
  const [payload, setPayload] = useState<Uint8Array | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [transmitError, setTransmitError] = useState<string | null>(null);
  const cancelRef = useRef(false);
  const [airtime, setAirtime] = useState<number | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const historyRef = useRef<number[]>([]);

  const frame = useMemo(() => packFrame(new TextEncoder().encode(text)), [text]);

  useEffect(() => {
    const debug: ModemDebug = { state, confidence, decoded };
    (window as unknown as { __MODEM__: ModemDebug }).__MODEM__ = debug;
  }, [state, confidence, decoded]);

  const decodeWav = useCallback(async (bytes: ArrayBuffer) => {
    const form = new FormData();
    form.append("file", new Blob([bytes], { type: "audio/wav" }), "capture.wav");
    form.append("parity", String(PARITY));
    const response = await fetch(`${API_BASE}/api/decode`, { method: "POST", body: form });
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      throw new Error(payload?.error?.message ?? `decode failed with ${response.status}`);
    }
    const raw = atob(payload.payload_b64 as string);
    const bytesOut = Uint8Array.from(raw, (char) => char.charCodeAt(0));
    setPayload(bytesOut);
    setDecoded(new TextDecoder("utf-8", { fatal: false }).decode(bytesOut));
    setStatus(`decoded ${bytesOut.length} bytes (${payload.corrected_symbols} corrected)`);
    setState("done");
  }, []);

  const encodeBurst = useCallback(async (): Promise<ArrayBuffer> => {
    const payloadB64 = btoa(String.fromCharCode(...new TextEncoder().encode(text)));
    const response = await fetch(`${API_BASE}/api/encode`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ payload_b64: payloadB64, parity: PARITY, repeat: REPEAT }),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => null);
      throw new Error(detail?.error?.message ?? `encode failed with ${response.status}`);
    }
    return await response.arrayBuffer();
  }, [text]);

  const play = useCallback(async () => {
    if (busy) {
      return;
    }
    setBusy(true);
    setTransmitError(null);
    try {
      const bytes = await encodeBurst();
      const context = audioRef.current ?? new AudioContext({ sampleRate: SAMPLE_RATE });
      audioRef.current = context;
      await context.resume();
      const buffer = await context.decodeAudioData(bytes.slice(0));
      const source = context.createBufferSource();
      source.buffer = buffer;
      source.connect(context.destination);
      source.start();
      setAirtime(buffer.duration);
      setStatus(`broadcasting ${buffer.duration.toFixed(2)} s from the service encoder`);
    } catch (cause) {
      setTransmitError(cause instanceof Error ? cause.message : "encode failed");
    } finally {
      setBusy(false);
    }
  }, [busy, encodeBurst]);

  const download = useCallback(async () => {
    setError(null);
    try {
      const bytes = await encodeBurst();
      setTransmitError(null);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
      link.download = "burst.wav";
      link.click();
      URL.revokeObjectURL(link.href);
    } catch (cause) {
      setTransmitError(cause instanceof Error ? cause.message : "encode failed");
    }
  }, [encodeBurst]);

  const onFile = useCallback(
    async (file: File | undefined) => {
      if (!file) {
        return;
      }
      if (file.size > DECODE_LIMIT) {
        setState("error");
        setError(`capture is ${file.size} bytes; the limit is ${DECODE_LIMIT}`);
        return;
      }
      setError(null);
      setState("syncing");
      try {
        await decodeWav(await file.arrayBuffer());
      } catch (cause) {
        setState("error");
        setError(cause instanceof Error ? cause.message : "decode failed");
      }
    },
    [decodeWav],
  );

  const stopCapture = useCallback(() => {
    cancelRef.current = true;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    historyRef.current = [];
    setConfidence(0);
    setState("idle");
  }, []);

  const startCapture = useCallback(async () => {
    setError(null);
    cancelRef.current = false;
    setState("capturing");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false },
      });
      if (cancelRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = stream;
      const context = audioRef.current ?? new AudioContext({ sampleRate: SAMPLE_RATE });
      audioRef.current = context;
      const analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.6;
      context.createMediaStreamSource(stream).connect(analyser);
      const bins = new Float32Array(analyser.frequencyBinCount);
      const canvas = canvasRef.current;
      const paint = canvas?.getContext("2d") ?? null;
      if (paint && canvas) {
        paint.fillStyle = "#060a10";
        paint.fillRect(0, 0, canvas.width, canvas.height);
      }
      const tick = () => {
        if (!streamRef.current) {
          return;
        }
        analyser.getFloatFrequencyData(bins);
        const lowBin = Math.floor((17_800 / SAMPLE_RATE) * analyser.fftSize);
        const highBin = Math.ceil((20_800 / SAMPLE_RATE) * analyser.fftSize);
        if (paint && canvas) {
          paint.fillStyle = "rgba(8, 12, 18, 0.25)";
          paint.fillRect(0, 0, canvas.width, canvas.height);
          for (let index = lowBin; index < highBin && index < bins.length; index += 1) {
            const level = bins[index] ?? -140;
            const ratio = Math.max(0, Math.min(1, (level + 120) / 90));
            paint.fillStyle = `hsl(${200 - ratio * 160}, 90%, ${18 + ratio * 55}%)`;
            paint.fillRect(
              ((index - lowBin) / Math.max(1, highBin - lowBin)) * canvas.width,
              canvas.height - ratio * canvas.height,
              2,
              ratio * canvas.height,
            );
          }
        }
        let strongest = -Infinity;
        let tone = 0;
        for (let index = 0; index < TONE_COUNT; index += 1) {
          const bin = Math.round((toneFrequency(index) / SAMPLE_RATE) * analyser.fftSize);
          const level = bins[bin] ?? -140;
          if (level > strongest) {
            strongest = level;
            tone = index;
          }
        }
        const history = historyRef.current;
        history.push(strongest > -80 ? tone : -1);
        if (history.length > 64) {
          history.shift();
        }
        const score = confidenceFromTones(history.filter((value) => value >= 0));
        setConfidence(score);
        if (score >= 0.75) {
          setState("receiving");
        } else if (score > 0) {
          setState("syncing");
        }
        requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    } catch (cause) {
      setState("error");
      setError(cause instanceof Error ? cause.message : "microphone unavailable");
    }
  }, []);

  useEffect(() => () => stopCapture(), [stopCapture]);

  return (
    <main className="shell">
      <header>
        <h1>Acoustic air-gap modem</h1>
        <p className="lede">
          Encode a payload into an 18.1–20.34 kHz burst and watch the band while a nearby
          microphone listens. Encoding runs in the Python service, so the Reed-Solomon parity is
          present and the CLI decodes exactly what this page plays.
        </p>
      </header>

      <section className="panel">
        <h2>Transmit</h2>
        <label htmlFor="payload">Payload</label>
        <textarea id="payload" value={text} onChange={(event) => setText(event.target.value)} rows={3} />
        <div className="row">
          <button type="button" onClick={play} disabled={!frame || busy}>{busy ? "Encoding…" : "Broadcast burst"}</button>
          <button type="button" className="ghost" onClick={download}>Download WAV</button>
        </div>
        <dl className="stats">
          <div><dt>Frame bytes</dt><dd>{frame.length}</dd></div>
          <div><dt>Parity</dt><dd>{PARITY}</dd></div>
          <div><dt>Airtime</dt><dd>{airtime === null ? "—" : `${airtime.toFixed(2)} s`}</dd></div>
        </dl>
        <p className="status" role="status">{status}</p>
        {transmitError ? <p className="error" role="alert">{transmitError}</p> : null}
      </section>

      <section className="panel">
        <h2>Receive</h2>
        <div className="row">
          <button type="button" onClick={state === "capturing" || state === "syncing" || state === "receiving" ? stopCapture : startCapture}>
            {state === "capturing" || state === "syncing" || state === "receiving" ? "Stop capture" : "Listen with microphone"}
          </button>
          <span className={`lock ${confidence >= 0.75 ? "locked" : ""}`}>
            {state} · sync {(confidence * 100).toFixed(0)}%
          </span>
        </div>
        <canvas ref={canvasRef} width={720} height={160} aria-label="Live spectrum waterfall" role="img" />
        <label
          className="dropzone"
          htmlFor="capture"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => {
            event.preventDefault();
            void onFile(event.dataTransfer.files?.[0]);
          }}
        >
          Drop or choose a capture WAV to decode
          <input
            id="capture"
            type="file"
            accept="audio/wav,.wav"
            onChange={(event) => void onFile(event.target.files?.[0])}
          />
        </label>
        {decoded !== null ? (
          <div className="decoded">
            <h3>Decoded payload</h3>
            <pre>{decoded}</pre>
            <div className="row">
              <button type="button" className="ghost" onClick={() => void navigator.clipboard.writeText(decoded)}>Copy text</button>
              <button
                type="button"
                className="ghost"
                disabled={payload === null}
                onClick={() => {
                  if (payload === null) {
                    return;
                  }
                  const link = document.createElement("a");
                  link.href = URL.createObjectURL(
                    new Blob([payload.slice().buffer as ArrayBuffer], { type: "application/octet-stream" }),
                  );
                  link.download = "payload.bin";
                  link.click();
                  URL.revokeObjectURL(link.href);
                }}
              >
                Save bytes
              </button>
            </div>
          </div>
        ) : null}
        {error ? <p className="error" role="alert">{error}</p> : null}
        <p className="hint">
          Full decoding, Reed-Solomon correction and sealed payloads run in the Python transceiver:
          <code> python -m cli.transceiver decode --in capture.wav</code>.
        </p>
      </section>
    </main>
  );
}
