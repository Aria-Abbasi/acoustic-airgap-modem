# acoustic-airgap-modem

Move a small payload - a key file, a config blob, a signed firmware header - between two
machines that share nothing but a speaker and a microphone. No pairing, no network stack, no
audio driver beyond the one the operating system already runs. The transmitter turns bytes into a
near-ultrasonic 8-tone FSK burst; the receiver finds the preamble in whatever the microphone
heard and hands the payload back with a CRC that either matches or refuses.

The Python core is the reference implementation and the WAV CLI is the primary interface. The
repository also ships a Vite + React console under `web/` (transmit panel, live spectrum, capture
decoder); the FastAPI process serves the same codec, and the WAV file remains the transport.
The optional `web/` console encodes through `POST /api/encode` and plays the returned WAV, so the
burst it broadcasts carries the same Reed-Solomon parity as the CLI and decodes identically.

```bash
cd web
npm install --no-audit --no-fund
npm run dev            # http://127.0.0.1:5173, proxying /api to the service
npm run build          # production bundle in web/dist
npm run typecheck      # tsc --noEmit
npm test               # vitest, 18 cases
```

Set `VITE_API_BASE` when the console is served from a different origin than the service.

**Known limitation.** The receive panel decodes a *captured WAV you drop on it*; it does not decode
live microphone audio. The spectrum view samples a 2048-point analyser once per animation frame
(~17 ms), while a symbol lasts 7.25 ms, so the tone-lock indicator is indicative only and cannot
drive a real demodulator — that needs an AudioWorklet capturing PCM at the symbol rate. Treat the
page as a transmitter plus a capture decoder, and use the CLI for live capture.

Version 0.4.1, Python 3.11+.

## What is actually on the wire

| Layer | Format | Size |
| --- | --- | --- |
| Payload | arbitrary bytes | up to 64 KiB |
| Frame | magic + version + flags + length + payload + CRC32 | payload + 18 |
| FEC | RS(255, 223) per block, zero padded | ceil(frame / 223) * 255 |
| Symbols | 8 tones, 3 bits, Gray coded | coded_bytes * 8 / 3 |
| Air | 300 samples per symbol at 48 kHz | symbols * 300 |

Every frame starts with the eight bytes AIRGAP01 so a receiver that locks onto noise rejects
the burst before the FEC stage. The flag byte is reserved for future routing modes; the version
byte is checked exactly and a mismatch is a hard error, not a warning.

## Quickstart

The shared toolchain only needs numpy, typer, cryptography and fastapi.

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. make a payload and a burst
head -c 64 /dev/urandom > secret.bin
python -m cli.transceiver encode --in secret.bin --out chirp.wav --parity 32

# 2. play it on one machine, capture with the other, then decode
python -m cli.transceiver probe --in capture.wav
python -m cli.transceiver decode --in capture.wav --out recovered.bin

# 3. loopback self-test through an AWGN channel, prints the bit error rate
python -m cli.transceiver selftest --size 512 --snr-db 6
```

Sealing a payload to a recipient key keeps the bytes opaque until they arrive. The key pair is
raw X25519 material:

```bash
python -c "from modem.crypto import generate_keypair as g; priv,pub=g(); print('public ',pub.hex()); print('private',priv.hex())"
python -m cli.transceiver encode --in secret.bin --out sealed.wav --encrypt-to <public-hex>
python -m cli.transceiver decode --in sealed.wav --decrypt-with private.key
```

```bash
make run PORT=8088
curl -s localhost:8088/api/config | python -m json.tool
curl -s -X POST localhost:8088/api/encode \
  -H 'content-type: application/json' \
  -d '{"payload_b64":"aGVsbG8=","parity":32}' -o hello.wav
curl -s -X POST localhost:8088/api/decode -F file=@hello.wav
```

## Signal chain

```mermaid
flowchart LR
    A[payload bytes] --> B[AIRGAP01 frame + CRC32]
    B --> C[RS 255,223 blocks]
    C --> D[3-bit groups, Gray map]
    D --> E[8-tone FSK slots, 300 samples]
    E --> F[preamble x2 + Hamming + raised cosine]
    F --> G[int16 WAV at 0.7 FS]
    G --> H[speaker / air / microphone]
    H --> I[energy envelope onset]
    I --> J[normalised preamble correlation]
    J --> K[matched filter per slot]
    K --> L[RS decode + CRC check]
    L --> M[payload bytes]
```

The tone plan is 18100, 18420, 18740, 19060, 19380, 19700, 20020 and 20340 Hz. A 300-sample
slot at 48 kHz is 6.25 ms, so neighbouring tones differ by exactly two cycles inside the window;
that is what makes the matched filter orthogonal even when the burst starts a sample or two late.
The Hamming window tapers each carrier and a 48-sample raised-cosine ramp flattens the edges so
adjacent slots do not splatter.

The preamble is a fixed permutation of all eight tones - 2, 6, 7, 3, 1, 5, 4, 0 - repeated twice
and used as the sync word. The receiver computes per-slot tone energies on a coarse grid seeded
by a moving energy envelope, refines to sample resolution, and scores the alignment with a
normalised cross-correlation between the observed energy distribution and the one-hot preamble:

    confidence = <v - 1/8, p - 1/8> / (||v - 1/8|| * ||p - 1/8||)

where v is each slot's energy vector normalised to sum one and p is the expected one-hot vector.
A clean burst lands at 1.0; a frame is only accepted above the configurable 0.55 threshold.

## Link budget

Symbol rate is 48000 / 300 = 160 symbols per second and each symbol carries 3 bits, so the raw
air rate is 480 bit/s. Reed-Solomon(255, 223) passes 223/255 of that, or 419.8 bit/s before
framing. A 4096-byte payload occupies a 4114-byte frame, which is 19 RS blocks (4845 coded
bytes), 12920 symbols and 80.75 seconds of audio - 405.8 bit/s of goodput, about 84.5% of raw.

The receiver integrates every tone over the full slot, so the noise bandwidth that matters is
1/T = 160 Hz rather than the 24 kHz Nyquist band. The processing gain against broadband noise is

    10 * log10(48000 / 320) = 21.8 dB

because the two adjacent decision bands sit on a 320 Hz grid. A 3 dB full-band SNR therefore
arrives at the tone detector as roughly 24.8 dB, which is why the AWGN test passes at 3 dB with
parity 48 and why the 6 dB case needs no corrections at all. Noncoherent 8-FSK needs about
13 dB of Eb/N0 for a 1e-3 symbol error rate; even after the 1.5 dB windowing loss and a couple of
dB of echo penalty there is comfortable margin at 6 dB.

Parity costs throughput linearly: parity 32 removes 12.5% of the coded bytes and corrects 16
symbol errors per block; parity 48 removes 18.8% and corrects 24. The tests use parity 48 only
for the 3 dB case, where the extra symbols buy back the last few dB of margin.

## HTTP surface

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | /healthz | - | status, service, version |
| GET | /api/config | - | tone plan, thresholds, upload cap |
| POST | /api/encode | JSON payload_b64, parity, repeat, optional encrypt_to | audio/wav |
| POST | /api/spectrogram | multipart WAV plus fft_size | band magnitude matrix |
| POST | /api/decode | multipart WAV file, optional parity form field | payload_b64, crc32, corrections, sync |
| POST | /api/simulate | JSON payload_b64, snr_db, parity, repeat, seed, echo | decode metrics and match flag |
| GET | / | - | the HTML probe page |

Uploads above 1 MiB are answered with 413 before the body is parsed; a non-RIFF body gets 415;
a valid WAV with no preamble gets 400 and an unrecoverable frame gets 422. Every error body is
shaped as {"error": {"code": "...", "message": "..."}}.

## Environment

| Variable | Default | Read by | Meaning |
| --- | --- | --- | --- |
| MODEM_SAMPLE_RATE | 48000 | modem, service | on-air sample rate in Hz |
| MODEM_BAND_LOW | 18000.0 | modem, service | lower band edge in Hz, exclusive |
| MODEM_BAND_HIGH | 20500.0 | modem, service | upper band edge in Hz, exclusive |
| MODEM_TONE_SPACING | 320.0 | modem, service | tone grid spacing in Hz |
| MODEM_SYMBOL_SAMPLES | 300 | modem, service | samples per FSK slot |
| MODEM_SYNC_THRESHOLD | 0.55 | modem, service | minimum preamble confidence |
| MODEM_PARITY | 32 | service | default RS parity bytes per block |
| MODEM_REPEAT | 1 | service | default on-air repeat count |
| MODEM_MAX_UPLOAD_BYTES | 1048576 | service | upload ceiling before 413 |
| MODEM_MAX_AUDIO_SECONDS | 180 | service | longest burst the encoder will allocate |
| MODEM_ENV_FILE | .env | service | dotenv file read at start-up |
| MODEM_CORS_ORIGINS | empty | service | comma separated allowed origins |
| MODEM_HOST | 127.0.0.1 | service | uvicorn bind address |
| MODEM_PORT | 8088 | service | uvicorn port |
| MODEM_LOG_LEVEL | INFO | cli, service | root logging level; logs always go to stderr |
| VITE_API_BASE | empty | web build | absolute service origin; empty means same origin |

The modem parameters are validated when the configuration object is built: a band edge at or
above Nyquist, a tone that falls outside the band, a guard interval longer than half a symbol or
a threshold outside (0, 1] all raise ConfigError instead of transmitting something the receiver
cannot decode.

## Security and failure modes

The CRC is not a security primitive and neither is Reed-Solomon - they detect and repair noise,
not tampering. Sealed payloads use ephemeral X25519 against the recipient's static key, HKDF-
SHA256 with the transcript of both public keys as salt, and ChaCha20-Poly1305. The associated
data is the literal frame magic AIRGAP01, so a sealed blob bound to one protocol cannot be opened
as another. The frame version is not part of the associated data: a blob lifted into a future
container version is rejected by the frame decoder before decryption is attempted, which is why
the version check runs first. A blob is 32 bytes of ephemeral key, 12 bytes of nonce and the ciphertext
with its tag; flipping any byte raises AuthenticationError.

Anyone within earshot can capture a burst. The ultrasonic band makes it inaudible to most adults
but it is still plain radio-like broadcast: do not treat the absence of a network as
confidentiality. There is no replay protection at this layer - a captured burst is a valid burst
forever. If that matters, put a monotonic counter or a timestamp into the payload and validate
it above this library.

Decoding beyond the RS correction radius is not guaranteed to fail loudly: any linear code can
land on a different valid codeword when the corruption is large enough, and a bounded-distance
decoder cannot tell. The 32-bit CRC over the whole frame is the backstop, and the test suite
requires either the exact payload or a typed error, never a wrong payload.

## Performance trade-offs

The audible band tops out around 20 kHz and most laptop speakers roll off hard above 18 kHz, so
the 18.0-20.5 kHz window is a compromise: high enough to be inaudible, low enough that consumer
hardware still emits something. Pushing the band higher shrinks the available spectrum and makes
the link fragile on phones; dropping it lower makes the chirp audible.

A 6.25 ms slot keeps the symbol rate high and the latency low, but it also gives the receiver a
stronger echo penalty. Doubling the slot would buy about 3 dB of echo tolerance at half the
throughput. A single tone per slot is simple and robust but wastes the rest of the 2.5 kHz band;
spreading the preamble over all eight tones at once is the one place where a full OFDM block is
used, and it is what makes the sync correlation sharp.

Encoding is dominated by per-symbol synthesis and decoding by the tone correlation; a 4 KiB
payload takes about 100 ms to encode and 60 ms to decode on a laptop, so the air time (81 s)
dwarfs the compute. The service does not persist anything: a transfer journal would be a
different product, and the WAV is already a durable artefact.

## Tests

```bash
make test
```

Thirty-two tests in five files, deterministic and offline. They cover RS round-trips across four
geometries, correction at exactly the radius, rejection beyond it, long-payload chunking, frame
magic/version/length validation and CRC corruption; tone placement and configuration rejection;
Goertzel versus rFFT agreement inside 5%; AGC on silence and clipping; preamble sync at start
offsets of 0, 1 and 2 symbols; clean WAV round-trips at 16 bytes, 512 bytes and 4 KiB; AWGN at
12, 6 and 3 dB; the two-tap echo channel with 0.5 attenuation; and the HTTP round-trip plus the
413, 415 and simulate paths.

## Repository layout

```text
modem/dsp.py         tone plan, modulation, preamble sync, detectors, AGC, spectrogram, WAV I/O
modem/ecc.py         GF(2^8) arithmetic, RS(255,223), AIRGAP01 framing and CRC
modem/crypto.py      X25519 + HKDF-SHA256 + ChaCha20-Poly1305 envelopes
modem/channel.py     AWGN, echo taps, attenuation, clipping and the channel spec
cli/transceiver.py   encode / decode / probe / selftest
server/app.py        FastAPI endpoints and the HTML probe page
tests/               codec, DSP, channel round-trips and HTTP tests
```

## License

MIT, see LICENSE.
