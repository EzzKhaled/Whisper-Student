#!/usr/bin/env python3
"""
Arabic ASR local demo - Paper 2: distilled Whisper student (Waheed et al., ACL 2024) - custom web UI, NO Gradio.

Student = exported ONNX files (CPU). Teacher = openai/whisper-small (PyTorch), optional.
The browser records / decodes audio itself (16 kHz mono), so no ffmpeg, soundfile or librosa needed.

Usage:
    python app_1_web.py
    python app_1_web.py --onnx-dir D:/models/onnx_whisper_student --int8
    python app_1_web.py --no-teacher            # student only
    python app_1_web.py --teacher D:/models/whisper-small
Then open http://127.0.0.1:7861
"""
import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import onnxruntime as ort

SR = 16000
MAX_SECONDS = 30
MIN_SECONDS = 0.3
HERE = os.path.dirname(os.path.abspath(__file__))
AUTHOR = "Ezz"


# ------------------------------------------------------------------ models
def default_threads():
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except Exception:
        pass
    n = os.cpu_count() or 4
    return n // 2 if n > 4 else n


class OnnxASR:
    def __init__(self, folder, int8=False, threads=None):
        from transformers import WhisperProcessor

        sfx = ".int8.onnx" if int8 else ".onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or default_threads()
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(os.path.join(folder, "encoder" + sfx), so, providers=prov)
        self.dec = ort.InferenceSession(os.path.join(folder, "decoder" + sfx), so, providers=prov)
        self.proc = WhisperProcessor.from_pretrained(folder)
        with open(os.path.join(folder, "onnx_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.fast = True
        self.dec_out = [self.dec.get_outputs()[0].name]
        self._warmup()

    def _warmup(self):
        try:
            f = self.proc.feature_extractor(np.zeros(SR, dtype=np.float32), sampling_rate=SR, return_tensors="np")
            h = self.enc.run(None, {"input_features": f["input_features"].astype(np.float32)})[0]
            ids = np.array([list(self.cfg["prompt_ids"])], dtype=np.int64)
            self.dec.run(None, {"decoder_input_ids": ids, "encoder_hidden_states": h})
        except Exception:
            pass

    def _step(self, ids, h, hv):
        """One decoder call. Passing the encoder output as a ready-made ORT value avoids re-copying it every step."""
        arr = np.array([ids], dtype=np.int64)
        if self.fast and hv is not None:
            try:
                return self.dec.run_with_ort_values(
                    self.dec_out, {"decoder_input_ids": ort.OrtValue.ortvalue_from_numpy(arr),
                                   "encoder_hidden_states": hv})[0].numpy()
            except Exception:
                self.fast = False
        return self.dec.run(None, {"decoder_input_ids": arr, "encoder_hidden_states": h})[0]

    def transcribe(self, wav):
        feats = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="np")["input_features"].astype(np.float32)
        h = self.enc.run(None, {"input_features": feats})[0]
        hv = None
        if self.fast:
            try:
                hv = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(h))
            except Exception:
                self.fast = False
        c = self.cfg
        ids = list(c["prompt_ids"])
        n_prompt = len(ids)
        max_new = min(int(c["max_new_tokens"]), int(len(wav) / SR * 12) + 20)
        for step in range(max_new):
            lg = self._step(ids, h, hv)[0, -1].copy()
            if c["suppress_tokens"]:
                lg[c["suppress_tokens"]] = -np.inf
            if step == 0 and c["begin_suppress_tokens"]:
                lg[c["begin_suppress_tokens"]] = -np.inf
            nxt = int(lg.argmax())
            if nxt == c["eos_token_id"]:
                break
            ids.append(nxt)
        return self.proc.tokenizer.decode(ids[n_prompt:], skip_special_tokens=True).strip()


class TeacherASR:
    def __init__(self, name_or_dir):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        torch.set_num_threads(default_threads())
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(name_or_dir, torch_dtype=self.dtype).to(self.dev).eval()
        self.proc = WhisperProcessor.from_pretrained(name_or_dir)

    def transcribe(self, wav):
        feats = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt").input_features
        with self.torch.inference_mode():
            ids = self.model.generate(feats.to(self.dev, self.dtype), language="ar", task="transcribe",
                                      num_beams=1, max_new_tokens=200)
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


# ------------------------------------------------------------------ server
import hashlib
import tempfile
from urllib.parse import parse_qs, urlparse

MAX_TOTAL = 600      # seconds of audio accepted per file; longer files are cut
CACHE = {}           # last results, so running the same audio again is instant


def load_audio(path):
    """Any audio file -> mono float32 at 16 kHz (server-side fallback for formats the browser cannot decode)."""
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    except Exception:
        import librosa

        wav, _ = librosa.load(path, sr=SR, mono=True)
    return np.ascontiguousarray(wav, dtype=np.float32)


def file_decode_ok():
    for mod in ("soundfile", "librosa"):
        try:
            __import__(mod)
            return True
        except Exception:
            pass
    return False


def decode(raw, fmt):
    if fmt == "file":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".audio") as f:
            f.write(raw)
            path = f.name
        try:
            wav = load_audio(path)
        finally:
            os.remove(path)
    else:
        wav = np.frombuffer(raw[: len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    return np.nan_to_num(wav)


def split_chunks(wav, limit=28.0, search=6.0):
    """Long audio -> pieces of <= 30 s, cut at the quietest moment near 28 s so words are not split."""
    L, fr, out, cur = int(limit * SR), int(0.1 * SR), [], 0
    while wav.size - cur > MAX_SECONDS * SR:
        a = cur + L - int(search * SR)
        seg = wav[a: cur + L]
        n = seg.size // fr
        rms = np.sqrt((seg[: n * fr].reshape(n, fr) ** 2).mean(axis=1))
        cut = a + int(rms.argmin()) * fr + fr // 2
        out.append(wav[cur:cut])
        cur = cut
    out.append(wav[cur:])
    return out


def remember(key, events):
    CACHE[key] = events
    while len(CACHE) > 8:
        CACHE.pop(next(iter(CACHE)))


def prepare(raw, fmt, emit):
    """Decode + length checks. Returns (wav, note), or None after sending an error."""
    wav = decode(raw, fmt)
    if wav.size < int(SR * MIN_SECONDS):
        emit({"type": "error", "error": f"The audio is too short. Use at least {MIN_SECONDS} seconds of speech."})
        return None
    note = ""
    if wav.size > SR * MAX_TOTAL:
        wav = wav[: SR * MAX_TOTAL]
        note = f"Audio was longer than {MAX_TOTAL // 60} min, so only the first {MAX_TOTAL // 60} min were transcribed."
    return wav, note


MODELS = []          # [(short name, asr object)]
INFO = {}
LOCK = threading.Lock()


def valid(which):
    return which == "all" or (which.isdigit() and int(which) < len(MODELS))


def stream_transcription(raw, fmt, which, emit):
    key = (hashlib.sha1(raw).hexdigest(), fmt, which)
    if key in CACHE:
        for ev in CACHE[key]:
            emit(ev)
        return
    prep = prepare(raw, fmt, emit)
    if prep is None:
        return
    wav, note = prep
    dur, chunks, events = wav.size / SR, split_chunks(wav), []
    idx = list(range(len(MODELS))) if which == "all" else [int(which)]

    def out(ev):
        events.append(ev)
        emit(ev)

    out({"type": "start", "duration": dur, "chunks": len(chunks), "note": note, "models": [MODELS[i][0] for i in idx]})
    with LOCK:
        for k, i in enumerate(idx):
            name, asr = MODELS[i]
            emit({"type": "run", "m": k})
            t0, parts = time.time(), []
            for c, ch in enumerate(chunks):
                parts.append(asr.transcribe(ch))
                if len(chunks) > 1:
                    emit({"type": "partial", "m": k, "chunk": c + 1, "chunks": len(chunks),
                          "text": " ".join(p for p in parts if p)})
            dt = time.time() - t0
            out({"type": "model", "m": k, "name": name, "text": " ".join(p for p in parts if p),
                 "time": dt, "rtf": dt / dur})
    out({"type": "done"})
    remember(key, events)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path in ("/", "/index.html"):
            self._send(200, PAGE.replace("__INFO__", json.dumps(INFO)).encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"Not found", "text/plain")

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/transcribe":
            return self._send(404, b"Not found", "text/plain")
        q = parse_qs(u.query)
        which, fmt = q.get("m", ["all"])[0], q.get("fmt", ["pcm"])[0]
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 250 * 1024 * 1024 or not valid(which):
                raise ValueError("Bad request")
            raw = self.rfile.read(n)
        except Exception as e:
            return self._send(400, str(e).encode(), "text/plain")
        # Streamed reply: one JSON object per line, so the page shows progress and results as they are ready.
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.close_connection = True

        def emit(ev):
            self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            stream_transcription(raw, fmt, which, emit)
        except (BrokenPipeError, ConnectionError):
            pass
        except Exception as e:
            try:
                emit({"type": "error", "error": f"Transcription failed: {e}"})
            except Exception:
                pass


def find_onnx_dir(arg):
    cands = [arg] if arg else [os.environ.get("ONNX_DIR"), os.path.join(HERE, "onnx_whisper_student"),
                               os.path.join(os.getcwd(), "onnx_whisper_student"), os.path.join(HERE, "onnx"), HERE]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "encoder.onnx")) and os.path.isfile(os.path.join(c, "decoder.onnx")):
            return os.path.abspath(c)
    sys.exit("Could not find encoder.onnx / decoder.onnx.\n"
             "Put the exported 'onnx_whisper_student' folder next to this file or run:\n"
             "  python app_1_web.py --onnx-dir PATH")


def main():
    global INFO
    ap = argparse.ArgumentParser(description="Arabic ASR demo (distilled Whisper student vs. teacher) - custom web UI")
    ap.add_argument("--onnx-dir", default=None)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--teacher", default="openai/whisper-small")
    ap.add_argument("--no-teacher", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    folder = find_onnx_dir(a.onnx_dir)
    print("Loading the distilled student (ONNX) from:", folder)
    MODELS.append(("Distilled Whisper student (ONNX)", OnnxASR(folder, int8=a.int8, threads=a.threads)))
    if not a.no_teacher:
        print("Loading the teacher", a.teacher, "(first run downloads ~1 GB) ...")
        try:
            MODELS.append(("Whisper teacher, zero-shot (PyTorch)", TeacherASR(a.teacher)))
        except Exception as e:
            print(f"!! Could not load the teacher ({type(e).__name__}: {str(e)[:200]})")
            print("   Continuing with the student only. Install torch, or check your internet connection.")
    INFO = {"precision": "INT8" if a.int8 else "FP32", "max_seconds": MAX_SECONDS, "author": AUTHOR,
            "models": [m[0] for m in MODELS],
            "max_total": MAX_TOTAL, "file_decode": file_decode_ok()}
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}"
    print("Ready ->", url)
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Bye")


# ------------------------------------------------------------------ front-end
PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Arabic Speech Recognition · Whisper</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;500;700&family=Noto+Naskh+Arabic:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#050d09;--card:rgba(255,255,255,.05);--line:rgba(190,255,220,.13);--txt:#eaf6ee;--mut:#86a392;
--a:#34d399;--b:#a3e635;--c:#fbbf24;--ok:#34d399;--warn:#fb923c;--bad:#f87171}
*{box-sizing:border-box;margin:0}
body{background:var(--bg);color:var(--txt);font-family:'Sora',system-ui,sans-serif;min-height:100vh;overflow-x:hidden}
.aurora{position:fixed;inset:0;z-index:-1;overflow:hidden}
.aurora i{position:absolute;width:55vmax;height:55vmax;border-radius:50%;filter:blur(95px);opacity:.34;animation:drift 24s ease-in-out infinite alternate}
.aurora i:nth-child(1){background:#059669;left:-15vmax;top:-22vmax}
.aurora i:nth-child(2){background:var(--c);right:-24vmax;top:14vmax;animation-delay:-8s;opacity:.2}
.aurora i:nth-child(3){background:var(--b);left:22vmax;bottom:-32vmax;animation-delay:-14s;opacity:.2}
@keyframes drift{to{transform:translate(8vmax,6vmax) scale(1.2) rotate(40deg)}}
.grid{position:fixed;inset:0;z-index:-1;background-image:radial-gradient(var(--line) 1.3px,transparent 1.3px);background-size:30px 30px;opacity:.55;mask-image:radial-gradient(ellipse at 50% 25%,#000,transparent 70%)}
.wrap{max-width:1180px;margin:0 auto;padding:34px 22px 28px}
header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:34px}
.brand{display:flex;align-items:center;gap:14px}
.logo{width:46px;height:46px;border-radius:50%;background:conic-gradient(from 200deg,var(--a),var(--b),var(--c),var(--a));display:grid;place-items:center;box-shadow:0 0 34px rgba(52,211,153,.5)}
.logo svg{width:24px;height:24px}
.brand b{font-size:1.05rem;letter-spacing:.02em}.brand small{display:block;color:var(--mut);font-size:.78rem}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:.76rem;padding:6px 12px;border-radius:99px;border:1px solid var(--line);background:var(--card);backdrop-filter:blur(10px);color:#c6dccd}
.chip.live{display:flex;align-items:center;gap:7px}.chip.live:before{content:"";width:7px;height:7px;border-radius:50%;background:var(--c);box-shadow:0 0 10px var(--c);animation:blink 1.8s infinite}
@keyframes blink{50%{opacity:.35}}
h1{font-size:clamp(2.6rem,7.2vw,5.4rem);line-height:1.02;letter-spacing:-.035em;font-weight:700;max-width:14ch}
h1 span{background:linear-gradient(90deg,var(--a),var(--b),var(--c),#fb923c,var(--a));background-size:300% 100%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 7s linear infinite}
@keyframes flow{to{background-position:300% 0}}
.sub{color:var(--mut);margin:16px 0 30px;max-width:62ch;line-height:1.6}
.cols{display:grid;grid-template-columns:5fr 6fr;gap:20px}
@media(max-width:900px){.cols{grid-template-columns:1fr}}
.card{position:relative;border:1px solid var(--line);background:var(--card);backdrop-filter:blur(18px);border-radius:24px;padding:24px;overflow:hidden}
.card:before{content:"";position:absolute;inset:0;border-radius:inherit;padding:1px;background:linear-gradient(140deg,rgba(52,211,153,.5),transparent 40%,rgba(251,191,36,.4));-webkit-mask:linear-gradient(#000 0 0) content-box,linear-gradient(#000 0 0);-webkit-mask-composite:xor;mask-composite:exclude;pointer-events:none}
.ct{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;gap:10px}
.ct h3{font-size:.8rem;font-weight:500;letter-spacing:.14em;text-transform:uppercase;color:var(--mut)}
.seg{display:flex;flex-wrap:wrap;gap:6px;padding:5px;border:1px solid var(--line);border-radius:14px;background:rgba(0,0,0,.25);margin-bottom:16px}
.seg button{flex:1;min-width:120px;font:500 .76rem 'Sora';padding:9px 10px;border:0;border-radius:10px;background:transparent;color:var(--mut);cursor:pointer;transition:.2s}
.seg button.on{background:linear-gradient(90deg,rgba(52,211,153,.28),rgba(251,191,36,.22));color:var(--txt);box-shadow:0 0 0 1px rgba(52,211,153,.45) inset}
.stage{height:140px;border-radius:18px;background:rgba(0,0,0,.3);border:1px solid var(--line);position:relative;overflow:hidden;cursor:pointer}
.stage canvas{width:100%;height:100%;display:block}
.stage .hint{position:absolute;inset:0;display:grid;place-items:center;text-align:center;color:var(--mut);font-size:.86rem;pointer-events:none;line-height:1.6;transition:opacity .3s}
.stage.drag{border-color:var(--a);box-shadow:0 0 0 3px rgba(52,211,153,.25) inset}
.timer{position:absolute;right:12px;top:10px;font-variant-numeric:tabular-nums;font-size:.8rem;color:#c6dccd}
.controls{display:flex;align-items:center;justify-content:center;gap:18px;margin:24px 0 18px}
.mic{position:relative;width:86px;height:86px;border-radius:50%;border:0;cursor:pointer;color:#04140c;background:linear-gradient(135deg,var(--a),var(--b));box-shadow:0 10px 40px rgba(52,211,153,.45);transition:transform .2s}
.mic:hover{transform:scale(1.06)}.mic svg{width:34px;height:34px}
.mic:before,.mic:after{content:"";position:absolute;inset:0;border-radius:50%;border:2px solid var(--c);opacity:0}
.mic.rec{color:#fff;background:linear-gradient(135deg,var(--bad),var(--warn));box-shadow:0 10px 44px rgba(248,113,113,.55)}
.mic.rec:before{animation:ring 1.6s infinite}.mic.rec:after{animation:ring 1.6s .8s infinite}
@keyframes ring{from{opacity:.9;transform:scale(1)}to{opacity:0;transform:scale(1.9)}}
.ib{width:50px;height:50px;border-radius:50%;border:1px solid var(--line);background:var(--card);color:var(--txt);cursor:pointer;display:grid;place-items:center;transition:.2s}
.ib:hover:not(:disabled){border-color:var(--a);background:rgba(52,211,153,.12)}.ib:disabled{opacity:.35;cursor:default}.ib svg{width:20px;height:20px}
.go{width:100%;padding:15px;border:0;border-radius:16px;font:600 1rem 'Sora';color:#06140c;cursor:pointer;background:linear-gradient(90deg,var(--a),var(--b),var(--c));background-size:200% 100%;transition:.3s;box-shadow:0 8px 30px rgba(52,211,153,.22)}
.go:hover:not(:disabled){background-position:100% 0;transform:translateY(-1px)}.go:disabled{opacity:.4;cursor:default}
.meta{display:flex;justify-content:space-between;color:var(--mut);font-size:.8rem;margin-top:12px;min-height:1.2em}
.out{min-height:210px;border-radius:18px;background:rgba(0,0,0,.3);border:1px solid var(--line);padding:14px;position:relative;display:grid;gap:12px}
.rc{border:1px solid var(--line);border-radius:14px;padding:14px 18px;background:rgba(255,255,255,.03);animation:pop .4s}
.rn{font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;color:var(--c);margin-bottom:6px}
.t{direction:rtl;text-align:right;font-family:'Noto Naskh Arabic','Segoe UI',serif;font-size:1.65rem;line-height:1.95;word-break:break-word;min-height:2em}
.t.ph{color:rgba(255,255,255,.22);font-size:1.1rem;direction:ltr;text-align:left;font-family:'Sora'}
.caret:after{content:"";display:inline-block;width:3px;height:1.4em;background:var(--b);vertical-align:middle;margin-right:4px;animation:blink .8s infinite}
.load{position:absolute;inset:0;border-radius:inherit;display:none;place-items:center;background:rgba(5,13,9,.78);backdrop-filter:blur(4px);text-align:center}
.load.on{display:grid;align-content:center;gap:12px}.load small{color:var(--mut);font-size:.8rem}
.bars{display:flex;gap:5px;align-items:center;height:40px;justify-content:center}
.bars i{width:5px;border-radius:3px;background:linear-gradient(var(--b),var(--c));animation:eq 1s ease-in-out infinite}
.bars i:nth-child(2){animation-delay:.12s}.bars i:nth-child(3){animation-delay:.24s}.bars i:nth-child(4){animation-delay:.36s}.bars i:nth-child(5){animation-delay:.48s}
@keyframes eq{0%,100%{height:8px}50%{height:38px}}
.tools{display:flex;gap:8px}.tb{font:500 .78rem 'Sora';padding:7px 13px;border-radius:99px;border:1px solid var(--line);background:var(--card);color:var(--txt);cursor:pointer;transition:.2s}
.tb:hover:not(:disabled){border-color:var(--a);color:var(--a)}.tb:disabled{opacity:.35;cursor:default}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:16px}
.st{border:1px solid var(--line);border-radius:16px;padding:14px;background:rgba(0,0,0,.22);animation:pop .4s}
.st .v{font-size:1.4rem;font-weight:700;font-variant-numeric:tabular-nums}.st .l{font-size:.7rem;color:var(--mut);margin-top:3px;letter-spacing:.03em;line-height:1.4}
.st.rtf .v{color:var(--ok)}.st.slow .v{color:var(--warn)}
.note{margin-top:12px;padding:11px 14px;border-radius:12px;font-size:.85rem;border:1px solid rgba(251,191,36,.35);background:rgba(251,191,36,.08);color:#fde68a;display:none}
.note.err{border-color:rgba(248,113,113,.4);background:rgba(248,113,113,.09);color:#fecaca}.note.on{display:block}
.hist{margin-top:20px}.hist .ct{margin-bottom:12px}
.hi{display:flex;justify-content:space-between;gap:16px;padding:13px 16px;border:1px solid var(--line);border-radius:14px;background:var(--card);margin-bottom:8px;cursor:pointer;transition:.2s;animation:pop .4s}
.hi:hover{border-color:var(--a);transform:translateX(3px)}
.hi p{direction:rtl;font-family:'Noto Naskh Arabic',serif;font-size:1.05rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;flex:1}.hi span{color:var(--mut);font-size:.76rem;white-space:nowrap;align-self:center}
@keyframes pop{from{opacity:0;transform:translateY(8px)}}
footer{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-top:34px;padding-top:18px;border-top:1px solid var(--line);color:var(--mut);font-size:.82rem}
footer b{color:var(--txt)}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

.up{width:100%;margin-bottom:10px;padding:13px;border-radius:16px;border:1.5px dashed rgba(52,211,153,.55);background:rgba(52,211,153,.07);color:var(--txt);font-weight:600;font-size:.92rem;font-family:inherit;cursor:pointer;transition:.2s}
.up:hover{background:rgba(52,211,153,.17);border-color:var(--a)}
#drop{position:fixed;inset:14px;z-index:50;display:none;place-items:center;background:rgba(4,8,14,.86);backdrop-filter:blur(8px);font-size:1.6rem;font-weight:700;border:3px dashed var(--a);border-radius:28px;pointer-events:none}
#drop.on{display:grid}
</style></head><body>
<div class="aurora"><i></i><i></i><i></i></div><div class="grid"></div>
<div id="drop">Drop audio files to transcribe</div>
<div class="wrap">
<header>
 <div class="brand"><div class="logo"><svg viewBox="0 0 24 24" fill="none" stroke="#04140c" stroke-width="2.4" stroke-linecap="round"><path d="M3 12v0M7 8v8M11 4v16M15 7v10M19 10v4M22 12v0"/></svg></div>
 <div><b>Distilled Whisper · Arabic ASR</b><small>Waheed et al., ACL 2024</small></div></div>
 <div class="chips"><span class="chip live">Local · offline</span><span class="chip" id="c1"></span><span class="chip">ONNX Runtime · CPU</span><span class="chip">16 kHz mono</span></div>
</header>
<h1>Arabic Speech Recognition <span>Whisper</span></h1>
<p class="sub">Compare a distilled Whisper student with its zero-shot teacher on the same clip. The student runs on this computer through ONNX Runtime, so expect a few seconds per clip.</p>

<div class="cols">
 <section class="card">
  <div class="ct"><h3>Audio input</h3><span class="chip" id="state">Idle</span></div>
  <div class="seg" id="seg"></div>
  <div class="stage" id="stage"><canvas id="cv"></canvas><div class="timer" id="timer"></div>
   <div class="hint" id="hint"><div>Press the mic to record<br>or drag &amp; drop audio files anywhere</div></div></div>
  <input type="file" id="file" accept="audio/*,video/*,.mp3,.wav,.m4a,.ogg,.oga,.opus,.flac,.aac,.wma,.webm,.mp4,.amr" multiple hidden>
  <div class="controls">
   <button class="ib" id="play" disabled title="Play"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg></button>
   <button class="mic" id="mic" title="Record"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="9" y="3" width="6" height="12" rx="3" fill="currentColor"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg></button>
   <button class="ib" id="clr" disabled title="Clear"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/></svg></button>
  </div>
  <button class="up" id="up">⬆ Upload audio file(s)</button>
  <button class="go" id="go" disabled>Transcribe</button>
  <div class="meta"><span id="m1"></span><span id="mx"></span></div>
 </section>

 <section class="card">
  <div class="ct"><h3>Transcription</h3><div class="tools"><button class="tb" id="cp" disabled>Copy</button><button class="tb" id="dl" disabled>Save .txt</button></div></div>
  <div class="out"><div id="res"></div>
   <div class="load" id="load"><div class="bars"><i></i><i></i><i></i><i></i><i></i></div><small id="lt">Transcribing…</small></div></div>
  <div class="note" id="note"></div>
  <div class="stats" id="stats"></div>
 </section>
</div>

<div class="hist" id="hist" style="display:none"><div class="ct"><h3>Session history</h3></div><div id="hl"></div></div>
<footer><span><b id="au"></b></span><span>Student: distilled Whisper (Waheed et al., ACL 2024) · Teacher: openai/whisper-small · greedy decoding</span></footer>
</div>

<script>
const INFO=__INFO__, SR=16000, $=id=>document.getElementById(id);
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('c1').textContent=INFO.precision; $('au').textContent=INFO.author;
$('mx').textContent='Any length · up to '+Math.round(INFO.max_total/60)+' min';
const MULTI=INFO.models.length>1; let choice=MULTI?'all':'0', lastResults=[];
(function(){const opts=INFO.models.map((n,i)=>[String(i),n]);if(MULTI)opts.push(['all','Compare all models']);
  opts.forEach(([v,n])=>{const b=document.createElement('button');b.textContent=n;b.dataset.v=v;if(v===choice)b.className='on';
    b.onclick=()=>{choice=v;[...$('seg').children].forEach(x=>x.className=x.dataset.v===v?'on':'')};$('seg').appendChild(b)})})();

const cv=$('cv'), g=cv.getContext('2d'); let W,H;
function fit(){const r=devicePixelRatio||1;W=cv.clientWidth*r;H=cv.clientHeight*r;cv.width=W;cv.height=H}
addEventListener('resize',()=>{fit();drawIdle()});fit();
const HINT=$('hint').innerHTML;
let wav=null, blob=null, peaks=null, blobUrl=null, audioEl=null, rec=null, ctx=null, an=null, raf=0, t0=0, tick=0, mode='idle', busy=false, fname='';
const grad=()=>{const l=g.createLinearGradient(0,0,W,0);l.addColorStop(0,'#34d399');l.addColorStop(.55,'#a3e635');l.addColorStop(1,'#fbbf24');return l};
function setState(s,t){mode=s;$('state').textContent=t}
function drawIdle(){cancelAnimationFrame(raf);if(mode==='rec')return;if(peaks){drawPeaks(0);return}
  g.clearRect(0,0,W,H);g.strokeStyle='rgba(255,255,255,.15)';g.lineWidth=2;g.beginPath();g.moveTo(0,H/2);g.lineTo(W,H/2);g.stroke()}
function drawPeaks(p){g.clearRect(0,0,W,H);const n=peaks.length,bw=W/n,gr=grad();
  for(let i=0;i<n;i++){const h=Math.max(3,peaks[i]*H*.86);g.fillStyle=i/n<=p?gr:'rgba(255,255,255,.22)';
    g.beginPath();g.roundRect(i*bw+bw*.18,(H-h)/2,bw*.64,h,bw*.3);g.fill()}}
function mkPeaks(a){const n=Math.min(110,Math.floor(cv.clientWidth/6)),s=Math.max(1,Math.floor(a.length/n)),o=[];let mx=1e-6;
  for(let i=0;i<n;i++){let m=0;for(let j=i*s;j<(i+1)*s&&j<a.length;j++){const v=Math.abs(a[j]);if(v>m)m=v}o.push(m);mx=Math.max(mx,m)}return o.map(v=>v/mx)}
function live(){const d=new Uint8Array(an.frequencyBinCount);(function loop(){an.getByteTimeDomainData(d);
  g.clearRect(0,0,W,H);const n=90,bw=W/n,gr=grad();
  for(let i=0;i<n;i++){let m=0;const s=Math.floor(d.length/n);for(let j=0;j<s;j++)m=Math.max(m,Math.abs(d[i*s+j]-128)/128);
    const h=Math.max(4,Math.min(1,m*2.2)*H*.9);g.fillStyle=gr;g.beginPath();g.roundRect(i*bw+bw*.2,(H-h)/2,bw*.6,h,bw*.3);g.fill()}
  raf=requestAnimationFrame(loop)})()}

async function toWav(buf){const ac=new (window.AudioContext||window.webkitAudioContext)();const dec=await ac.decodeAudioData(buf.slice(0));ac.close();
  const off=new OfflineAudioContext(1,Math.max(1,Math.ceil(dec.duration*SR)),SR),s=off.createBufferSource();
  s.buffer=dec;s.connect(off.destination);s.start();return (await off.startRendering()).getChannelData(0)}
function pcm16(a){const o=new Int16Array(a.length);for(let i=0;i<a.length;i++){const v=Math.max(-1,Math.min(1,a[i]));o[i]=v<0?v*32768:v*32767}return o.buffer}
async function readNdjson(r,cb){const rd=r.body.getReader(),dec=new TextDecoder();let buf='';
  for(;;){const {done,value}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let k;
    while((k=buf.indexOf('\n'))>=0){const l=buf.slice(0,k).trim();buf=buf.slice(k+1);if(l)cb(JSON.parse(l))}}}
function note(t,err){const n=$('note');n.textContent=t;n.className='note'+(t?' on':'')+(err?' err':'')}
function type(el,text){el.classList.remove('ph');el.classList.add('caret');el.textContent='';let i=0;const step=Math.max(1,Math.ceil(text.length/90));
  const iv=setInterval(()=>{i+=step;el.textContent=text.slice(0,i);if(i>=text.length){clearInterval(iv);el.classList.remove('caret')}},22)}
function setText(el,text){el.classList.remove('ph','caret');el.textContent=text}
function count(el,to,dec,suf){const t=performance.now();(function f(n){const p=Math.min(1,(n-t)/700);el.textContent=(to*(1-Math.pow(1-p,3))).toFixed(dec)+suf;if(p<1)requestAnimationFrame(f)})(t)}

const PLAY='<svg viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>',PAUSE='<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h4v14H7zM13 5h4v14h-4z"/></svg>';
async function load(b,name){
  setState('busy','Decoding…');blob=b;fname=name||'audio';wav=peaks=null;
  if(blobUrl)URL.revokeObjectURL(blobUrl);blobUrl=URL.createObjectURL(b);audioEl=new Audio(blobUrl);
  audioEl.onended=()=>{if(peaks)drawPeaks(0);$('play').innerHTML=PLAY};
  try{wav=await toWav(await b.arrayBuffer());peaks=mkPeaks(wav);$('hint').style.opacity=0;drawPeaks(0);
    $('m1').textContent=fname+' · '+(wav.length/SR).toFixed(1)+' s'}
  catch(e){ // browser cannot decode this format: let the server try (needs soundfile or librosa)
    if(!INFO.file_decode){note('This browser cannot decode that file type. Convert it to WAV or MP3, or install soundfile/librosa for server-side decoding.',1);setState('idle','Idle');return false}
    g.clearRect(0,0,W,H);$('hint').firstChild.textContent=fname+' · will be decoded by the server';$('hint').style.opacity=1;$('m1').textContent=fname}
  ['go','play','clr'].forEach(i=>$(i).disabled=false);setState('idle','Ready');$('timer').textContent='';return true}
$('play').onclick=()=>{if(!audioEl)return;if(audioEl.paused){audioEl.play().catch(()=>{});$('play').innerHTML=PAUSE;
  (function f(){if(audioEl.paused)return;if(peaks)drawPeaks(audioEl.currentTime/audioEl.duration);requestAnimationFrame(f)})()}else{audioEl.pause();$('play').innerHTML=PLAY}};

$('mic').onclick=async()=>{
  if(mode==='rec'){rec.stop();return}
  if(busy)return;
  try{const st=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true}});
    ctx=new AudioContext();an=ctx.createAnalyser();an.fftSize=1024;ctx.createMediaStreamSource(st).connect(an);
    const ch=[];rec=new MediaRecorder(st);rec.ondataavailable=e=>ch.push(e.data);
    rec.onstop=async()=>{clearInterval(tick);cancelAnimationFrame(raf);st.getTracks().forEach(t=>t.stop());ctx.close();
      $('mic').classList.remove('rec');mode='idle';if(await load(new Blob(ch,{type:rec.mimeType}),'Recording'))transcribe()};
    rec.start();mode='rec';setState('rec','Recording');$('mic').classList.add('rec');$('hint').style.opacity=0;peaks=null;note('');
    t0=Date.now();tick=setInterval(()=>{const s=(Date.now()-t0)/1000;$('timer').textContent=s.toFixed(1)+' s';if(s>=INFO.max_total)rec.stop()},100);live();
  }catch(e){note('Microphone unavailable: '+e.message,1)}};

// ---- uploading existing files: button, click on the waveform area, or drag & drop anywhere on the page
async function handle(fs){fs=[...fs].filter(f=>f.size);if(!fs.length)return;
  if(busy||mode==='rec'){note('Please wait for the current job to finish.',1);return}
  for(const f of fs){if(await load(f,f.name))await transcribe()}}
$('up').onclick=()=>{if(!busy&&mode!=='rec')$('file').click()};
$('stage').onclick=()=>{if(!busy&&mode!=='rec')$('file').click()};
$('file').onchange=e=>{const fs=[...e.target.files];e.target.value='';handle(fs)};
let dc=0;const isFiles=e=>e.dataTransfer&&[...e.dataTransfer.types].includes('Files');
addEventListener('dragenter',e=>{if(isFiles(e)){e.preventDefault();dc++;$('drop').classList.add('on')}});
addEventListener('dragleave',e=>{if(isFiles(e)){dc--;if(dc<=0){dc=0;$('drop').classList.remove('on')}}});
addEventListener('dragover',e=>{if(isFiles(e))e.preventDefault()});
addEventListener('drop',e=>{if(isFiles(e)){e.preventDefault();dc=0;$('drop').classList.remove('on');handle(e.dataTransfer.files)}});

$('clr').onclick=()=>{if(busy)return;if(audioEl)audioEl.pause();wav=blob=peaks=audioEl=null;$('hint').innerHTML=HINT;$('hint').style.opacity=1;
  ['go','play','clr','cp','dl'].forEach(i=>$(i).disabled=true);$('m1').textContent='';$('timer').textContent='';resetUI();note('');drawIdle()};
$('go').onclick=()=>transcribe();
$('cp').onclick=async()=>{await navigator.clipboard.writeText(joined());$('cp').textContent='Copied ✓';setTimeout(()=>$('cp').textContent='Copy',1400)};
$('dl').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([joined()],{type:'text/plain;charset=utf-8'}));a.download=(fname.replace(/\.[^.]+$/,'')||'transcript')+'.txt';a.click()};
addEventListener('keydown',e=>{if(e.code==='Space'&&e.target===document.body){e.preventDefault();$('mic').click()}});

const joined=()=>lastResults.length>1?lastResults.map(r=>r.name+':\n'+r.text).join('\n\n'):(lastResults[0]||{}).text||'';
function placeholder(){$('res').innerHTML='<div class="rc"><div class="t ph">The text appears here, right to left…</div></div>'}
function resetUI(){placeholder();$('stats').innerHTML='';lastResults=[]}
function addHistory(results,dur){const e=document.createElement('div');e.className='hi';e.innerHTML='<p></p><span></span>';
  e.firstChild.textContent=results[0].text;e.lastChild.textContent=fname+' · '+dur.toFixed(1)+' s · '+results.length+' model'+(results.length>1?'s':'');
  e.onclick=()=>{lastResults=results;$('res').innerHTML='';results.forEach(r=>{const c=document.createElement('div');c.className='rc';c.innerHTML='<div class="rn"></div><div class="t"></div>';
    c.firstChild.textContent=r.name;c.lastChild.textContent=r.text;$('res').appendChild(c)});$('cp').disabled=$('dl').disabled=false};
  $('hl').prepend(e);$('hist').style.display='block'}

async function transcribe(){
  if(busy||(!wav&&!blob))return;busy=true;note('');lastResults=[];
  $('load').classList.add('on');$('go').disabled=true;$('cp').disabled=$('dl').disabled=true;setState('busy','Transcribing…');
  let body,url='/api/transcribe?m='+choice+'&fmt=';
  if(wav){body=pcm16(wav.length>SR*INFO.max_total?wav.slice(0,SR*INFO.max_total):wav);url+='pcm'}else{body=blob;url+='file'}
  let chunks=1,cards=[],names=[],dur=0;const hide=()=>$('load').classList.remove('on');
  try{const r=await fetch(url,{method:'POST',body});if(!r.ok)throw new Error(await r.text());
    await readNdjson(r,ev=>{
      if(ev.type==='start'){chunks=ev.chunks;dur=ev.duration;names=ev.models;if(ev.note)note(ev.note);$('res').innerHTML='';
        cards=names.map(n=>{const c=document.createElement('div');c.className='rc';c.innerHTML='<div class="rn"></div><div class="t ph">Waiting…</div>';
          c.firstChild.textContent=n;$('res').appendChild(c);return c.lastChild});
        $('stats').innerHTML='<div class="st"><div class="v">'+dur.toFixed(1)+' s</div><div class="l">AUDIO LENGTH'+(chunks>1?'<br>'+chunks+' segments':'')+'</div></div>'}
      else if(ev.type==='run'){setState('busy','Running model '+(ev.m+1)+'/'+names.length+'…')}
      else if(ev.type==='partial'){hide();setText(cards[ev.m],ev.text);setState('busy','Model '+(ev.m+1)+'/'+names.length+' · segment '+ev.chunk+'/'+ev.chunks)}
      else if(ev.type==='model'){hide();lastResults.push(ev);const tx=ev.text||'(no speech detected)';
        if(chunks>1)setText(cards[ev.m],tx);else type(cards[ev.m],tx);
        $('stats').insertAdjacentHTML('beforeend','<div class="st '+(ev.rtf<1?'rtf':'slow')+'"><div class="v">'+ev.time.toFixed(2)+' s</div><div class="l">'+esc(ev.name)+'<br>Real-time factor '+ev.rtf.toFixed(2)+'x</div></div>')}
      else if(ev.type==='done'){if(lastResults.some(x=>x.text)){$('cp').disabled=$('dl').disabled=false;addHistory(lastResults.slice(),dur)}}
      else if(ev.type==='error'){hide();note(ev.error,1);placeholder()}})
  }catch(e){note('Could not reach the local server: '+e.message,1)}
  hide();$('go').disabled=false;setState('idle','Ready');busy=false}
placeholder();drawIdle();
</script></body></html>
"""

if __name__ == "__main__":
    main()
