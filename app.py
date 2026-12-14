#!/usr/bin/env python3
"""
Arabic ASR local demo - Paper 2: knowledge-distilled Whisper student (Waheed et al., ACL 2024).

Like the notebook demo, every clip can be transcribed by TWO models and compared:
  * the distilled student, from the exported ONNX files (no PyTorch needed for this one), and
  * the zero-shot teacher openai/whisper-small, run with PyTorch + transformers
    (downloaded once from Hugging Face, ~1 GB, then cached; or pass a local folder with --teacher).
If PyTorch or the teacher weights are not available the app falls back to the student only.

Folder layout expected (this is what the notebook's ONNX export cell produced):
    onnx_whisper_student/
        encoder.onnx, decoder.onnx, onnx_config.json
        preprocessor_config.json, tokenizer.json, vocab.json, merges.txt, normalizer.json, ...

Usage:
    pip install -r requirements.txt
    python app.py                         # looks for ./onnx_whisper_student next to this file
    python app.py --onnx-dir D:/models/onnx_whisper_student
    python app.py --int8                  # only if you exported encoder.int8.onnx / decoder.int8.onnx
    python app.py --no-teacher            # student only (fast start, no PyTorch / download needed)
    python app.py --teacher D:/models/whisper-small   # teacher from a local folder

Note: the exported decoder has no KV cache (simple greedy loop), so CPU decoding takes several seconds
per clip. That is expected - the ONNX export is for portability, not for speed records.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import onnxruntime as ort

SR = 16000
MAX_SECONDS = 30          # Whisper's encoder always works on one 30 s window
MIN_SECONDS = 0.3
HERE = os.path.dirname(os.path.abspath(__file__))
AUTHOR = "Ezz"            # shown at the bottom-left of the page


# --------------------------------------------------------------------------------------
# Model (same logic as the infer_onnx.py written by the notebook: greedy decoding)
# --------------------------------------------------------------------------------------
def default_threads():
    """Physical cores usually beat logical (hyper-threaded) cores for ONNX Runtime."""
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
        self._warmup()

    def _warmup(self):
        """First ONNX run is slow (graph setup). Pay that cost at startup, not on the first click."""
        try:
            f = self.proc.feature_extractor(np.zeros(SR, dtype=np.float32), sampling_rate=SR, return_tensors="np")
            h = self.enc.run(None, {"input_features": f["input_features"].astype(np.float32)})[0]
            ids = np.array([list(self.cfg["prompt_ids"])], dtype=np.int64)
            self.dec.run(None, {"decoder_input_ids": ids, "encoder_hidden_states": h})
        except Exception:
            pass

    def transcribe(self, wav):
        """wav: 1-D float32 numpy array, 16 kHz mono, <= 30 s."""
        feats = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="np")["input_features"].astype(np.float32)
        h = self.enc.run(None, {"input_features": feats})[0]
        c = self.cfg
        ids = list(c["prompt_ids"])
        n_prompt = len(ids)
        # Safety cap so silence / noise cannot make the (cache-less) decoder loop for 200 steps.
        # ~12 tokens per second of audio is far above normal Arabic speech.
        max_new = min(int(c["max_new_tokens"]), int(len(wav) / SR * 12) + 20)
        for step in range(max_new):
            lg = self.dec.run(
                None,
                {"decoder_input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": h},
            )[0][0, -1].copy()
            if c["suppress_tokens"]:
                lg[c["suppress_tokens"]] = -np.inf
            if step == 0 and c["begin_suppress_tokens"]:
                lg[c["begin_suppress_tokens"]] = -np.inf
            nxt = int(lg.argmax())
            if nxt == c["eos_token_id"]:
                break
            ids.append(nxt)
        return self.proc.tokenizer.decode(ids[n_prompt:], skip_special_tokens=True).strip()


# --------------------------------------------------------------------------------------
# Teacher (zero-shot Whisper-small, PyTorch): same decoding as the notebook
# --------------------------------------------------------------------------------------
class TeacherASR:
    def __init__(self, name_or_dir):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(name_or_dir, torch_dtype=self.dtype).to(self.dev).eval()
        self.proc = WhisperProcessor.from_pretrained(name_or_dir)

    def transcribe(self, wav):
        """wav: 1-D float32 numpy array, 16 kHz mono, <= 30 s. Greedy decoding, Arabic, as in the notebook."""
        feats = self.proc.feature_extractor(wav, sampling_rate=SR, return_tensors="pt").input_features
        with self.torch.no_grad():
            ids = self.model.generate(
                feats.to(self.dev, self.dtype), language="ar", task="transcribe", num_beams=1, max_new_tokens=200
            )
        return self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()


# --------------------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------------------
def load_audio(path):
    """Any audio file -> mono float32 at 16 kHz."""
    try:
        import soundfile as sf

        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    except Exception:  # e.g. mp3 / m4a that soundfile cannot read
        import librosa

        wav, _ = librosa.load(path, sr=SR, mono=True)
    return np.ascontiguousarray(wav, dtype=np.float32)


# --------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --ink: #0f2a33;
    --teal: #0e7c86;
    --teal-dark: #0a5f67;
    --mist: #eef3f4;
    --line: #d5e0e3;
    --muted: #5b7078;
    --amber: #e0a526;
}
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    font-family: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif !important;
    background: #fff !important;
}
body { background: var(--mist) !important; }

/* ---------- header ---------- */
#hero {
    background: var(--ink);
    color: #fff;
    border-radius: 14px;
    padding: 28px 32px 26px;
    margin-bottom: 18px;
    border-bottom: 4px solid var(--amber);
}
#hero h1 { margin: 0 0 6px; font-size: 1.85rem; font-weight: 600; letter-spacing: -0.01em; color: #fff; }
#hero p { margin: 0 0 16px; color: #b9cdd2; font-size: 1rem; max-width: 66ch; line-height: 1.5; }
#hero .chips { display: flex; flex-wrap: wrap; gap: 8px; }
#hero .chip {
    font-size: 0.8rem;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.18);
    color: #e3eef0;
}

/* ---------- panels ---------- */
.panel {
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    background: #fff !important;
    padding: 18px !important;
}
.panel-title { font-size: 1.05rem; font-weight: 600; color: var(--ink); margin: 0 0 2px; }
.panel-hint { font-size: 0.9rem; color: var(--muted); margin: 0 0 12px; }

/* ---------- buttons ---------- */
#go-btn {
    background: var(--teal) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    min-height: 46px;
}
#go-btn:hover { background: var(--teal-dark) !important; }
#clear-btn {
    border-radius: 10px !important;
    min-height: 46px;
    border: 1px solid var(--line) !important;
    background: #fff !important;
    color: var(--ink) !important;
}
button:focus-visible, textarea:focus-visible {
    outline: 3px solid var(--amber) !important;
    outline-offset: 2px;
}

/* ---------- transcript ---------- */
.transcript textarea {
    font-family: 'IBM Plex Sans Arabic', 'Segoe UI', Tahoma, sans-serif !important;
    font-size: 1.35rem !important;
    line-height: 2 !important;
    color: var(--ink) !important;
    background: var(--mist) !important;
    border-radius: 10px !important;
}

/* ---------- stats ---------- */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin-top: 4px; }
.stat { border: 1px solid var(--line); border-radius: 10px; padding: 10px 14px; background: #fff; }
.stat .v { font-size: 1.35rem; font-weight: 600; color: var(--ink); }
.stat .l { font-size: 0.8rem; color: var(--muted); margin-top: 2px; line-height: 1.35; }
.stat.good .v { color: var(--teal-dark); }
.notice {
    border-left: 4px solid var(--amber);
    background: #fff8e6;
    color: #5c4300;
    padding: 10px 14px;
    border-radius: 6px;
    font-size: 0.92rem;
    margin-top: 8px;
}
.notice.err { border-left-color: #c0392b; background: #fdecea; color: #7a1f16; }

/* ---------- footer ---------- */
#foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    text-align: left;
    color: var(--muted);
    font-size: 0.85rem;
    margin-top: 18px;
    padding: 14px 4px 6px;
    border-top: 1px solid var(--line);
}
#foot .by { font-weight: 600; color: var(--ink); font-size: 0.95rem; }
#foot .about { text-align: right; }

@media (max-width: 720px) {
    #hero { padding: 22px 20px; }
    #foot { flex-direction: column; align-items: flex-start; gap: 4px; }
    #foot .about { text-align: left; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
"""

FORCE_LIGHT_JS = "() => { document.body.classList.remove('dark'); }"
COMPARE = "Compare all models"


def short_name(label):
    return label.replace("Paper 2 - ", "")


def stats_html(dur=None, rows=None, note="", message="", error=False):
    """Readouts: audio length, then processing time + real-time factor for each model that ran."""
    if message:
        cls = "notice err" if error else "notice"
        return f'<div class="{cls}">{message}</div>'
    if dur is None:
        cards = (
            '<div class="stat"><div class="v">-</div><div class="l">Audio length</div></div>'
            '<div class="stat"><div class="v">-</div><div class="l">Processing time</div></div>'
        )
    else:
        cards = f'<div class="stat"><div class="v">{dur:.1f} s</div><div class="l">Audio length</div></div>'
        for name, dt in rows or []:
            rtf = dt / dur
            good = " good" if rtf < 1 else ""
            cards += (
                f'<div class="stat{good}"><div class="v">{dt:.2f} s</div>'
                f'<div class="l">{name}<br>Real-time factor {rtf:.2f}x</div></div>'
            )
    html = f'<div class="stats">{cards}</div>'
    if note:
        html += f'<div class="notice">{note}</div>'
    return html


def build_ui(models, int8=False):
    """models: {label: asr_object}. Adds a 'Compare all models' choice when there is more than one."""
    import gradio as gr

    names = list(models)                       # full labels (keys of `models`)
    shown = {n: short_name(n) for n in names}  # labels shown on the page
    by_shown = {v: k for k, v in shown.items()}
    choices = [shown[n] for n in names] + ([COMPARE] if len(names) > 1 else [])
    default = choices[-1]
    n_models = len(names)

    def chosen_names(choice):
        return names if choice == COMPARE else [by_shown[choice]]

    def visibility(choice):
        ch = chosen_names(choice)
        return [gr.update(visible=(n in ch)) for n in names]

    cache = {}

    def _run(audio_path, choice, auto):
        def blank(msg, error=False):
            return [gr.update(value="") for _ in names] + [stats_html(message=msg, error=error)]

        if audio_path is None:
            if auto:  # audio was just cleared: leave the screen alone
                return [gr.update() for _ in names] + [gr.update()]
            return blank("No audio yet. Record with the microphone or upload a file, then select Transcribe.")
        try:
            key = (audio_path, os.path.getmtime(audio_path), choice)
        except OSError:
            key = None
        if key is not None and key in cache:  # same recording and model again: instant
            return cache[key]
        try:
            wav = load_audio(audio_path)
        except Exception as e:
            return blank(f"Could not read the audio file: {e}", True)
        if wav.size < int(SR * MIN_SECONDS):
            return blank(f"The audio is too short. Use at least {MIN_SECONDS} seconds of speech.", True)
        note = ""
        if wav.size > SR * MAX_SECONDS:
            wav = wav[: SR * MAX_SECONDS]
            note = f"Audio was longer than {MAX_SECONDS} s, so only the first {MAX_SECONDS} s were transcribed."
        dur = wav.size / SR
        chosen = chosen_names(choice)
        texts, rows = {}, []
        try:
            for n in chosen:
                t0 = time.time()
                texts[n] = models[n].transcribe(wav)
                rows.append((shown[n], time.time() - t0))
        except Exception as e:
            return blank(f"Transcription failed: {e}", True)
        result = [gr.update(value=texts.get(n, ""), visible=(n in chosen)) for n in names]
        result.append(stats_html(dur=dur, rows=rows, note=note))
        if key is not None:
            cache.clear()
            cache[key] = result
        return result

    def run(audio_path, choice):
        return _run(audio_path, choice, auto=False)

    def auto_run(audio_path, choice):
        return _run(audio_path, choice, auto=True)

    def clear():
        return [None] + [gr.update(value="") for _ in names] + [stats_html()]

    precision = "INT8" if int8 else "FP32"
    chip_list = ["Distilled Whisper student (Waheed et al., ACL 2024)", "ONNX Runtime on CPU", precision]
    if n_models > 1:
        chip_list.append("Teacher: Whisper small, zero-shot")
    chip_list += ["16 kHz mono", f"Up to {MAX_SECONDS} s"]
    chips = "".join(f'<span class="chip">{c}</span>' for c in chip_list)

    style = dict(css=CSS, js=FORCE_LIGHT_JS)
    try:
        style["theme"] = gr.themes.Base(primary_hue="teal", neutral_hue="slate", radius_size="lg")
    except Exception:
        pass
    # Gradio 6 moved css/theme/js from Blocks() to launch(); older versions still take them in Blocks().
    new_api = int(gr.__version__.split(".")[0]) >= 6
    demo_ctx = gr.Blocks(title="Arabic Speech Recognition - distilled Whisper") if new_api else gr.Blocks(title="Arabic Speech Recognition - distilled Whisper", **style)

    with demo_ctx as demo:
        gr.HTML(
            '<div id="hero">'
            "<h1>Arabic Speech Recognition</h1>"
            "<p>Compare a distilled Whisper student with its zero-shot teacher on the same clip. "
            "The student runs on this computer through ONNX Runtime, so expect a few seconds per clip.</p>"
            f'<div class="chips">{chips}</div>'
            "</div>"
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel"):
                gr.HTML('<p class="panel-title">Your audio</p><p class="panel-hint">Record with the microphone or upload a file.</p>')
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", show_label=False)
                if n_models > 1:
                    choice = gr.Radio(choices, value=default, label="Model")
                else:
                    choice = gr.Radio(choices, value=default, label="Model", interactive=False)
                with gr.Row():
                    btn = gr.Button("Transcribe", elem_id="go-btn", scale=3)
                    clr = gr.Button("Clear", elem_id="clear-btn", scale=1)

            with gr.Column(scale=6, elem_classes="panel"):
                gr.HTML('<p class="panel-title">Transcription</p><p class="panel-hint">The text appears here, right to left.</p>')
                boxes = []
                for n in names:
                    tb_kwargs = dict(label=shown[n], lines=4, elem_classes="transcript", placeholder="...",
                                     visible=(n in chosen_names(default)))
                    box = None
                    for extra in (
                        {"rtl": True, "show_copy_button": True},
                        {"rtl": True, "buttons": ["copy"]},
                        {"rtl": True},
                        {},
                    ):
                        try:
                            box = gr.Textbox(**tb_kwargs, **extra)
                            break
                        except TypeError:
                            continue
                    boxes.append(box)
                info = gr.HTML(stats_html())

        gr.HTML(
            '<div id="foot">'
            f'<span class="by">{AUTHOR}</span>'
            '<span class="about">Student: distilled Whisper (Waheed et al., ACL 2024). Teacher: openai/whisper-small. Greedy decoding.</span>'
            "</div>"
        )

        outputs = boxes + [info]
        btn.click(run, [audio, choice], outputs)
        audio.change(auto_run, [audio, choice], outputs)  # starts once the recording/upload is really there
        choice.change(visibility, choice, boxes)
        clr.click(clear, None, [audio] + outputs)
    demo._launch_style = style if new_api else {}
    return demo


def find_onnx_dir(arg):
    cands = [arg] if arg else [
        os.environ.get("ONNX_DIR"),
        os.path.join(HERE, "onnx_whisper_student"),
        os.path.join(os.getcwd(), "onnx_whisper_student"),
        os.path.join(HERE, "onnx"),
        HERE,
    ]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "encoder.onnx")) and os.path.isfile(os.path.join(c, "decoder.onnx")):
            return os.path.abspath(c)
    sys.exit(
        "Could not find encoder.onnx / decoder.onnx.\n"
        "Put the exported 'onnx_whisper_student' folder next to app.py or run:\n"
        "  python app.py --onnx-dir PATH_TO_ONNX_FOLDER"
    )


def main():
    ap = argparse.ArgumentParser(description="Local Arabic ASR demo (distilled Whisper student vs. teacher)")
    ap.add_argument("--onnx-dir", default=None, help="folder with encoder.onnx, decoder.onnx, tokenizer files")
    ap.add_argument("--int8", action="store_true", help="use encoder.int8.onnx / decoder.int8.onnx")
    ap.add_argument("--teacher", default="openai/whisper-small", help="teacher model id or local folder")
    ap.add_argument("--no-teacher", action="store_true", help="student only (no PyTorch / download needed)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for ONNX Runtime (default: physical cores)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio link")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    folder = find_onnx_dir(a.onnx_dir)
    print("Loading the distilled student (ONNX) from:", folder)
    models = {"Paper 2 - distilled Whisper student (ONNX)": OnnxASR(folder, int8=a.int8, threads=a.threads)}
    if not a.no_teacher:
        print("Loading the teacher", a.teacher, "(first run downloads ~1 GB) ...")
        try:
            models["Paper 2 - Whisper teacher, zero-shot (PyTorch)"] = TeacherASR(a.teacher)
        except Exception as e:
            print(f"!! Could not load the teacher ({type(e).__name__}: {str(e)[:200]})")
            print("   Continuing with the student only. Install torch, or check your internet connection.")
    print("Ready.")
    demo = build_ui(models, int8=a.int8)
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser,
                       **getattr(demo, "_launch_style", {}))


if __name__ == "__main__":
    main()
