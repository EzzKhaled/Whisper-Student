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


# --------------------------------------------------------------------------------------
# Model (same logic as the infer_onnx.py written by the notebook: greedy decoding)
# --------------------------------------------------------------------------------------
class OnnxASR:
    def __init__(self, folder, int8=False, threads=None):
        from transformers import WhisperProcessor

        sfx = ".int8.onnx" if int8 else ".onnx"
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or os.cpu_count() or 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CPUExecutionProvider"]
        self.enc = ort.InferenceSession(os.path.join(folder, "encoder" + sfx), so, providers=prov)
        self.dec = ort.InferenceSession(os.path.join(folder, "decoder" + sfx), so, providers=prov)
        self.proc = WhisperProcessor.from_pretrained(folder)
        with open(os.path.join(folder, "onnx_config.json"), encoding="utf-8") as f:
            self.cfg = json.load(f)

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
def build_ui(models):
    """models: {label: asr_object}. Adds a 'Compare all models' choice when there is more than one."""
    import gradio as gr

    labels = list(models) + (["Compare all models"] if len(models) > 1 else [])

    def run(audio_path, choice):
        if audio_path is None:
            return "Please record or upload audio first.", ""
        try:
            wav = load_audio(audio_path)
        except Exception as e:
            return f"Could not read the audio file: {e}", ""
        if wav.size < int(SR * MIN_SECONDS):
            return "The audio is too short.", ""
        note = ""
        if wav.size > SR * MAX_SECONDS:
            wav = wav[: SR * MAX_SECONDS]
            note = f" (only the first {MAX_SECONDS} s were used)"
        dur = wav.size / SR
        chosen = list(models) if choice == "Compare all models" else [choice]
        texts, info = [], []
        for label in chosen:
            t0 = time.time()
            text = models[label].transcribe(wav)
            dt = time.time() - t0
            texts.append(f"[{label}]\n{text}\n")
            info.append(f"{label}: {dt:.2f}s for {dur:.1f}s of audio (RTF {dt / dur:.2f}){note}")
        return "\n".join(texts), "\n".join(info)

    with gr.Blocks(title="Arabic ASR - distilled Whisper") as demo:
        gr.Markdown(
            "# Arabic Speech Recognition - distilled Whisper student vs. teacher\n"
            "Record with the microphone or upload an audio file (max 30 s), choose a model "
            "(or **Compare all models**) and press **Transcribe**. "
            "The student runs through ONNX Runtime on CPU; expect a few seconds per clip."
        )
        audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Arabic speech")
        choice = gr.Dropdown(labels, value=labels[-1], label="Model")
        btn = gr.Button("Transcribe", variant="primary")
        try:
            out = gr.Textbox(label="Transcription", lines=7, rtl=True)
        except TypeError:  # very old gradio without rtl
            out = gr.Textbox(label="Transcription", lines=7)
        info = gr.Textbox(label="Speed", lines=3)
        btn.click(run, [audio, choice], [out, info])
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
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio link")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    folder = find_onnx_dir(a.onnx_dir)
    print("Loading the distilled student (ONNX) from:", folder)
    models = {"Paper 2 - distilled Whisper student (ONNX)": OnnxASR(folder, int8=a.int8)}
    if not a.no_teacher:
        print("Loading the teacher", a.teacher, "(first run downloads ~1 GB) ...")
        try:
            models["Paper 2 - Whisper teacher, zero-shot (PyTorch)"] = TeacherASR(a.teacher)
        except Exception as e:
            print(f"!! Could not load the teacher ({type(e).__name__}: {str(e)[:200]})")
            print("   Continuing with the student only. Install torch, or check your internet connection.")
    print("Ready.")
    demo = build_ui(models)
    demo.queue().launch(server_name=a.host, server_port=a.port, share=a.share, inbrowser=not a.no_browser)


if __name__ == "__main__":
    main()
