# Distilling Whisper for Arabic Speech Recognition

A scaled-down replication of **"To Distill or Not to Distill? On the Robustness of Robust Knowledge Distillation"** (Waheed, Kadaoui and Abdul-Mageed, ACL 2024) on Common Voice Arabic, with a local demo that compares the distilled student with its teacher.
Speech Recognition System project, **Phase 2** (implementation of Paper 2 from our Phase 1 analysis).

| | |
|---|---|
| Teacher | `openai/whisper-small` (241.7M parameters), zero-shot |
| Student | 185.0M parameters (-23%): all 12 encoder layers, 6 of 12 decoder layers |
| Data | Common Voice 18 Arabic: 12 h train, 1 h dev, 2 h test |
| Headline result | student **43.1% WER / 15.5% CER** vs teacher 47.4% / 22.4% on the held-out test set |
| Demo | Gradio app: ONNX student, optional PyTorch teacher, side-by-side comparison |

## Method

1. The teacher transcribes the 12 h of training audio (pseudo-labels).
2. Pseudo-labels whose WER against the reference exceeds **80%** are dropped: 11,079 -> 8,734 clips kept (21.2% removed; the paper removes 28%).
3. The student is initialised from the teacher with maximally spaced layers: all 12 encoder layers and decoder layers 0, 2, 4, 7, 9 and 11.
4. The student is trained on the pseudo-labels with **0.8 x KL divergence + 1.0 x cross-entropy**, as in the paper (and Distil-Whisper).

Training settings: 5 epochs, effective batch 16 (8 x 2 accumulation), learning rate 5e-5 (the paper uses 1e-4 for a much larger model) with 50 warm-up steps, mixed precision, seed 42, one Tesla T4. References are used only to filter pseudo-labels, not as training targets.

## Results

Held-out test set: 1,851 clips, 2 hours, 7,955 reference words. Scores use our `basic` Arabic normalisation.

| Model | WER | CER | Parameters | Real-time factor | Peak GPU memory |
|---|---|---|---|---|---|
| Teacher, whisper-small (zero-shot) | 47.42% | 22.35% | 241.7M | 0.0190 | 1.57 GB |
| Student before distillation (layers removed) | 100.0% | 100.0% | 185.0M | | |
| **Student, distilled (ours)** | **43.08%** | **15.50%** | **185.0M** | **0.0134** | **0.97 GB** |
| Relative change vs teacher | -9% | -31% | -23% | -29% | -38% |

Student dev WER per epoch: 33.0%, 31.8%, 32.0%, 30.2%, 27.3% (still falling: the student is undertrained).

| Error type | Teacher | Student |
|---|---|---|
| Substitutions | 2,895 | 2,940 |
| Deletions | 300 | 376 |
| Insertions | 577 | 111 (-81%) |

The student hallucinates far less than the teacher. Largest gain by age group: teens 73.3% -> 54.5% WER. Student WER by gender: male 46.6%, female 38.2%, unknown 41.5%. About 41% of test clips carry no gender or age label, and no dialect breakdown is possible (the accent field is empty).

### Paper versus this implementation

| | Paper (Waheed et al.) | This repo |
|---|---|---|
| Teacher | Whisper-large-v2, 1.5B | Whisper-small, 242M |
| Student | 0.44-1.22B (best 1.12B) | 185M |
| Distillation data | 100K-500K segments, 7 corpora | 11,079 Common Voice clips (12 h) |
| Label filter | WER > 80%: 28% removed | WER > 80%: 21.2% removed |
| Training | 10 epochs, 3,000+ A100 GPU hours | 5 epochs, one T4 |
| Test data | 10 sets, MSA and 7 dialects | Common Voice test, 2 h, read MSA |
| Teacher to student WER | 55.1% to 45.0% (-18%) | 47.4% to 43.1% (-9%) |
| Teacher to student CER | 32.3% to 19.2% (-41%) | 22.4% to 15.5% (-31%) |

The trend is reproduced at a much smaller scale. The student was trained on in-domain data while the teacher is zero-shot, so part of the gain is domain adaptation; a fine-tuned-teacher baseline would separate the two.

## Repository contents

```
Whisper-Student/
├── Paper2_Whisper_Distillation_Phase2_Submit.ipynb   # data, pseudo-labels, distillation, evaluation, ONNX export
├── app.py                                            # local Gradio demo (student ONNX + optional teacher)
├── requirements.txt                                  # packages for app.py
├── results/                                          # metrics, tables and plots produced by the notebook
└── onnx_whisper_student/                             # NOT in Git: download from Google Drive (see below)
```

## Quick start: run the demo locally

1. Clone this repository and install the packages:
   ```bash
   git clone https://github.com/EzzKhaled/Whisper-Student.git
   cd Whisper-Student
   pip install -r requirements.txt
   ```
2. Download the **ONNX zip** from the [Google Drive folder](https://drive.google.com/drive/folders/1-K1CJuHhG8xU7_Ani_JS9U9ifSduISAP?usp=drive_link) and unzip it **next to `app.py`**. Keep the folder name `onnx_whisper_student`:
   ```
   Whisper-Student/
   ├── app.py
   ├── requirements.txt
   └── onnx_whisper_student/
       ├── encoder.onnx
       ├── decoder.onnx
       ├── onnx_config.json
       └── tokenizer and preprocessor files (tokenizer.json, vocab.json, merges.txt, ...)
   ```
   Make sure `encoder.onnx` sits directly inside `onnx_whisper_student/`, not inside a second nested folder.
3. Start the app:
   ```bash
   python app.py
   ```
   It opens `http://127.0.0.1:7861`. The first run also downloads the teacher (`openai/whisper-small`, about 1 GB) from Hugging Face. Choose **Compare all models** to transcribe the same clip with the student and the teacher, then press **Transcribe**.

### Options

| Command | What it does |
|---|---|
| `python app.py --share` | also prints a temporary public `https://xxxx.gradio.live` link (valid about a week; your computer must stay on) |
| `python app.py --no-teacher` | student only: no PyTorch needed and no 1 GB download |
| `python app.py --teacher PATH` | load the teacher from a local folder instead of Hugging Face |
| `python app.py --onnx-dir PATH` | use an ONNX folder stored somewhere else |
| `python app.py --port 7870` | use another port |
| `python app.py --host 0.0.0.0` | make the app reachable on your local network |
| `python app.py --int8` | use `encoder.int8.onnx` / `decoder.int8.onnx` if you exported them |

The exported decoder has no key-value cache, so the ONNX student takes several seconds per clip on CPU (8-12 s on Colab); it is exported for portability, not speed. Audio is limited to 30 s. Microphone recording works from `127.0.0.1` or `localhost`.

## Reproduce the training

Open `Paper2_Whisper_Distillation_Phase2_Submit.ipynb` in Google Colab or Kaggle (a free T4 GPU is enough) and run the cells from top to bottom. Data loading, text normalisation (`basic` is the headline, `strict` is also reported) and the 12 h / 1 h / 2 h Common Voice splits are the same as in the ArTST repository. Set `USE_REFERENCE_LABELS = True` to run the ablation that trains on human references instead of pseudo-labels.

## Limitations

- Far below the paper's scale: whisper-small teacher, 12 h of data, 5 epochs.
- Dev WER is still falling at epoch 5, and test WER (43.1%) is still high in absolute terms.
- No fine-tuned-teacher baseline.
- Read speech only; no dialect labels in the data; no language model.
- Only the student is exported to ONNX; the teacher runs in PyTorch.

## Downloads

| What | Where |
|---|---|
| Student checkpoint and ONNX folder | [Google Drive](https://drive.google.com/drive/folders/1-K1CJuHhG8xU7_Ani_JS9U9ifSduISAP?usp=drive_link) |
|Companion repository (distilled Whisper, Paper 2) | [Whisper-Student](https://github.com/EzzKhaled/Whisper-Student) |

## References

1. A. Waheed, K. Kadaoui, and M. Abdul-Mageed, "To distill or not to distill? On the robustness of robust knowledge distillation," in *Proc. ACL*, 2024, pp. 12603-12621.
2. S. Gandhi, P. von Platen, and A. M. Rush, "Distil-Whisper: Robust knowledge distillation via large-scale pseudo labelling," arXiv:2311.00430, 2023.
3. A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023.
4. R. Ardila et al., "Common Voice: A massively-multilingual speech corpus," arXiv:1912.06670, 2019.

## Team

Ezz Eldien Khaled (8806), AbdelRahman Mohamed (9052), Ahmed Mohamed (8786).
