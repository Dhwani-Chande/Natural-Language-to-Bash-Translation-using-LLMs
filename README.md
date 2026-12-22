# NL → Bash Translator

> Fully fine-tuned Llama-3.2-1B and Qwen2.5-Coder-0.5B on 40,639 natural language → Bash pairs (NL2SH-ALFA), compared 8 heuristics for judging whether two commands are equivalent, and served the model through a FastAPI app on Hugging Face Spaces.

**[🚀 Live Demo](https://dhwanichande29-nl-to-bash.hf.space)** &nbsp;·&nbsp; **[📄 Portfolio Page](https://dhwani-chande.github.io/Natural-Language-to-Bash-Translation-using-LLMs)**

---

## Overview

This project explores whether a compact, fine-tuned LLM can translate plain English descriptions into correct Bash commands, a task that needs both an understanding of user intent and correct shell syntax.

Example outputs from the fine-tuned Qwen2.5-Coder-0.5B model:

```
Input:  "count lines in a text file"
Output: wc -l path/to/file

Input:  "show disk usage"
Output: du -h /
```

---

## Results

All models are evaluated on the 300-example NL2SH-ALFA test set.

### Fine-tuned models

| Model | Exact match | Semantic match (cosine ≥ 0.8) | Avg. similarity |
|---|---:|---:|---:|
| Llama-3.2-1B-Instruct, fine-tuned | 11.00% (33/300) | 57.00% | 0.766 |
| **Qwen2.5-Coder-0.5B-Instruct, fine-tuned** | **13.67% (41/300)** | **60.33%** | **0.776** |

Semantic match embeds the predicted and reference commands with `all-MiniLM-L6-v2` and counts a prediction as correct when their cosine similarity is at least 0.8 ([`training/evaluate.py`](training/evaluate.py)).

For reference, the **base** Llama-3.2-1B-Instruct scores **31%** in [`example.ipynb`](notebooks/example.ipynb) using the NL2SH-ALFA benchmark's own functional check (`submit_command`, embedding mode, threshold 0.75), which runs each command in a container. That metric is more lenient than exact match, so the numbers are not directly comparable.

### Judging command equivalence

Exact match undercounts correct answers, since many different commands do the same thing. [`feh_comparison.ipynb`](notebooks/feh_comparison.ipynb) compares 8 **functional equivalence heuristics** (FEHs), i.e. ways of deciding whether two commands are equivalent, on 600 labeled pairs: the 300 test pairs plus 300 non-equivalent pairs made by rotating the dataset.

| Heuristic | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| BLEU > 0.75 | 0.99 | 0.39 | 0.56 | 0.69 |
| NL2CMD metric | 0.98 | 0.20 | 0.33 | 0.60 |
| TF-IDF similarity | 0.99 | 0.46 | 0.63 | 0.73 |
| TF-IDF on execution output | 0.99 | 0.65 | 0.78 | 0.82 |
| mxbai-embed similarity | 0.83 | 0.82 | 0.82 | 0.82 |
| **mxbai-embed on execution output** | **0.96** | **0.83** | **0.89** | **0.90** |
| Llama 3 as judge | 0.49 | 0.78 | 0.60 | 0.48 |
| Llama 3 as judge, with execution output | 0.61 | 0.91 | 0.73 | 0.67 |

Comparing the commands' **execution output** improves every heuristic, and embedding similarity on execution output is the most reliable judge.

---

## Model & Training

| Detail | Value |
|---|---|
| Base models | `meta-llama/Llama-3.2-1B-Instruct`, `Qwen/Qwen2.5-Coder-0.5B-Instruct` |
| Fine-tuning method | Full fine-tuning (all weights) with the Hugging Face `Trainer` |
| Dataset | [`westenfelder/NL2SH-ALFA`](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA): 40,639 training pairs, 300 test pairs |
| Prompt format | Each model's chat template, with a fixed system prompt |
| Epochs / steps | 10 epochs, 5,420 optimization steps |
| Batch size | 15 per device × 5 gradient accumulation steps |
| Learning rate | 1e-5, weight decay 0.01, max grad norm 2, bf16 |
| Max sequence length | 150 tokens |
| Tracking | Weights & Biases (project `nl2sh`) |

All settings are in [`training/config.py`](training/config.py).

---

## Project Structure

```
├── notebooks/
│   ├── finetune.ipynb          # Fine-tuning both models, sample outputs, exact + semantic evaluation
│   ├── feh_comparison.ipynb    # 8 command-equivalence heuristics compared
│   └── example.ipynb           # Base Llama-3.2-1B inference and NL2SH-ALFA benchmark
├── training/
│   ├── config.py               # Models, dataset and training hyperparameters
│   ├── dataset.py              # Loading and chat-template tokenization
│   ├── finetune.py             # Training script
│   └── evaluate.py             # Exact-match and semantic evaluation
├── api/
│   ├── app/
│   │   ├── main.py             # FastAPI app and routes
│   │   ├── models.py           # Pydantic request/response schemas
│   │   ├── translator.py       # Model loading and inference
│   │   ├── logger.py           # Request logging
│   │   └── tests/test_api.py   # pytest suite (20 tests)
│   ├── Dockerfile              # Local container, port 8000
│   ├── render.yaml             # Render deployment config
│   └── requirements.txt
├── Dockerfile                  # Hugging Face Spaces container, port 7860
├── index.html                  # Portfolio page
└── .github/workflows/test.yml  # Runs the API tests on pushes and PRs to main
```

---

## API

The model is served with FastAPI and deployed on Hugging Face Spaces. Interactive docs are at `/docs` (the root URL redirects there).

**Translate a command**

```bash
curl -X POST https://dhwanichande29-nl-to-bash.hf.space/translate \
  -H "Content-Type: application/json" \
  -d '{"instruction": "list all files modified in the last 7 days"}'
```

**Response** (example values)

```json
{
  "instruction": "list all files modified in the last 7 days",
  "bash_command": "find . -mtime -7 -type f -ls",
  "confidence": 0.9,
  "latency_ms": 143.2
}
```

**Endpoints**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | API status, loaded model name, and whether the model is ready |
| `POST` | `/translate` | Translate one instruction (`instruction`: 3–500 characters, optional `max_new_tokens`: 10–512, default 128) |
| `POST` | `/batch` | Translate up to 10 instructions |

Every response carries an `X-Latency-Ms` header.

**Notes**

- `confidence` is a heuristic based on output length, not a model probability.
- If the model can't be loaded, the API starts in **mock mode** and returns placeholder commands (`/health` then reports `"ready": false`). This lets the tests run even where the model can't be downloaded.

---

## Run Locally

```bash
# Clone the repo
git clone https://github.com/Dhwani-Chande/Natural-Language-to-Bash-Translation-using-LLMs
cd Natural-Language-to-Bash-Translation-using-LLMs/api

# Install dependencies
pip install -r requirements.txt

# Start the API (from the api/ folder)
uvicorn app.main:app --reload
```

Open <http://localhost:8000/docs>.

The model defaults to `dhwanichande29/nl-to-bash`. To use another checkpoint, set `MODEL_NAME`:

```bash
MODEL_NAME=Qwen/Qwen2.5-Coder-0.5B-Instruct uvicorn app.main:app --reload
```

**Docker**

```bash
# From the api/ folder, serves on port 8000
docker build -t nl-to-bash .
docker run -p 8000:8000 nl-to-bash

# Or the Hugging Face Spaces image, from the repository root, serves on port 7860
docker build -t nl-to-bash-space .
docker run -p 7860:7860 nl-to-bash-space
```

**Tests**

```bash
# From the api/ folder
pytest app/tests/ -v
```

**Training** needs a GPU with bf16 support, a Hugging Face token with access to Llama 3.2, and a Weights & Biases login. Run [`notebooks/finetune.ipynb`](notebooks/finetune.ipynb), or the scripts in `training/`.

---

## Tech Stack

- **Models:** Llama-3.2-1B-Instruct, Qwen2.5-Coder-0.5B-Instruct
- **Training:** Hugging Face Transformers `Trainer`, Datasets, Weights & Biases
- **Evaluation:** sentence-transformers, NL2SH-ALFA benchmark, BLEU, TF-IDF, NL2CMD metric, Ollama (mxbai-embed, Llama 3)
- **API:** FastAPI + Uvicorn, Pydantic
- **Deployment:** Docker → Hugging Face Spaces (Render config included)
- **CI:** GitHub Actions (pytest)

---

## Author

**Dhwani Chande**

[![GitHub](https://img.shields.io/badge/GitHub-Dhwani--Chande-black?logo=github)](https://github.com/Dhwani-Chande)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-dhwanichande29-yellow?logo=huggingface)](https://huggingface.co/dhwanichande29)
