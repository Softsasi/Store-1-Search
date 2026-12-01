# Store-1-Search (0.8B) — Multilingual Store Search & Reranker

Built by **[Softsasi](https://www.softsasi.com)** — *Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company*.

- **Live Production App:** [Softsasi Store](https://store.softsasi.com)
- **Ollama:** [`ollama run Softsasi/store-1-search`](https://ollama.com/Softsasi/store-1-search)
- **Hugging Face:** [Model](https://huggingface.co/Softsasi/Store-1-Search) · [GGUF](https://huggingface.co/Softsasi/Store-1-Search-GGUF) · [Dataset](https://huggingface.co/datasets/Softsasi/Store-1-Search-Dataset) · [Demo Space](https://huggingface.co/spaces/Softsasi/Store-1-Search-Demo)
- **Kaggle:** [Model](https://www.kaggle.com/models/shakilanowersamrat/store-1-search) · [Dataset](https://www.kaggle.com/datasets/shakilanowersamrat/store-1-search-dataset) · [Notebook](https://www.kaggle.com/code/shakilanowersamrat/store-1-search-0-8b-gguf-multilingual-store-sear)
- **License:** Apache 2.0

---

## Why We Built `Store-1-Search`

Softsasi Store previously stuffed up to 100 app JSON summaries into a single LLM prompt for `aiSearch()`. As the catalog grows across Apps, Games, Websites, Assets, Themes, and Plugins, large prompts become slow and hit context limits. **Store-1-Search** solves this with ultra-fast semantic candidate reranking and multilingual query expansion.

## Role in Softsasi Software

Powers real-time **English, Bangla (`বাংলা`), and Romanized Banglish** search, filter expansion, and candidate reranking inside **Softsasi Store**.

## Why `unsloth/Qwen3.5-0.8B` (0.8B (873.4M params)) Is Optimal Here

`unsloth/Qwen3.5-0.8B` (`873.4M` params, Gated DeltaNet hybrid, `248,320` vocab covering 201 languages, `262,144` max context) fits comfortably in `547 MB` (`Q4_K_M`) / `752 MB` Ollama image while delivering sub-second JSON output with zero `<think>` overhead.

## Training & Evaluation Metrics

- **Dataset:** `900` train / `90` held-out validation rows (zero PII, zero query overlap)
- **Training (`2× T4`, LoRA 16-bit, `r=16`, `6m 11s`):** Train loss `0.4747` (Step 1) → `0.0783` (Step 40, exported checkpoint) → `0.0593` (Step 60)
- **Validation Loss:** `~0.1900` (Step 20) → **`~0.1889` (Step 40, lowest)** → `~0.1940` (Step 60)

---

## Quickstart

### 1. Run Locally with Ollama

```bash
ollama run Softsasi/store-1-search
```

### 2. Python Inference (`inference.py`)

```bash
pip install -r requirements.txt
python inference.py
```

### 3. Production FastAPI Server (`server.py`) & Docker

```bash
uvicorn server:app --host 0.0.0.0 --port 8000
# or with Docker:
docker build -t softsasi-store-1-search .
docker run -p 8000:8000 -e OLLAMA_BASE_URL=http://host.docker.internal:11434/v1 softsasi-store-1-search
```

### 4. Evaluation (`evaluate.py`)

```bash
python evaluate.py
```

---

## Connect with Softsasi

**Softsasi** — Bangladesh's #1 Open-Weight LLM & Enterprise AI Development Company.

| Platform | Link |
| :--- | :--- |
| **Website** | [softsasi.com](https://www.softsasi.com) |
| **Sitemap** | [softsasi.com/sitemap](https://www.softsasi.com/sitemap) |
| **GitHub Suite** | [github.com/Softsasi/-Softsasi-AI-Suite](https://github.com/Softsasi/-Softsasi-AI-Suite) |
| **Hugging Face** | [huggingface.co/Softsasi](https://huggingface.co/Softsasi) ([Suite Collection](https://huggingface.co/collections/Softsasi/softsasi-enterprise-ai-suite-6b0b8c6cff9a86755a727c4c)) |
| **Kaggle** | [kaggle.com/shakilanowersamrat](https://www.kaggle.com/shakilanowersamrat) ([Suite Collection](https://www.kaggle.com/work/collections/19710065)) |
| **Ollama** | [ollama.com/Softsasi](https://ollama.com/Softsasi) |
| **LinkedIn** | [linkedin.com/company/softsasi](https://linkedin.com/company/softsasi) |
| **YouTube** | [youtube.com/@softsasillc](https://www.youtube.com/@softsasillc) |
| **X (Twitter)** | [x.com/Softsasillc](https://x.com/Softsasillc) |
| **Facebook** | [facebook.com/softsasi](https://www.facebook.com/softsasi) |

