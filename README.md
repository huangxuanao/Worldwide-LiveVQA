<div align="center">

# 🌍 Worldwide-LiveVQA

**Real-Time Visual Knowledge Seeking and Updating Across Languages**

[![ACL 2026 Findings](https://img.shields.io/badge/ACL%202026-Findings-blue?style=flat-square&logo=academia)](https://aclanthology.org/2026.findings-acl.1984/)
[![Project Page](https://img.shields.io/badge/Project-Website-green?style=flat-square&logo=googlechrome)](https://worldwide-livevqa.github.io/)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Hugging%20Face-Dataset-yellow?style=flat-square)](https://huggingface.co/datasets/reiofa/Worldwide-LiveVQA)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

</div>

<p align="center">
  <img src="assets/overview.png" alt="Worldwide-LiveVQA Overview" width="95%">
</p>

---

## ✨ Overview

**Worldwide-LiveVQA** is a multilingual, real-time visual question answering benchmark designed to evaluate Multimodal Large Language Models (MLLMs) on live visual knowledge seeking and updating across **10 languages** (`Arabic`, `Chinese`, `English`, `French`, `German`, `Indonesian`, `Japanese`, `Portuguese`, `Russian`, `Spanish`) and **3 domains**:

| Domain (`benchmark`) | Questions | Languages | Description |
| :--- | ---: | :---: | :--- |
| 📰 `news` | 200 | 10 (20 / lang) | Global news articles & press photos |
| 📄 `papers` | 100 | English | Recent arXiv / chemRxiv / medRxiv figures |
| 🎬 `videos` | 200 | 10 (20 / lang) | Keyframes extracted from recent YouTube videos |
| **Total** | **500** | **10** | **488 distinct images · Level 1 (250) & Level 2 (250)** |

---

## 📦 Dataset

The public test split is hosted on Hugging Face: **[reiofa/Worldwide-LiveVQA](https://huggingface.co/datasets/reiofa/Worldwide-LiveVQA)**.

```python
from datasets import load_dataset

dataset = load_dataset("reiofa/Worldwide-LiveVQA", split="test")
print(len(dataset))  # 500
```

---

## 🚀 Evaluation

### 1. Installation

```bash
pip install datasets openai pillow
```

### 2. Run Evaluation

The official evaluation script [eval/evaluate.py](eval/evaluate.py) loads `reiofa/Worldwide-LiveVQA` directly from Hugging Face and supports any OpenAI-compatible API endpoint (OpenAI, OpenRouter, vLLM, etc.).

```bash
export OPENAI_API_KEY="your-api-key"
# Optional: for OpenRouter or local vLLM servers
# export OPENAI_BASE_URL="https://openrouter.ai/api/v1"

python eval/evaluate.py \
  --model gpt-4o \
  --mode mcq \
  --workers 4 \
  --output-dir eval_outputs

# Open-ended QA mode with an independent judge model (default: gpt-5)
python eval/evaluate.py \
  --model gpt-4o \
  --mode qa \
  --judge-model gpt-5 \
  --workers 4 \
  --output-dir eval_outputs
```

Outputs saved to `eval_outputs/` (timestamped to prevent overwriting previous runs, with `--resume <checkpoint.jsonl>` support):
* `results_<model>_<mode>_<timestamp>.csv` — per-question predictions, grades, and status
* `summary_<model>_<mode>_<timestamp>.json` — overall accuracy and breakdowns by `benchmark`, `language`, and `level`
* `checkpoint_<model>_<mode>_<timestamp>.jsonl` — incremental per-sample checkpoint

---

## 🗺️ Roadmap

- [x] Release public test split on [Hugging Face](https://huggingface.co/datasets/reiofa/Worldwide-LiveVQA)
- [x] Release official evaluation script (`eval/evaluate.py`)
- [ ] Release `LiveVQA-Toolbox` data collection & update pipeline

---

## 📚 Citation

If you find **Worldwide-LiveVQA** useful in your research, please cite our ACL 2026 Findings paper:

```bibtex
@inproceedings{huang-etal-2026-worldwide,
    title = "Worldwide {L}ive{VQA}: Real-Time Visual Knowledge Seeking and Updating Across Languages",
    author = "Huang, Xuanao  and
      Liu, Xingjia  and
      Zhou, Zetong  and
      Peng, Yuyang  and
      Wan, Yao  and
      Chen, Dongping",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.1984/",
    doi = "10.18653/v1/2026.findings-acl.1984",
    pages = "39819--39894"
}
```
