# Hallucination Detection in RAG

Research on detecting, while text is still being generated, when a retrieval-augmented model is drifting from its evidence.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

**Status: in progress.** The pipeline and a 50-example pilot annotation set are in place; no final results are reported yet.

## Plan

1. Generate responses over HotpotQA and SQuAD v2
2. Annotate hallucinations at token level
3. Extract internal model signals and train a scoring function
4. Cross-validate, test across domains and try real-time interventions

## Layout

| Path | What it is |
|---|---|
| `scripts/` | Numbered pipeline steps, from download to figures |
| `notebooks/` | Exploration and analysis |
| `data/annotations/` | Pilot annotations |
| `docs/` | Research plan |

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

---

By [Vishal Fulsundar](https://github.com/vishalgwu) · [Portfolio](https://vishalgwu.github.io/vishal-portfolio/) · [LinkedIn](https://www.linkedin.com/in/vishalfulsundar/)
