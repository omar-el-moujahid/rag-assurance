# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Local RAG assistant for French home-insurance contracts. The user uploads their **Conditions Particulières (CP)**; the system identifies which **Conditions Générales (CG)** apply, retrieves passages from those CG only, and generates a sourced answer. Everything runs locally (Ollama for LLMs/embeddings, PyTorch for the reranker). Code, identifiers, comments, prompts and commit messages are in **French** — keep that convention.

## Commands

All modules use absolute imports (`from config import ...`, `from src.x.y import ...`), so run everything **from the repo root** with `python -m`.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:7b && ollama pull qwen3:8b && ollama pull bge-m3

python -m src.indexing.indexing          # (re)build chroma_db/ from data/cg/catalogue.json — wipes the DB first
streamlit run app.py                     # demo UI

# Run a single stage on one CP:
python -m src.extraction_cp.extraction data/cp/cp_03_sogessur_F190315.pdf
python -m src.retrieval.retrieval data/cp/cp_01_luko_etendue.pdf "Suis-je couvert si on me vole mon vélo dans ma cave ?"
python -m src.generation.generation data/cp/cp_01_luko_etendue.pdf "<question>"
```

Benchmarks (results in `results/`, judge = qwen3:8b in reasoning mode, blind to the system name):
```bash
python -m src.NonRag.benchmark tailles|generer|juger|long        # RAG vs non-RAG (5 systems)
python -m src.evaluation.benchmark_rag generer [config ...]     # RAG variants, one CSV per config in results/benchmark_rag/
python -m src.evaluation.benchmark_rag juger                    # judges only configs not yet judged
python -m src.evaluation.benchmark_rag synthese
```

There is no test suite or linter. Evaluation is done in notebooks (`src/evaluation/*.ipynb`) against `data/eval/questions.json`, with outputs written to `results/`. `Test_olllam.py` is a quick Ollama connectivity check.

## Architecture

Pipeline: `CP PDF → extraction_cp.analyser_cp → (texte_cp, fiche, contrat_id) → retrieval.rechercher → generation.generer → answer + sources`.

- **`config.py`** is the single source of truth for paths, model names, chunking, retrieval params (`TOP_K`, `RERANK`, `N_CANDIDATS`), the generation `PROMPT`, and `TRACING` (`"langfuse"`, `"langsmith"` or `None`). It also loads `.env`. Experiments are toggled here (e.g. `RERANK=False` is the v1 baseline; the README reports v2 = reranking).
- **`data/cg/catalogue.json`** drives both indexing and contract identification. Each entry (one per PDF, CG or IPID) carries `contrat_id`, `assureur`, `alias`, `reference`, `edition`, `type_doc`. These fields become Chroma metadata. Adding a new contract = add the PDF + catalogue entries, then re-index.
- **Indexing** (`src/indexing`): pypdf per page → clean → `RecursiveCharacterTextSplitter` *per page* (so `page` metadata stays exact) → bge-m3 → Chroma collection `cg_habitation` (cosine). Chunk ids are `"{fichier}#{i}"`.
- **Contract identification** (`src/extraction_cp/extraction.py`): the LLM (`LLM_MODEL`, structured output `FicheCP`) only *extracts* insurer/reference/edition; `trouver_contrat` then picks the `contrat_id` with **deterministic normalized string rules** against the catalogue and returns `None` unless exactly one candidate matches. This is deliberate (LLM picked the "closest" version on trap cases) — don't replace it with LLM selection.
- **CPs are never indexed**: the full CP text is injected into the prompt; only CGs/IPIDs live in Chroma.
- **Retrieval** (`src/retrieval`): always filtered by `{"contrat_id": ...}`; `None` contract → no search. Optional cross-encoder rerank (`bge-reranker-v2-m3`, lazy-loaded, GPU if available) over `N_CANDIDATS`, deduplicated by (file, page).
- **Generation** (`src/generation/generation.py`): `GEN_MODEL` (qwen3:8b, `reasoning=False`). The LLM cites `[CP]` / `[n]`; `ajouter_sources` then appends the real file+page from passage metadata in code (never trust the LLM for sources). `repondre()` returns the fixed refusal `MESSAGE_HORS_BASE` when `contrat_id is None`. Return shape `{"reponse", "passages", "temps"}` is what `app.py` consumes.
- **Graph variant** (`src/graphe/graphe.py`, WIP): LangGraph CRAG loop — retrieve → grade passages → at most one query reformulation → generate. `repondre_graphe` mirrors `repondre`'s output (+ `tentatives`). `config.PIPELINE` is meant to choose between `"simple"` and the graph but is not wired into `app.py` yet.
- **Tracing** (`src/tracing/tracing.py`): use the `@tracer(nom, type_)` decorator and pass `config={"callbacks": callbacks()}` to LangChain calls rather than importing LangSmith/Langfuse directly; call `envoyer_traces()` at the end of short scripts.
- `src/hybride` (BM25 hybrid — measured, no gain, not retained) is an experiment, not part of the app path.

## Current work: `src/NonRag/benchmark.ipynb` (RAG vs. no-RAG)

Compares the RAG pipeline against a "summary-in-context" baseline on one contract (`CONTRAT = "gmf"`):

1. Read all CG + IPID PDFs for the contract (matched by `CONTRAT` substring in the filename) and the matching CP.
2. Estimate tokens via a chars-per-token ratio calibrated on an excerpt with Ollama `usage_metadata` (CG ≫ `FENETRE = 8192`).
3. Summarize the CG in 10 000-char blocks, splitting `BUDGET_RESUME = 5000` tokens across blocks → `resume_{CONTRAT}.txt` (cached; reloaded rather than regenerated).
4. Check that `config.PROMPT` with CP + summary + answer margin (600) fits in the window.
5. For questions from `data/eval/questions.json` filtered on `cp == "cp_04_gmf_domopass.pdf"`, answer with both systems using the **same `config.PROMPT`**, only `{passages}` differs (summary vs. retrieved chunks), same generation settings as the RAG → `reponses.csv` (`id, type, question, reference, systeme, reponse, latence_s`).

Notes for this notebook:
- The kernel runs from `src/NonRag`; root imports rely on `sys.path.insert(0, str(Path.cwd().parents[1]))`. Output files (`resume_*.txt`, `reponses.csv`) are written relative to `src/NonRag`.
- It sets `config.RERANK = True` (RAG v2) *after* importing `config` — that must happen before `src.retrieval` is imported for the default arg of `rechercher` to pick it up (default is bound at import time).
- Several cells are scratch/stale (undefined `content`, `pdf_cg`, `fichiers_cp`, `llm_compteur`; duplicated import cells; placeholder `QUESTIONS` list). The working path is cells 15–17, 19–20, 26.
- `etape1_taille_tokens.py` uses the HF Qwen3 tokenizer with outdated `data/...` paths; `benchmark.py` is empty.

## Gotchas

- `src/generation/generation.py` currently has **module-level side effects**: on import it opens the store, runs `analyser_cp` on `cp_01` and a retrieval (debug leftovers). Anything importing it (app, graph, notebooks) pays that cost — move such code under `if __name__ == "__main__":` when touching that file.
- Models in `extraction.py`/`graphe.py` are instantiated at import time; Ollama must be running before importing them.
- Re-running indexing deletes `chroma_db/` entirely; the embedding model at query time must match the one used to index.
- `.env` holds LangSmith, Langfuse and Groq keys plus `HF_HUB_OFFLINE` (reranker must already be in the HF cache when offline).
