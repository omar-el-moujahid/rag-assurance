"""Recherche lexicale (BM25) et hybride (BM25 + vecteurs, fusion RRF), reprises de bm25.ipynb.
Même filtre que la recherche vectorielle : un index BM25 par contrat, construit depuis Chroma.
Les deux fonctions renvoient des Documents LangChain, comme rechercher() : elles se branchent
telles quelles sur le reranker et la génération.
"""
import re
import unicodedata

from langchain_core.documents import Document
from nltk.stem.snowball import FrenchStemmer
from rank_bm25 import BM25Okapi

from config import N_CANDIDATS, TOP_K
from src.retrieval.retrieval import rechercher

stem = FrenchStemmer().stem

STOPWORDS = {"le", "la", "les", "de", "des", "du", "un", "une", "et", "ou", "en", "a", "au", "aux",
             "pour", "par", "sur", "dans", "est", "que", "qui", "ce", "se", "l", "d",
             "suis", "me", "moi", "mon", "ma", "mes", "etre", "ai", "je", "il", "vous", "votre"}


def tokeniser(texte):
    """minuscules -> apostrophes normalisées -> sans accents -> mots -> sans mots vides -> racines"""
    texte = texte.lower().replace("ʼ", "'").replace("’", "'")
    texte = unicodedata.normalize("NFD", texte)
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    return [stem(t) for t in re.findall(r"\w+", texte) if len(t) > 1 and t not in STOPWORDS]


_index = {}

def index_bm25(store, contrat_id):
    """Un index BM25 par contrat, construit une seule fois à partir des chunks déjà dans Chroma."""
    if contrat_id not in _index:
        d = store.get(where={"contrat_id": contrat_id}, include=["documents", "metadatas"])
        docs = [Document(page_content=t, metadata=m) for t, m in zip(d["documents"], d["metadatas"])]
        _index[contrat_id] = (BM25Okapi([tokeniser(t) for t in d["documents"]]), docs)
    return _index[contrat_id]


def rechercher_bm25(store, question, contrat_id, k=TOP_K):
    if contrat_id is None:
        return []
    bm25, docs = index_bm25(store, contrat_id)
    scores = bm25.get_scores(tokeniser(question))
    return [docs[i] for i in sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:k]]


def fusion_rrf(listes, k=TOP_K, rrf_k=60):
    """Reciprocal Rank Fusion : chaque chunk gagne 1/(rrf_k + rang) dans chaque liste où il apparaît."""
    scores, items = {}, {}
    for liste in listes:
        for rang, d in enumerate(liste, start=1):
            cle = d.metadata["chunk_id"]
            scores[cle] = scores.get(cle, 0) + 1 / (rrf_k + rang)
            items[cle] = d
    return [items[c] for c in sorted(scores, key=scores.get, reverse=True)[:k]]


def rechercher_hybride(store, question, contrat_id, k=TOP_K, n=N_CANDIDATS):
    """n candidats vecteurs + n candidats BM25, fusionnés par RRF, k gardés."""
    if contrat_id is None:
        return []
    vect = rechercher(store, question, contrat_id, k=n, rerank=False)
    return fusion_rrf([vect, rechercher_bm25(store, question, contrat_id, k=n)], k=k)
