"""Benchmark des variantes du RAG, sur les réponses finales (pas seulement la recherche).
Mêmes 25 questions, même prompt, même juge que src/NonRag/benchmark.py.
On change UNE chose à la fois par rapport à la référence « v2 » (vecteurs + reranking 20 -> 5, qwen3:8b) :

  recherche  : vecteurs (v1) / bm25 / hybride / vecteurs+rerank (v2) / hybride+rerank
  pipeline   : crag (v2 + note des passages + 1 reformulation au plus)
  modèle     : v2 avec qwen2.5:7b / qwen3.5:4b   (v2_groq : modèle distant, seulement si demandé)

Une configuration = un fichier dans results/benchmark_rag/ : on peut lancer et relancer config par config.
Lancer depuis la racine du projet :
  python -m src.evaluation.benchmark_rag generer               # toutes les configs locales
  python -m src.evaluation.benchmark_rag generer crag bm25     # seulement celles-là
  python -m src.evaluation.benchmark_rag juger                 # note les configs pas encore notées
  python -m src.evaluation.benchmark_rag synthese              # tableaux
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # racine du projet, même lancé en script

import pandas as pd
from langchain_ollama import ChatOllama

from config import GEN_MODEL, PROMPT, TOP_K, N_CANDIDATS, DOSSIER_RESULTATS
from src.NonRag.benchmark import (preparer, Note, JUGE, CONSIGNE_HORS, JUGE_MODEL, est_refus,
                                  FENETRE, MARGE_REPONSE)
from src.retrieval.retrieval import rechercher, reclasser
from src.generation.generation import formater_passages, ajouter_sources, MESSAGE_HORS_BASE
from src.hybride.bm25 import rechercher_bm25, rechercher_hybride

DOSSIER = DOSSIER_RESULTATS / "benchmark_rag"


# ------------------------------------------------------------------ Les recherches
def r_vecteurs(store, q, cid):
    return rechercher(store, q, cid, k=TOP_K, rerank=False)

def r_vecteurs_rerank(store, q, cid):
    return rechercher(store, q, cid, k=TOP_K, rerank=True)

def r_bm25(store, q, cid):
    return rechercher_bm25(store, q, cid, k=TOP_K)

def r_hybride(store, q, cid):
    return rechercher_hybride(store, q, cid, k=TOP_K)

def r_hybride_rerank(store, q, cid):
    candidats = rechercher_hybride(store, q, cid, k=N_CANDIDATS)
    return reclasser(q, candidats, TOP_K) if candidats else []


def modele(nom):
    if nom.startswith("groq:"):
        from langchain_groq import ChatGroq
        return ChatGroq(model=nom[5:], temperature=0, max_tokens=1500)
    reflexion = {"reasoning": False} if nom.startswith("qwen3") else {}   # qwen2.5 n'a pas de mode réflexion
    return ChatOllama(model=nom, temperature=0, num_ctx=FENETRE, num_predict=MARGE_REPONSE, **reflexion)


#        nom                   recherche           modèle de génération    pipeline
CONFIGS = {
    "v1_vecteurs":         (r_vecteurs,        GEN_MODEL,               "simple"),
    "bm25":                (r_bm25,            GEN_MODEL,               "simple"),
    "hybride":             (r_hybride,         GEN_MODEL,               "simple"),
    "v2_vecteurs_rerank":  (r_vecteurs_rerank, GEN_MODEL,               "simple"),   # référence
    "hybride_rerank":      (r_hybride_rerank,  GEN_MODEL,               "simple"),
    "crag":                (r_vecteurs_rerank, GEN_MODEL,               "crag"),
    "v2_qwen2.5-7b":       (r_vecteurs_rerank, "qwen2.5:7b",            "simple"),
    "v2_qwen3.5-4b":       (r_vecteurs_rerank, "qwen3.5:4b",            "simple"),
}
# Modèle distant : les CP et les CG partent chez Groq. Pas lancé par défaut, il faut le nommer.
CONFIGS_DISTANTES = {
    "v2_groq_gpt-oss-120b": (r_vecteurs_rerank, "groq:openai/gpt-oss-120b", "simple"),
}


def pages_attendues(q):
    """Pages des CG qui contiennent la réponse (la CP n'est jamais dans l'index)."""
    return {(s["fichier"], p) for s in q.get("sources", []) if not s["fichier"].startswith("cp_")
            for p in s["pages"] if isinstance(p, int)}


def generer_config(nom, store, questions, cps):
    recherche, nom_modele, pipeline = {**CONFIGS, **CONFIGS_DISTANTES}[nom]
    if pipeline == "crag":
        from src.graphe.graphe import construire_graphe, repondre_graphe
        graphe = construire_graphe(store, recherche)
    else:
        llm = modele(nom_modele)

    lignes = []
    for q in questions:
        texte_cp, cid = cps[q["cp"]]
        tentatives, t_recherche = 0, 0.0
        t0 = time.perf_counter()
        if pipeline == "crag":
            r = repondre_graphe(graphe, q["question"], texte_cp, cid)
            reponse, passages, tentatives = r["reponse"], r["passages"], r["tentatives"]
        elif cid is None:
            reponse, passages = MESSAGE_HORS_BASE, []
        else:
            passages = recherche(store, q["question"], cid)
            t_recherche = time.perf_counter() - t0
            prompt = PROMPT.format(cp=texte_cp, passages=formater_passages(passages), question=q["question"])
            reponse = ajouter_sources(llm.invoke(prompt).content, passages)
        latence = time.perf_counter() - t0

        attendues = pages_attendues(q)
        trouvees = {(p.metadata["fichier"], p.metadata["page"]) for p in passages}
        lignes.append({
            "config": nom, "id": q["id"], "type": q["type"], "question": q["question"],
            "reference": q["reponse_attendue"], "reponse": reponse,
            "pages": "; ".join(f"{f} p.{p}" for f, p in sorted(trouvees)),
            "hit": float(bool(attendues & trouvees)) if attendues else None,   # float : moyenne sans les vides
            "recall": len(attendues & trouvees) / len(attendues) if attendues else None,
            "tentatives": tentatives,
            "recherche_s": round(t_recherche, 2), "latence_s": round(latence, 1),
        })
        print(f"[{nom}] {q['id']} {latence:5.1f} s")
    DOSSIER.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(lignes).to_csv(DOSSIER / f"{nom}.csv", index=False, encoding="utf-8")


def generer(noms):
    store, questions, cps = preparer()
    for nom in noms:
        # Échauffement hors chrono (chargement du modèle, du reranker, de l'index BM25)
        q0 = next(q for q in questions if cps[q["cp"]][1])
        recherche, nom_modele, _ = {**CONFIGS, **CONFIGS_DISTANTES}[nom]
        recherche(store, q0["question"], cps[q0["cp"]][1])
        modele(nom_modele).invoke("Bonjour")
        generer_config(nom, store, questions, cps)


def juger():
    """Note chaque fichier de config qui n'a pas encore de colonne « justesse »."""
    juge = ChatOllama(model=JUGE_MODEL, temperature=0, num_ctx=8192, reasoning=True) \
        .with_structured_output(Note, method="json_schema")
    for fichier in sorted(DOSSIER.glob("*.csv")):
        df = pd.read_csv(fichier, encoding="utf-8")
        if "justesse" in df.columns:
            continue
        notes = []
        for _, r in df.iterrows():
            hors = r["type"] == "HORS"
            if est_refus(r["reponse"]) and not hors:
                n = Note(justification="Refus alors que l'information est dans les documents.",
                         verdict="faux", invention=False)
            else:
                n = juge.invoke(JUGE.format(question=r["question"], reference=r["reference"],
                                            reponse=r["reponse"], consigne_hors=CONSIGNE_HORS if hors else ""))
            notes.append({**n.model_dump(), "justesse": n.justesse})
            print(f"{r['config']:22} {r['id']} {n.verdict}")
        df = pd.concat([df, pd.DataFrame(notes)], axis=1)
        df["refus"] = df["reponse"].apply(est_refus)
        df.to_csv(fichier, index=False, encoding="utf-8")


def respect_prompt(df):
    """Règles du PROMPT vérifiables sans juge (ce que qwen2.5 respectait mal).
    Le bloc « Sources : » final est ajouté par le code (ajouter_sources) : on ne regarde que le texte du LLM."""
    corps = df["reponse"].str.rsplit("\n\nSources :\n", n=1).str[0]
    repond = ~df["refus"]
    return pd.DataFrame({
        "config": df["config"],
        # Règle 3 : citer [CP] ou [n] après chaque information (seulement quand il répond)
        "cite_sources": corps.str.contains(r"\[(?:CP|\d+)\]", regex=True).astype(float).where(repond),
        # Règle 3 : citer un numéro d'extrait qui n'existe pas
        "citation_inventee": df["reponse"].str.contains("citation inexistante"),
        # Règle 6 : commencer par la conclusion (oui / non / oui sous conditions / à vérifier)
        "conclusion_en_tete": corps.str.strip().str.lower()
                                  .str.match(r"(\*\*)?(réponse\s*:\s*)?(oui|non|à vérifier)").astype(float).where(repond),
        # Règle 6 : « ne recopie pas son contenu » (l'exemple de la vitre cassée)
        "exemple_recopie": corps.str.contains("simples rayures|ma vitre est cassée", case=False, regex=True),
        # Hors consigne : recopier la question, écrire soi-même un bloc de sources
        "question_recopiee": [q.lower()[:40] in r.lower() for q, r in zip(df["question"], corps)],
        "sources_ecrites_par_llm": corps.str.contains("Sources", case=False),
        "mots": corps.str.split().str.len(),
    })


def synthese():
    df = pd.concat([pd.read_csv(f, encoding="utf-8") for f in sorted(DOSSIER.glob("*.csv"))])
    if "justesse" not in df.columns:
        print("Pas encore noté : lancer « juger »")
        return
    df = df.dropna(subset=["justesse"])
    hors = df["type"] == "HORS"
    ordre = [c for c in {**CONFIGS, **CONFIGS_DISTANTES} if c in set(df["config"])]
    t = df.groupby("config").agg(
        hit5=("hit", "mean"), recall5=("recall", "mean"),
        justesse_moy=("justesse", "mean"),
        juste_pct=("justesse", lambda s: (s == 2).mean()),
        invention_pct=("invention", "mean"),
        latence_s=("latence_s", "median"),
        reformulations=("tentatives", "sum"),
    )
    t["refus_a_tort_pct"] = df[~hors].groupby("config")["refus"].mean()
    print(t.reindex(ordre).round(2).to_string())
    print()
    print(df.pivot_table(index="config", columns="type", values="justesse", aggfunc="mean")
            .reindex(ordre).round(2).to_string())
    print("\nRespect du prompt (% des réponses ; « mots » = médiane) :")
    rp = respect_prompt(df)
    agg = rp.drop(columns="mots").groupby("config").mean()
    agg["mots"] = rp.groupby("config")["mots"].median()
    print(agg.reindex(ordre).round(2).to_string())


if __name__ == "__main__":
    action, noms = (sys.argv[1] if len(sys.argv) > 1 else "synthese"), sys.argv[2:]
    if action == "generer":
        inconnues = [n for n in noms if n not in CONFIGS and n not in CONFIGS_DISTANTES]
        if inconnues:
            sys.exit(f"Config inconnue : {inconnues}. Disponibles : {list(CONFIGS) + list(CONFIGS_DISTANTES)}")
        generer(noms or list(CONFIGS))
    elif action == "juger":
        juger()
    elif action == "synthese":
        synthese()
