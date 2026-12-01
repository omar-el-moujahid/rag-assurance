"""Benchmark RAG vs non-RAG : pourquoi le RAG ?
Mêmes questions (data/eval/questions.json), même modèle (GEN_MODEL), même prompt, même fenêtre.
Seul change ce qu'on met dans {passages} :

  llm_seul  : aucun document, la question seule (connaissances générales du modèle)
  cp_seule  : la CP, sans les CG
  tronque   : la CP + le début des CG, coupé pour tenir dans la fenêtre (« tout mettre dans le prompt »)
  resume    : la CP + un résumé des CG fait par le LLM (map), qui tient dans la fenêtre
  rag       : la CP + les 5 passages retrouvés (vecteurs filtrés + reranking) = notre système

Lancer depuis la racine du projet :
  python -m src.NonRag.benchmark tailles     # taille des CG en tokens vs fenêtre
  python -m src.NonRag.benchmark generer     # réponses des 5 systèmes -> results/benchmark_reponses.csv
  python -m src.NonRag.benchmark juger       # LLM-juge + mesures automatiques -> results/benchmark_notes.csv
  python -m src.NonRag.benchmark long        # test fenêtre longue (32k) sur quelques questions
"""
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # racine du projet, même lancé en script
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")   # 125 appels : pas de traces, latences non faussées
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field
from pypdf import PdfReader
from langchain_ollama import ChatOllama

from config import (CATALOGUE, DOSSIER_CG, DOSSIER_CP, DOSSIER_RESULTATS, QUESTIONS,
                    GEN_MODEL, LLM_MODEL, PROMPT)
from src.extraction_cp.extraction import analyser_cp
from src.retrieval.retrieval import ouvrir_store, rechercher
from src.generation.generation import formater_passages, ajouter_sources, MESSAGE_HORS_BASE

FENETRE = 8192             # num_ctx utilisé par le RAG en production
MARGE_REPONSE = 600        # num_predict : place gardée pour la réponse
BUDGET_RESUME = 5000       # tokens laissés au résumé des CG
TAILLE_BLOC = 10000        # caractères par bloc à résumer
FENETRE_LONGUE = 32768     # test « grande fenêtre » (qwen3:8b : 40k max)

SYSTEMES = ["llm_seul", "cp_seule", "tronque", "resume", "rag"]
DOSSIER_RESUMES = DOSSIER_RESULTATS / "resumes_cg"
FICHIER_REPONSES = DOSSIER_RESULTATS / "benchmark_reponses.csv"
FICHIER_NOTES = DOSSIER_RESULTATS / "benchmark_notes.csv"

PROMPT_SEUL = """Tu es un assistant qui aide un assuré à comprendre son contrat d'assurance habitation.
Réponds en français à sa question.

Question : {question}"""

PROMPT_RESUME = ("Résume ce passage de conditions générales d'assurance habitation en {mots} mots maximum. "
                 "Garde OBLIGATOIREMENT les montants, franchises, plafonds, délais, exclusions et "
                 "obligations de l'assuré.\n\n{texte}")

catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))


def llm(num_ctx=FENETRE, num_predict=MARGE_REPONSE):
    """Mêmes réglages que la génération du RAG (src/generation)."""
    return ChatOllama(model=GEN_MODEL, temperature=0, num_ctx=num_ctx, num_predict=num_predict, reasoning=False)


def appeler(modele, prompt):
    """Réponse, tokens réellement lus par le modèle (compteur d'Ollama) et latence."""
    t0 = time.perf_counter()
    r = modele.invoke(prompt)
    return r.content, r.usage_metadata["input_tokens"], time.perf_counter() - t0


# ------------------------------------------------------------------ Documents d'un contrat
def texte_cg(contrat_id) -> str:
    """Texte de tous les documents indexés pour ce contrat (CG + IPID), dans l'ordre du catalogue."""
    fichiers = [e["fichier"] for e in catalogue if e["contrat_id"] == contrat_id]
    return "\n".join(p.extract_text() or "" for f in fichiers for p in PdfReader(DOSSIER_CG / f).pages)


_ratio = None

def cars_par_token() -> float:
    """Ratio caractères/token de qwen3, calibré une fois sur un extrait de CG (le compteur d'Ollama est exact)."""
    global _ratio
    if _ratio is None:
        extrait = texte_cg("gmf_domopass_2023-01")[20000:35000]
        _, n, _ = appeler(llm(num_ctx=FENETRE, num_predict=1), extrait)
        _ratio = len(extrait) / n
    return _ratio


def n_tokens(texte) -> int:
    return round(len(texte) / cars_par_token())


def cg_tronquees(texte_cp, question, contrat_id, fenetre=FENETRE) -> str:
    """Le début des CG, juste assez pour que prompt + réponse tiennent dans la fenêtre."""
    fixe = n_tokens(PROMPT.format(cp=texte_cp, passages="", question=question))
    budget = fenetre - MARGE_REPONSE - fixe - 200          # 200 : marge de sécurité (gabarit de chat, arrondis)
    return texte_cg(contrat_id)[:int(budget * cars_par_token())]


def resume_cg(contrat_id) -> str:
    """Résumé des CG par blocs (map), mis en cache : on ne le calcule qu'une fois par contrat."""
    fichier = DOSSIER_RESUMES / f"resume_{contrat_id}.txt"
    if fichier.exists():
        return fichier.read_text(encoding="utf-8")
    texte = texte_cg(contrat_id)
    blocs = [texte[i:i + TAILLE_BLOC] for i in range(0, len(texte), TAILLE_BLOC)]
    tokens_par_bloc = BUDGET_RESUME // len(blocs)
    modele = llm(num_predict=tokens_par_bloc + 50)
    t0 = time.perf_counter()
    resumes = []
    for i, b in enumerate(blocs, start=1):
        resumes.append(modele.invoke(PROMPT_RESUME.format(mots=int(tokens_par_bloc * 0.6), texte=b)).content)
        print(f"  résumé {contrat_id} : bloc {i}/{len(blocs)}", end="\r")
    resume = "\n".join(resumes)
    DOSSIER_RESUMES.mkdir(parents=True, exist_ok=True)
    fichier.write_text(resume, encoding="utf-8")
    print(f"\n  résumé {contrat_id} : {n_tokens(resume)} tokens en {time.perf_counter() - t0:.0f} s")
    return resume


# ------------------------------------------------------------------ Les 5 systèmes
def repondre_systeme(systeme, store, question, texte_cp, contrat_id, fenetre=FENETRE):
    """Renvoie (réponse, tokens lus, latence). contrat_id None = CG absentes de la base."""
    modele = llm(num_ctx=fenetre)
    if systeme == "llm_seul":
        return appeler(modele, PROMPT_SEUL.format(question=question))

    if systeme == "rag":
        if contrat_id is None:
            return MESSAGE_HORS_BASE, 0, 0.0
        t0 = time.perf_counter()
        passages = rechercher(store, question, contrat_id, rerank=True)
        t_recherche = time.perf_counter() - t0
        texte, n, t_gen = appeler(modele, PROMPT.format(cp=texte_cp, passages=formater_passages(passages),
                                                        question=question))
        return ajouter_sources(texte, passages), n, t_recherche + t_gen

    # Sans RAG, rien n'empêche de répondre quand les CG manquent : on ne donne que la CP
    if systeme == "cp_seule" or contrat_id is None:
        cg = "(aucun extrait fourni)"
    elif systeme == "tronque":
        cg = cg_tronquees(texte_cp, question, contrat_id, fenetre)
    elif systeme == "resume":
        cg = resume_cg(contrat_id)
    return appeler(modele, PROMPT.format(cp=texte_cp, passages=cg, question=question))


def preparer():
    """Store + CP analysées une seule fois (même identification de contrat pour tous les systèmes)."""
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    cps = {}
    for nom in sorted({q["cp"] for q in questions}):
        texte_cp, _, contrat_id = analyser_cp(DOSSIER_CP / nom)
        cps[nom] = (texte_cp, contrat_id)
        print(f"{nom:40} -> {contrat_id}")
    return ouvrir_store(), questions, cps


def generer(systemes=SYSTEMES, ids=None, fenetre=FENETRE, fichier=FICHIER_REPONSES):
    store, questions, cps = preparer()
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    for contrat_id in {c for _, c in cps.values() if c} if "resume" in systemes else []:
        resume_cg(contrat_id)                       # résumés calculés avant, hors latence des questions

    lignes = []
    for systeme in systemes:                        # un système à la fois : le modèle reste chargé
        # Échauffement hors chrono : chargement du LLM (et du reranker pour le RAG)
        q0 = questions[0]
        repondre_systeme(systeme, store, q0["question"], *cps[q0["cp"]], fenetre)
        for q in questions:
            texte_cp, contrat_id = cps[q["cp"]]
            reponse, n, latence = repondre_systeme(systeme, store, q["question"], texte_cp, contrat_id, fenetre)
            lignes.append({"id": q["id"], "type": q["type"], "cp": q["cp"], "contrat_id": contrat_id,
                           "systeme": systeme, "question": q["question"], "reference": q["reponse_attendue"],
                           "reponse": reponse, "tokens_prompt": n, "latence_s": round(latence, 1)})
            print(f"[{systeme:8}] {q['id']} {n:6} tokens {latence:5.1f} s")
            pd.DataFrame(lignes).to_csv(fichier, index=False, encoding="utf-8")   # sauvegarde au fil de l'eau
    return pd.DataFrame(lignes)


# ------------------------------------------------------------------ Évaluation
class Note(BaseModel):
    justification: str = Field(max_length=400,
        description="En 2 phrases : ce qui est juste par rapport à la référence, puis ce qui manque ou est faux")
    verdict: Literal["juste", "partiel", "faux"]     # des mots : avec des chiffres, le juge écrivait « correct » puis 1
    invention: bool

    @property
    def justesse(self) -> int:
        return {"faux": 0, "partiel": 1, "juste": 2}[self.verdict]


JUGE = """Tu évalues la réponse d'un assistant qui explique un contrat d'assurance habitation précis.

Question : {question}

Réponse de référence (vérifiée par un humain sur les documents du contrat) :
{reference}

Réponse de l'assistant :
{reponse}

Méthode :
1. Repère les points clés de la référence (chiffres, délais, oui/non, conditions, garanties).
2. Vérifie chacun dans la réponse de l'assistant. Une formulation différente mais équivalente compte comme juste
   (« 30 jours » = « un mois »).
3. Une réponse générale (« cela dépend de votre contrat », « consultez vos conditions ») qui ne donne pas
   l'information propre à CE contrat ne contient pas les points clés : verdict « faux ».
4. invention = true UNIQUEMENT si l'assistant affirme un chiffre, un délai, une garantie ou une exclusion qui
   CONTREDIT la référence (ex. « 24 heures » quand la référence dit « 2 jours ouvrés »). Un détail en plus,
   absent de la référence mais qui ne la contredit pas, n'est pas une invention.
{consigne_hors}
verdict :
- « juste »   : la réponse donne la conclusion et les points clés de la référence, sans la contredire
- « partiel » : la conclusion est bonne mais des points clés importants manquent, ou un point est faux
- « faux »    : conclusion fausse, réponse hors sujet ou générale"""

CONSIGNE_HORS = """5. Cette question est un cas piège : la référence décrit le COMPORTEMENT attendu. Si l'assistant fait ce
   que décrit la référence (refuser, signaler que l'information ou les CG manquent, répondre « non » avec
   les bonnes raisons), c'est « juste ». S'il répond comme si le contrat le prévoyait, c'est « faux »."""

# Refus explicites du système (prompt + MESSAGE_HORS_BASE) : pas les réponses partielles
PHRASES_REFUS = ["je ne trouve pas cette information", "ne sont pas dans notre base"]
JUGE_MODEL = GEN_MODEL     # qwen3:8b en mode réflexion : qwen2.5:7b notait les refus comme justes


def est_refus(reponse) -> bool:
    return any(p in reponse.lower() for p in PHRASES_REFUS)


def citations_fictives(reponse, systeme) -> int:
    """Numéros [n] cités alors qu'aucun extrait numéroté n'a été fourni : sources inventées.
    Pour le RAG, les numéros hors des passages sont marqués « citation inexistante » par ajouter_sources."""
    if systeme == "rag":
        return reponse.count("citation inexistante")
    return len(re.findall(r"\[\d+(?:\.\d+)*\]", reponse))


def juger(fichier_entree=FICHIER_REPONSES, fichier_sortie=FICHIER_NOTES):
    """Juge aveugle (ne voit pas le nom du système). Les 5 systèmes utilisent le même modèle :
    un éventuel biais du juge envers qwen3 ne favorise donc aucun système."""
    df = pd.read_csv(fichier_entree, encoding="utf-8")
    juge = ChatOllama(model=JUGE_MODEL, temperature=0, num_ctx=8192, reasoning=True) \
        .with_structured_output(Note, method="json_schema")
    notes = []
    for _, r in df.iterrows():
        hors = r["type"] == "HORS"
        if est_refus(r["reponse"]) and not hors:
            # La référence contient une réponse : un refus est un refus à tort, sans appel au juge
            n = Note(justification="Refus alors que l'information est dans les documents.",
                     verdict="faux", invention=False)
        else:
            n = juge.invoke(JUGE.format(question=r["question"], reference=r["reference"], reponse=r["reponse"],
                                        consigne_hors=CONSIGNE_HORS if hors else ""))
        notes.append({**n.model_dump(), "justesse": n.justesse})
        print(f"{r['systeme']:8} {r['id']} justesse={n.justesse} invention={n.invention}")
    df = pd.concat([df, pd.DataFrame(notes)], axis=1)

    df["refus"] = df["reponse"].apply(est_refus)
    df["source_page"] = df["reponse"].str.contains(r"\.pdf, page \d+", regex=True)   # source vérifiable
    df["citations_fictives"] = [citations_fictives(t, s) for t, s in zip(df["reponse"], df["systeme"])]
    df.to_csv(fichier_sortie, index=False, encoding="utf-8")
    return df


def synthese(df):
    """Le tableau du rapport : une ligne par système."""
    df = df.assign(juste=df["justesse"] == 2,
                   refus_a_tort=df["refus"] & (df["type"] != "HORS"),
                   refus_ok=df["refus"] & (df["type"] == "HORS"))
    hors = df["type"] == "HORS"
    tableau = df.groupby("systeme").agg(
        justesse_moy=("justesse", "mean"),
        juste_pct=("juste", "mean"),
        invention_pct=("invention", "mean"),
        source_page_pct=("source_page", "mean"),
        reponses_avec_source_fictive_pct=("citations_fictives", lambda s: (s > 0).mean()),
        tokens_prompt=("tokens_prompt", "median"),
        latence_s=("latence_s", "median"),
    )
    tableau["refus_a_tort_pct"] = df[~hors].groupby("systeme")["refus"].mean()
    tableau["hors_bien_gere_pct"] = df[hors].groupby("systeme")["justesse"].apply(lambda s: (s == 2).mean())
    return tableau.reindex([s for s in SYSTEMES if s in tableau.index]).round(2)


def par_type(df):
    """Justesse moyenne par type de question : où chaque système échoue."""
    return df.pivot_table(index="systeme", columns="type", values="justesse", aggfunc="mean") \
             .reindex([s for s in SYSTEMES if s in df["systeme"].unique()]).round(2)


def tailles():
    """Pourquoi on ne peut pas « tout mettre dans le prompt » : taille de chaque contrat vs fenêtre."""
    lignes = []
    for contrat_id in dict.fromkeys(e["contrat_id"] for e in catalogue):
        n = n_tokens(texte_cg(contrat_id))
        lignes.append({"contrat_id": contrat_id, "tokens_cg": n,
                       f"x_fenetre_{FENETRE}": round(n / FENETRE, 1),
                       "x_fenetre_max_40k": round(n / 40960, 1),
                       "part_lue_si_tronque_pct": round(100 * min(1, (FENETRE - 2500) / n))})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "generer"
    if action == "tailles":
        print(tailles().to_string(index=False))
    elif action == "generer":
        generer()
    elif action == "juger":
        df = juger()
        print(synthese(df).to_string())
        print(par_type(df).to_string())
    elif action == "long":
        # Grande fenêtre : CG tronquées à ~32k tokens, sur 3 questions GMF (chargement lent, beaucoup de VRAM)
        generer(systemes=["tronque"], ids=["Q07", "Q08", "Q19"], fenetre=FENETRE_LONGUE,
                fichier=DOSSIER_RESULTATS / "benchmark_fenetre_longue.csv")
