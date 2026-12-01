"""Pipeline en graphe (LangGraph) avec une branche CRAG : noter les passages, reformuler une seule fois si besoin."""
import time
from typing import TypedDict

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END

from config import GEN_MODEL
from src.retrieval.retrieval import rechercher
from src.generation.generation import generer, MESSAGE_HORS_BASE
from src.tracing.tracing import callbacks, tracer


class Etat(TypedDict):
    question: str             # la question d'origine : c'est elle qui sert à générer la réponse
    question_recherche: str   # la question utilisée pour chercher (reformulée au 2e tour)
    contrat_id: str
    texte_cp: str
    passages: list
    pertinent: bool
    tentatives: int
    reponse: str


class Note(BaseModel):
    pertinent: bool = Field(description="true si au moins un passage contient l'information nécessaire pour répondre")


class Reformulation(BaseModel):
    question: str = Field(max_length=300, description="La question reformulée")


llm = ChatOllama(model=GEN_MODEL, temperature=0, num_ctx=8192, num_predict=300, reasoning=False)
noteur = llm.with_structured_output(Note, method="json_schema")
reformulateur = llm.with_structured_output(Reformulation, method="json_schema")


def construire_graphe(store, recherche=rechercher):
    """recherche(store, question, contrat_id) : permet de brancher une autre recherche (ex. avec reranking)."""
    @tracer("chercher")
    def n_rechercher(etat: Etat):
        return {"passages": recherche(store, etat["question_recherche"], etat["contrat_id"])}

    @tracer("noter_passages")
    def n_noter(etat: Etat):
        extraits = "\n\n".join(f"[{i}] {d.page_content[:600]}" for i, d in enumerate(etat["passages"], start=1))
        note = noteur.invoke(f"Question : {etat['question']}\n\nPassages :\n{extraits}\n\n"
                             "Au moins un de ces passages contient-il l'information nécessaire pour répondre ?",
                             config={"callbacks": callbacks()})
        return {"pertinent": note.pertinent}

    @tracer("reformuler")
    def n_reformuler(etat: Etat):
        r = reformulateur.invoke("Reformule cette question d'assuré avec le vocabulaire des Conditions Générales "
                                 f"d'assurance habitation, sans changer son sens : {etat['question']}",
                                 config={"callbacks": callbacks()})
        return {"question_recherche": r.question, "tentatives": etat["tentatives"] + 1}

    @tracer("generer")
    def n_generer(etat: Etat):
        return {"reponse": generer(etat["question"], etat["texte_cp"], etat["passages"])}

    def apres_note(etat: Etat):
        if etat["pertinent"] or etat["tentatives"] >= 1:     # une seule reformulation au maximum
            return "generer"
        return "reformuler"

    g = StateGraph(Etat)
    g.add_node("rechercher", n_rechercher)
    g.add_node("noter", n_noter)
    g.add_node("reformuler", n_reformuler)
    g.add_node("generer", n_generer)
    g.add_edge(START, "rechercher")
    g.add_edge("rechercher", "noter")
    g.add_conditional_edges("noter", apres_note, {"generer": "generer", "reformuler": "reformuler"})
    g.add_edge("reformuler", "rechercher")
    g.add_edge("generer", END)
    return g.compile()


@tracer("repondre_graphe")
def repondre_graphe(graphe, question, texte_cp, contrat_id):
    """Même sortie que repondre(), plus le nombre de reformulations."""
    if contrat_id is None:                                    # stratégie stricte, avant le graphe
        return {"reponse": MESSAGE_HORS_BASE, "passages": [], "temps": 0.0, "tentatives": 0}
    debut = time.time()
    etat = graphe.invoke({"question": question, "question_recherche": question, "contrat_id": contrat_id,
                          "texte_cp": texte_cp, "passages": [], "pertinent": False, "tentatives": 0, "reponse": ""})
    return {"reponse": etat["reponse"], "passages": etat["passages"],
            "temps": time.time() - debut, "tentatives": etat["tentatives"]}