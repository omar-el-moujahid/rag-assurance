# etape1_taille_tokens.py
from pypdf import PdfReader
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")  # tokenizer seul, quelques Mo

# À adapter : tes contrat_id -> chemins des PDF de CG (comme dans ton indexation)
CONTRATS = {
    "luko": ["data/luko_HCE.pdf", "data/luko_HMIN_2504.pdf"],
    "sogessur": ["data/sg_D.pdf", "data/sg_F.pdf", "data/sg_G_190315.pdf"],
    "gmf": ["data/gmf_domo_pass.pdf"],
    "matmut": ["data/matmut_rp.pdf"],
}
FENETRE = 8192

for contrat, fichiers in CONTRATS.items():
    texte = ""
    pages = 0
    for f in fichiers:
        reader = PdfReader(f)
        pages += len(reader.pages)
        texte += "\n".join(p.extract_text() or "" for p in reader.pages)
    n = len(tok.encode(texte))
    print(f"{contrat:10s} {pages:4d} pages  {n:8,d} tokens  = {n/FENETRE:5.1f} × la fenêtre")