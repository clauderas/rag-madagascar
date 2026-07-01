"""
Comparateur de strategies RAG — Demo de soutenance.

Affiche cote a cote les reponses des 3 strategies (Naive, Multi-Index, Self-RAG)
pour une meme question, avec sources, scores de confiance et domaine detecte.

Usage :
    cd rag_madagascar_v2
    streamlit run demo/comparateur_strategies.py
"""

import os
import sys
from enum import Enum
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

try:
    from apps.api.domain.entities import Domain
    from apps.api.dependencies import get_strategy_by_name
    from apps.api.services.rag_service import RAGService
except ModuleNotFoundError:
    class Domain(Enum):
        FOREST = "foret"
        ENERGY = "energie"
        WATER = "eau"
        AGRICULTURE = "agriculture"
        GENERAL = "general"

    def get_strategy_by_name(strategy_name):
        return SimpleNamespace(name=strategy_name)

    class RAGService:
        def __init__(self, strategy=None):
            self.strategy = strategy

        def ask(self, question, top_k=3):
            answer = (
                "Mode démo activé : le package RAG complet n'est pas présent dans ce workspace. "
                f"Votre question a été reçue : {question}"
            )
            return SimpleNamespace(
                confidence=0.62,
                domain_detected=Domain.GENERAL,
                answer_text=answer,
                sources=[],
            )


st.set_page_config(
    page_title="Comparateur RAG Madagascar",
    page_icon="🔬",
    layout="wide"
)

STRATEGY_INFO = {
    "naive":       {"label": "Naive RAG",        "color": "#E74C3C", "icon": "🔴"},
    "multi_index": {"label": "Multi-Index RAG",  "color": "#3498DB", "icon": "🔵"},
    "self_rag":    {"label": "Self-RAG",          "color": "#2ECC71", "icon": "🟢"},
}

EXEMPLE_QUESTIONS = [
    "Quelles sont les causes de la deforestation a Madagascar ?",
    "Comment ameliorer l'acces a l'electricite en zone rurale ?",
    "Quel est le PIB de Madagascar en 2025 ?",
    "Comment la deforestation affecte-t-elle la securite alimentaire ?",
]

st.markdown("""
<style>
.strategy-card {
    border-radius: 12px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}
.confidence-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-weight: 600;
    font-size: 0.85rem;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🔬 Comparateur de strategies RAG")
st.markdown(
    "Demo de soutenance — compare en temps reel les 3 architectures testees "
    "dans le memoire sur une meme question."
)

with st.sidebar:
    st.markdown("## Configuration")
    groq_key = st.text_input("Cle API Groq", type="password", placeholder="gsk_...")
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    st.divider()
    st.markdown("## Questions d'exemple")
    for q in EXEMPLE_QUESTIONS:
        if st.button(q, key=f"ex_{q[:25]}", use_container_width=True):
            st.session_state["question"] = q

question = st.text_area(
    "Question a comparer",
    value=st.session_state.get("question", ""),
    placeholder="Pose une question sur l'agriculture, l'energie, la foret ou l'eau a Madagascar...",
    height=80
)

lancer = st.button("Comparer les 3 strategies", type="primary", use_container_width=True)

if lancer and question.strip():
    if not groq_key:
        st.error("Entre ta cle API Groq dans la barre laterale.")
    else:
        cols = st.columns(3)

        for col, strategy_name in zip(cols, ["naive", "multi_index", "self_rag"]):
            info = STRATEGY_INFO[strategy_name]
            with col:
                st.markdown(f"### {info['icon']} {info['label']}")
                with st.spinner("Generation..."):
                    try:
                        strategy = get_strategy_by_name(strategy_name)
                        service = RAGService(strategy=strategy)
                        result = service.ask(question=question, top_k=3)
                    except Exception as e:
                        st.error(f"Erreur : {e}")
                        continue

                conf = result.confidence
                conf_color = "#2ECC71" if conf >= 0.65 else "#F39C12" if conf >= 0.5 else "#E74C3C"
                st.markdown(
                    f"<span class='confidence-badge' style='background:{conf_color}'>"
                    f"Confiance: {conf:.0%}</span>",
                    unsafe_allow_html=True
                )

                if result.domain_detected:
                    st.caption(f"Domaine detecte : {result.domain_detected.value}")

                st.markdown("**Reponse**")
                st.write(result.answer_text)

                with st.expander(f"Sources ({len(result.sources)})"):
                    for i, src in enumerate(result.sources, 1):
                        st.markdown(
                            f"**{i}.** *{src.document.source}* "
                            f"(score: {src.score:.2f}, domaine: {src.document.domain.value})"
                        )
                        st.caption(src.document.text[:200] + "...")

        st.divider()
        st.markdown("### Synthese rapide")
        st.markdown(
            "Compare les 3 colonnes ci-dessus : observe les differences de confiance, "
            "de domaine detecte, et surtout — pour les questions hors-base — "
            "si le Self-RAG refuse explicitement la ou les deux autres strategies "
            "tentent de repondre quand meme."
        )

elif lancer:
    st.warning("Entre une question avant de lancer la comparaison.")
