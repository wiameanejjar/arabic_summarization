# ---------- Configuration ----------
import sys
import os
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Ajouter le dossier racine au chemin Python pour importer utils/
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Importer la fonction de nettoyage depuis utils
from utils.preprocessing import clean_arabic_text

# Interface Streamlit 
st.set_page_config(page_title="Résumé Automatique Arabe", layout="wide")
st.title("🤖 Résumé Automatique de Texte en Arabe")
st.markdown("Reproduction fidèle de l'article *'Deep Transformer Language Models for Arabic Text Summarization'*")

# Chemins vers les modèles entraînés (ajuste si nécessaire)
MODEL_PATHS = {
    "PEGASUS-XSum": "./results/pegasus_xsum",
    "mT5-Large": "./results/mt5_large",
    "mBART-Large": "./results/mbart_large",
    "AraBART": "./results/araBART"
}


col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Paramètres")
    selected_model = st.selectbox("Choisir un modèle", list(MODEL_PATHS.keys()))
    max_length = st.slider("Longueur max du résumé (tokens)", 5, 30, 12)
    num_beams = st.slider("Beam search", 1, 8, 4)
    
    st.info("""
    🔹 **Conforme à l'article** :  
    - Input tronqué à 200 tokens  
    - Output limité à 12 tokens  
    - Diacritiques supprimées
    """)

with col1:
    input_text = st.text_area(
        "Entrez votre texte arabe ici :",
        height=200,
        placeholder="مثال: يُعد الصدق هو الحل الأفضل في مثل تلك الحالات، لأن الكذب على فتاة في مثل تلك المو..."
    )
    
    if st.button("📝 Générer le résumé"):
        if not input_text.strip():
            st.error("Veuillez entrer un texte.")
        else:
            with st.spinner(f"Traitement avec {selected_model}..."):
                try:
                    # Appliquer le même prétraitement que pendant l'entraînement
                    cleaned_text = clean_arabic_text(input_text)
                    
                    if not cleaned_text:
                        st.error("Le texte nettoyé est vide. Veuillez entrer du texte arabe valide.")
                        st.stop()
                    
                    # Charger le modèle et tokenizer
                    model_path = MODEL_PATHS[selected_model]
                    tokenizer = AutoTokenizer.from_pretrained(model_path)
                    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
                    
                    # Configuration spécifique à mBART
                    if "mbart" in selected_model.lower():
                        tokenizer.src_lang = "ar_AR"
                        tokenizer.tgt_lang = "ar_AR"
                    
                    # Tokenizer l'entrée (troncature à 200 tokens)
                    inputs = tokenizer(
                        cleaned_text,
                        return_tensors="pt",
                        max_length=200,
                        truncation=True,
                        padding="max_length"
                    )
                    
                    # Déplacer sur GPU si disponible
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model.to(device)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    
                    # Génération du résumé
                    with torch.no_grad():
                        summary_ids = model.generate(
                            **inputs,
                            max_length=max_length,
                            num_beams=num_beams,
                            early_stopping=True
                        )
                    
                    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
                    
                    # Affichage des résultats
                    st.success(" Résumé généré !")
                    st.subheader("Texte d'origine (nettoyé) :")
                    st.write(cleaned_text)
                    st.subheader("Résumé :")
                    st.write(f"**{summary}**")
                    
                except Exception as e:
                    st.error(f"Erreur lors du chargement ou de la génération : {str(e)}")
                    st.code(str(e))


st.markdown("---")
st.caption("Projet NLP - Master SDIA S9 | Basé sur Chouikhi & Alsuhaibani (2022)")