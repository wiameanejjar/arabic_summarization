import streamlit as st
import sys
import subprocess
import os

# Vérifie si le Python courant est celui du .venv
VENV_PYTHON = r"C:\Users\OURAHMA\Desktop\arabic_summarization\.venv\Scripts\python.exe"

if sys.executable != VENV_PYTHON:
    st.write("Redémarrage avec le Python du .venv...")
    subprocess.run([VENV_PYTHON, *sys.argv])
    sys.exit()

# Set page config - DOIT ÊTRE LA PREMIÈRE COMMANDE STREAMLIT
st.set_page_config(
    page_title="Arabic Text Summarizer",
    page_icon="📝",
    layout="wide"
)

print("Python executable:",sys.executable)

# Imports
import torch
import numpy as np
import re
from typing import List, Tuple
import pandas as pd
from peft import PeftModel, PeftConfig
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# CSS pour une meilleure apparence
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .arabic-text {
        font-size: 1.2rem;
        line-height: 2;
        text-align: right;
        direction: rtl;
        font-family: 'Arial', sans-serif;
    }
    .summary-box {
        background-color: green;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin: 1rem 0;
    }
    .example-box {
        background-color: #EFF6FF;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        cursor: pointer;
    }
    .example-box:hover {
        background-color: #DBEAFE;
    }
    .metric-box {
        background-color: #F0F9FF;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Titre
st.markdown('<h1 class="main-header">📝 Arabic Text Summarizer</h1>', unsafe_allow_html=True)

# Initialisation de l'état de session
if 'model' not in st.session_state:
    st.session_state.model = None
    st.session_state.tokenizer = None
    st.session_state.device = None
    st.session_state.model_loaded = False

# Initialisation du texte d'entrée
if 'input_text_area' not in st.session_state:
    st.session_state.input_text_area = ""

# Vérifier si un exemple doit être chargé depuis la clé tampon
if 'selected_example_to_load' in st.session_state:
    st.session_state.input_text_area = st.session_state.selected_example_to_load
    del st.session_state.selected_example_to_load


# Chemins des modèles
BASE_MODEL = "moussaKam/AraBART"
ADAPTER_PATH = r"C:\Users\OURAHMA\Desktop\arabic_summarization\results\ARABART"

# Vérification du chemin de l'adaptateur
if not os.path.exists(ADAPTER_PATH):
    st.error(f"❌ Le chemin de l'adaptateur n'existe pas: {ADAPTER_PATH}")
    st.info("Veuillez vérifier que le modèle est dans ce dossier.")

# Fonction de nettoyage du texte arabe
DIACRITICS = re.compile(r'[\u064B-\u065F\u0670\u0610-\u061A]')

def clean_arabic(text: str) -> str:
    """Nettoyer le texte arabe en supprimant les diacritiques et les espaces supplémentaires."""
    if not isinstance(text, str):
        return ""
    text = DIACRITICS.sub("", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def calculate_readability(text: str) -> dict:
    """Calculer les métriques de lisibilité pour le texte arabe."""
    words = text.split()
    sentences = text.split('۔') if '۔' in text else text.split('.')
    sentences = [s.strip() for s in sentences if s.strip()]
    
    word_count = len(words)
    sentence_count = len(sentences) if sentences else 1
    avg_sentence_length = word_count / sentence_count if sentence_count > 0 else 0
    avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0
    
    return {
        'word_count': word_count,
        'sentence_count': sentence_count,
        'avg_sentence_length': avg_sentence_length,
        'avg_word_length': avg_word_length
    }

# Fonction pour charger le modèle
def load_model():
    """Charger le modèle fine-tuned."""
    with st.spinner("Chargement du modèle et du tokenizer..."):
        try:
            # Vérifier si l'adaptateur existe
            if not os.path.exists(ADAPTER_PATH):
                st.error(f"❌ Le chemin de l'adaptateur n'existe pas: {ADAPTER_PATH}")
                return
            
            # Charger le tokenizer
            st.write("🔧 Chargement du tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=False)
            st.success("✅ Tokenizer chargé")
            
            # Charger le modèle de base
            st.write("🔧 Chargement du modèle de base...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            if device == "cuda":
                base_model = AutoModelForSeq2SeqLM.from_pretrained(
                    BASE_MODEL,
                    torch_dtype=torch.float16
                ).to(device)
            else:
                base_model = AutoModelForSeq2SeqLM.from_pretrained(
                    BASE_MODEL,
                    torch_dtype=torch.float32
                )
            
            st.success("✅ Modèle de base chargé")
            
            # Charger l'adaptateur LoRA
            st.write("🔧 Chargement de l'adaptateur LoRA...")
            model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
            st.success("✅ Adaptateur LoRA chargé")
            
            # Fusionner les poids LoRA avec le modèle de base pour l'inférence
            st.write("🔧 Fusion des poids LoRA...")
            model = model.merge_and_unload()
            st.success("✅ Poids LoRA fusionnés")
            
            # Déplacer le modèle vers le bon device
            model = model.to(device)
            model.eval()
            
            # Sauvegarder dans l'état de session
            st.session_state.tokenizer = tokenizer
            st.session_state.model = model
            st.session_state.device = device
            st.session_state.model_loaded = True
            
            st.success(f"✅ Modèle chargé avec succès sur {device.upper()}!")
            st.info(f"Taille du vocabulaire: {tokenizer.vocab_size}")
            
        except Exception as e:
            st.error(f"❌ Erreur lors du chargement du modèle: {str(e)}")
            import traceback
            st.error(f"Traceback: {traceback.format_exc()}")

# Barre latérale pour le chargement du modèle et les paramètres
with st.sidebar:
    st.markdown("## ⚙️ Paramètres du modèle")
    
    st.markdown("#### Informations du modèle:")
    st.info(f"""
    **Modèle de base:** {BASE_MODEL}
    
    **Chemin de l'adaptateur:** {ADAPTER_PATH}
    
    **Statut:** {'✅ Chargé' if st.session_state.model_loaded else '❌ Non chargé'}
    
    **Périphérique:** {'CUDA (GPU)' if torch.cuda.is_available() else 'CPU'}
    """)
    
    if st.button("🚀 Charger le modèle", type="primary", use_container_width=True):
        load_model()
    
    if st.session_state.model_loaded:
        st.success("Modèle prêt pour l'inférence!")
    
    st.markdown("---")
    st.markdown("### ⚡ Paramètres de génération")
    
    max_input_length = st.slider(
        "Longueur maximale d'entrée",
        min_value=128,
        max_value=1024,
        value=768,
        step=64,
        help="Longueur maximale du texte d'entrée (tokens)"
    )
    
    max_summary_length = st.slider(
        "Longueur maximale du résumé",
        min_value=50,
        max_value=300,
        value=150,
        step=10,
        help="Longueur maximale du résumé généré (tokens)"
    )
    
    num_beams = st.slider(
        "Nombre de beams",
        min_value=1,
        max_value=8,
        value=4,
        help="Nombre de beams pour la recherche beam (plus élevé = meilleure qualité mais plus lent)"
    )
    
    temperature = st.slider(
        "Température",
        min_value=0.1,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Contrôle le caractère aléatoire de la génération (plus bas = plus déterministe)"
    )
    
    no_repeat_ngram_size = st.slider(
        "Taille des n-grammes non répétitifs",
        min_value=1,
        max_value=5,
        value=3,
        help="Empêche la répétition des n-grammes dans le texte généré"
    )

# Exemples pré-chargés
EXAMPLES = [
    {
        "id": 1,
        "title": "فن العمارة الإسلامية",
        "text": """العمارة الإسلامية هي فن البناء الذي طوره المسلمون في مختلف أنحاء العالم الإسلامي منذ القرن السابع الميلادي. تتميز العمارة الإسلامية بالعديد من السمات المميزة مثل استخدام الأقواس والقباب والمآذن والزخرفة الهندسية والخط العربي. تشمل العمارة الإسلامية المساجد والمدارس والقصور والقلاع والخانات. من أشهر الأمثلة على العمارة الإسلامية مسجد قبة الصخرة في القدس ومسجد قرطبة في إسبانيا وتاج محل في الهند. استخدم المعماريون المسلمون مواد بناء محلية وتقنيات متطورة في الإنشاءات. تعكس العمارة الإسلامية التنوع الثقافي للعالم الإسلامي مع الحفاظ على الوحدة الجوهرية.""",
    },
    {
        "id": 2,
        "title": "تاريخ الطب في الحضارة العربية",
        "text": """شهد الطب في الحضارة العربية الإسلامية تطوراً كبيراً خلال العصر الذهبي للإسلام من القرن الثامن إلى القرن الثالث عشر الميلادي. ترجم الأطباء المسلمون الأعمال الطبية اليونانية والهندية والفارسية وأضافوا إليها اكتشافاتهم الخاصة. من أشهر الأطباء العرب ابن سينا الذي ألف كتاب القانون في الطب الذي بقي مرجعاً طبيًا في أوروبا لقرون، والرازي الذي ألف كتاب الحاوي في الطب. أسس المسلمون المستشفيات العامة المجهزة بأقسام متخصصة والصيدليات والمدارس الطبية. اهتم الأطباء العرب بتشريح الجسم البشري وتطوير الجراحة وعلاج الأمراض بالأعشاب. ساهم الطب العربي في تطور الطب العالمي ونقل المعرفة الطبية إلى أوروبا.""",
    },
    {
        "id": 3,
        "title": "أهمية الماء في حياة الإنسان",
        "text": """الماء هو المكون الأساسي للحياة على كوكب الأرض، حيث يشكل حوالي 60% من جسم الإنسان البالغ و70% من دماغه. يحتاج الإنسان إلى شرب حوالي 2-3 لترات من الماء يومياً للحفاظ على وظائف الجسم الحيوية. يساعد الماء في تنظيم درجة حرارة الجسم ونقل المغذيات والتخلص من الفضلات. تشمل مصادر الماء الطبيعية الأنهار والبحيرات والمياه الجوفية والمحيطات. يعاني أكثر من مليار شخص في العالم من نقص المياه النظيفة. يعد تلوث المياه من المشاكل البيئية الخطيرة التي تؤثر على الصحة العامة. يجب ترشيد استهلاك الماء وحماية مصادر المياه من التلوث للحفاظ على هذه الثروة الحيوية للأجيال القادمة.""",
        
    }
]

# Fonction pour générer un résumé
def generate_summary(text: str, model_params: dict) -> Tuple[str, dict]:
    """Générer un résumé pour le texte arabe."""
    if not st.session_state.model_loaded:
        return None, None
    
    # Nettoyer le texte d'entrée
    cleaned_text = clean_arabic(text)
    
    # Tokeniser l'entrée
    inputs = st.session_state.tokenizer(
        cleaned_text,
        max_length=model_params['max_input_length'],
        truncation=True,
        padding=True,
        return_tensors="pt"
    ).to(st.session_state.device)
    
    # Générer le résumé
    with torch.no_grad():
        outputs = st.session_state.model.generate(
            **inputs,
            max_length=model_params['max_summary_length'],
            num_beams=model_params['num_beams'],
            temperature=model_params['temperature'],
            no_repeat_ngram_size=model_params['no_repeat_ngram_size'],
            early_stopping=True
        )
    
    # Décoder le résumé généré
    summary = st.session_state.tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Calculer les statistiques
    input_stats = calculate_readability(cleaned_text)
    summary_stats = calculate_readability(summary)
    
    compression_ratio = (1 - (summary_stats['word_count'] / input_stats['word_count'])) * 100 if input_stats['word_count'] > 0 else 0
    
    stats = {
        'input_words': input_stats['word_count'],
        'summary_words': summary_stats['word_count'],
        'compression_ratio': compression_ratio,
        'input_sentences': input_stats['sentence_count'],
        'summary_sentences': summary_stats['sentence_count']
    }
    
    return summary, stats

# Interface principale
tab1, = st.tabs(["📝 Résumer du texte"])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<h3 class="sub-header">📥 Texte d\'entrée</h3>', unsafe_allow_html=True)
        
        # Zone de texte d'entrée avec clé
        input_text = st.text_area(
            "Entrez le texte arabe à résumer:",
            height=300,
            placeholder="اكتب النص العربي هنا...",
            help="Entrez du texte arabe pour générer un résumé",
            key="input_text_area"
        )
        
        # Sélection d'exemples pré-chargés
        st.markdown("### أو اختر مثالاً من مجموعة البيانات:")
        selected_example = st.selectbox(
            "Sélectionnez un exemple:",
            options=EXAMPLES,
            format_func=lambda x: f"{x['id']}. {x['title']}",
            help="Choisissez un exemple pré-chargé",
            key="example_selector"
        )
        
        if selected_example:
            if st.button(f"📥 Charger l'exemple {selected_example['id']}", key=f"load_example_btn_{selected_example['id']}"):
                st.session_state.selected_example_to_load = selected_example['text']
                st.experimental_rerun() 

    
    with col2:
        st.markdown('<h3 class="sub-header">📤 Résumé généré</h3>', unsafe_allow_html=True)
        
        if not st.session_state.model_loaded:
            st.warning("⚠️ Veuillez d'abord charger le modèle depuis la barre latérale.")
        elif input_text:
            # Bouton pour générer le résumé
            if st.button("✨ Générer le résumé", type="primary", use_container_width=True, key="generate_btn"):
                with st.spinner("Génération du résumé en cours..."):
                    model_params = {
                        'max_input_length': max_input_length,
                        'max_summary_length': max_summary_length,
                        'num_beams': num_beams,
                        'temperature': temperature,
                        'no_repeat_ngram_size': no_repeat_ngram_size
                    }
                    
                    summary, stats = generate_summary(input_text, model_params)
                    
                    if summary:
                        st.markdown('<div class="arabic-text">', unsafe_allow_html=True)
                        st.write(summary)
                        st.markdown('</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Afficher les statistiques
                        col_stat1, col_stat2, col_stat3 = st.columns(3)
                        with col_stat1:
                            st.metric("Mots d'entrée", stats['input_words'])
                        with col_stat2:
                            st.metric("Mots du résumé", stats['summary_words'])
                        with col_stat3:
                            st.metric("Compression", f"{stats['compression_ratio']:.1f}%")
                        
        else:
            st.info("📝 Entrez du texte arabe ou sélectionnez un exemple pour commencer.")