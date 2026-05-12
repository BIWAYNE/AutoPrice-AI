import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AutoPrice AI — Estimation de véhicules d'occasion",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }

/* ── Background ── */
.stApp { background-color: #080C14; }
section.main, .main .block-container {
    background-color: #080C14;
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* ── Typography ── */
.stApp, .stApp p, .stApp span, .stApp div, .stApp label {
    font-family: 'Inter', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: #F1F5F9 !important;
}

/* ── HERO ── */
.hero {
    background: #0D1728;
    border-radius: 18px;
    border: 1px solid rgba(245,158,11,0.18);
    padding: 2.75rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-line {
    position: absolute;
    left: 0; top: 0; bottom: 0;
    width: 4px;
    background: linear-gradient(180deg, #F59E0B 0%, #D97706 100%);
    border-radius: 18px 0 0 18px;
}
.hero-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    color: #F59E0B;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-bottom: 0.6rem;
    font-family: 'Inter', sans-serif;
}
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    color: #F1F5F9;
    margin: 0 0 0.6rem 0;
    letter-spacing: -0.025em;
    line-height: 1.1;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.hero-title em { font-style: normal; color: #F59E0B; }
.hero-sub {
    font-size: 0.95rem;
    color: #64748B;
    margin: 0 0 1.5rem 0;
    line-height: 1.65;
    max-width: 520px;
}
.chips { display: flex; gap: 0.5rem; flex-wrap: wrap; }
.chip {
    display: inline-flex;
    align-items: center;
    padding: 0.3rem 0.8rem;
    border-radius: 6px;
    background: rgba(245,158,11,0.08);
    border: 1px solid rgba(245,158,11,0.2);
    color: #FCD34D;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    font-family: 'Inter', sans-serif;
}

/* ── STATUS ── */
.status-ok {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    color: #34D399;
    font-weight: 500;
    padding: 0.3rem 0.75rem;
    background: rgba(52,211,153,0.07);
    border: 1px solid rgba(52,211,153,0.18);
    border-radius: 6px;
    margin-bottom: 1.25rem;
    font-family: 'Inter', sans-serif;
}
.status-warn {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.72rem;
    color: #FBBF24;
    font-weight: 500;
    padding: 0.3rem 0.75rem;
    background: rgba(251,191,36,0.07);
    border: 1px solid rgba(251,191,36,0.18);
    border-radius: 6px;
    margin-bottom: 1.25rem;
    font-family: 'Inter', sans-serif;
}

/* ── PRICE CARD ── */
.price-card {
    background: #0D1728;
    border-radius: 18px;
    border: 1px solid rgba(245,158,11,0.2);
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 0 50px rgba(245,158,11,0.06), 0 8px 32px rgba(0,0,0,0.3);
}
.price-eyebrow {
    font-size: 0.68rem;
    font-weight: 700;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 0.75rem;
    font-family: 'Inter', sans-serif;
}
@keyframes priceReveal {
    from { opacity: 0; transform: scale(0.93); }
    to   { opacity: 1; transform: scale(1);    }
}
.price-amount {
    font-size: 4.5rem;
    font-weight: 800;
    color: #F59E0B;
    line-height: 1;
    margin-bottom: 0.5rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    letter-spacing: -0.02em;
    animation: priceReveal 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.price-range {
    font-size: 0.82rem;
    color: #475569;
    font-family: 'Inter', sans-serif;
    margin-bottom: 0.75rem;
}
.price-range b { color: #64748B; }

/* ── CONFIDENCE BADGE ── */
.confidence-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.3rem 0.85rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    font-family: 'Inter', sans-serif;
}
.confidence-high { background: rgba(52,211,153,0.09);  border: 1px solid rgba(52,211,153,0.22);  color: #34D399; }
.confidence-good { background: rgba(251,191,36,0.09);  border: 1px solid rgba(251,191,36,0.22);  color: #FBBF24; }
.confidence-mod  { background: rgba(148,163,184,0.09); border: 1px solid rgba(148,163,184,0.18); color: #94A3B8; }

/* ── KPI CARDS ── */
.kpi-card {
    background: #0F1724;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    border: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 1.75rem;
    transition: border-color 0.2s, transform 0.2s;
}
.kpi-card:hover {
    border-color: rgba(245,158,11,0.35);
    transform: translateY(-3px);
}
.kpi-label {
    font-size: 0.62rem;
    color: #475569;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.4rem;
    font-family: 'Inter', sans-serif;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #F1F5F9;
    line-height: 1.1;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* ── SECTION TITLE ── */
.section-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 0 0 0.9rem 0;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* ── INFO CARDS ── */
.info-card {
    background: #0F1724;
    border-radius: 14px;
    padding: 1.5rem;
    border: 1px solid rgba(255,255,255,0.06);
    height: 100%;
    transition: border-color 0.2s, transform 0.2s;
}
.info-card:hover {
    border-color: rgba(245,158,11,0.18);
    transform: translateY(-2px);
}
.info-card-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 0.6rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.info-card p {
    font-size: 0.85rem;
    color: #64748B;
    line-height: 1.65;
    margin: 0;
}
.info-card strong { color: #94A3B8; }

/* ── INTERPRETATION CARD ── */
.interp-card {
    background: #0F1724;
    border-radius: 14px;
    padding: 1.5rem;
    border: 1px solid rgba(255,255,255,0.06);
}
.interp-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 1rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.interp-row {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
}
.interp-row:last-child { border-bottom: none; }
.interp-icon { font-size: 0.7rem; font-weight: 700; min-width: 1rem; margin-top: 0.15rem; }
.interp-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: #F1F5F9;
    font-family: 'Plus Jakarta Sans', sans-serif;
    line-height: 1.3;
}
.interp-desc {
    font-size: 0.72rem;
    color: #475569;
    font-family: 'Inter', sans-serif;
    margin-top: 0.1rem;
}

/* ── ONBOARDING ── */
.intro-bar {
    background: #0F1724;
    border-radius: 10px;
    border: 1px solid rgba(255,255,255,0.06);
    padding: 0.85rem 1.25rem;
    font-size: 0.83rem;
    color: #475569;
    margin-bottom: 1.5rem;
    font-family: 'Inter', sans-serif;
}
.step-card {
    background: #0F1724;
    border-radius: 16px;
    padding: 1.75rem 1.5rem;
    border: 1px solid rgba(255,255,255,0.06);
    text-align: center;
    transition: border-color 0.2s, transform 0.2s;
}
.step-card:hover {
    border-color: rgba(245,158,11,0.18);
    transform: translateY(-2px);
}
.step-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 36px;
    height: 36px;
    border-radius: 9px;
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.2);
    font-size: 0.95rem;
    font-weight: 800;
    color: #F59E0B;
    margin-bottom: 0.85rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.step-title {
    font-size: 0.875rem;
    font-weight: 700;
    color: #F1F5F9;
    margin-bottom: 0.4rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.step-desc {
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.5;
    font-family: 'Inter', sans-serif;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background-color: #0A1628;
    border-right: 1px solid rgba(255,255,255,0.05);
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] span {
    color: #94A3B8 !important;
    font-family: 'Inter', sans-serif;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #F1F5F9 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.sidebar-sep {
    font-size: 0.6rem;
    font-weight: 700;
    color: #F59E0B;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    padding: 0.5rem 0 0.35rem 0;
    border-bottom: 1px solid rgba(245,158,11,0.12);
    margin-bottom: 0.5rem;
    margin-top: 0.25rem;
    font-family: 'Inter', sans-serif;
}

/* ── BUTTON ── */
.stButton > button {
    background-color: #F59E0B !important;
    color: #080C14 !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.04em !important;
    transition: background-color 0.2s, transform 0.15s !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.stButton > button:hover {
    background-color: #D97706 !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ── EXPORT BUTTON ── */
.export-wrap .stDownloadButton > button {
    background: linear-gradient(135deg, rgba(245,158,11,0.12), rgba(217,119,6,0.08)) !important;
    border: 1px solid rgba(245,158,11,0.45) !important;
    color: #FBBF24 !important;
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    border-radius: 10px !important;
    transition: background 0.2s, border-color 0.2s, transform 0.15s !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.export-wrap .stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(245,158,11,0.22), rgba(217,119,6,0.15)) !important;
    border-color: rgba(245,158,11,0.7) !important;
    transform: translateY(-1px) !important;
}

/* ── ANIMATIONS ── */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0);   }
}
.hero       { animation: fadeUp 0.4s ease both; }
.price-card { animation: fadeUp 0.35s ease both; }
.kpi-card   { animation: fadeUp 0.4s ease both; }
.info-card  { animation: fadeUp 0.4s ease both; }
.step-card  { animation: fadeUp 0.4s ease both; }
.interp-card { animation: fadeUp 0.4s ease both; }

/* ── LOADING ── */
@keyframes pulse {
    0%, 100% { opacity: 1;   }
    50%       { opacity: 0.3; }
}
.loading-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.9rem 1.25rem;
    background: #0F1724;
    border: 1px solid rgba(245,158,11,0.2);
    border-radius: 10px;
    font-size: 0.85rem;
    color: #94A3B8;
    font-family: 'Inter', sans-serif;
    margin-bottom: 1rem;
}
.loading-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #F59E0B;
    animation: pulse 1.2s ease-in-out infinite;
    flex-shrink: 0;
}

/* ── MISC ── */
.stSpinner > div { border-top-color: #F59E0B !important; }
hr {
    border: none;
    height: 1px;
    background: rgba(255,255,255,0.05);
    margin: 2rem 0;
}

/* ── FOOTER ── */
.footer {
    text-align: center;
    padding: 1.75rem 0 0.5rem 0;
    border-top: 1px solid rgba(255,255,255,0.05);
    margin-top: 1.5rem;
}
.footer p {
    font-size: 0.72rem;
    color: #1E293B;
    margin: 0.2rem 0;
    font-family: 'Inter', sans-serif;
}

/* ── RESET BUTTON ── */
.reset-wrap .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(148,163,184,0.2) !important;
    color: #475569 !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    letter-spacing: 0.02em !important;
    transition: border-color 0.2s, color 0.2s !important;
}
.reset-wrap .stButton > button:hover {
    border-color: rgba(148,163,184,0.4) !important;
    color: #94A3B8 !important;
    background: rgba(148,163,184,0.05) !important;
    transform: none !important;
}

/* ── MARKET COMPARISON ── */
.market-bar {
    display: flex;
    align-items: center;
    gap: 1rem;
    background: #0F1724;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.06);
    padding: 0.85rem 1.25rem;
    margin-bottom: 1.5rem;
    font-family: 'Inter', sans-serif;
    flex-wrap: wrap;
}
.market-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 700;
    white-space: nowrap;
}
.market-low  { background: rgba(52,211,153,0.09);  border: 1px solid rgba(52,211,153,0.22);  color: #34D399; }
.market-mid  { background: rgba(251,191,36,0.09);  border: 1px solid rgba(251,191,36,0.22);  color: #FBBF24; }
.market-high { background: rgba(248,113,113,0.09); border: 1px solid rgba(248,113,113,0.22); color: #F87171; }
.market-text { font-size: 0.82rem; color: #475569; }
.market-text b { color: #64748B; }

/* ── HISTORY ── */
.hist-price { font-size: 0.88rem; font-weight: 700; color: #F59E0B; }
.hist-label { font-size: 0.72rem; color: #475569; margin-top: 0.1rem; }
.hist-load-wrap .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(245,158,11,0.2) !important;
    color: #F59E0B !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    padding: 0.15rem 0.55rem !important;
    border-radius: 6px !important;
    letter-spacing: 0.01em !important;
    transition: border-color 0.2s, background 0.2s !important;
}
.hist-load-wrap .stButton > button:hover {
    background: rgba(245,158,11,0.07) !important;
    border-color: rgba(245,158,11,0.4) !important;
    transform: none !important;
}

/* ── RESPONSIVE MOBILE ── */
@media (max-width: 768px) {
    .price-amount { font-size: 2.8rem; }
    .hero-title   { font-size: 1.9rem; }
    .hero         { padding: 1.75rem 1.5rem; }
    .main .block-container { padding-left: 0.75rem; padding-right: 0.75rem; }
    .kpi-value    { font-size: 1.35rem; }
    .market-bar   { flex-direction: column; align-items: flex-start; gap: 0.5rem; }
}
</style>
""", unsafe_allow_html=True)

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent / "models/best_model.joblib"

@st.cache_resource
def load_model():
    """Charge le modèle avec mise en cache"""
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f" Erreur de chargement du modèle: {e}")
        return None

def format_price(price):
    """Formate le prix en dollars"""
    if price is None:
        return "—"
    return f"${price:,.0f}"

def get_model_columns():
    """Récupère les colonnes attendues par le modèle"""
    return ['id', 'region', 'year', 'manufacturer', 'model', 'condition',
            'cylinders', 'fuel', 'odometer', 'title_status', 'transmission',
            'drive', 'size', 'type', 'paint_color', 'state', 'lat', 'long']

def create_input_dataframe(inputs):
    """Crée le DataFrame d'entrée pour le modèle"""
    columns = get_model_columns()
    data = {col: [inputs.get(col, '')] for col in columns}
    return pd.DataFrame(data)

def compute_confidence(title_status, odometer, year, condition):
    """Score de confiance heuristique 0–100"""
    score = 0
    if title_status == 'clean':
        score += 35
    score += max(0, min(30, 30 - int(odometer / 10000)))
    score += max(0, min(20, int((year - 2005) * 20 / 15)))
    if condition in ['excellent', 'like new']:
        score += 15
    elif condition == 'good':
        score += 10
    return min(100, score)

def get_price_interpretation(inputs):
    """Retourne les facteurs clés influençant la prédiction"""
    factors = []
    yr = int(inputs['year'])
    if yr >= 2018:
        factors.append(("▲", "Année récente", f"{yr} — valorise le prix positivement", "#34D399"))
    elif yr >= 2012:
        factors.append(("◆", "Année correcte", f"{yr} — impact neutre sur le marché", "#94A3B8"))
    else:
        factors.append(("▼", "Véhicule ancien", f"{yr} — pression baissière sur le prix", "#F87171"))

    km = int(inputs['odometer'])
    if km < 60000:
        factors.append(("▲", "Faible kilométrage", f"{km:,} km — atout majeur", "#34D399"))
    elif km < 130000:
        factors.append(("◆", "Kilométrage raisonnable", f"{km:,} km — dans la norme du marché", "#94A3B8"))
    else:
        factors.append(("▼", "Kilométrage élevé", f"{km:,} km — impact négatif sur le prix", "#F87171"))

    if inputs['transmission'] == 'automatic':
        factors.append(("▲", "Transmission automatique", "Demande plus forte sur le marché", "#34D399"))
    else:
        factors.append(("◆", "Transmission manuelle", "Segment de niche, moins recherché", "#94A3B8"))

    if inputs['title_status'] == 'clean':
        factors.append(("▲", "Titre propre", "Aucune mention négative — rassure l'acheteur", "#34D399"))
    elif inputs['title_status'] in ['salvage', 'rebuilt']:
        factors.append(("▼", "Titre dégradé", "Décote significative attendue sur le marché", "#F87171"))
    else:
        factors.append(("◆", "Statut du titre", f"{inputs['title_status'].title()}", "#94A3B8"))

    return factors

def get_market_reference(vehicle_type, year, manufacturer):
    """Retourne un prix de référence marché heuristique"""
    base = {
        'sedan': 15000, 'SUV': 22000, 'pickup': 26000, 'truck': 24000,
        'coupe': 17000, 'hatchback': 13000, 'wagon': 14000, 'van': 16000, 'other': 15000
    }.get(vehicle_type, 15000)
    age = max(1, 2026 - int(year))
    depreciation = max(0.15, 1 - age * 0.075)
    premium = {
        'bmw': 1.65, 'mercedes-benz': 1.75, 'audi': 1.5,
        'volkswagen': 1.1, 'toyota': 1.05, 'honda': 1.03
    }
    mfr_factor = premium.get(manufacturer, 1.0)
    return base * depreciation * mfr_factor

def generate_export_html(inputs, predicted_price, confidence):
    """Génère un rapport HTML téléchargeable"""
    age = 2026 - int(inputs['year'])
    km_label = "faible" if inputs['odometer'] < 80000 else "moyen" if inputs['odometer'] < 150000 else "élevé"
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>AutoPrice AI — Estimation</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; max-width: 720px; margin: 40px auto; color: #1E293B; line-height: 1.6; }}
  h1 {{ color: #D97706; font-size: 1.8rem; margin-bottom: 0.2rem; }}
  .subtitle {{ color: #94A3B8; font-size: 0.85rem; margin-bottom: 1.5rem; }}
  .price-block {{ background: #FEF3C7; border-left: 4px solid #D97706; padding: 1rem 1.5rem; border-radius: 8px; margin: 1.5rem 0; }}
  .price-main {{ font-size: 2.5rem; font-weight: 800; color: #D97706; }}
  .price-sub {{ font-size: 0.88rem; color: #92400E; margin-top: 0.25rem; }}
  .conf {{ display: inline-block; margin-top: 0.5rem; padding: 0.2rem 0.75rem; border-radius: 20px; font-size: 0.78rem; font-weight: 600; background: #D1FAE5; color: #065F46; }}
  h2 {{ font-size: 1rem; color: #475569; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 2rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; }}
  td, th {{ padding: 9px 14px; border-bottom: 1px solid #E2E8F0; text-align: left; font-size: 0.88rem; }}
  th {{ background: #F8FAFC; font-weight: 700; color: #475569; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; }}
  tr:last-child td {{ border-bottom: none; }}
  footer {{ margin-top: 2rem; padding-top: 1rem; border-top: 1px solid #E2E8F0; font-size: 0.72rem; color: #94A3B8; text-align: center; }}
</style>
</head>
<body>
<h1>AutoPrice AI</h1>
<p class="subtitle">Rapport d'estimation · Projet de Synthèse INF4173 · Hiver 2026</p>
<div class="price-block">
  <div class="price-main">{format_price(predicted_price)}</div>
  <div class="price-sub">Fourchette indicative : {format_price(predicted_price * 0.9)} — {format_price(predicted_price * 1.1)} (±10 %)</div>
  <div class="conf">Confiance : {confidence} %</div>
</div>
<h2>Caractéristiques du véhicule</h2>
<table>
<tr><th>Champ</th><th>Valeur</th></tr>
<tr><td>Constructeur</td><td>{inputs['manufacturer'].title()}</td></tr>
<tr><td>Modèle</td><td>{inputs['model'].title()}</td></tr>
<tr><td>Année</td><td>{int(inputs['year'])}</td></tr>
<tr><td>Kilométrage</td><td>{int(inputs['odometer']):,} km ({km_label})</td></tr>
<tr><td>État</td><td>{inputs['condition'].title()}</td></tr>
<tr><td>Carburant</td><td>{inputs['fuel'].title()}</td></tr>
<tr><td>Transmission</td><td>{inputs['transmission'].title()}</td></tr>
<tr><td>Traction</td><td>{inputs['drive'].upper()}</td></tr>
<tr><td>Type</td><td>{inputs['type'].title()}</td></tr>
<tr><td>Couleur</td><td>{inputs['paint_color'].title()}</td></tr>
<tr><td>Statut titre</td><td>{inputs['title_status'].title()}</td></tr>
<tr><td>Âge estimé</td><td>{age} ans</td></tr>
</table>
<footer>Généré par AutoPrice AI &nbsp;·&nbsp; Cheick Dit Papa Diarra &nbsp;·&nbsp; Mouhamadou Thiam &nbsp;·&nbsp; Université du Québec en Outaouais</footer>
</body>
</html>"""

# ─── PRESETS & SESSION STATE ───────────────────────────────────────────────────

PRESETS = {
    'sport': {
        'sb_year': 2019, 'sb_manufacturer': 'ford', 'sb_model_name': 'mustang',
        'sb_condition': 'good', 'sb_cylinders': '8 cylinders', 'sb_fuel': 'gas',
        'sb_transmission': 'manual', 'sb_drive': 'rwd', 'sb_type': 'coupe',
        'sb_size': 'mid-size', 'sb_paint_color': 'black',
        'sb_title_status': 'clean', 'sb_odometer': 35000,
    },
    'family': {
        'sb_year': 2020, 'sb_manufacturer': 'toyota', 'sb_model_name': 'highlander',
        'sb_condition': 'good', 'sb_cylinders': '6 cylinders', 'sb_fuel': 'gas',
        'sb_transmission': 'automatic', 'sb_drive': 'fwd', 'sb_type': 'SUV',
        'sb_size': 'full-size', 'sb_paint_color': 'white',
        'sb_title_status': 'clean', 'sb_odometer': 60000,
    },
}

_defaults = {
    'sb_year': 2018, 'sb_manufacturer': 'toyota', 'sb_model_name': 'camry',
    'sb_condition': 'good', 'sb_cylinders': '4 cylinders', 'sb_fuel': 'gas',
    'sb_transmission': 'automatic', 'sb_drive': 'fwd', 'sb_type': 'sedan',
    'sb_size': 'mid-size', 'sb_paint_color': 'white',
    'sb_title_status': 'clean', 'sb_odometer': 50000,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if 'estimation_history' not in st.session_state:
    st.session_state.estimation_history = []

if 'preset' in st.session_state:
    preset_key = st.session_state.preset
    if preset_key in PRESETS:
        for k, v in PRESETS[preset_key].items():
            st.session_state[k] = v
    del st.session_state['preset']

# ─── HERO ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <div class="hero-line"></div>
    <div class="hero-eyebrow">Projet de Synthèse · INF4173 · Hiver 2026</div>
    <div class="hero-title">Auto<em>Price</em> AI</div>
    <div class="hero-sub">Estimez le prix de marché d'un véhicule d'occasion en quelques secondes grâce au machine learning.</div>
    <div class="chips">
        <span class="chip">⬡ LightGBM</span>
        <span class="chip">426 K+ véhicules</span>
        <span class="chip">R² 82.4 %</span>
        <span class="chip">MAE ≈ 3 667 $</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Configurateur")
    st.markdown('<p style="font-size:0.78rem;color:#334155;margin-top:-0.5rem;margin-bottom:1rem">Renseignez les caractéristiques du véhicule</p>', unsafe_allow_html=True)

    # Suggestions rapides
    st.markdown('<div class="sidebar-sep">Suggestions rapides</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Sportive", use_container_width=True):
            st.session_state.preset = "sport"
            st.rerun()
    with col2:
        if st.button("Familiale", use_container_width=True):
            st.session_state.preset = "family"
            st.rerun()

    st.markdown('<div class="reset-wrap">', unsafe_allow_html=True)
    if st.button("↺ Réinitialiser les champs", use_container_width=True):
        for k, v in _defaults.items():
            st.session_state[k] = v
        if 'preset' in st.session_state:
            del st.session_state['preset']
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    # Section 1: Caractéristiques principales
    st.markdown('<div class="sidebar-sep">Caractéristiques principales</div>', unsafe_allow_html=True)

    year = st.slider("Année", min_value=1990, max_value=2026, step=1, key='sb_year')
    odometer = st.number_input("Kilométrage (km)", min_value=0, max_value=500000, step=1000,
                               key='sb_odometer', help="Kilométrage total du véhicule")

    manufacturer = st.selectbox("Constructeur",
        ["toyota", "ford", "chevrolet", "honda", "nissan", "jeep", "ram", "gmc",
         "bmw", "mercedes-benz", "audi", "volkswagen", "hyundai", "kia"],
        key='sb_manufacturer')

    model_options = {
        "toyota": ["camry", "corolla", "rav4", "highlander", "tacoma", "4runner"],
        "ford": ["f-150", "escape", "explorer", "mustang", "focus", "fusion"],
        "chevrolet": ["silverado", "equinox", "malibu", "traverse", "cruze", "tahoe"],
        "honda": ["civic", "accord", "cr-v", "pilot", "odyssey", "fit"],
        "nissan": ["altima", "sentra", "rogue", "pathfinder", "maxima", "frontier"],
    }

    cur_models = model_options.get(manufacturer, ["autre"])
    if st.session_state.get('sb_model_name') not in cur_models:
        st.session_state.sb_model_name = cur_models[0]
    model_name = st.selectbox("Modèle", cur_models, key='sb_model_name')

    # Section 2: État et équipements
    st.markdown('<div class="sidebar-sep">État et équipements</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        condition = st.selectbox("État",
            ["excellent", "good", "fair", "like new", "salvage"], key='sb_condition')
        cylinders = st.selectbox("Cylindres",
            ["4 cylinders", "6 cylinders", "8 cylinders", "other"], key='sb_cylinders')
    with col2:
        fuel = st.selectbox("Carburant",
            ["gas", "diesel", "hybrid", "electric", "other"], key='sb_fuel')
        transmission = st.selectbox("Transmission",
            ["automatic", "manual", "other"], key='sb_transmission')

    drive = st.selectbox("Traction", ["4wd", "fwd", "rwd"], key='sb_drive')

    # Section 3: Détails supplémentaires
    st.markdown('<div class="sidebar-sep">Détails supplémentaires</div>', unsafe_allow_html=True)

    vehicle_type = st.selectbox("Type de véhicule",
        ["sedan", "SUV", "pickup", "truck", "coupe", "hatchback", "wagon", "van", "other"],
        key='sb_type')
    size = st.selectbox("Taille",
        ["compact", "mid-size", "full-size", "sub-compact"], key='sb_size')
    paint_color = st.selectbox("Couleur",
        ["white", "black", "silver", "grey", "blue", "red", "green", "brown", "other"],
        key='sb_paint_color')
    title_status = st.selectbox("Statut du titre",
        ["clean", "rebuilt", "salvage", "lien", "missing"], key='sb_title_status')

    # Localisation
    with st.expander("Localisation (optionnel)"):
        region = st.text_input("Région", value="montreal")
        state = st.text_input("État / Province", value="qc")
        col1, col2 = st.columns(2)
        with col1:
            lat = st.number_input("Latitude", value=45.5017, format="%.4f")
        with col2:
            lon = st.number_input("Longitude", value=-73.5673, format="%.4f")
        car_id = st.number_input("ID", value=1, min_value=1)

    st.markdown("---")

    predict_button = st.button("ESTIMER LE PRIX", use_container_width=True, type="primary")

    # Historique des estimations
    if st.session_state.estimation_history:
        with st.expander(f"Historique ({len(st.session_state.estimation_history)})"):
            for i, e in enumerate(st.session_state.estimation_history):
                col_info, col_btn = st.columns([4, 1])
                with col_info:
                    st.markdown(f"""
                    <div style="padding:0.3rem 0">
                        <div class="hist-price">{format_price(e['price'])}</div>
                        <div class="hist-label">{e['label']} · {e['time']}</div>
                    </div>""", unsafe_allow_html=True)
                with col_btn:
                    st.markdown('<div class="hist-load-wrap">', unsafe_allow_html=True)
                    if st.button("↩", key=f"hist_{i}", help="Recharger ce véhicule"):
                        for k, v in e['inputs'].items():
                            st.session_state[k] = v
                        st.rerun()
                    st.markdown('</div>', unsafe_allow_html=True)
                if i < len(st.session_state.estimation_history) - 1:
                    st.markdown(
                        '<hr style="border:none;height:1px;background:rgba(255,255,255,0.04);margin:0.1rem 0">',
                        unsafe_allow_html=True
                    )


# ─── ZONE PRINCIPALE ──────────────────────────────────────────────────────────

input_data = {
    'id': car_id if 'car_id' in locals() else 1,
    'region': region if 'region' in locals() else 'montreal',
    'year': float(year),
    'manufacturer': manufacturer,
    'model': model_name,
    'condition': condition,
    'cylinders': cylinders,
    'fuel': fuel,
    'odometer': float(odometer),
    'title_status': title_status,
    'transmission': transmission,
    'drive': drive,
    'size': size,
    'type': vehicle_type,
    'paint_color': paint_color,
    'state': state if 'state' in locals() else 'qc',
    'lat': float(lat) if 'lat' in locals() else 45.5017,
    'long': float(lon) if 'lon' in locals() else -73.5673,
}

input_df = create_input_dataframe(input_data)

model_exists = MODEL_PATH.exists()

if model_exists:
    st.markdown('<div class="status-ok">● Modèle chargé — prêt à estimer</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="status-warn">⚠ Modèle introuvable — vérifiez models/best_model.joblib</div>', unsafe_allow_html=True)

# ─── PRÉDICTION ───────────────────────────────────────────────────────────────

if predict_button or 'last_prediction' in st.session_state:

    if predict_button:
        st.markdown("""
        <div class="loading-bar">
            <div class="loading-dot"></div>
            <span>Analyse du véhicule en cours…</span>
        </div>
        """, unsafe_allow_html=True)
        if model_exists:
            try:
                model = load_model()
                if model is not None:
                    prediction = model.predict(input_df)[0]
                    st.session_state.last_prediction = prediction
                    st.session_state.prediction_success = True
                    entry = {
                        'price': prediction,
                        'time': datetime.now().strftime('%H:%M'),
                        'label': f"{manufacturer.title()} {model_name.title()} {int(year)}",
                        'inputs': {k: st.session_state[k] for k in _defaults}
                    }
                    st.session_state.estimation_history = (
                        [entry] + st.session_state.estimation_history
                    )[:5]
                else:
                    st.session_state.prediction_success = False
            except Exception as e:
                st.error(f"Erreur lors de la prédiction: {str(e)}")
                st.session_state.prediction_success = False
                with st.expander("Informations de débogage"):
                    st.write("**Colonnes envoyées:**", input_df.columns.tolist())
                    st.write("**Données:**")
                    st.dataframe(input_df)
                    st.write("**Erreur complète:**")
                    st.exception(e)
        else:
            st.session_state.prediction_success = False

    if st.session_state.get('prediction_success', False):
        predicted_price = st.session_state.last_prediction

        # ── Confiance ──
        confidence = compute_confidence(title_status, odometer, year, condition)
        if confidence >= 80:
            conf_class, conf_label = "confidence-high", f"Confiance élevée · {confidence} %"
        elif confidence >= 60:
            conf_class, conf_label = "confidence-good", f"Confiance bonne · {confidence} %"
        else:
            conf_class, conf_label = "confidence-mod",  f"Confiance modérée · {confidence} %"

        # ── Prix principal ──
        st.markdown(f"""
        <div class="price-card">
            <div class="price-eyebrow">Prix estimé</div>
            <div class="price-amount">{format_price(predicted_price)}</div>
            <div class="price-range">Fourchette indicative &nbsp;·&nbsp; <b>{format_price(predicted_price * 0.9)}</b> — <b>{format_price(predicted_price * 1.1)}</b> &nbsp;(±10 %)</div>
            <div><span class="confidence-badge {conf_class}">● {conf_label}</span></div>
        </div>
        """, unsafe_allow_html=True)

        # ── Comparaison au marché ──
        market_ref = get_market_reference(vehicle_type, year, manufacturer)
        ratio = predicted_price / market_ref
        if ratio < 0.87:
            mk_class, mk_icon, mk_label = "market-low", "↓", "Prix inférieur au marché"
        elif ratio > 1.13:
            mk_class, mk_icon, mk_label = "market-high", "↑", "Prix supérieur au marché"
        else:
            mk_class, mk_icon, mk_label = "market-mid", "≈", "Prix cohérent avec le marché"

        sign = "+" if ratio >= 1 else ""
        st.markdown(f"""
        <div class="market-bar">
            <span class="market-badge {mk_class}">{mk_icon} {mk_label}</span>
            <span class="market-text">Référence estimée : <b>{format_price(market_ref)}</b>
            &nbsp;·&nbsp; Écart : <b>{sign}{(ratio - 1) * 100:.0f} %</b></span>
        </div>
        """, unsafe_allow_html=True)

        # ── KPI secondaires ──
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Année</div><div class="kpi-value">{int(year)}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Kilométrage</div><div class="kpi-value">{odometer:,.0f} km</div></div>', unsafe_allow_html=True)
        with col3:
            age = 2026 - year
            price_per_year = predicted_price / max(age, 1)
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Prix / An</div><div class="kpi-value">{format_price(price_per_year)}</div></div>', unsafe_allow_html=True)

        st.markdown("---")

        # ── Graphiques ──
        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-title">Impact du kilométrage</div>', unsafe_allow_html=True)

            km_range = np.linspace(0, 250000, 50)
            prices = []
            for km in km_range:
                temp_data = input_data.copy()
                temp_data['odometer'] = float(km)
                temp_df = create_input_dataframe(temp_data)
                try:
                    model = load_model()
                    if model is not None:
                        pred = model.predict(temp_df)[0]
                        prices.append(pred)
                    else:
                        prices.append(None)
                except:
                    prices.append(None)

            if None not in prices:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=km_range, y=prices,
                    mode='lines',
                    fill='tozeroy',
                    line=dict(color='#FBBF24', width=3),
                    fillcolor='rgba(251,191,36,0.13)'
                ))
                fig.add_vline(x=odometer, line_dash="dash", line_color="#60A5FA",
                             annotation_text="Votre véhicule", annotation_font_color="#60A5FA")
                fig.update_layout(
                    xaxis_title="Kilométrage",
                    yaxis_title="Prix estimé ($)",
                    template="plotly_dark",
                    showlegend=False,
                    height=320,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(13,23,40,1)',
                    margin=dict(l=0, r=0, t=10, b=0),
                    font=dict(family='Inter', color='#64748B', size=11)
                )
                fig.update_xaxes(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.05)')
                fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.05)')
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown('<div class="section-title">Impact de l\'année</div>', unsafe_allow_html=True)

            year_range = np.arange(2010, 2027)
            prices_year = []
            for yr in year_range:
                temp_data = input_data.copy()
                temp_data['year'] = float(yr)
                temp_df = create_input_dataframe(temp_data)
                try:
                    model = load_model()
                    if model is not None:
                        pred = model.predict(temp_df)[0]
                        prices_year.append(pred)
                    else:
                        prices_year.append(None)
                except:
                    prices_year.append(None)

            if None not in prices_year:
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=year_range, y=prices_year,
                    marker=dict(
                        color=prices_year,
                        colorscale=[[0, '#1E3A5F'], [0.5, '#D97706'], [1, '#F59E0B']],
                        showscale=False
                    )
                ))
                fig.add_vline(x=year, line_dash="dash", line_color="#60A5FA",
                             annotation_text="Votre véhicule", annotation_font_color="#60A5FA")
                fig.update_layout(
                    xaxis_title="Année",
                    yaxis_title="Prix estimé ($)",
                    template="plotly_dark",
                    showlegend=False,
                    height=320,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(13,23,40,1)',
                    margin=dict(l=0, r=0, t=10, b=0),
                    font=dict(family='Inter', color='#64748B', size=11)
                )
                fig.update_xaxes(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.05)')
                fig.update_yaxes(gridcolor='rgba(255,255,255,0.05)', zerolinecolor='rgba(255,255,255,0.05)')
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")

        # ── Analyse et recommandations ──
        st.markdown('<div class="section-title">Analyse et recommandations</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Fourchette de prix</div>
                <p>Le prix estimé peut varier de <strong>±10 %</strong> selon l'état exact du véhicule et ses options.<br><br>
                Fourchette indicative : <strong>{format_price(predicted_price * 0.9)}</strong> — <strong>{format_price(predicted_price * 1.1)}</strong></p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            age = 2026 - year
            depreciation = age * 15
            km_label = "faible" if odometer < 80000 else "moyen" if odometer < 150000 else "élevé"
            st.markdown(f"""
            <div class="info-card">
                <div class="info-card-title">Dépréciation estimée</div>
                <p>Ce véhicule a environ <strong>{age} ans</strong>.<br>
                Dépréciation estimée : <strong>~{min(depreciation, 95):.0f} %</strong><br><br>
                Kilométrage <strong>{km_label}</strong> pour son âge — {odometer:,.0f} km.</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Interprétation du prix ──
        st.markdown('<div class="section-title">Interprétation du prix</div>', unsafe_allow_html=True)

        factors = get_price_interpretation(input_data)
        rows = []
        for icon, label, desc, color in factors:
            rows.append(
                '<div style="display:flex;align-items:flex-start;gap:0.75rem;'
                'padding:0.55rem 0;border-bottom:1px solid rgba(255,255,255,0.04)">'
                '<div style="color:' + color + ';font-size:0.75rem;font-weight:700;'
                'min-width:1.1rem;margin-top:0.15rem;flex-shrink:0">' + icon + '</div>'
                '<div>'
                '<div style="font-size:0.82rem;font-weight:600;color:#F1F5F9;'
                "font-family:'Plus Jakarta Sans',sans-serif;line-height:1.3\">" + label + '</div>'
                '<div style="font-size:0.72rem;color:#475569;'
                'font-family:Inter,sans-serif;margin-top:0.15rem">' + desc + '</div>'
                '</div></div>'
            )
        if rows:
            rows[-1] = rows[-1].replace(
                'border-bottom:1px solid rgba(255,255,255,0.04)', 'border-bottom:none'
            )

        interp_html = (
            '<div style="background:#0F1724;border-radius:14px;padding:1.5rem 1.75rem;'
            'border:1px solid rgba(255,255,255,0.06)">'
            '<div style="font-size:0.85rem;font-weight:700;color:#F1F5F9;margin-bottom:1rem;'
            "font-family:'Plus Jakarta Sans',sans-serif\">"
            'Facteurs principaux influençant cette estimation</div>'
            + ''.join(rows)
            + '</div>'
        )
        st.markdown(interp_html, unsafe_allow_html=True)

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

        # ── Export ──
        export_html = generate_export_html(input_data, predicted_price, confidence)
        col_exp, _ = st.columns([2, 2])
        with col_exp:
            st.markdown('<div class="export-wrap">', unsafe_allow_html=True)
            st.download_button(
                label="↓ Télécharger le rapport HTML",
                data=export_html.encode('utf-8'),
                file_name="autoprice_estimation.html",
                mime="text/html",
                use_container_width=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        with st.expander("Voir les détails techniques"):
            st.dataframe(input_df, use_container_width=True)

else:
    # ── État initial ──
    st.markdown('<div class="intro-bar">← Renseignez le véhicule dans le panneau gauche, puis cliquez sur <strong style="color:#F59E0B">ESTIMER LE PRIX</strong></div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">1</div>
            <div class="step-title">Remplir</div>
            <div class="step-desc">Saisissez les caractéristiques du véhicule dans le formulaire</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">2</div>
            <div class="step-title">Estimer</div>
            <div class="step-desc">Cliquez sur le bouton pour obtenir une estimation instantanée</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="step-card">
            <div class="step-num">3</div>
            <div class="step-title">Analyser</div>
            <div class="step-desc">Consultez les graphiques et recommandations personnalisées</div>
        </div>
        """, unsafe_allow_html=True)

# ─── FOOTER ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <p>Projet de Synthèse INF4173 · Hiver 2026</p>
    <p>Cheick Dit Papa Diarra · Mouhamadou Thiam · Superviseur : De Lima Sobreira Péricles</p>
</div>
""", unsafe_allow_html=True)
