import streamlit as st
import pandas as pd
import numpy as np
import joblib

from utils import (
    get_sentiment,
    detect_themes,
    recommend_for_themes,
    satisfaction_bucket,
    THEME_KEYWORDS,
)

st.set_page_config(
    page_title="Flight Feedback Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root{
--burgundy:#7A1F3D;
--burgundy-deep:#5A1229;
--burgundy-mid:#963052;
--burgundy-soft:#F7EDF0;
--border:#E8E2E0;
--border-soft:#F0EBE9;
--muted:#6E6568;
--text:#1F1A1C;
--bg:#FAF8F7;
}

html,body,[class*="css"]{
font-family:'Inter',sans-serif;
}

.stApp{
background:
radial-gradient(circle at 6% 0%,rgba(122,31,61,.07),transparent 40%),
radial-gradient(circle at 100% 100%,rgba(122,31,61,.05),transparent 42%),
#FAF8F7;
background-attachment:fixed;
color:var(--text);
}

header[data-testid="stHeader"]{
background:transparent;
}

#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{
visibility:hidden;
}

.block-container{
padding-top:1.8rem;
padding-left:2.5rem;
padding-right:2.5rem;
padding-bottom:3rem;
max-width:1420px;
}

h1,h2,h3{
font-family:'Playfair Display',serif;
color:var(--text);
letter-spacing:-.01em;
}

/* ---------- Sidebar ---------- */

section[data-testid="stSidebar"]{
background:#FFFFFF;
border-right:1px solid var(--border);
box-shadow:8px 0 30px rgba(31,26,28,.04);
}

section[data-testid="stSidebar"] > div{
padding-top:1.4rem;
}

.side-brand{
display:flex;
align-items:center;
gap:12px;
padding:4px 6px 18px 6px;
margin-bottom:16px;
border-bottom:1px solid var(--border-soft);
}

.side-logo{
width:42px;
height:42px;
flex:0 0 42px;
border-radius:12px;
display:flex;
align-items:center;
justify-content:center;
font-size:20px;
color:#fff;
background:linear-gradient(135deg,#7A1F3D,#963052);
box-shadow:0 8px 18px rgba(122,31,61,.28);
}

.brand-name{
font-family:'Playfair Display',serif;
font-size:18px;
font-weight:700;
color:var(--text);
line-height:1.15;
}

.brand-sub{
font-size:11px;
letter-spacing:.14em;
text-transform:uppercase;
color:var(--muted);
margin-top:3px;
}

.side-label{
font-size:11px;
font-weight:600;
letter-spacing:.16em;
text-transform:uppercase;
color:var(--muted);
padding:6px 6px 4px 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"]{
gap:.3rem;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label{
display:flex;
align-items:center;
padding:11px 14px;
border-radius:12px;
border:1px solid transparent;
background:transparent;
cursor:pointer;
transition:all .22s ease;
color:#4A4245;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child{
display:none;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p{
font-size:14.5px;
font-weight:500;
color:#4A4245;
transition:color .2s ease;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{
background:#FAF5F6;
border-color:#EFE5E8;
transform:translateX(2px);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){
background:linear-gradient(100deg,#7A1F3D,#963052);
border-color:transparent;
box-shadow:0 10px 22px rgba(122,31,61,.24);
}

section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{
color:#FFFFFF !important;
font-weight:600;
}

.side-card{
margin-top:10px;
padding:16px 16px 14px 16px;
border-radius:16px;
background:linear-gradient(160deg,#FFFFFF,#FBF4F6);
border:1px solid var(--border);
box-shadow:0 8px 22px rgba(31,26,28,.04);
}

.side-card h5{
margin:0 0 12px 0;
font-family:'Inter',sans-serif;
font-size:11px;
font-weight:600;
letter-spacing:.14em;
text-transform:uppercase;
color:var(--muted);
}

.side-stat-row{
display:flex;
justify-content:space-between;
align-items:baseline;
padding:7px 0;
border-bottom:1px dashed var(--border-soft);
}

.side-stat-row:last-child{
border-bottom:none;
}

.side-stat-row span{
font-size:13px;
color:var(--muted);
}

.side-stat-row b{
font-size:15px;
color:var(--burgundy-deep);
font-weight:600;
}

.side-foot{
margin-top:14px;
padding:0 6px;
font-size:11.5px;
line-height:1.6;
color:#9A9194;
}

/* ---------- Hero ---------- */

.hero{
position:relative;
overflow:hidden;
display:flex;
align-items:center;
justify-content:space-between;
gap:28px;
padding:36px 40px;
margin-bottom:26px;
border-radius:26px;
background:
radial-gradient(circle at 100% 0%,rgba(122,31,61,.10),transparent 46%),
linear-gradient(135deg,#FFFFFF,#FCF7F8);
border:1px solid var(--border);
box-shadow:0 18px 45px rgba(31,26,28,.07);
animation:fadeUp .6s ease both;
}

.hero::before{
content:"";
position:absolute;
left:0;
top:0;
bottom:0;
width:6px;
background:linear-gradient(180deg,#7A1F3D,#B4536F);
}

.hero-eyebrow{
font-size:11px;
font-weight:600;
letter-spacing:.18em;
text-transform:uppercase;
color:var(--burgundy);
margin-bottom:10px;
}

.hero h1{
font-family:'Playfair Display',serif;
font-size:42px;
line-height:1.1;
margin:0 0 12px 0;
color:var(--text);
}

.hero p{
font-size:16px;
line-height:1.65;
color:var(--muted);
max-width:640px;
margin:0;
}

.hero-icon{
flex:0 0 96px;
width:96px;
height:96px;
border-radius:24px;
display:flex;
align-items:center;
justify-content:center;
font-size:42px;
background:linear-gradient(135deg,#7A1F3D,#963052);
box-shadow:0 16px 34px rgba(122,31,61,.28);
animation:floatSoft 5s ease-in-out infinite;
}

@keyframes floatSoft{
0%,100%{transform:translateY(0);}
50%{transform:translateY(-6px);}
}

/* ---------- Cards ---------- */

.metric-card{
position:relative;
overflow:hidden;
background:#FFFFFF;
padding:22px 22px 20px 22px;
border-radius:18px;
border:1px solid var(--border);
box-shadow:0 8px 24px rgba(31,26,28,.05);
transition:transform .28s ease,box-shadow .28s ease,border-color .28s ease;
animation:fadeUp .55s ease both;
height:100%;
}

.metric-card::after{
content:"";
position:absolute;
left:0;
top:0;
bottom:0;
width:4px;
background:linear-gradient(180deg,#7A1F3D,#C2708C);
opacity:.9;
}

.metric-card:hover{
transform:translateY(-5px);
border-color:#E3D2D7;
box-shadow:0 18px 38px rgba(122,31,61,.13);
}

.metric-card h4{
font-family:'Inter',sans-serif;
font-size:11.5px;
font-weight:600;
letter-spacing:.13em;
text-transform:uppercase;
color:var(--muted);
margin:0 0 10px 0;
}

.metric-card h2{
font-family:'Playfair Display',serif;
font-size:32px;
font-weight:600;
color:var(--burgundy-deep);
margin:0 0 8px 0;
line-height:1.1;
}

.metric-card p{
font-size:13.5px;
color:var(--muted);
margin:0;
}

.badge{
display:inline-block;
padding:7px 14px;
margin:4px 4px 4px 0;
border-radius:999px;
background:var(--burgundy-soft);
border:1px solid #EEDCE2;
color:var(--burgundy-deep);
font-size:13px;
font-weight:500;
transition:all .2s ease;
}

.badge:hover{
background:#F2E2E7;
transform:translateY(-1px);
}

.rec{
background:#FFFFFF;
border:1px solid var(--border);
border-left:4px solid var(--burgundy);
padding:16px 18px;
margin-bottom:12px;
border-radius:12px;
color:#3D3538;
font-size:14.5px;
line-height:1.55;
box-shadow:0 4px 14px rgba(31,26,28,.04);
transition:transform .24s ease,box-shadow .24s ease,border-color .24s ease;
animation:fadeUp .55s ease both;
}

.rec:hover{
transform:translateX(4px);
box-shadow:0 10px 24px rgba(122,31,61,.09);
border-color:#E6D3D9;
border-left-color:var(--burgundy-deep);
}

/* ---------- Buttons ---------- */

.stButton>button{
min-height:48px;
border-radius:13px;
font-weight:600;
font-family:'Inter',sans-serif;
letter-spacing:.01em;
background:linear-gradient(100deg,#7A1F3D,#963052);
border:1px solid transparent;
color:#FFFFFF;
box-shadow:0 8px 20px rgba(122,31,61,.20);
transition:transform .22s ease,box-shadow .22s ease,filter .22s ease;
}

.stButton>button:hover{
transform:translateY(-2px);
box-shadow:0 14px 28px rgba(122,31,61,.30);
filter:brightness(1.05);
color:#FFFFFF;
}

.stButton>button:active{
transform:translateY(0);
}

.stButton>button[kind="secondary"]{
background:#FFFFFF;
color:var(--burgundy-deep);
border:1px solid #DCC7CE;
box-shadow:0 4px 12px rgba(31,26,28,.04);
}

.stButton>button[kind="secondary"]:hover{
background:var(--burgundy-soft);
border-color:var(--burgundy);
color:var(--burgundy-deep);
box-shadow:0 10px 22px rgba(122,31,61,.12);
}

.stButton>button:focus-visible{
outline:2px solid var(--burgundy);
outline-offset:2px;
}

.stButton>button p{
font-weight:600;
}

/* ---------- Inputs ---------- */

[data-testid="stTextArea"] label{
font-weight:600;
color:#3D3538;
}

textarea{
border-radius:16px !important;
background:#FFFFFF !important;
color:var(--text) !important;
border:1px solid var(--border) !important;
font-size:15px !important;
line-height:1.6 !important;
transition:border-color .22s ease,box-shadow .22s ease;
}

textarea::placeholder{
color:#A9A0A3 !important;
}

textarea:focus{
border-color:var(--burgundy) !important;
box-shadow:0 0 0 3px rgba(122,31,61,.12) !important;
}

[data-baseweb="textarea"]{
border-radius:16px;
background:transparent;
}

/* ---------- Tabs / Expander / Alerts ---------- */

button[data-baseweb="tab"]{
font-size:15px;
font-weight:600;
padding:14px 22px;
color:var(--muted);
}

button[data-baseweb="tab"][aria-selected="true"]{
color:var(--burgundy-deep);
border-bottom:3px solid var(--burgundy);
}

[data-testid="stExpander"]{
background:#FFFFFF;
border:1px solid var(--border);
border-radius:16px;
overflow:hidden;
box-shadow:0 6px 18px rgba(31,26,28,.04);
}

[data-testid="stExpander"] summary{
padding:14px 18px;
font-weight:600;
color:#3D3538;
}

[data-testid="stExpander"] summary:hover{
color:var(--burgundy);
}

[data-testid="stAlert"]{
border-radius:14px;
border:1px solid var(--border);
}

[data-testid="stSpinner"] p{
animation:pulseSoft 1.4s ease-in-out infinite;
}

/* ---------- Dataframe & charts ---------- */

[data-testid="stDataFrame"]{
border-radius:16px;
overflow:hidden;
border:1px solid var(--border);
box-shadow:0 8px 24px rgba(31,26,28,.05);
background:#FFFFFF;
}

[data-testid="stPlotlyChart"]{
background:#FFFFFF;
border:1px solid var(--border);
border-radius:18px;
padding:10px;
box-shadow:0 8px 24px rgba(31,26,28,.05);
transition:box-shadow .26s ease,transform .26s ease;
}

[data-testid="stPlotlyChart"]:hover{
box-shadow:0 16px 36px rgba(122,31,61,.10);
}

hr{
border-color:var(--border-soft);
}

/* ---------- Footer / about ---------- */

.footer-card{
margin-top:40px;
padding:34px 28px;
text-align:center;
border-radius:24px;
background:
radial-gradient(circle at 15% 20%,rgba(255,255,255,.12),transparent 42%),
linear-gradient(120deg,#5A1229,#7A1F3D 55%,#963052);
border:1px solid rgba(255,255,255,.10);
box-shadow:0 20px 44px rgba(90,18,41,.24);
color:#fff;
animation:fadeUp .6s ease both;
}

.footer-card h2{
font-family:'Playfair Display',serif;
color:#FFFFFF;
margin:0 0 8px 0;
font-size:26px;
}

.footer-card p{
color:rgba(255,255,255,.82);
margin:4px 0;
font-size:14px;
}

.about-card{
margin-top:40px;
padding:30px 28px;
border-radius:22px;
background:#FFFFFF;
border:1px solid var(--border);
box-shadow:0 10px 28px rgba(31,26,28,.05);
text-align:center;
transition:box-shadow .26s ease;
}

.about-card:hover{
box-shadow:0 16px 36px rgba(122,31,61,.10);
}

.about-card h2{
font-family:'Playfair Display',serif;
margin:0 0 8px 0;
font-size:24px;
color:var(--text);
}

.about-card p{
color:var(--muted);
margin:4px 0;
font-size:14px;
}

/* ---------- Landing ---------- */

.landing-hero{
position:relative;
overflow:hidden;
display:flex;
align-items:center;
justify-content:space-between;
gap:44px;
padding:46px 48px;
margin-bottom:24px;
border-radius:28px;
background:
radial-gradient(circle at 92% 8%,rgba(122,31,61,.12),transparent 46%),
radial-gradient(circle at 0% 100%,rgba(122,31,61,.06),transparent 40%),
linear-gradient(135deg,#FFFFFF,#FCF6F8);
border:1px solid var(--border);
box-shadow:0 22px 50px rgba(31,26,28,.07);
animation:fadeUp .6s ease both;
}

.landing-copy{
flex:1 1 460px;
max-width:620px;
}

.landing-badge{
display:inline-flex;
align-items:center;
gap:8px;
padding:7px 14px;
margin-bottom:18px;
border-radius:999px;
background:var(--burgundy-soft);
border:1px solid #EEDCE2;
color:var(--burgundy-deep);
font-size:11.5px;
font-weight:600;
letter-spacing:.14em;
text-transform:uppercase;
}

.landing-copy h1{
font-family:'Playfair Display',serif;
font-size:50px;
line-height:1.08;
letter-spacing:-.02em;
margin:0 0 16px 0;
color:var(--text);
}

.landing-copy h1 span{
color:var(--burgundy);
font-style:italic;
}

.landing-copy p{
font-size:16.5px;
line-height:1.7;
color:var(--muted);
margin:0 0 22px 0;
max-width:540px;
}

.landing-pills{
display:flex;
flex-wrap:wrap;
gap:8px;
}

.landing-pill{
padding:6px 12px;
border-radius:999px;
background:#FFFFFF;
border:1px solid var(--border);
font-size:12.5px;
font-weight:500;
color:#555;
}

.landing-preview{
flex:0 1 340px;
padding:22px;
border-radius:22px;
background:#FFFFFF;
border:1px solid var(--border);
box-shadow:0 18px 40px rgba(122,31,61,.10);
animation:floatSoft 6s ease-in-out infinite;
}

.preview-head{
display:flex;
align-items:center;
justify-content:space-between;
margin-bottom:14px;
}

.preview-head span{
font-size:11px;
font-weight:600;
letter-spacing:.14em;
text-transform:uppercase;
color:var(--muted);
}

.preview-dot{
width:9px;
height:9px;
border-radius:50%;
background:#7A1F3D;
box-shadow:0 0 0 4px rgba(122,31,61,.12);
}

.preview-quote{
font-size:13px;
line-height:1.6;
color:#555;
background:#FAF6F7;
border:1px solid var(--border-soft);
border-radius:12px;
padding:12px 14px;
margin-bottom:14px;
}

.preview-grid{
display:grid;
grid-template-columns:1fr 1fr;
gap:10px;
margin-bottom:14px;
}

.preview-tile{
padding:12px;
border-radius:12px;
background:#FCF9FA;
border:1px solid var(--border-soft);
}

.preview-tile small{
display:block;
font-size:10.5px;
letter-spacing:.1em;
text-transform:uppercase;
color:var(--muted);
margin-bottom:4px;
}

.preview-tile b{
font-family:'Playfair Display',serif;
font-size:19px;
color:var(--burgundy-deep);
}

.preview-bar{
height:8px;
border-radius:999px;
background:#F1E7EA;
overflow:hidden;
margin-bottom:14px;
}

.preview-bar i{
display:block;
height:100%;
width:82%;
border-radius:999px;
background:linear-gradient(90deg,#7A1F3D,#B4536F);
}

.preview-chips{
display:flex;
flex-wrap:wrap;
gap:6px;
}

.preview-chips span{
padding:5px 10px;
border-radius:999px;
font-size:11.5px;
font-weight:500;
background:var(--burgundy-soft);
border:1px solid #EEDCE2;
color:var(--burgundy-deep);
}

.landing-section-label{
margin:34px 0 14px 0;
font-size:11.5px;
font-weight:600;
letter-spacing:.16em;
text-transform:uppercase;
color:var(--muted);
}

.landing-stat{
background:#FFFFFF;
padding:20px 22px;
border-radius:16px;
border:1px solid var(--border);
box-shadow:0 6px 18px rgba(31,26,28,.04);
transition:transform .25s ease,box-shadow .25s ease;
animation:fadeUp .5s ease both;
}

.landing-stat:hover{
transform:translateY(-4px);
box-shadow:0 14px 30px rgba(122,31,61,.10);
}

.landing-stat b{
display:block;
font-family:'Playfair Display',serif;
font-size:28px;
font-weight:600;
color:var(--burgundy-deep);
line-height:1.1;
margin-bottom:4px;
}

.landing-stat span{
font-size:12.5px;
color:var(--muted);
}

.step-card,
.feature-card{
position:relative;
height:100%;
background:#FFFFFF;
padding:22px;
border-radius:18px;
border:1px solid var(--border);
box-shadow:0 8px 22px rgba(31,26,28,.04);
transition:transform .26s ease,box-shadow .26s ease,border-color .26s ease;
animation:fadeUp .55s ease both;
}

.step-card:hover,
.feature-card:hover{
transform:translateY(-5px);
border-color:#E3D2D7;
box-shadow:0 18px 38px rgba(122,31,61,.12);
}

.step-num{
display:inline-flex;
align-items:center;
justify-content:center;
width:38px;
height:38px;
margin-bottom:14px;
border-radius:11px;
background:linear-gradient(135deg,#7A1F3D,#963052);
color:#fff;
font-size:13px;
font-weight:700;
letter-spacing:.04em;
box-shadow:0 8px 18px rgba(122,31,61,.24);
}

.step-card h4,
.feature-card h4{
font-family:'Inter',sans-serif;
font-size:15.5px;
font-weight:600;
color:var(--text);
margin:0 0 8px 0;
}

.step-card p,
.feature-card p{
font-size:13.5px;
line-height:1.65;
color:var(--muted);
margin:0;
}

.feature-icon{
display:inline-flex;
align-items:center;
justify-content:center;
width:42px;
height:42px;
margin-bottom:14px;
border-radius:12px;
background:var(--burgundy-soft);
border:1px solid #EEDCE2;
font-size:19px;
}

.landing-cta{
position:relative;
overflow:hidden;
margin-top:34px;
padding:36px 40px;
border-radius:24px;
background:
radial-gradient(circle at 88% 10%,rgba(255,255,255,.14),transparent 44%),
linear-gradient(120deg,#5A1229,#7A1F3D 55%,#963052);
box-shadow:0 20px 44px rgba(90,18,41,.22);
color:#fff;
animation:fadeUp .6s ease both;
}

.landing-cta h2{
font-family:'Playfair Display',serif;
color:#FFFFFF;
font-size:28px;
margin:0 0 8px 0;
}

.landing-cta p{
color:rgba(255,255,255,.82);
font-size:14.5px;
line-height:1.6;
margin:0;
max-width:560px;
}

.landing-foot{
margin-top:28px;
text-align:center;
font-size:12.5px;
color:#9A9194;
}

@media (max-width:1000px){
.landing-hero{
flex-direction:column;
align-items:flex-start;
padding:30px 26px;
}
.landing-copy h1{font-size:36px;}
.landing-preview{flex:1 1 auto;width:100%;}
}

/* ---------- Selection & scrollbar ---------- */

::selection{
background:var(--burgundy);
color:#FFFFFF;
}

::-webkit-scrollbar{
width:9px;
height:9px;
}

::-webkit-scrollbar-track{
background:#F4EFEE;
}

::-webkit-scrollbar-thumb{
background:#C7A7B1;
border-radius:999px;
}

::-webkit-scrollbar-thumb:hover{
background:var(--burgundy);
}

/* ---------- Animations ---------- */

@keyframes fadeUp{
0%{
opacity:0;
transform:translateY(16px);
}
100%{
opacity:1;
transform:translateY(0);
}
}

@keyframes pulseSoft{
0%,100%{opacity:.55;}
50%{opacity:1;}
}

@media (max-width:900px){
.hero{
flex-direction:column;
align-items:flex-start;
padding:28px 24px;
}
.hero h1{font-size:32px;}
.hero-icon{
width:64px;
height:64px;
flex-basis:64px;
font-size:30px;
border-radius:18px;
}
.block-container{
padding-left:1.2rem;
padding-right:1.2rem;
}
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
    model = joblib.load("models/csat_model.pkl")
    meta = joblib.load("models/meta.pkl")
    return vectorizer, model, meta

@st.cache_data
def load_reference_data():
    return pd.read_csv("data/reviews.csv")

vectorizer, model, meta = load_artifacts()

def predict_rating(text):
    sentiment = get_sentiment(text)["compound"]
    X_text = vectorizer.transform([text]).toarray()
    X = np.hstack([X_text, [[sentiment]]])
    pred = model.predict(X)[0]
    return float(np.clip(pred,1,10))

# ---------- SIDEBAR ----------
PAGE_HOME = "🏠  Home"
PAGE_ANALYZE = "🔍  Analyze Review"
PAGE_DASHBOARD = "📊  Dashboard"

def go_to(page_name):
    st.session_state["nav_page"] = page_name

with st.sidebar:
    st.markdown("""
    <div class="side-brand">
        <div class="side-logo">✈</div>
        <div>
            <div class="brand-name">Flight Feedback</div>
            <div class="brand-sub">Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='side-label'>Navigation</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [PAGE_HOME, PAGE_ANALYZE, PAGE_DASHBOARD],
        key="nav_page",
        label_visibility="collapsed"
    )

    st.markdown(f"""
    <div class="side-card">
        <h5>Model Snapshot</h5>
        <div class="side-stat-row"><span>Mean Absolute Error</span><b>{meta['mae']:.2f}</b></div>
        <div class="side-stat-row"><span>R² Score</span><b>{meta['r2']:.2f}</b></div>
        <div class="side-stat-row"><span>Engine</span><b>TF-IDF + RF</b></div>
    </div>
    <div class="side-foot">
        AI-powered airline review analytics.<br>
        Sentiment, themes and satisfaction in one workspace.
    </div>
    """, unsafe_allow_html=True)

# ---------- HOME / LANDING ----------
if page == PAGE_HOME:

    home_df = load_reference_data()
    home_reviews = len(home_df)
    home_rating = home_df["rating"].mean()
    home_themes = len(THEME_KEYWORDS)

    st.markdown(f"""
    <div class='landing-hero'>
        <div class='landing-copy'>
            <div class='landing-badge'>✈ Aviation Feedback Intelligence</div>
            <h1>Turn passenger feedback into <span>confident decisions.</span></h1>
            <p>
            One workspace for airline customer experience teams.
            Predict satisfaction, find the service themes behind every score,
            and get clear recommendations from real review text.
            </p>
            <div class='landing-pills'>
                <div class='landing-pill'>😊 Sentiment Analysis</div>
                <div class='landing-pill'>⭐ Satisfaction Score</div>
                <div class='landing-pill'>🏷️ Theme Detection</div>
                <div class='landing-pill'>💡 Recommendations</div>
            </div>
        </div>
        <div class='landing-preview'>
            <div class='preview-head'>
                <span>Live preview</span>
                <div class='preview-dot'></div>
            </div>
            <div class='preview-quote'>
                “Cabin crew were polite, but the flight was delayed and baggage arrived late.”
            </div>
            <div class='preview-grid'>
                <div class='preview-tile'><small>Sentiment</small><b>Negative</b></div>
                <div class='preview-tile'><small>Satisfaction</small><b>38/100</b></div>
            </div>
            <div class='preview-bar'><i></i></div>
            <div class='preview-chips'>
                <span>✈ Flight Delays</span>
                <span>🧳 Baggage Handling</span>
                <span>👩‍✈️ Cabin Crew</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    cta1, cta2, cta_space = st.columns([1, 1, 2.2])
    with cta1:
        st.button(
            "🔍 Analyze a Review",
            type="primary",
            use_container_width=True,
            key="home_cta_analyze",
            on_click=go_to,
            args=(PAGE_ANALYZE,)
        )
    with cta2:
        st.button(
            "📊 Explore Dashboard",
            use_container_width=True,
            key="home_cta_dashboard",
            on_click=go_to,
            args=(PAGE_DASHBOARD,)
        )

    st.markdown("<div class='landing-section-label'>At a glance</div>", unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(f"""
        <div class='landing-stat'>
        <b>{home_reviews}</b>
        <span>Reviews in the dataset</span>
        </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown(f"""
        <div class='landing-stat'>
        <b>{home_rating:.1f}/10</b>
        <span>Average passenger rating</span>
        </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown(f"""
        <div class='landing-stat'>
        <b>{home_themes}</b>
        <span>Service themes tracked</span>
        </div>
        """, unsafe_allow_html=True)
    with s4:
        st.markdown(f"""
        <div class='landing-stat'>
        <b>{meta['r2']:.2f}</b>
        <span>Model R² score</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='landing-section-label'>How it works</div>", unsafe_allow_html=True)

    h1_col, h2_col, h3_col = st.columns(3)
    with h1_col:
        st.markdown("""
        <div class='step-card'>
        <div class='step-num'>01</div>
        <h4>Paste a passenger review</h4>
        <p>Use any real review, or load the built-in example to start in one click.</p>
        </div>
        """, unsafe_allow_html=True)
    with h2_col:
        st.markdown("""
        <div class='step-card'>
        <div class='step-num'>02</div>
        <h4>AI reads the experience</h4>
        <p>The model estimates sentiment, a satisfaction score, the key themes, and the next best action.</p>
        </div>
        """, unsafe_allow_html=True)
    with h3_col:
        st.markdown("""
        <div class='step-card'>
        <div class='step-num'>03</div>
        <h4>Act on clear insights</h4>
        <p>Open the dashboard to see the portfolio picture, theme trends, and the satisfaction index.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='landing-section-label'>What you get</div>", unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3)
    with f1:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>😊</div>
        <h4>Sentiment Analysis</h4>
        <p>See if each review reads as positive, neutral, or negative, with a compound score.</p>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>⭐</div>
        <h4>Satisfaction Prediction</h4>
        <p>Get a 0–100 satisfaction score with a clear bucket from the trained model.</p>
        </div>
        """, unsafe_allow_html=True)
    with f3:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>🏷️</div>
        <h4>Theme Detection</h4>
        <p>Find the service areas each review talks about, from delays to cabin crew.</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    f4, f5, f6 = st.columns(3)
    with f4:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>💡</div>
        <h4>Recommended Actions</h4>
        <p>Each detected theme maps to a specific, practical recommendation for the team.</p>
        </div>
        """, unsafe_allow_html=True)
    with f5:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>📊</div>
        <h4>Portfolio Dashboard</h4>
        <p>Review sentiment split, theme frequency, sample reviews, and quick insights in one view.</p>
        </div>
        """, unsafe_allow_html=True)
    with f6:
        st.markdown("""
        <div class='feature-card'>
        <div class='feature-icon'>🎯</div>
        <h4>Satisfaction Gauge</h4>
        <p>Track the overall customer satisfaction index and model performance at a glance.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class='landing-cta'>
    <h2>Ready to read your reviews?</h2>
    <p>Start with a single review, or open the dashboard to see the whole picture.</p>
    </div>
    """, unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1, 1, 2.2])
    with b1:
        st.button(
            "🚀 Open Analyzer",
            type="primary",
            use_container_width=True,
            key="home_bottom_analyze",
            on_click=go_to,
            args=(PAGE_ANALYZE,)
        )
    with b2:
        st.button(
            "📊 View Dashboard",
            use_container_width=True,
            key="home_bottom_dashboard",
            on_click=go_to,
            args=(PAGE_DASHBOARD,)
        )

    st.markdown(
        "<div class='landing-foot'>Premium Flight Feedback Intelligence Dashboard • Part 3</div>",
        unsafe_allow_html=True
    )
    st.stop()

# ---------- HERO ----------
st.markdown("""
<div class='hero'>
    <div>
        <div class='hero-eyebrow'>Aviation Analytics Suite</div>
        <h1>✈ Flight Feedback Intelligence</h1>
        <p>
        AI powered airline review analytics.
        Predict customer satisfaction, discover themes,
        and generate business recommendations.
        </p>
    </div>
    <div class='hero-icon'>✈️</div>
</div>
""", unsafe_allow_html=True)

# ---------- DASHBOARD DATA (same calculations as before) ----------
df = load_reference_data()

with st.spinner("Preparing analytics dashboard..."):

    df["sentiment"] = df["review_text"].apply(
        lambda x: get_sentiment(x)["label"]
    )

    df["theme"] = df["review_text"].apply(
        lambda x: detect_themes(x,1)[0]
    )


if page == PAGE_ANALYZE:

    st.markdown("## ✨ AI Review Analyzer")
    st.caption("Paste a customer review and let AI analyze the experience.")

    example = (
        "The flight was delayed by four hours. "
        "Cabin crew were polite but communication "
        "was poor and baggage arrived late."
    )

    left,right = st.columns([5,1])

    with left:
        review_text = st.text_area(
            "Customer Review",
            value="",
            placeholder=example,
            height=220
        )

    with right:
        st.write("")
        st.write("")
        use_example = st.button("📄 Example", use_container_width=True)
        analyze = st.button("🚀 Analyze", type="primary", use_container_width=True)

    if use_example:
        review_text = example
        analyze = True

    if analyze:

        if not review_text.strip():
            st.warning("Please enter a review.")
        else:

            with st.spinner("🤖 AI is analyzing the review..."):

                sentiment = get_sentiment(review_text)

                predicted = predict_rating(review_text)

                score = round((predicted-1)/9*100)

                bucket = satisfaction_bucket(score)

                themes = detect_themes(review_text,3)

                recommendations = recommend_for_themes(themes)

            st.markdown("---")

            c1,c2,c3 = st.columns(3)

            with c1:
                st.markdown(f"""
                <div class="metric-card">
                <h4>😊 Sentiment</h4>
                <h2>{sentiment["label"]}</h2>
                <p>Compound Score : {sentiment["compound"]:.2f}</p>
                </div>
                """, unsafe_allow_html=True)

            with c2:
                st.markdown(f"""
                <div class="metric-card">
                <h4>⭐ Satisfaction</h4>
                <h2>{score}/100</h2>
                <p>{bucket}</p>
                </div>
                """, unsafe_allow_html=True)

            with c3:

                chips = ""

                icon_map = {
                    "delay":"🛫",
                    "staff":"👨‍✈️",
                    "crew":"👨‍✈️",
                    "food":"🍽️",
                    "seat":"💺",
                    "comfort":"💺",
                    "service":"🤝",
                    "baggage":"🧳"
                }

                for t in themes:
                    icon="🏷️"
                    low=t.lower()
                    for k,v in icon_map.items():
                        if k in low:
                            icon=v
                            break
                    chips += f"<span class='badge'>{icon} {t}</span>"

                st.markdown(f"""
                <div class="metric-card">
                <h4>🏷️ Themes</h4>
                <br>
                {chips}
                </div>
                """, unsafe_allow_html=True)

            st.markdown("### 💡 Recommended Actions")

            for rec in recommendations:
                st.markdown(
                    f"<div class='rec'>✅ {rec}</div>",
                    unsafe_allow_html=True
                )

            st.success("Analysis Complete ✔")


else:

    st.markdown("## 📊 Portfolio Analytics Dashboard")

    k1,k2,k3,k4 = st.columns(4)

    with k1:
        st.markdown(f"""
        <div class='metric-card'>
        <h4>📝 Reviews</h4>
        <h2>{len(df)}</h2>
        </div>
        """,unsafe_allow_html=True)

    with k2:
        st.markdown(f"""
        <div class='metric-card'>
        <h4>⭐ Avg Rating</h4>
        <h2>{df['rating'].mean():.1f}/10</h2>
        </div>
        """,unsafe_allow_html=True)

    with k3:
        positive=(df["sentiment"]=="Positive").mean()*100
        st.markdown(f"""
        <div class='metric-card'>
        <h4>😊 Positive</h4>
        <h2>{positive:.0f}%</h2>
        </div>
        """,unsafe_allow_html=True)

    with k4:
        recommend=(df["recommended"]=="yes").mean()*100
        st.markdown(f"""
        <div class='metric-card'>
        <h4>👍 Recommend</h4>
        <h2>{recommend:.0f}%</h2>
        </div>
        """,unsafe_allow_html=True)

    st.markdown("---")

    left,right = st.columns(2)

    with left:
        st.subheader("📈 Sentiment Distribution")
        st.bar_chart(df["sentiment"].value_counts())

    with right:
        st.subheader("🏷️ Service Themes")
        st.bar_chart(df["theme"].value_counts())

    st.markdown("---")

    st.subheader("📋 Sample Reviews")

    st.dataframe(
        df[
            [
                "review_text",
                "rating",
                "sentiment",
                "theme"
            ]
        ].head(15),
        use_container_width=True,
        height=360
    )

    with st.expander("🤖 Model Performance"):

        st.metric(
            "Mean Absolute Error",
            f"{meta['mae']:.2f}"
        )

        st.metric(
            "R² Score",
            f"{meta['r2']:.2f}"
        )

        st.info(
            "Replace data/reviews.csv with a larger dataset "
            "and retrain using train_model.py for production results."
        )

st.markdown("---")
st.caption("Premium Flight Feedback Intelligence Dashboard • Part 3")


import plotly.express as px
import plotly.graph_objects as go

# ---------- PREMIUM CHARTS ----------
st.markdown("## 🚀 Advanced Insights")

left,right=st.columns(2)

with left:

    sentiment_counts=df["sentiment"].value_counts().reset_index()
    sentiment_counts.columns=["Sentiment","Count"]

    fig=px.pie(
        sentiment_counts,
        names="Sentiment",
        values="Count",
        hole=.65,
        title="Sentiment Split",
        color_discrete_sequence=["#7A1F3D","#B4536F","#D9A3B3","#E8CDD5"]
    )

    fig.update_traces(
        textfont=dict(family="Inter",size=13,color="#FFFFFF"),
        marker=dict(line=dict(color="#FFFFFF",width=2))
    )

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter",color="#1F1A1C"),
        title=dict(font=dict(size=17,color="#1F1A1C")),
        legend=dict(font=dict(size=12,color="#4A4245")),
        height=430,
        margin=dict(l=20,r=20,t=60,b=20)
    )

    st.plotly_chart(fig,use_container_width=True,theme=None)

with right:

    theme_counts=df["theme"].value_counts().reset_index()
    theme_counts.columns=["Theme","Count"]

    fig2=px.bar(
        theme_counts,
        x="Theme",
        y="Count",
        text="Count"
    )

    fig2.update_traces(
        marker_color="#7A1F3D",
        textposition="outside",
        textfont=dict(family="Inter",size=12,color="#3D3538"),
        marker_line_width=0
    )

    fig2.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter",color="#1F1A1C"),
        title=dict(text="Theme Frequency",font=dict(size=17,color="#1F1A1C")),
        height=430,
        margin=dict(l=20,r=20,t=60,b=30),
        xaxis=dict(gridcolor="#F0EBE9",linecolor="#E8E2E0",tickfont=dict(size=11)),
        yaxis=dict(gridcolor="#F0EBE9",linecolor="#E8E2E0",zerolinecolor="#F0EBE9")
    )

    st.plotly_chart(fig2,use_container_width=True,theme=None)

st.markdown("---")

# ---------- GAUGE ----------
st.subheader("⭐ Overall Satisfaction Index")

overall=((df["rating"].mean()-1)/9)*100

gauge=go.Figure(go.Indicator(
    mode="gauge+number",
    value=overall,
    number={'suffix':"%",'font':{'color':'#5A1229','family':'Inter'}},
    title={'text':"Customer Satisfaction",'font':{'color':'#1F1A1C','family':'Inter','size':17}},
    gauge={
        'axis':{'range':[0,100],'tickcolor':'#A9A0A3','tickfont':{'color':'#6E6568','family':'Inter'}},
        'bar':{'color':'#7A1F3D'},
        'bgcolor':'#FFFFFF',
        'borderwidth':0,
        'steps':[
            {'range':[0,40],'color':'#F3DDE3'},
            {'range':[40,70],'color':'#EBD8C4'},
            {'range':[70,100],'color':'#D9E7DD'}
        ]
    }
))

gauge.update_layout(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter",color="#1F1A1C"),
    height=420
)

st.plotly_chart(gauge,use_container_width=True,theme=None)

st.markdown("---")

st.subheader("💬 Quick Insights")

positive=(df["sentiment"]=="Positive").mean()*100

if positive>80:
    st.success("Overall customer experience is highly positive.")
elif positive>60:
    st.info("Customer satisfaction is good but has room for improvement.")
else:
    st.warning("Negative feedback is significant. Investigate key service issues.")

top_theme=df["theme"].value_counts().idxmax()

st.markdown(f"""
<div class="rec">
<b>Most Mentioned Theme</b><br><br>
🏷️ {top_theme}
</div>
""",unsafe_allow_html=True)

st.markdown("""
<div class="footer-card">
<h2>✈ Flight Feedback Intelligence</h2>
<p>Built with Streamlit • Scikit-Learn • NLP • Plotly</p>
<p>Premium Dashboard UI</p>
</div>
""",unsafe_allow_html=True)

st.markdown("---")

st.markdown(
"""
### 🚀 About this Project

This dashboard combines **Machine Learning**, **Natural Language Processing**
and **interactive analytics** to convert customer airline reviews into
business insights.

#### Features
- 😊 Sentiment Analysis
- ⭐ Satisfaction Prediction
- 🏷️ Theme Detection
- 💡 AI Recommendations
- 📊 Interactive Analytics Dashboard
- 🎯 Satisfaction Gauge
"""
)

with st.expander("🛠 Technology Stack"):
    st.markdown("""
- **Python**
- **Streamlit**
- **Scikit-Learn**
- **NLTK**
- **TF-IDF Vectorization**
- **Pandas & NumPy**
- **Plotly**
- **Joblib**
""")

st.markdown(
"""
<div class="about-card">
<h2>✈ Flight Feedback Intelligence</h2>
<p>Designed as a modern AI dashboard for airline customer experience analysis.</p>
<p style="opacity:.75;">
Built using Streamlit • Machine Learning • NLP • Plotly
</p>
</div>
""",
unsafe_allow_html=True
)
