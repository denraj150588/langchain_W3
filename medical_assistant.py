import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title='Medical Semantic Search', page_icon='🩺', layout='wide')

st.markdown('''
<style>
@keyframes gradientMove {0%{background-position:0% 50%;}50%{background-position:100% 50%;}100%{background-position:0% 50%;}}
.main {background: linear-gradient(270deg,#c7f0ff,#d7ffe8,#e6dcff,#ffe7f2); background-size: 600% 600%; animation: gradientMove 12s ease infinite; min-height:100vh;} 
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
.card {background:rgba(255,255,255,0.35);backdrop-filter: blur(12px);-webkit-backdrop-filter: blur(12px);padding:1rem 1.2rem;border-radius:18px;border:1px solid rgba(255,255,255,0.4);box-shadow:0 8px 24px rgba(0,0,0,.08);margin-bottom:1rem;} .pulse{display:inline-block;animation:pulse 1.2s infinite;} @keyframes pulse{0%{transform:scale(1);}50%{transform:scale(1.18);}100%{transform:scale(1);}}
.big-title {font-size:2.4rem;font-weight:800;margin-bottom:0.2rem;}
.sub {color:#5b6470;margin-bottom:1rem;}
.footer {text-align:center;color:#6b7280;padding-top:1rem;}
</style>
''', unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def get_collection():
    client = chromadb.Client()
    collection = client.create_collection(name='medical_docs_ui')
    docs = [
        'Diabetes symptoms include thirst, frequent urination, fatigue, blurred vision. Treatments include insulin, exercise, healthy diet.',
        'Hypertension may involve headaches or dizziness. Treatments include low-salt diet, exercise, medication.',
        'Asthma symptoms include wheezing, cough, chest tightness, shortness of breath. Treatments include inhalers.',
        'Migraine symptoms include severe headache, nausea, sensitivity to light. Treatments include rest and pain relief.',
        'COVID-19 symptoms include fever, cough, loss of taste, breathing difficulty. Treatments include hydration and medical care.'
    ]
    ids=[str(i) for i in range(len(docs))]
    model=get_model()
    emb=model.encode(docs).tolist()
    collection.add(ids=ids,documents=docs,embeddings=emb)
    return collection

model=get_model()
collection=get_collection()

with st.sidebar:
    st.header('⚙️ Controls')
    dark = st.toggle('Dark Mode')
    st.markdown('---')
    st.write('Quick Search')
    st.caption('Use natural language symptoms')

if 'dark' not in st.session_state:
    st.session_state.dark = False
st.session_state.dark = dark

if dark:
    st.markdown("""<style>
    .stApp {background: linear-gradient(270deg,#0f172a,#111827,#1f2937,#0b1220) !important; color: #f9fafb !important;}
    .main {color:#f9fafb !important;}
    .card {background:rgba(17,24,39,0.65) !important; color:#f9fafb !important; border:1px solid rgba(255,255,255,0.12) !important;}
    .sub,.footer,label,p,div,h1,h2,h3 {color:#f9fafb !important;}
    section[data-testid='stSidebar'] {background:#111827 !important;}
    .stTextInput input {background:#1f2937 !important; color:#f9fafb !important;}
    .stSelectbox div[data-baseweb='select'] {background:#1f2937 !important;}
    </style>""", unsafe_allow_html=True)

st.markdown("<div class='big-title'>🩺 <span class='pulse'>💓</span> Medical Knowledge Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='sub'>Semantic Search using Embeddings + ChromaDB</div>", unsafe_allow_html=True)

c1,c2,c3=st.columns(3)
c1.metric('Diseases', '5+')
c2.metric('Search Type', 'Semantic')
c3.metric('Speed', 'Fast')

query=st.text_input('🔍 Search symptoms, disease, or treatment', placeholder='e.g. fever and cough')
num=st.selectbox('Results to show',[1,2,3],index=2)

severity_bg = ''
if st.button('✨ Search Now', use_container_width=True) and query:
    medical_keywords = ['fever','cough','pain','headache','diabetes','asthma','covid','blood pressure','hypertension','migraine','dizziness','breathing','symptom','disease','treatment','nausea','thirst']
    if not any(k in query.lower() for k in medical_keywords):
        st.error('❌ Invalid input. Please enter a medical symptom, disease, or treatment related query.')
    else:
        qlow = query.lower()
        severe = ['chest pain','breathing difficulty','shortness of breath','severe fever','unconscious','stroke']
        moderate = ['fever','cough','headache','dizziness','pain','nausea']
        if any(s in qlow for s in severe):
            severity_bg = "<style>.stApp{background:linear-gradient(135deg,#7f1d1d,#b91c1c,#fecaca)!important;}</style>"
            st.error('🔴 High severity symptoms detected. Seek urgent medical attention.')
        elif any(s in qlow for s in moderate):
            severity_bg = "<style>.stApp{background:linear-gradient(135deg,#78350f,#f59e0b,#fef3c7)!important;}</style>"
            st.warning('🟡 Moderate symptoms detected. Monitor and consult a doctor if needed.')
        else:
            severity_bg = "<style>.stApp{background:linear-gradient(135deg,#065f46,#10b981,#d1fae5)!important;}</style>"
            st.success('🟢 Mild/general query detected.')
        st.markdown(severity_bg, unsafe_allow_html=True)
        q=model.encode([query]).tolist()
        res=collection.query(query_embeddings=q,n_results=num)
        st.subheader('Top Matches')
        for i,doc in enumerate(res['documents'][0],1):
            st.markdown(f"<div class='card'><b>Result {i}</b><br>{doc}</div>", unsafe_allow_html=True)
else:
    st.info('Try searches: headache, cough, diabetes, breathing problem')

st.markdown("<div class='footer'>Demo only • Not a substitute for professional medical advice</div>", unsafe_allow_html=True)
