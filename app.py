"""
SmartDoc - document question answering (RAG) in a single Streamlit file.

Setup
    pip install "streamlit>=1.40" google-genai pypdf numpy python-docx

API key (any one of these)
    export GEMINI_API_KEY="your-key"
    .streamlit/secrets.toml  ->  GEMINI_API_KEY = "your-key"
    or paste it into the sidebar field when the app starts

Run
    streamlit run app.py

Pipeline
    upload -> extract text (PDF / DOCX / TXT / MD) -> paragraph-aware chunking
    -> Gemini embeddings -> cosine search (NumPy) -> grounded streamed answer
    with numbered citations and a source panel showing the retrieved passages.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import streamlit as st

APP_NAME = "SmartDoc"
MODEL_PREFERENCE = (
    "gemini-3.8-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.5-flash-lite",
)

try:
    from pypdf import PdfReader
except ImportError:  # handled in the UI
    PdfReader = None
try:
    import docx  # python-docx
except ImportError:
    docx = None
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


# --------------------------------------------------------------------------
# Design system
# --------------------------------------------------------------------------

THEMES = {
    "Light": {
        "bg": "#F4F7FC",
        "surface": "#FFFFFF",
        "side": "#FFFFFF",
        "ink": "#172B4D",
        "muted": "#64748B",
        "line": "#DCE4EF",
        "accent": "#2563EB",
        "accent_mid": "#93C5FD",
        "accent_light": "#DBEAFE",
        "hero_start": "#DBEAFE",
        "hero_mid": "#EFF6FF",
        "hero_ink": "#172B4D",
        "soft": "#EFF6FF",
        "placeholder": "#94A3B8",
        "chat_surface": "#FFFFFF",
        "inactive_control": "#F1F5F9",
        "active_control": "#DBEAFE",
        "active_control_text": "#172B4D",
        "send_icon": "#FFFFFF",
        "onaccent": "#FFFFFF",
    },
    "Dark": {
        "bg": "#111827",
        "surface": "#1E293B",
        "side": "#172033",
        "ink": "#F8FAFC",
        "muted": "#CBD5E1",
        "line": "#334155",
        "accent": "#3B82F6",
        "accent_mid": "#60A5FA",
        "accent_light": "#263449",
        "hero_start": "#263449",
        "hero_mid": "#1E293B",
        "hero_ink": "#F8FAFC",
        "soft": "#263449",
        "placeholder": "#CBD5E1",
        "chat_surface": "#263449",
        "inactive_control": "#263449",
        "active_control": "#3B82F6",
        "active_control_text": "#FFFFFF",
        "send_icon": "#FFFFFF",
        "onaccent": "#FFFFFF",
    },
}

STATIC_CSS = """
html, body, .stApp, button, input, textarea, select {
  font-family: Inter, 'Segoe UI', system-ui, -apple-system, sans-serif;
}
.stApp { background: var(--bg); color: var(--ink); opacity: 1 !important; }
main, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  opacity: 1 !important;
  filter: none !important;
}
header[data-testid="stHeader"] { background: transparent; }
footer, [data-testid="stDecoration"] { display: none; }
.block-container { max-width: 1180px; padding-top: 1.5rem; padding-bottom: 6rem; }

[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { width: 100%; max-width: none; padding: 1.25rem 1.1rem 2rem; }
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { overflow-x: hidden; }

.stApp h1, .stApp h2, .stApp h3 {
  font-family: Inter, 'Segoe UI', system-ui, sans-serif; color: var(--ink);
  letter-spacing: -0.02em; font-weight: 700;
}
.stApp p, .stApp li, .stApp label, .stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stWidgetLabel"] p { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stMarkdownContainer"] p { line-height: 1.65; }

/* Header and summary cards */
.fo-hero { padding: 2rem 2.25rem; margin-bottom: 1rem; border-radius: 16px;
  background: linear-gradient(120deg, var(--hero-start), var(--hero-mid));
  border: 1px solid var(--line); }
.fo-hero .fo-eyebrow { color: var(--hero-ink) !important; font-size: .72rem; font-weight: 600;
  letter-spacing: .14em; margin: 0 0 .45rem 0; }
.fo-hero .fo-title { font-family: Inter, 'Segoe UI', system-ui, sans-serif; font-size: 2.35rem; font-weight: 700;
  letter-spacing: -0.02em; line-height: 1.1; margin: 0; color: var(--hero-ink) !important; }
.fo-hero .fo-sub { color: var(--hero-ink) !important; margin: .55rem 0 0 0;
  font-size: 1rem; max-width: 60ch; }
.fo-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .8rem;
  margin-bottom: 1.6rem; }
.fo-stat { padding: 1rem 1.1rem; border: 1px solid var(--line); border-radius: 12px;
  background: var(--surface); box-shadow: 0 3px 12px rgba(20,33,61,.05); min-height: 82px; min-width: 0; }
.fo-stat b { display: block; font-size: 1.08rem; font-weight: 600; color: var(--ink);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fo-stat span { font-size: .78rem; color: var(--muted); }

/* Sidebar */
.fo-brand-lockup { display: flex; align-items: center; gap: .7rem; margin-bottom: 1.25rem; }
.fo-mark { display: inline-flex; align-items: center; justify-content: center; width: 2.45rem;
  height: 2.45rem; border-radius: 10px;
  background: linear-gradient(135deg, var(--accent), var(--accent-mid)) !important;
  color: var(--onaccent); font-weight: 700; font-size: 1.15rem; }
.fo-brand { font-family: Inter, 'Segoe UI', system-ui, sans-serif; font-size: 1.35rem; font-weight: 700;
  color: var(--ink); line-height: 1; }
.fo-brand-sub { color: var(--muted); font-size: .78rem; margin-top: .25rem; }
.fo-side-title { font-weight: 600; font-size: .95rem; color: var(--ink); margin: 1.2rem 0 .4rem 0;
  padding-bottom: .35rem; border-bottom: 1px solid var(--line); }
.fo-doc { background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
  padding: .7rem .8rem; margin-bottom: .45rem; }
.fo-doc b { display: block; font-size: .88rem; font-weight: 500; color: var(--ink);
  word-break: break-word; }
.fo-doc span { font-size: .78rem; color: var(--muted); }

/* Empty state */
.fo-empty { border: 1px solid var(--line); border-radius: 14px; background: var(--surface);
  padding: 2rem; box-shadow: 0 6px 18px rgba(20,33,61,.05); }
.fo-empty h3 { margin: 0 0 .5rem 0; font-size: 1.4rem; }
.fo-empty p { color: var(--muted); margin: 0 0 .9rem 0; max-width: 60ch; }
.fo-empty ul { margin: 0; padding-left: 1.1rem; color: var(--muted); }
.fo-features { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .75rem; margin-top: 1.4rem; }
.fo-feature { border: 1px solid var(--line); border-radius: 10px; background: var(--bg); padding: .85rem; }
.fo-feature b { display: block; color: var(--ink); font-size: .88rem; margin-bottom: .25rem; }
.fo-feature span { color: var(--muted); font-size: .8rem; line-height: 1.5; }

/* Chat */
[data-testid="stChatMessage"] { background: var(--surface); border: 1px solid var(--line);
  border-radius: 14px; padding: 1rem 1.15rem; margin-bottom: .8rem;
  box-shadow: 0 3px 12px rgba(20,33,61,.035); }
[data-testid="stChatMessage"] p { color: var(--ink); }
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--bg); }
[data-testid="stChatInput"] {
  background: var(--chat-surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px;
  box-shadow: 0 4px 16px rgba(23,43,77,.08);
  pointer-events: auto !important;
  z-index: 20;
}
[data-testid="stChatInput"] [data-baseweb="textarea"],
[data-testid="stChatInput"] [data-baseweb="textarea"] > div,
[data-testid="stChatInput"] [data-baseweb="input"] {
  background: var(--chat-surface) !important;
  border: 0 !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: #3B82F6 !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,.12);
}
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] [data-baseweb="textarea"] {
  color: var(--ink) !important; background: var(--chat-surface) !important;
  caret-color: var(--accent) !important;
  min-height: 48px;
}
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-testid="stChatInput"] textarea {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  caret-color: var(--accent) !important;
}
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--placeholder) !important;
  -webkit-text-fill-color: var(--placeholder) !important;
  opacity: 1;
}
[data-testid="stChatInput"] button {
  color: var(--send-icon) !important;
  background: var(--accent) !important;
  border: 1px solid var(--accent) !important;
  border-radius: 8px !important;
  min-width: 40px;
  min-height: 40px;
}
[data-testid="stChatInput"] button svg,
[data-testid="stChatInput"] button [data-testid="stIconMaterial"] {
  color: var(--send-icon) !important;
  fill: var(--send-icon) !important;
}

/* Source cards */
.src-card { border: 1px solid var(--line); border-radius: 10px; padding: .75rem .9rem;
  background: var(--surface); margin-bottom: .6rem; }
.src-top { display: flex; align-items: center; gap: .6rem; margin-bottom: .5rem; }
.src-id { background: var(--soft); color: var(--ink); font-weight: 600; font-size: .78rem;
  min-width: 1.5rem; height: 1.5rem; border-radius: 6px; display: inline-flex;
  align-items: center; justify-content: center; }
.src-name { font-size: .88rem; font-weight: 500; color: var(--ink); flex: 1; min-width: 0;
  word-break: break-word; }
.src-score { font-size: .78rem; color: var(--muted); white-space: nowrap; }
.src-bar { height: 4px; background: var(--line); border-radius: 2px; margin-bottom: .6rem; }
.src-bar div { height: 100%; background: var(--accent); border-radius: 2px; }
.src-text { font-size: .86rem; line-height: 1.6; color: var(--muted); }

/* Controls */
.stButton > button, .stDownloadButton > button {
  background: var(--surface); color: var(--ink); border: 1px solid var(--line);
  border-radius: 10px; font-weight: 500; transition: border-color .15s, color .15s;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--accent); color: var(--ink); }
.stButton > button[data-testid="stBaseButton-primary"] {
  background: var(--accent); color: var(--onaccent); border-color: var(--accent);
}
.stButton > button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.08); color: var(--onaccent); }
.stButton > button:disabled { opacity: .5; }
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] .stDownloadButton > button { width: 100%; }
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--accent) !important;
  color: var(--onaccent) !important;
  border-color: var(--accent) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:disabled {
  background: #DBEAFE !important;
  color: #64748B !important;
  border-color: #BFDBFE !important;
  opacity: 1;
}

[data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  background: var(--surface) !important; border-color: var(--line) !important; color: var(--ink) !important;
}
[data-testid="stTextInputRootElement"] {
  background: var(--surface) !important; border-color: var(--line) !important;
}
[data-testid="stTextInputField"] { color: var(--ink) !important; background: transparent !important; }
[data-baseweb="input"] input, [data-baseweb="select"] div { color: var(--ink) !important; }
[data-baseweb="select"] svg,
[data-baseweb="select"] [data-testid="stIconMaterial"] {
  color: var(--accent) !important;
  fill: var(--accent) !important;
}
.st-key-smartdoc_model_choice [role="group"] {
  background: var(--surface) !important; border: 1px solid var(--line) !important;
  color: var(--ink) !important;
}
.st-key-smartdoc_model_choice input[role="combobox"] {
  color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
  caret-color: var(--accent) !important;
}
.st-key-smartdoc_model_choice [role="group"]:focus-within {
  border-color: var(--accent) !important;
}
[data-baseweb="popover"] ul, [data-baseweb="menu"] { background: var(--surface) !important; color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] {
  background: #FFFFFF !important;
  border: 1px dashed #DCE4EF !important;
  color: #172B4D !important;
}
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p {
  color: #64748B !important;
  -webkit-text-fill-color: #64748B !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background: #2563EB !important;
  color: #FFFFFF !important;
  border: 1px solid #2563EB !important;
}
[data-testid="stFileUploaderDropzone"] svg,
[data-testid="stFileUploaderDropzone"] [data-testid="stIconMaterial"] {
  color: #2563EB !important;
  fill: #2563EB !important;
}
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p { color: var(--ink); font-weight: 500; }
[data-testid="stStatusWidget"], [data-testid="stStatus"] { background: var(--surface); border-color: var(--line); }
[data-testid="stAlert"] { border-radius: 10px; }
div[data-testid="stSlider"] [role="slider"] { background: var(--accent); }
[data-testid="stSegmentedControl"] [role="radiogroup"] {
  background: var(--inactive-control) !important;
  border: 1px solid var(--line) !important;
  gap: 4px;
  padding: 3px;
  border-radius: 10px;
}
[data-testid="stSegmentedControl"] button {
  color: var(--ink) !important;
  background: var(--inactive-control) !important;
  border-color: var(--line) !important;
  min-height: 36px;
  border-radius: 8px !important;
}
[data-testid="stSegmentedControl"] button[aria-checked="true"] {
  color: var(--active-control-text) !important;
  background: var(--active-control) !important;
  border-color: var(--active-control) !important;
}

:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
@media (max-width: 640px) {
  .fo-stats { grid-template-columns: 1fr; }
  .fo-features { grid-template-columns: 1fr; }
  .fo-hero { padding: 1.6rem; }
  .fo-hero .fo-title { font-size: 1.85rem; }
  .fo-hero .fo-sub { font-size: .92rem; }
  .block-container { padding-left: .75rem; padding-right: .75rem; }
  [data-testid="stChatInput"] { border-radius: 10px; }
}
"""


def inject_css(theme_name: str) -> None:
    t = THEMES.get(theme_name, THEMES["Light"])
    variables = ":root{" + "".join(
        f"--{k.replace('_', '-')}: {v};" for k, v in t.items()
    ) + "}"
    st.markdown(f"<style>{variables}{STATIC_CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

def init_state() -> None:
    defaults = {
        "theme": "Light",
        "docs": {},          # doc_id -> {"name", "pages", "passages"}
        "chunks": [],        # list of {"doc_id", "doc", "page", "text"}
        "emb": None,         # np.ndarray (n, d), L2-normalised
        "messages": [],      # {"role", "content", "sources"}
        "uploader_key": 0,
        "model_discovery": None,
        "model_validation": None,
        "smartdoc_api_key": get_api_key(),
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    if st.session_state.theme not in THEMES:
        st.session_state.theme = "Light"


def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return genai.Client(api_key=api_key)


def discover_gemini_models(api_key: str) -> tuple[list[str], str]:
    """Return generation-capable Gemini model IDs from Google's Models API."""
    url = "https://generativelanguage.googleapis.com/v1beta/models?" + urllib.parse.urlencode(
        {"key": api_key}
    )
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            details = json.loads(exc.read().decode("utf-8"))
            message = details.get("error", {}).get("message", "")
        except Exception:
            message = ""
        if exc.code in (401, 403):
            if "API key" in message or "API_KEY" in message:
                return [], "The Gemini API key is invalid or has been restricted."
            return [], "Gemini API access was denied. Check API key restrictions and enable the Gemini API."
        if exc.code == 429:
            return [], "The Gemini API quota was exceeded while listing models."
        return [], f"Gemini Models API request failed (HTTP {exc.code})."
    except urllib.error.URLError:
        return [], "Could not reach the Gemini Models API. Check your network connection."
    except TimeoutError:
        return [], "The Gemini Models API timed out. Check your network connection."

    models = []
    for item in payload.get("models", []):
        methods = item.get("supportedGenerationMethods") or item.get(
            "supported_generation_methods"
        ) or []
        if "generateContent" not in methods:
            continue
        name = item.get("name", "")
        model_id = name.rsplit("/", 1)[-1] if name else ""
        if model_id and model_id not in models and model_id.startswith("gemini"):
            models.append(model_id)

    if not models:
        return [], "No Gemini models supporting generateContent are available to this API key."

    models.sort(key=lambda model_id: (
        MODEL_PREFERENCE.index(model_id)
        if model_id in MODEL_PREFERENCE
        else len(MODEL_PREFERENCE),
        model_id,
    ))
    return models, ""


def validate_gemini_model(client, model_id: str) -> str:
    """Send one minimal request to confirm that a discovered model can generate text."""
    try:
        response = with_retry(lambda: client.models.generate_content(
            model=model_id,
            contents="Reply with exactly: OK",
            config=types.GenerateContentConfig(temperature=0),
        ))
        if not (response.text or "").strip():
            return "The Gemini model returned an empty response during validation."
        return ""
    except Exception as e:  # noqa: BLE001
        return explain(e, model_id, "generation")


# --------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------

def extract_pages(name: str, data: bytes):
    """Return a list of (page_number | None, text)."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("PDF support needs the pypdf package.")
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if ext == "docx":
        if docx is None:
            raise RuntimeError("DOCX support needs the python-docx package.")
        d = docx.Document(io.BytesIO(data))
        return [(None, "\n\n".join(p.text for p in d.paragraphs if p.text.strip()))]
    return [(None, data.decode("utf-8", errors="ignore"))]


def _units(text: str, size: int):
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= size:
            yield para
            continue
        for sent in re.split(r"(?<=[.!?])\s+", para):
            while len(sent) > size:
                yield sent[:size]
                sent = sent[size:]
            if sent.strip():
                yield sent.strip()


def split_text(text: str, size: int, overlap: int):
    """Paragraph-aware chunking with a character overlap between chunks."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    chunks, cur = [], ""
    for unit in _units(text, size):
        if cur and len(cur) + len(unit) + 2 > size:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            if " " in tail:
                tail = tail[tail.find(" ") + 1:]
            cur = (tail + " " + unit).strip()
        else:
            cur = f"{cur}\n\n{unit}" if cur else unit
    if cur.strip():
        chunks.append(cur)
    return chunks


def with_retry(fn, tries: int = 3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            transient = any(k in str(e) for k in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
            if i == tries - 1 or not transient:
                raise
            time.sleep(3 * (i + 1))


def embed(client, model: str, texts, task: str) -> np.ndarray:
    out = []
    for i in range(0, len(texts), 100):
        batch = texts[i:i + 100]
        res = with_retry(lambda b=batch: client.models.embed_content(
            model=model, contents=b,
            config=types.EmbedContentConfig(task_type=task)))
        out.extend(e.values for e in res.embeddings)
    arr = np.array(out, dtype=np.float32)
    arr /= np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)
    return arr


def ingest(client, files, cfg) -> None:
    with st.status("Indexing documents", expanded=True) as status:
        for f in files:
            data = f.getvalue()
            doc_id = hashlib.sha1(data).hexdigest()[:12]
            if doc_id in st.session_state.docs:
                st.write(f"{f.name}: already in the library")
                continue
            st.write(f"Reading {f.name}")
            try:
                pages = extract_pages(f.name, data)
            except Exception as e:  # noqa: BLE001
                st.error(f"{f.name}: PDF/DOCX text extraction failed: {e}")
                continue
            new = [
                {"doc_id": doc_id, "doc": f.name, "page": page, "text": t}
                for page, text in pages
                for t in split_text(text, cfg["chunk"], cfg["overlap"])
            ]
            if not new:
                st.error(f"{f.name}: no extractable text was found. Scanned PDFs need OCR before indexing.")
                continue
            st.write(f"Embedding {len(new)} passages from {f.name}")
            try:
                vecs = embed(client, cfg["embed_model"], [c["text"] for c in new], "RETRIEVAL_DOCUMENT")
            except Exception as e:  # noqa: BLE001
                status.update(label="Indexing failed", state="error")
                st.error(explain(e, cfg["embed_model"], "embedding"))
                return
            emb = st.session_state.emb
            if emb is not None and emb.shape[1] != vecs.shape[1]:
                status.update(label="Indexing failed", state="error")
                st.error("The embedding model changed. Remove existing documents, then add them again.")
                return
            st.session_state.emb = vecs if emb is None else np.vstack([emb, vecs])
            st.session_state.chunks.extend(new)
            st.session_state.docs[doc_id] = {"name": f.name, "pages": len(pages), "passages": len(new)}
        status.update(label="Library updated", state="complete", expanded=False)
    st.session_state.uploader_key += 1


def remove_doc(doc_id: str) -> None:
    chunks = st.session_state.chunks
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] != doc_id]
    st.session_state.chunks = [chunks[i] for i in keep]
    emb = st.session_state.emb
    st.session_state.emb = emb[keep] if (emb is not None and keep) else None
    st.session_state.docs.pop(doc_id, None)


# --------------------------------------------------------------------------
# Retrieval and generation
# --------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "Cite the passages you rely on with their numbers in square brackets, for example [1] or [2][3]. "
    "If the passages do not contain the answer, say so plainly and do not guess. "
    "Write clearly and concisely. Use short paragraphs or lists when they help."
)


def explain(e: Exception, model: str = "", operation: str = "") -> str:
    m = str(e)
    if "API_KEY_INVALID" in m or "INVALID_ARGUMENT" in m and "API key" in m:
        return "The Gemini API key is invalid. Check the key in the sidebar and try again."
    if "API key" in m or "PERMISSION_DENIED" in m:
        return "Gemini API access was denied. Check the API key restrictions and enable Gemini API access."
    if "403" in m:
        return "Gemini API access is forbidden. Verify API key restrictions and project API enablement."
    if "401" in m:
        return "The Gemini API key was rejected. Check the key in the sidebar and try again."
    if "429" in m or "RESOURCE_EXHAUSTED" in m:
        return "The rate or quota limit was reached. Wait a minute and retry, or choose a model with a higher quota."
    if "Failed to connect" in m or "Connection" in m or "URLError" in m:
        return "Could not connect to the Gemini API. Check your network connection."
    if "UNSUPPORTED" in m or "generateContent" in m:
        return f"The selected model '{model}' does not support generateContent for this API key."
    if "404" in m or "NOT_FOUND" in m:
        if model:
            return (
                f"The selected model '{model}' was not found or is unavailable to this API key "
                "even though it was selected. Refresh the available models and choose another model."
            )
        return "The requested model or resource was not found. Check the model IDs under Settings."
    return f"The request failed: {m[:300]}"


def condense(client, model: str, history, question: str) -> str:
    """Turn a follow-up into a standalone search query."""
    if not history:
        return question
    convo = "\n".join(f"{m['role']}: {m['content'][:600]}" for m in history[-6:])
    prompt = (
        "Rewrite the final question as a standalone search query that makes sense without the "
        "conversation. Return only the query.\n\n"
        f"Conversation:\n{convo}\n\nFinal question: {question}\n\nStandalone query:"
    )
    try:
        r = with_retry(lambda: client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0)))
        return (r.text or question).strip() or question
    except Exception:  # noqa: BLE001
        return question


def retrieve(client, cfg, query: str):
    q = embed(client, cfg["embed_model"], [query], "RETRIEVAL_QUERY")[0]
    sims = st.session_state.emb @ q
    order = np.argsort(-sims)[: cfg["top_k"]]
    return [(int(i), float(sims[i])) for i in order if sims[i] >= cfg["min_score"]]


def stream_answer(client, cfg, question: str, passages, history):
    ctx = "\n\n".join(
        f"[{n}] ({c['doc']}{', page ' + str(c['page']) if c['page'] else ''})\n{c['text']}"
        for n, c in enumerate(passages, 1)
    )
    convo = "\n".join(f"{m['role']}: {m['content'][:800]}" for m in history[-6:]) or "(none)"
    contents = f"Context passages:\n{ctx}\n\nConversation so far:\n{convo}\n\nQuestion: {question}"
    stream = client.models.generate_content_stream(
        model=cfg["model"], contents=contents,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=cfg["temperature"]),
    )
    for part in stream:
        if part.text:
            yield part.text


# --------------------------------------------------------------------------
# UI pieces
# --------------------------------------------------------------------------

def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            pct = int(round(max(0.0, min(1.0, s["score"])) * 100))
            loc = html.escape(s["doc"]) + (f", page {s['page']}" if s["page"] else "")
            body = html.escape(s["text"][:700].replace("\n", " "))
            more = "..." if len(s["text"]) > 700 else ""
            st.markdown(
                f'<div class="src-card"><div class="src-top"><span class="src-id">{s["n"]}</span>'
                f'<span class="src-name">{loc}</span><span class="src-score">{pct}% match</span></div>'
                f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                f'<div class="src-text">{body}{more}</div></div>',
                unsafe_allow_html=True,
            )


def transcript_markdown() -> str:
    lines = [f"# {APP_NAME} conversation", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else APP_NAME
        lines += [f"**{who}**", "", m["content"], ""]
        if m.get("sources"):
            lines.append("Sources:")
            for s in m["sources"]:
                loc = s["doc"] + (f", page {s['page']}" if s["page"] else "")
                lines.append(f"- [{s['n']}] {loc}")
            lines.append("")
    return "\n".join(lines)


def sidebar() -> dict:
    with st.sidebar:
        st.markdown(
            '<div class="fo-brand-lockup"><span class="fo-mark">S</span><div>'
            f'<div class="fo-brand">{html.escape(APP_NAME)}</div>'
            '<div class="fo-brand-sub">Your documents, easier to search</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        # Connection
        st.markdown('<div class="fo-side-title">API connection</div>', unsafe_allow_html=True)
        key = st.text_input(
            "Gemini API key",
            type="password",
            key="smartdoc_api_key",
            placeholder="Paste your Gemini API key",
            help="Paste a Google Gemini API key. It stays masked and is used only for this session.",
        ).strip()

        st.markdown('<div class="fo-side-title">Engine &amp; model settings</div>', unsafe_allow_html=True)
        available_models = []
        discovery_error = ""
        if key:
            key_fingerprint = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
            discovery = st.session_state.model_discovery
            if not discovery or discovery.get("fingerprint") != key_fingerprint:
                available_models, discovery_error = discover_gemini_models(key)
                st.session_state.model_discovery = {
                    "fingerprint": key_fingerprint,
                    "models": available_models,
                    "error": discovery_error,
                }
            else:
                available_models = discovery["models"]
                discovery_error = discovery["error"]
        else:
            discovery_error = "Enter a Gemini API key to validate available models."

        if discovery_error:
            st.error(discovery_error)
        elif available_models:
            st.success("Gemini API connected.")

        model_options = available_models + (["Custom model ID"] if available_models else [])
        stale_model = st.session_state.get("smartdoc_model_choice")
        if stale_model not in model_options:
            st.session_state.pop("smartdoc_model_choice", None)

        if model_options:
            model_choice = st.selectbox(
                "Answer model",
                options=model_options,
                index=0,
                key="smartdoc_model_choice",
                help="Models are listed only when the Gemini Models API confirms generateContent support.",
            )
            if model_choice == "Custom model ID":
                model = st.text_input(
                    "Custom model ID",
                    placeholder="Enter an exact model ID confirmed by the Models API",
                    key="smartdoc_custom_model",
                ).strip()
            else:
                model = model_choice
        else:
            model = ""

        model_validation_error = ""
        if key and model:
            if model != "Custom model ID":
                validation_fingerprint = hashlib.sha1(
                    f"{key}|{model}".encode("utf-8")
                ).hexdigest()[:16]
                validation = st.session_state.model_validation
                if not validation or validation.get("fingerprint") != validation_fingerprint:
                    model_validation_error = validate_gemini_model(get_client(key), model)
                    st.session_state.model_validation = {
                        "fingerprint": validation_fingerprint,
                        "error": model_validation_error,
                    }
                else:
                    model_validation_error = validation["error"]
            if model_validation_error:
                st.error(model_validation_error)
            else:
                st.caption("Selected model is verified for text generation.")

        # Advanced settings
        with st.expander("Advanced settings", icon=":material/tune:"):
            embed_model = st.text_input("Embedding model", value="gemini-embedding-001",
                                        key="smartdoc_embed_model")
            top_k = st.slider("Passages per answer", 1, 12, 5,
                              key="smartdoc_top_k")
            min_score = st.slider("Minimum match", 0.0, 0.8, 0.30, 0.05,
                                  key="smartdoc_min_score",
                                  help="Passages scoring below this are ignored.")
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05,
                                    key="smartdoc_temperature")
            chunk = st.slider("Passage length (characters)", 400, 2000, 1000, 100,
                              key="smartdoc_chunk",
                              help="Applies to documents added after the change.")
            overlap = st.slider("Passage overlap (characters)", 0, 400, 150, 25,
                                key="smartdoc_overlap")
            followups = st.toggle("Understand follow-up questions", value=True,
                                  key="smartdoc_followups",
                                  help="Rewrites follow-ups into standalone searches. Uses one extra model call.")
            show_sources = st.toggle("Show sources under answers", value=True,
                                     key="smartdoc_show_sources")

        cfg = {
            "key": key, "model": model.strip(), "embed_model": embed_model.strip(),
            "top_k": top_k, "min_score": min_score, "temperature": temperature,
            "chunk": chunk, "overlap": min(overlap, chunk // 2),
            "followups": followups, "show_sources": show_sources,
            "model_validation_error": model_validation_error,
        }

        # Library
        st.markdown('<div class="fo-side-title">Document library</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Add documents", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed",
        )
        if st.button("Add to library", type="primary", icon=":material/upload_file:",
                     disabled=not files or not key):
            ingest(get_client(key), files, cfg)
            st.rerun()
        if files and not key:
            st.caption("Enter an API key to index documents.")

        for doc_id, d in list(st.session_state.docs.items()):
            pages = f"{d['pages']} pages, " if d["pages"] > 1 else ""
            st.markdown(f'<div class="fo-doc"><b>{html.escape(d["name"])}</b>'
                        f'<span>{pages}{d["passages"]} passages</span></div>', unsafe_allow_html=True)
            st.button("Remove", key=f"rm_{doc_id}", on_click=remove_doc, args=(doc_id,),
                      icon=":material/delete:")

        # Conversation and appearance
        st.markdown('<div class="fo-side-title">Conversation</div>', unsafe_allow_html=True)
        if st.session_state.messages:
            st.download_button("Export as Markdown", transcript_markdown(),
                               file_name="smartdoc-conversation.md", mime="text/markdown",
                               icon=":material/download:")
            if st.button("Clear conversation", icon=":material/restart_alt:"):
                st.session_state.messages = []
                st.rerun()
        else:
            st.caption("No messages yet.")

        st.markdown('<div class="fo-side-title">Appearance</div>', unsafe_allow_html=True)
        st.segmented_control(
            "Theme", list(THEMES), key="theme", label_visibility="collapsed"
        )
    return cfg


def header(cfg: dict) -> None:
    docs = len(st.session_state.docs)
    passages = len(st.session_state.chunks)
    st.markdown(
        '<section class="fo-hero">'
        '<p class="fo-eyebrow">DOCUMENT QUESTION-ANSWERING WORKSPACE</p>'
        f'<h1 class="fo-title">{html.escape(APP_NAME)}</h1>'
        '<p class="fo-sub">Search your documents and get streamed answers grounded in cited passages.</p>'
        '</section>'
        '<div class="fo-stats">'
        f'<div class="fo-stat"><b>{docs}</b><span>Documents</span></div>'
        f'<div class="fo-stat"><b>{passages}</b><span>Searchable passages</span></div>'
        f'<div class="fo-stat"><b>{html.escape(cfg["model"] or "not set")}</b><span>Answer model</span></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    st.markdown(
        '<div class="fo-empty"><h3>Add documents to start asking questions</h3>'
        f'<p>Upload files from the sidebar, then choose Add to library. {APP_NAME} extracts and indexes '
        'their text so you can search passages and get answers grounded in your documents.</p>'
        '<ul><li>Supported formats: PDF, DOCX, TXT and Markdown</li>'
        '<li>Scanned PDFs need text recognition before they can be searched</li>'
        '<li>The library lasts for the current browser session</li></ul>'
        '<div class="fo-features">'
        '<div class="fo-feature"><b>Document search</b><span>Find relevant passages using semantic embeddings.</span></div>'
        '<div class="fo-feature"><b>Live answers</b><span>Watch answers stream as they are generated.</span></div>'
        '<div class="fo-feature"><b>Source citations</b><span>Review the passages used to ground each answer.</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


SUGGESTIONS = [
    "Summarize the main points",
    "List the key terms and their definitions",
    "What conclusions or recommendations are given?",
]


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=":material/auto_awesome:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_css(st.session_state.theme)

    if genai is None:
        st.error("The google-genai package is missing. Run: pip install google-genai")
        st.stop()

    cfg = sidebar()
    header(cfg)

    ready = (
        bool(st.session_state.docs)
        and bool(cfg["key"])
        and bool(cfg["model"])
        and not cfg["model_validation_error"]
    )
    if not st.session_state.docs:
        empty_state()
    elif not cfg["key"]:
        st.warning("Enter a Gemini API key in the sidebar to ask questions.")
    elif not cfg["model"]:
        st.warning("Enter a Gemini model ID in Settings to ask questions.")
    elif cfg["model_validation_error"]:
        st.warning("Resolve the selected Gemini model validation error before asking questions.")

    for m in st.session_state.messages:
        avatar = ":material/person:" if m["role"] == "user" else ":material/menu_book:"
        with st.chat_message(m["role"], avatar=avatar):
            st.markdown(m["content"])
            if m["role"] == "assistant" and cfg["show_sources"]:
                render_sources(m.get("sources"))

    queued = None
    if ready and not st.session_state.messages:
        st.caption("Try one of these")
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS):
            if col.button(text, key=f"sg_{text}"):
                queued = text

    typed = st.chat_input(
        "Ask a question about your documents",
        key="smartdoc_chat_input",
        submit_mode="disable",
    )
    prompt = queued or typed
    if not prompt:
        return
    if not st.session_state.docs:
        st.warning("Upload and add at least one document before asking a question.")
        return
    if not cfg["key"]:
        st.warning("Enter a Gemini API key in the sidebar before asking a question.")
        return
    if not cfg["model"]:
        st.warning("Enter a Gemini model ID in Settings before asking a question.")
        return
    if cfg["model_validation_error"]:
        st.error(cfg["model_validation_error"])
        return

    client = get_client(cfg["key"])
    history = list(st.session_state.messages)
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    sources, answer = [], ""
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        active_model = cfg["model"]
        operation = "answer"
        try:
            with st.spinner("Searching your documents"):
                query = condense(client, cfg["model"], history, prompt) if cfg["followups"] else prompt
                active_model = cfg["embed_model"]
                operation = "embedding"
                hits = retrieve(client, cfg, query)
            if not hits:
                answer = ("No passages in your documents match this question closely enough. "
                          "Try rephrasing it, lowering the minimum match in Settings, "
                          "or adding more documents.")
                st.markdown(answer)
            else:
                passages = [st.session_state.chunks[i] for i, _ in hits]
                sources = [
                    {"n": n, "doc": c["doc"], "page": c["page"], "score": s, "text": c["text"]}
                    for n, (c, (_, s)) in enumerate(zip(passages, hits), 1)
                ]
                active_model = cfg["model"]
                operation = "answer"
                answer = st.write_stream(stream_answer(client, cfg, prompt, passages, history))
                if cfg["show_sources"]:
                    render_sources(sources)
        except Exception as e:  # noqa: BLE001
            answer = explain(e, active_model, operation)
            st.error(answer)
            sources = []

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})


if __name__ == "__main__":
    main()
