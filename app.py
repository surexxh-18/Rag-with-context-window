"""
SmartDoc - document question answering (RAG) in a single Streamlit file.

Setup
    pip install -r requirements.txt

Set the server-side Gemini key in .streamlit/secrets.toml, a local .env file,
or Streamlit Cloud Secrets. The visitor interface never accepts API keys.

Run
    streamlit run app.py

Pipeline
    files / links / images -> extract or describe -> chunk and embed
    -> cosine search -> grounded answer with numbered citations and source panel.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import io
import json
import logging
import mimetypes
import os
import re
import socket
import time
import random
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse, urlunparse

import numpy as np
import streamlit as st

APP_NAME = "SmartDoc"
UNAVAILABLE_MESSAGE = "Folio is temporarily unavailable. Please try again later."
MAX_QUESTIONS = 30
MAX_FILES = 10
MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_LINKS = 5
MAX_LINK_BYTES = 5 * 1024 * 1024
MAX_REDIRECTS = 3
MAX_RETRIES = 4
SUPPORTED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
logger = logging.getLogger(__name__)

try:
    from pypdf import PdfReader
except ImportError:  # handled in the UI
    PdfReader = None
try:
    import docx  # python-docx
except ImportError:
    docx = None
try:
    import requests
except ImportError:
    requests = None
try:
    import trafilatura
except ImportError:
    trafilatura = None
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None
try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None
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
        "docs": {},
        "chunks": [],
        "emb": None,
        "messages": [],
        "uploader_key": 0,
        "model_catalog": None,
        "question_count": 0,
        "retry_prompt": None,
        "link_input_key": 0,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    if st.session_state.theme not in THEMES:
        st.session_state.theme = "Light"


def get_api_key() -> str:
    try:
        secret = st.secrets.get("GEMINI_API_KEY")
        if secret:
            return str(secret).strip()
    except Exception:
        pass
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if load_dotenv is not None:
        load_dotenv(override=False)
    return os.environ.get("GEMINI_API_KEY", "").strip()


def log_missing_key_setup() -> None:
    logger.error(
        "SmartDoc has no server-side Gemini key. Admin setup: set "
        "GEMINI_API_KEY in .streamlit/secrets.toml, a local .env file, or "
        "Streamlit Cloud Secrets. Never enter a key in the visitor UI."
    )


@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    return genai.Client(api_key=api_key)


def _model_value(item, *names):
    dumped = {}
    if hasattr(item, "model_dump"):
        try:
            dumped = item.model_dump(by_alias=True)
        except TypeError:
            dumped = item.model_dump()
    for name in names:
        if name in dumped and dumped[name] is not None:
            return dumped[name]
        value = getattr(item, name, None)
        if value is not None:
            return value
    return None


def discover_gemini_models(client) -> tuple[list[str], list[str]]:
    """Discover generation and embedding models available to the server key."""
    catalog = with_retry(lambda: list(client.models.list()))
    generation, embeddings = [], []
    for item in catalog:
        name = _model_value(item, "name") or ""
        model_id = str(name).rsplit("/", 1)[-1]
        methods = _model_value(
            item, "supportedGenerationMethods", "supported_generation_methods",
            "supported_actions",
        ) or []
        methods = {str(method).lower() for method in methods}
        if model_id and ("generatecontent" in methods or "generate_content" in methods):
            generation.append(model_id)
        if model_id and ("embedcontent" in methods or "embed_content" in methods):
            embeddings.append(model_id)
    return generation, embeddings


def model_order(models: list[str], configured: str = "") -> list[str]:
    preferred = [name.strip() for name in configured.split(",") if name.strip()]
    ordered = [name for name in preferred if name in models]
    return ordered + [name for name in models if name not in ordered]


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


class LinkFetchError(Exception):
    def __init__(self, reason: str, message: str, status_code=None,
                 content_type: str = "", final_url: str = ""):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code
        self.content_type = content_type
        self.final_url = final_url


def canonical_url(value: str) -> str:
    parsed = urlparse(value.strip())
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path or "/",
                       "", parsed.query, ""))


def validate_public_url(value: str) -> str:
    try:
        parsed = urlparse(value.strip())
        port = parsed.port
    except ValueError as exc:
        raise LinkFetchError("address", "This address is not allowed.") from exc
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise LinkFetchError("address", "This address is not allowed.")
    if parsed.username or parsed.password or (port is not None and port not in (80, 443)):
        raise LinkFetchError("address", "This address is not allowed.")

    host = parsed.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise LinkFetchError("address", "This address is not allowed.")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            addresses = [
                ipaddress.ip_address(result[4][0].split("%", 1)[0])
                for result in socket.getaddrinfo(host, port or (443 if parsed.scheme == "https" else 80),
                                                 type=socket.SOCK_STREAM)
            ]
        except (OSError, ValueError) as exc:
            raise LinkFetchError("address", "This address could not be verified.") from exc
    if not addresses or any(not address.is_global for address in addresses):
        raise LinkFetchError("address", "This address is not allowed.")
    return value.strip()


def sniff_image_type(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _read_http(url: str, max_bytes: int = MAX_LINK_BYTES):
    if requests is None:
        raise LinkFetchError("unavailable", "Link fetching is unavailable right now.")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,text/plain,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    current = validate_public_url(url)
    redirects = 0
    network_attempt = 0
    while True:
        try:
            response = requests.get(current, headers=headers, timeout=15, stream=True,
                                    allow_redirects=False)
        except (requests.Timeout, requests.ConnectionError) as exc:
            if network_attempt < 1:
                network_attempt += 1
                continue
            if isinstance(exc, requests.Timeout):
                raise LinkFetchError("timeout", "The page took too long to respond.",
                                     final_url=current) from exc
            raise LinkFetchError("network", "The page could not be reached.",
                                 final_url=current) from exc

        if response.is_redirect or response.is_permanent_redirect:
            location = response.headers.get("Location")
            status = response.status_code
            final_type = response.headers.get("Content-Type", "")
            response.close()
            if not location or redirects >= MAX_REDIRECTS:
                raise LinkFetchError("redirect", "The page redirected too many times.",
                                     status, final_type, current)
            current = validate_public_url(urljoin(current, location))
            redirects += 1
            continue

        status = response.status_code
        if status in (403, 429):
            final_type = response.headers.get("Content-Type", "")
            response.close()
            raise LinkFetchError("blocked", "This site blocked the page request.",
                                 status, final_type, current)
        if status >= 500 and network_attempt < 1:
            response.close()
            network_attempt += 1
            continue
        if status < 200 or status >= 300:
            final_type = response.headers.get("Content-Type", "")
            response.close()
            raise LinkFetchError("http", f"The page returned HTTP {status}.",
                                 status, final_type, current)

        length = response.headers.get("Content-Length")
        if length and length.isdigit() and int(length) > max_bytes:
            final_type = response.headers.get("Content-Type", "")
            response.close()
            raise LinkFetchError("large", "The page exceeds the 5 MB limit.",
                                 status, final_type, current)
        body = bytearray()
        try:
            for block in response.iter_content(chunk_size=65536):
                if block:
                    body.extend(block)
                    if len(body) > max_bytes:
                        raise LinkFetchError("large", "The page exceeds the 5 MB limit.",
                                             status, response.headers.get("Content-Type", ""), current)
        except (requests.Timeout, requests.ConnectionError) as exc:
            if network_attempt < 1:
                network_attempt += 1
                continue
            reason = "timeout" if isinstance(exc, requests.Timeout) else "network"
            message = "The page took too long to respond." if reason == "timeout" else "The page could not be reached."
            raise LinkFetchError(reason, message, status,
                                 response.headers.get("Content-Type", ""), current) from exc
        finally:
            response.close()
        return bytes(body), response.headers.get("Content-Type", ""), current, status


def _extract_html(data: bytes) -> tuple[str, str]:
    raw_html = data.decode("utf-8", errors="replace")
    title = ""
    text = ""
    if trafilatura is not None:
        text = trafilatura.extract(raw_html, include_comments=False, include_tables=True) or ""
        try:
            metadata = trafilatura.extract_metadata(raw_html)
            title = (metadata.title or "").strip() if metadata else ""
        except (AttributeError, TypeError, ValueError):
            title = ""
    if len(text.strip()) < 200 and BeautifulSoup is not None:
        soup = BeautifulSoup(raw_html, "html.parser")
        if not title and soup.title:
            title = soup.title.get_text(" ", strip=True)
        for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
            node.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        text = main.get_text("\n", strip=True)
    if len(text.strip()) < 200 and BeautifulSoup is None:
        cleaned = re.sub(r"(?is)<(script|style|nav|footer).*?>.*?</\1>", " ", raw_html)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", cleaned))
    return re.sub(r"\s+", " ", text).strip(), title


def _github_readme_urls(url: str) -> list[str]:
    parsed = urlparse(url)
    if parsed.hostname not in ("github.com", "www.github.com"):
        return []
    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        return []
    owner, repo = parts[0], parts[1].removesuffix(".git")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", owner) or not re.fullmatch(r"[A-Za-z0-9_.-]+", repo):
        return []
    return [
        f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md"
        for branch in ("HEAD", "main", "master")
    ]


def fetch_page(url: str) -> dict:
    """Fetch a public web page or supported image with SSRF and size guards."""
    url = validate_public_url(url)
    readme_urls = _github_readme_urls(url)
    candidates = readme_urls or [url]
    last_error = None
    for candidate in candidates:
        try:
            data, content_type, final_url, status = _read_http(candidate)
            break
        except LinkFetchError as exc:
            if not exc.final_url:
                exc.final_url = candidate
            last_error = exc
            if not readme_urls or exc.status_code != 404:
                raise
    else:
        raise last_error or LinkFetchError("http", "The page could not be read.")

    declared_type = content_type.split(";", 1)[0].strip().lower()
    image_type = sniff_image_type(data)
    if image_type:
        return {
            "kind": "image", "content": data, "mime_type": image_type,
            "title": urlparse(url).path.rsplit("/", 1)[-1] or urlparse(url).hostname,
            "final_url": final_url, "content_type": content_type, "status": status,
        }
    if declared_type in SUPPORTED_IMAGE_TYPES:
        return {
            "kind": "image", "content": data, "mime_type": declared_type,
            "title": urlparse(url).path.rsplit("/", 1)[-1] or urlparse(url).hostname,
            "final_url": final_url, "content_type": content_type, "status": status,
        }

    is_html = declared_type in ("text/html", "application/xhtml+xml")
    is_plain = declared_type == "text/plain"
    if not is_html and not is_plain:
        sample = data[:512].lstrip().lower()
        is_html = sample.startswith((b"<!doctype html", b"<html", b"<?xml")) or b"<html" in sample
        if not is_html:
            try:
                decoded = data.decode("utf-8")
                is_plain = sum(ch.isprintable() or ch.isspace() for ch in decoded) / max(1, len(decoded)) > 0.9
            except UnicodeDecodeError:
                is_plain = False
    if is_html:
        text, title = _extract_html(data)
    elif is_plain:
        text, title = data.decode("utf-8", errors="replace").strip(), ""
    else:
        raise LinkFetchError("unsupported", "This page has an unsupported content type.",
                             status, content_type, final_url)
    if len(text) < 200:
        raise LinkFetchError("unreadable", "No readable text was found on this page.",
                             status, content_type, final_url)
    if not title:
        title = urlparse(url).hostname or "Web page"
    if readme_urls:
        title = f"{title} — GitHub README"
    return {
        "kind": "link", "text": text, "title": title, "final_url": final_url,
        "content_type": content_type, "status": status,
    }


def with_retry(fn, tries: int = MAX_RETRIES):
    retry_note = st.empty()
    for attempt in range(tries):
        try:
            result = fn()
            retry_note.empty()
            return result
        except Exception as exc:  # noqa: BLE001
            if attempt == tries - 1 or not is_transient_error(exc):
                retry_note.empty()
                raise
            retry_note.info("Service is busy, retrying...")
            time.sleep(min(8.0, 0.75 * (2 ** attempt)) + random.uniform(0, 0.35))


def is_transient_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if status in (429, 500, 503):
        return True
    if status in (400, 401, 403):
        return False
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if requests is not None and isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    text = str(exc).lower()
    if any(token in text for token in (" 400", " 401", " 403", "invalid_argument", "permission_denied")):
        return False
    return any(token in text for token in (
        "429", "500", "503", "resource_exhausted", "unavailable", "timeout",
        "timed out", "connection reset", "connection refused", "network",
    ))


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


def _index_source(client, cfg, doc_id: str, name: str, pages, kind: str,
                  url: str | None = None, image_data: bytes | None = None,
                  mime_type: str | None = None) -> int:
    new = [
        {"doc_id": doc_id, "doc": name, "page": page, "text": passage,
         "kind": kind, "url": url}
        for page, text in pages
        for passage in split_text(text, cfg["chunk"], cfg["overlap"])
    ]
    if not new:
        raise ValueError("No readable text was found in this source.")
    vecs = embed(client, cfg["embed_model"], [chunk["text"] for chunk in new],
                 "RETRIEVAL_DOCUMENT")
    current = st.session_state.emb
    if current is not None and current.shape[1] != vecs.shape[1]:
        raise ValueError("The embedding model changed. Remove existing sources, then add them again.")
    st.session_state.emb = vecs if current is None else np.vstack([current, vecs])
    st.session_state.chunks.extend(new)
    st.session_state.docs[doc_id] = {
        "name": name, "pages": len(pages), "passages": len(new), "kind": kind,
        "url": url, "image_data": image_data, "mime_type": mime_type,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return len(new)


def _image_mime(name: str, data: bytes) -> str | None:
    detected = sniff_image_type(data)
    if detected in {"image/jpeg", "image/png", "image/webp"}:
        return detected
    guessed, _ = mimetypes.guess_type(name)
    return guessed if guessed in {"image/jpeg", "image/png", "image/webp"} else None


def ingest(client, files, cfg) -> None:
    current_files = sum(
        1 for item in st.session_state.docs.values()
        if item.get("kind") == "document" or (item.get("kind") == "image" and not item.get("url"))
    )
    if current_files + len(files) > MAX_FILES:
        st.error(f"You can add up to {MAX_FILES} files in this session.")
        return
    with st.status("Indexing documents", expanded=True) as status:
        for f in files:
            data = f.getvalue()
            if len(data) > MAX_FILE_BYTES:
                st.error(f"{f.name}: files must be 15 MB or smaller.")
                continue
            doc_id = hashlib.sha1(data).hexdigest()[:12]
            if doc_id in st.session_state.docs:
                st.write(f"{f.name}: already in the library")
                continue
            mime_type = _image_mime(f.name, data)
            if mime_type:
                st.write(f"Describing {f.name}")
                try:
                    description, _, _ = generate_with_fallback(
                        client, cfg,
                        "Describe this image in detail: identify visible objects, colors, "
                        "brand/model if visible, all readable text (OCR), and notable details.",
                        images=[(data, mime_type)],
                    )
                    count = _index_source(
                        client, cfg, doc_id, f.name, [(None, description)], "image",
                        image_data=data, mime_type=mime_type,
                    )
                    st.write(f"Added {f.name} with {count} passages")
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Could not index uploaded image")
                    st.error(f"{f.name}: the image could not be indexed right now.")
                continue
            if f.name.lower().rsplit(".", 1)[-1] not in ("pdf", "docx", "txt", "md"):
                st.error(f"{f.name}: use PDF, DOCX, TXT, Markdown, PNG, JPG, JPEG, or WEBP.")
                continue
            try:
                pages = extract_pages(f.name, data)
                count = _index_source(client, cfg, doc_id, f.name, pages, "document")
                st.write(f"Added {f.name} with {count} passages")
            except Exception as exc:  # noqa: BLE001
                logger.exception("Could not index uploaded document")
                st.error(f"{f.name}: the document could not be indexed. Check that it is readable.")
                continue
        status.update(label="Library updated", state="complete", expanded=False)
    st.session_state.uploader_key += 1


def add_link(client, cfg, url: str) -> tuple[bool, str]:
    try:
        url = validate_public_url(url)
        canonical = canonical_url(url)
        for entry in st.session_state.docs.values():
            if entry.get("url") and canonical_url(entry["url"]) == canonical:
                return False, "This URL is already in the library."
        link_count = sum(1 for entry in st.session_state.docs.values() if entry.get("url"))
        if link_count >= MAX_LINKS:
            return False, f"You can add up to {MAX_LINKS} links in this session."

        page = None
        try:
            page = fetch_page(url)
        except LinkFetchError as exc:
            if exc.reason not in ("blocked", "unreadable"):
                raise
            logger.info("Using Gemini URL context after page fetch reason: %s", exc.reason)
            try:
                extracted, _, _ = generate_with_fallback(
                    client, cfg,
                    f"Read and summarize the important factual content from this URL. "
                    f"Return plain text suitable for search indexing, with a useful page title.\n\n{url}",
                    url_context=True,
                )
            except Exception as context_error:  # noqa: BLE001
                raise exc from context_error
            if len(extracted.strip()) < 50:
                raise exc
            page = {
                "kind": "link", "text": extracted, "title": urlparse(url).hostname or "Web page",
                "final_url": url, "content_type": "Gemini URL context",
            }

        if page["kind"] == "image":
            description, _, _ = generate_with_fallback(
                client, cfg,
                "Describe this image in detail: identify visible objects, colors, brand/model "
                "if visible, all readable text (OCR), and notable details.",
                images=[(page["content"], page["mime_type"])],
            )
            kind = "image"
            pages = [(None, description)]
            image_data = page["content"]
            mime_type = page["mime_type"]
        else:
            kind = "link"
            pages = [(None, page["text"])]
            image_data = None
            mime_type = None
        title = page["title"] or (urlparse(url).hostname or "Web page")
        doc_id = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]
        count = _index_source(
            client, cfg, doc_id, title, pages, kind, url=url,
            image_data=image_data, mime_type=mime_type,
        )
        return True, f"Added **{title}** with {count} passages."
    except LinkFetchError as exc:
        logger.exception("Could not add link")
        friendly = {
            "address": "This address is not allowed.",
            "timeout": "The page took too long to respond.",
            "large": "This page or image exceeds the 5 MB limit.",
            "unsupported": "This page has an unsupported content type.",
            "unreadable": "No readable text was found. The page may require JavaScript or a login.",
            "blocked": "This site blocked the page request, and web access could not read it.",
        }
        return False, friendly.get(exc.reason, "The page could not be read right now.")
    except Exception:  # noqa: BLE001
        logger.exception("Could not index link")
        return False, "The page could not be indexed right now. Please try again."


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
    "Answer using the supplied numbered context passages and any enabled grounding tools. "
    "Cite context passages with their numbers in square brackets, such as [1] or [2][3]. "
    "Do not invent facts or citations. If the available sources do not answer the question, say so. "
    "Write clearly and concisely. Use short paragraphs or lists when they help."
)


def explain(e: Exception, model: str = "", operation: str = "") -> str:
    if is_transient_error(e):
        return "The AI service is busy right now. Please try again in a moment."
    status = getattr(e, "status_code", None)
    if status is None:
        status = getattr(e, "code", None)
    if status in (401, 403):
        return "SmartDoc is temporarily unavailable. Please try again later."
    if operation == "web":
        return "Web search is unavailable right now. I couldn't find an answer in the available sources."
    return "I couldn't complete that request right now. Please try again."


def generate_with_fallback(client, cfg, contents, google_search: bool = False,
                           url_context: bool = False, images=None, temperature: float | None = None):
    models = cfg.get("models") or []
    if not models:
        raise RuntimeError("No generation-capable model is available.")
    parts = [contents]
    for data, mime_type in images or []:
        parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
    tools = []
    if google_search:
        tools.append(types.Tool(google_search=types.GoogleSearch()))
    if url_context:
        tools.append(types.Tool(url_context=types.UrlContext()))
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=cfg.get("temperature", 0.2) if temperature is None else temperature,
        tools=tools or None,
    )
    last_error = None
    for index, model in enumerate(models):
        try:
            response = with_retry(lambda m=model: client.models.generate_content(
                model=m, contents=parts, config=config
            ))
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise RuntimeError("Gemini returned an empty response.")
            if index:
                logger.warning("Gemini request succeeded with a fallback model.")
            return text, model, response
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            status = getattr(exc, "status_code", None)
            if status is None:
                status = getattr(exc, "code", None)
            if status in (400, 401, 403):
                raise
            text = str(exc).lower()
            compatible_fallback = (
                "unsupported" in text or "not supported" in text or "tool" in text
                or "not found" in text or "404" in text
            )
            if index == len(models) - 1 or (not is_transient_error(exc) and not compatible_fallback):
                raise
            logger.warning("A Gemini model was unavailable for this request; trying fallback %d.",
                           index + 1)
    raise last_error or RuntimeError("No Gemini model completed the request.")


def condense(client, cfg, history, question: str) -> str:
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
        rewritten, _, _ = generate_with_fallback(client, cfg, prompt, temperature=0)
        return rewritten
    except Exception:  # noqa: BLE001
        logger.exception("Could not rewrite follow-up question")
        st.warning("I couldn't rewrite the follow-up, so I'll search using your original question.")
        return question


def retrieve(client, cfg, query: str):
    if st.session_state.emb is None or not st.session_state.chunks:
        return []
    q = embed(client, cfg["embed_model"], [query], "RETRIEVAL_QUERY")[0]
    sims = st.session_state.emb @ q
    order = np.argsort(-sims)[: cfg["top_k"]]
    return [(int(i), float(sims[i])) for i in order if sims[i] >= cfg["min_score"]]


def _grounding_chunks(response):
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return [], []
    metadata = getattr(candidates[0], "grounding_metadata", None)
    chunks = getattr(metadata, "grounding_chunks", None) or []
    supports = getattr(metadata, "grounding_supports", None) or []
    sources = []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        url = getattr(web, "uri", None) if web else None
        title = getattr(web, "title", None) if web else None
        if url and not any(existing["url"] == url for existing in sources):
            sources.append({"kind": "web", "doc": title or urlparse(url).hostname or "Web",
                            "url": url, "text": title or url})
    return sources, supports


def add_grounding_citations(answer: str, response, base_number: int):
    web_sources, supports = _grounding_chunks(response)
    for offset, source in enumerate(web_sources, 1):
        source["n"] = base_number + offset
    insertions = {}
    for support in supports:
        segment = getattr(support, "segment", None)
        end = getattr(segment, "end_index", None) if segment else None
        chunk_indices = getattr(support, "grounding_chunk_indices", None) or []
        marks = []
        for index in chunk_indices:
            if isinstance(index, int) and 0 <= index < len(web_sources):
                marks.append(f"[{web_sources[index]['n']}]")
        if end is not None and marks:
            insertions.setdefault(int(end), set()).update(marks)
    if insertions:
        for end in sorted(insertions, reverse=True):
            answer = answer[:end] + " " + " ".join(sorted(insertions[end])) + answer[end:]
    elif web_sources:
        answer += " " + " ".join(f"[{source['n']}]" for source in web_sources)
    return answer, web_sources


def answer_chunks(answer: str):
    for token in re.findall(r"\S+\s*", answer):
        yield token


def stream_answer(client, cfg, question: str, passages, history, include_web: bool,
                  images=None, url_context: bool = False):
    ctx = "\n\n".join(
        f"[{n}] ({c.get('kind', 'document').title()}: {c['doc']}"
        f"{', page ' + str(c['page']) if c.get('page') else ''})\n{c['text']}"
        for n, c in enumerate(passages, 1)
    )
    convo = "\n".join(f"{m['role']}: {m['content'][:800]}" for m in history[-6:]) or "(none)"
    contents = (
        f"Context passages:\n{ctx or '(none)'}\n\nConversation so far:\n{convo}\n\n"
        f"Question: {question}\nAnswer using the numbered sources and enabled tools."
    )
    answer, model, response = generate_with_fallback(
        client, cfg, contents, google_search=include_web, url_context=url_context, images=images,
    )
    sources, _ = _grounding_chunks(response)
    answer, web_sources = add_grounding_citations(answer, response, len(passages))
    return answer, model, web_sources, answer_chunks(answer)


# --------------------------------------------------------------------------
# UI pieces
# --------------------------------------------------------------------------

def render_sources(sources) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            kind = s.get("kind", "document").title()
            loc = html.escape(s.get("doc", "Source"))
            if s.get("page"):
                loc += f", page {s['page']}"
            score = s.get("score")
            score_markup = ""
            bar_markup = ""
            if score is not None:
                pct = int(round(max(0.0, min(1.0, score)) * 100))
                score_markup = f'<span class="src-score">{pct}% match</span>'
                bar_markup = f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
            body_text = s.get("text", "")
            body = html.escape(body_text[:700].replace("\n", " "))
            more = "..." if len(body_text) > 700 else ""
            st.markdown(
                f'<div class="src-card"><div class="src-top"><span class="src-id">{s["n"]}</span>'
                f'<span class="src-name">{kind}: {loc}</span>{score_markup}</div>'
                f'{bar_markup}'
                f'<div class="src-text">{body}{more}</div></div>',
                unsafe_allow_html=True,
            )
            if s.get("image_data"):
                st.image(s["image_data"], caption=s.get("doc", "Image source"),
                         alt=s.get("doc", "Indexed image"))
            if s.get("url"):
                st.link_button("Open source", s["url"], icon=":material/open_in_new:")


def exportable_message(message: dict) -> dict:
    sources = []
    for source in message.get("sources", []):
        sources.append({
            "number": source.get("n"),
            "type": source.get("kind", "document").title(),
            "title": source.get("doc", ""),
            "url": source.get("url"),
            "page": source.get("page"),
            "description": source.get("text", ""),
        })
    return {
        "role": message["role"],
        "content": message["content"],
        "sources": sources,
    }


def transcript_markdown() -> str:
    lines = [f"# {APP_NAME} conversation", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else APP_NAME
        lines += [f"**{who}**", "", m["content"], ""]
        if m.get("sources"):
            lines.append("Sources:")
            for s in m["sources"]:
                kind = s.get("kind", "document").title()
                loc = s.get("doc", "Source") + (f", page {s['page']}" if s.get("page") else "")
                if s.get("url"):
                    loc = f"[{loc}]({s['url']})"
                lines.append(f"- [{s['n']}] **{kind}:** {loc}")
                if kind == "Image":
                    lines.append(f"  - Description: {s.get('text', '')}")
            lines.append("")
    return "\n".join(lines)


def transcript_json() -> str:
    payload = {
        "app": APP_NAME,
        "messages": [exportable_message(message) for message in st.session_state.messages],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def sidebar(generation_models: list[str], embedding_models: list[str], model_error: str) -> dict:
    models = model_order(
        generation_models,
        ",".join(filter(None, (os.environ.get("GEMINI_MODEL", ""),
                               os.environ.get("GEMINI_FALLBACK_MODELS", "")))),
    )
    embedding_preference = os.environ.get("GEMINI_EMBEDDING_MODEL", "")
    embed_models = model_order(embedding_models, embedding_preference)
    if model_error:
        logger.error("Gemini model discovery failed: %s", model_error)
    model = models[0] if models else ""
    embed_model = embed_models[0] if embed_models else ""

    with st.sidebar:
        st.markdown(
            '<div class="fo-brand-lockup"><span class="fo-mark">S</span><div>'
            f'<div class="fo-brand">{html.escape(APP_NAME)}</div>'
            '<div class="fo-brand-sub">Your documents, easier to search</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="fo-side-title">Search settings</div>', unsafe_allow_html=True)
        search_web = st.toggle("Search the web", value=True, key="smartdoc_search_web")
        search_mode = st.selectbox(
            "Search mode",
            ["Documents first, web as fallback", "Documents + web", "Documents only"],
            index=0,
            key="smartdoc_search_mode",
        )

        # Advanced settings
        with st.expander("Advanced settings", icon=":material/tune:"):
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
            "model": model, "models": models, "embed_model": embed_model,
            "top_k": top_k, "min_score": min_score, "temperature": temperature,
            "chunk": chunk, "overlap": min(overlap, chunk // 2),
            "followups": followups, "show_sources": show_sources,
            "search_web": search_web, "search_mode": search_mode,
        }

        # Library
        st.markdown('<div class="fo-side-title">Document library</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Add files", type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}", label_visibility="collapsed",
        )
        file_count = sum(
            1 for item in st.session_state.docs.values()
            if item.get("kind") == "document" or (item.get("kind") == "image" and not item.get("url"))
        )
        if st.button("Add to library", type="primary", icon=":material/upload_file:",
                     disabled=not files or file_count >= MAX_FILES):
            ingest(get_client(get_api_key()), files, cfg)
            st.rerun()

        with st.form(f"add_link_form_{st.session_state.link_input_key}"):
            link_url = st.text_input("Page or image URL", placeholder="https://example.com/page")
            add_link_clicked = st.form_submit_button(
                "Add a link", type="primary", icon=":material/add_link:"
            )
        if add_link_clicked:
            added, message = add_link(get_client(get_api_key()), cfg, link_url)
            if added:
                st.success(message)
            else:
                st.error(message)

        for doc_id, d in list(st.session_state.docs.items()):
            if d.get("image_data"):
                st.image(d["image_data"], caption=d["name"], alt=f"Thumbnail for {d['name']}",
                         width=110)
            kind = d.get("kind", "document").title()
            pages = f"{d['pages']} pages, " if d.get("pages", 0) > 1 else ""
            st.markdown(
                f'<div class="fo-doc"><b>{html.escape(kind)}: {html.escape(d["name"])}</b>'
                f'<span>{pages}{d["passages"]} passages · indexed '
                f'{html.escape(d.get("created_at", "in this session"))}</span></div>',
                unsafe_allow_html=True,
            )
            if d.get("url"):
                st.caption(d["url"])
            st.button("Remove", key=f"rm_{doc_id}", on_click=remove_doc, args=(doc_id,),
                      icon=":material/delete:")
        st.caption(f"Questions used: {st.session_state.question_count}/{MAX_QUESTIONS}")
        if not models or not embed_model:
            st.caption("Search is temporarily unavailable.")

        # Conversation and appearance
        st.markdown('<div class="fo-side-title">Conversation</div>', unsafe_allow_html=True)
        if st.session_state.messages:
            st.download_button("Export as Markdown", transcript_markdown(),
                               file_name="smartdoc-conversation.md", mime="text/markdown",
                               icon=":material/download:")
            st.download_button("Export as JSON", transcript_json(),
                               file_name="smartdoc-conversation.json", mime="application/json",
                               icon=":material/data_object:")
            if st.button("Clear conversation", icon=":material/restart_alt:"):
                st.session_state.messages = []
                st.rerun()
        else:
            st.caption("No messages yet.")

        st.markdown('<div class="fo-side-title">Appearance</div>', unsafe_allow_html=True)
        st.segmented_control(
            "Theme", list(THEMES), key="theme", label_visibility="collapsed"
        )
    cfg["current_model"] = models[0] if models else ""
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
        '<div class="fo-empty"><h3>Search your sources or the web</h3>'
        f'<p>Add files or page links from the sidebar, or ask a question to search the web with {APP_NAME}.</p>'
        '<ul><li>Supported files: PDF, DOCX, TXT, Markdown, PNG, JPG, JPEG and WEBP</li>'
        '<li>Scanned PDFs need text recognition before they can be searched</li>'
        '<li>Your library lasts for the current browser session</li></ul>'
        '<div class="fo-features">'
        '<div class="fo-feature"><b>Source search</b><span>Find relevant passages across files, links and images.</span></div>'
        '<div class="fo-feature"><b>Live answers</b><span>Watch answers stream as they are generated.</span></div>'
        '<div class="fo-feature"><b>Citations</b><span>Review numbered references and export conversations.</span></div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


SUGGESTIONS = [
    "Summarize the main points",
    "List the key terms and their definitions",
    "What conclusions or recommendations are given?",
]


def _prompt_url(prompt: str) -> str | None:
    match = re.search(r"https?://[^\s<>\"]+", prompt, flags=re.IGNORECASE)
    return match.group(0).rstrip(".,);!?]") if match else None


def _asks_for_unindexed_link(prompt: str) -> bool:
    return bool(re.search(r"\b(?:the|this|that)\s+link\b", prompt, flags=re.IGNORECASE))


def queue_regeneration(prompt: str) -> None:
    st.session_state.retry_prompt = prompt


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
    api_key = get_api_key()
    if not api_key:
        log_missing_key_setup()
        st.info(UNAVAILABLE_MESSAGE)
        st.stop()
    if genai is None or types is None:
        logger.error("The google-genai SDK is unavailable.")
        st.info(UNAVAILABLE_MESSAGE)
        st.stop()

    inject_css(st.session_state.theme)
    client = get_client(api_key)
    model_error = ""
    catalog = st.session_state.model_catalog
    if catalog is None:
        try:
            generation_models, embedding_models = discover_gemini_models(client)
            catalog = {"generation": generation_models, "embedding": embedding_models}
            st.session_state.model_catalog = catalog
        except Exception as exc:  # noqa: BLE001
            logger.exception("Could not discover Gemini models")
            model_error = explain(exc, operation="model discovery")
            catalog = {"generation": [], "embedding": []}

    cfg = sidebar(catalog["generation"], catalog["embedding"], model_error)
    header(cfg)
    ready = bool(cfg["models"]) and bool(cfg["embed_model"])
    if not st.session_state.docs:
        empty_state()
    if model_error or not ready:
        st.info("SmartDoc search is temporarily unavailable. Please try again later.")

    for m in st.session_state.messages:
        avatar = ":material/person:" if m["role"] == "user" else ":material/menu_book:"
        with st.chat_message(m["role"], avatar=avatar):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("answered_from"):
                    st.caption(f"Answered from: {m['answered_from']}")
                if cfg["show_sources"]:
                    render_sources(m.get("sources"))
                if m.get("retryable"):
                    st.button(
                        "Regenerate", key=f"regenerate_{m.get('question_id', 'last')}",
                        icon=":material/refresh:",
                        on_click=queue_regeneration, args=(m.get("question", ""),),
                    )

    queued = None
    if ready and not st.session_state.messages:
        st.caption("Try one of these")
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS):
            if col.button(text, key=f"sg_{text}"):
                queued = text

    typed = st.chat_input(
        "Ask about your sources or the web",
        key="smartdoc_chat_input",
        submit_mode="disable",
    )
    retry_prompt = st.session_state.get("retry_prompt")
    is_retry = retry_prompt is not None
    if is_retry:
        del st.session_state["retry_prompt"]
    prompt = retry_prompt or queued or typed
    if not prompt:
        return
    if not ready:
        st.info("SmartDoc search is temporarily unavailable. Please try again later.")
        return
    if st.session_state.question_count >= MAX_QUESTIONS and not is_retry:
        st.warning(f"You've reached the {MAX_QUESTIONS}-question session limit.")
        return

    history = list(st.session_state.messages)
    if is_retry and len(history) >= 2 and history[-1]["role"] == "assistant":
        history = history[:-2]
    user_prompt = prompt
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    sources, answer, answered_from = [], "", ""
    retryable = False
    counted_answer = False
    question_id = hashlib.sha1(f"{time.time_ns()}:{prompt}".encode()).hexdigest()[:12]
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        should_answer = True
        try:
            direct_url = _prompt_url(prompt)
            if direct_url:
                added, link_message = add_link(client, cfg, direct_url)
                if not added and "already in the library" not in link_message:
                    answer = link_message
                    st.error(answer)
                    should_answer = False
                elif re.fullmatch(r"https?://\S+", prompt.strip(), flags=re.IGNORECASE):
                    prompt = "Summarize this link"
            elif _asks_for_unindexed_link(prompt) and not any(
                item.get("url") for item in st.session_state.docs.values()
            ):
                answer = "I don't have a link yet. Paste a URL in the chat or use Add a link in the sidebar."
                st.markdown(answer)
                should_answer = False

            if should_answer:
                with st.spinner("Searching your sources"):
                    query = condense(client, cfg, history, prompt) if cfg["followups"] else prompt
                    hits = retrieve(client, cfg, query)
                passages = [st.session_state.chunks[index] for index, _ in hits]
                for number, (chunk, (_, score)) in enumerate(zip(passages, hits), 1):
                    entry = st.session_state.docs.get(chunk["doc_id"], {})
                    sources.append({
                        "n": number, "doc": chunk["doc"], "page": chunk.get("page"),
                        "score": score, "text": chunk["text"],
                        "kind": chunk.get("kind", "document"), "url": chunk.get("url"),
                        "image_data": entry.get("image_data"),
                    })

                mode = cfg["search_mode"]
                use_web = cfg["search_web"] and mode != "Documents only" and (
                    mode == "Documents + web" or not passages
                )
                image_context, seen_images = [], set()
                for chunk in passages:
                    entry = st.session_state.docs.get(chunk["doc_id"], {})
                    if (entry.get("kind") == "image" and entry.get("image_data")
                            and chunk["doc_id"] not in seen_images):
                        image_context.append((entry["image_data"], entry["mime_type"]))
                        seen_images.add(chunk["doc_id"])
                        if len(image_context) == 3:
                            break

                if not passages and not use_web:
                    answer = "No matching source passages were found. Add a source or turn on Search the web."
                    st.info(answer)
                else:
                    try:
                        answer, used_model, web_sources, stream = stream_answer(
                            client, cfg, prompt, passages, history, use_web, image_context,
                        )
                        if use_web and not passages and not web_sources:
                            answer = "Web search is unavailable right now. Please try again later."
                            st.error(answer)
                            retryable = True
                        else:
                            if used_model != cfg["model"]:
                                stream = list(stream)
                                stream.append(f"\n\n*Answered with fallback model: {used_model}*")
                            if use_web and not web_sources and passages:
                                answer = ""
                                raise RuntimeError("Search returned no web source citations.")
                            st.write_stream(stream)
                            sources.extend(web_sources)
                            kinds = {source["kind"] for source in sources}
                            labels = [
                                label for kind, label in (
                                    ("document", "Documents"), ("link", "Links"),
                                    ("image", "Images"),
                                ) if kind in kinds
                            ]
                            if web_sources:
                                labels.append("Web")
                            answered_from = " / ".join(labels) if labels else "Web"
                            st.caption(f"Answered from: {answered_from}")
                            if cfg["show_sources"]:
                                render_sources(sources)
                            counted_answer = True
                    except Exception as web_error:  # noqa: BLE001
                        logger.exception("Gemini answer generation failed")
                        if use_web and passages:
                            try:
                                answer, used_model, _, stream = stream_answer(
                                    client, cfg, prompt, passages, history, False, image_context,
                                )
                                if used_model != cfg["model"]:
                                    answer += f"\n\n*Answered with fallback model: {used_model}*"
                                answer += "\n\nWeb search is unavailable, so this answer uses your indexed sources only."
                                st.write_stream(answer_chunks(answer))
                                st.info("Web search is unavailable, so this answer uses your indexed sources only.")
                                kinds = {source["kind"] for source in sources}
                                answered_from = " / ".join(
                                    label for kind, label in (
                                        ("document", "Documents"), ("link", "Links"),
                                        ("image", "Images"),
                                    ) if kind in kinds
                                )
                                st.caption(f"Answered from: {answered_from}")
                                if cfg["show_sources"]:
                                    render_sources(sources)
                                counted_answer = True
                            except Exception:  # noqa: BLE001
                                logger.exception("Gemini sources-only fallback failed")
                                answer = explain(web_error, operation="web")
                                st.error(answer)
                                retryable = True
                        else:
                            answer = explain(web_error, operation="web" if use_web else "answer")
                            st.error(answer)
                            retryable = True
        except Exception as exc:  # noqa: BLE001
            logger.exception("Question processing failed")
            answer = explain(exc, operation="answer")
            st.error(answer)
            retryable = True

    assistant_message = {
        "role": "assistant", "content": answer, "sources": sources,
        "answered_from": answered_from, "retryable": retryable,
        "question": user_prompt, "question_id": question_id,
    }
    if is_retry and st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        st.session_state.messages[-1] = assistant_message
    else:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        st.session_state.messages.append(assistant_message)
    if counted_answer:
        st.session_state.question_count += 1


if __name__ == "__main__":
    main()
