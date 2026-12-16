# SmartDoc — document and web Q&A

SmartDoc is a Streamlit RAG app for asking questions about uploaded documents, web pages, images, and the public web. Answers stream directly from Gemini and are grounded in retrieved passages or Google Search grounding, with numbered citations and source panels.

## Features

- Upload PDF, DOCX (paragraphs and tables), TXT, Markdown, PNG, JPG, JPEG, and WEBP files (files are indexed automatically on selection).
- Add public page/image URLs from the sidebar or paste a URL directly into chat.
- Gemini embeddings (`gemini-embedding-001` preferred) with cosine-similarity retrieval, whole-document summary coverage, follow-up rewriting (skipped on the first question), and image descriptions with OCR.
- Optional Google Search grounding with `Documents first, web as fallback`, `Documents + web`, and `Documents only` modes.
- Numbered UTF-8-safe citations, light/dark themes with consistent blue styling, and Markdown/JSON conversation exports.
- SSRF-protected URL fetching (public IPv4/IPv6 only, NAT64/multicast blocked, per-hop DNS IP pinning, 3 redirects max, 15 s hop timeout, 30 s total download deadline), bounded uploads, per-session limits, and plain-language error recovery with **Regenerate**.

## Server-side API key

Visitors do not enter or provide an API key. Configure it only on the server.

For local development, create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example`:

```toml
GEMINI_API_KEY = "your_key_here"
```

Alternatively, put `GEMINI_API_KEY=your_key_here` in a local `.env` file or set the `GEMINI_API_KEY` environment variable. The app checks Streamlit Secrets first, then the environment, then `.env`. `.env` and `.streamlit/secrets.toml` are ignored by git.

For Streamlit Community Cloud, open **App settings → Secrets** and add:

```toml
GEMINI_API_KEY = "your_key_here"
```

Never commit a real key or paste it into the visitor UI.

## Limits and model behavior

- 30 successfully answered questions per browser session (failed or interrupted requests do not count).
- Up to 10 uploaded files per session; each file is limited to 15 MB.
- Up to 5 indexed URLs per session; each fetched page/image is limited to 5 MB.
- Text-generation and embedding models are discovered from the server key's Models API (special-purpose image/TTS/audio/research models are excluded from text generation). Defaults prefer `gemini-3.8-flash` and `gemini-embedding-001` when listed; optional overrides are `GEMINI_MODEL`, comma-separated `GEMINI_FALLBACK_MODELS`, and `GEMINI_EMBEDDING_MODEL`.
- Transient errors (429, 500, 503, timeouts, network drops) honour server-suggested `retryDelay`, respect a ~30-second total retry budget, and move quickly to available fallback models. Invalid API keys stop immediately.
- Local URL fetching allows only public HTTP(S) hosts on ports 80/443, pins validated IPs per hop against DNS rebinding, follows at most three redirects, and revalidates redirect destinations. GitHub repository root URLs index the `README.md`; GitHub profile URLs index the profile page only. If page extraction is blocked or unreadable, Gemini URL context may be used.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Offline tests and diagnostics:

```powershell
.\.venv\Scripts\python.exe test_smartdoc_offline.py -v
.\.venv\Scripts\python.exe test_links.py https://en.wikipedia.org/wiki/Hyundai_Verna
```
