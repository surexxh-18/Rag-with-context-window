# SmartDoc — document and web Q&A

SmartDoc is a Streamlit RAG app for asking questions about uploaded documents, web pages, images, and the public web. Answers are grounded in retrieved passages or Gemini's built-in Google Search grounding, with numbered citations and source panels.

## Features

- Upload PDF, DOCX, TXT, Markdown, PNG, JPG, JPEG, and WEBP files.
- Add public page/image URLs, or paste a URL directly into chat.
- Gemini embeddings with cosine-similarity retrieval, follow-up rewriting, and image descriptions.
- Optional Google Search grounding with document-first, combined, or documents-only modes.
- Numbered source citations, light/dark themes, and Markdown/JSON conversation exports.
- SSRF-protected URL fetching, bounded uploads, per-session limits, and friendly transient-error handling.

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

- 30 successfully answered questions per browser session (failed requests do not count).
- Up to 10 uploaded files per session; each file is limited to 15 MB.
- Up to 5 indexed URLs per session; each fetched page/image is limited to 5 MB.
- Gemini models are discovered from the server key's Models API. Optional model preferences are `GEMINI_MODEL`, comma-separated `GEMINI_FALLBACK_MODELS`, and `GEMINI_EMBEDDING_MODEL`; preferences are used only when listed as available.
- Gemini requests retry up to four times with exponential backoff and jitter for transient rate limits, server errors, timeouts, and network failures. Other available models are tried when a compatible fallback is needed. The UI shows retry status and identifies fallback models.
- Local URL fetching allows only public HTTP(S) hosts on ports 80/443, follows at most three redirects, and revalidates redirect destinations. If page extraction is blocked or too short, Gemini URL context may be used.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

`python test_links.py https://en.wikipedia.org/wiki/Hyundai_Verna` runs the link-fetch diagnostic. It prints the HTTP status, content type, final URL, extracted text length, and a full traceback on failures.
