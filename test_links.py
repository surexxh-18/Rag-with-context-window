"""Diagnose public page fetching without starting the Streamlit interface."""

import sys
import traceback

from app import LinkFetchError, fetch_page


DEFAULT_URLS = [
    "https://en.wikipedia.org/wiki/Hyundai_Verna",
    "http://localhost:8501",
    "http://127.0.0.1",
]


def main(urls):
    for url in urls:
        print(f"\nURL: {url}")
        try:
            page = fetch_page(url)
            content_length = len(page.get("text", ""))
            print(f"HTTP status: {page.get('status', 'not available')}")
            print(f"Content type: {page.get('content_type', 'not available')}")
            print(f"Final URL: {page.get('final_url', url)}")
            print(f"Extracted text length: {content_length}")
        except LinkFetchError as exc:
            status = exc.status_code if exc.status_code is not None else "not received"
            print(f"HTTP status: {status}")
            print(f"Content type: {exc.content_type or 'not available'}")
            print(f"Final URL: {exc.final_url or url}")
            print("Extracted text length: 0")
            traceback.print_exc(file=sys.stdout)
        except Exception:
            print("HTTP status: not available")
            print("Content type: not available")
            print(f"Final URL: {url}")
            print("Extracted text length: 0")
            traceback.print_exc(file=sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT_URLS)
