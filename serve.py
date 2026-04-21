"""Tiny static-file server for the website.  Uses PORT env var if set."""
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial

port = int(os.environ.get("PORT", "8766"))
directory = os.path.join(os.path.dirname(__file__), "website")
handler = partial(SimpleHTTPRequestHandler, directory=directory)
with ThreadingHTTPServer(("127.0.0.1", port), handler) as s:
    print(f"serving {directory} on http://127.0.0.1:{port}/", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
