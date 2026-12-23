"""Serve the built application on loopback, without accepting file uploads."""

from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import argparse
import socket
import webbrowser


def main():
    parser = argparse.ArgumentParser(description="Sawit Sumatra: server web lokal")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--no-open", action="store_true", help="Tidak membuka browser secara otomatis"
    )
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1] / "dist"
    if not (directory / "index.html").is_file():
        raise SystemExit(
            "Build web belum tersedia. Jalankan npm run build dari folder web."
        )
    if not 1024 <= args.port <= 65535:
        raise SystemExit("Port harus antara 1024 dan 65535.")
    url = f"http://127.0.0.1:{args.port}/"

    class Handler(SimpleHTTPRequestHandler):
        extensions_map = {
            **SimpleHTTPRequestHandler.extensions_map,
            ".wasm": "application/wasm",
            ".mjs": "text/javascript",
        }

        def end_headers(self):
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "same-origin")
            super().end_headers()

    try:
        server = ThreadingHTTPServer(
            ("127.0.0.1", args.port), partial(Handler, directory=str(directory))
        )
    except OSError as e:
        print(
            f"Port {args.port} tidak tersedia: {e}. Gunakan --port 8766 bila diperlukan.",
            flush=True,
        )
        raise SystemExit(1)
    print(f"Sawit Sumatra siap: {url}", flush=True)
    print(
        "Pemrosesan citra berjalan di browser. Tekan Ctrl+C atau tutup terminal untuk menghentikan server.",
        flush=True,
    )
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
