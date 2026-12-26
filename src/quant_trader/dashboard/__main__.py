"""python -m quant_trader.dashboard [--port 3000] [--open]"""

import argparse
import webbrowser

from .server import server


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--open", action="store_true", help="啟動後開啟預設瀏覽器")
    args = parser.parse_args()
    with server(args.port) as httpd:
        url = f"http://127.0.0.1:{httpd.server_port}/"
        print(f"預測平台 {url} ，按 Ctrl+C 結束", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
