import argparse
from pathlib import Path

from .common import ACTIVE


def main():
    parser = argparse.ArgumentParser(description="Q1 video audit")
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("fetch").add_argument("datasets", choices=ACTIVE, nargs="+")
    cmd.add_parser("stage").add_argument(
        "datasets", choices=["vid", "hockey", "ubi"], nargs="+"
    )
    cmd.add_parser("audit").add_argument("--workers", type=int, default=3)
    cmd.add_parser("dashboard").add_argument("--open", action="store_true")
    cmd.add_parser("split")
    cmd.add_parser("bundle").add_argument("dataset", choices=ACTIVE)
    cmd.add_parser("plan").add_argument(
        "--config", type=Path, default=Path("configs/l4.json")
    )
    args = parser.parse_args()
    if args.action == "fetch":
        from .fetch import fetch

        for ds in args.datasets:
            fetch(ds)
    elif args.action == "stage":
        from .stage import stage

        reports = [stage(ds) for ds in args.datasets]
        if any("error" in r or not r["files"] for r in reports):
            raise SystemExit(1)
    elif args.action == "audit":
        from .audit import audit

        audit(args.workers)
    elif args.action == "split":
        from .splits import split

        split()
    elif args.action == "bundle":
        from .bundle import bundle

        bundle(args.dataset)
    elif args.action == "plan":
        from .plan import jobs

        jobs(args.config)
    else:
        from werkzeug.serving import make_server

        from .dashboard import create_app

        url = "http://127.0.0.1:8877"
        if args.open:
            import webbrowser

            import requests

            try:
                if (
                    requests.get(url + "/health", timeout=1, allow_redirects=False).text
                    == "q1-review"
                ):
                    webbrowser.open(url)
                    return
            except requests.RequestException:
                pass
        server = make_server("127.0.0.1", 8877, create_app(), threaded=True)
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
