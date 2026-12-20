"""python -m dashboard --provider cpu --host 127.0.0.1 --port 8080"""

import argparse
import sys

from runtime.config import RuntimeConfig
from runtime.runner import load_engine

from .server import create_server


def main(argv=None):
    parser = argparse.ArgumentParser(description="RAD-SENTINEL O1 yerel izleme paneli")
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--mode", choices=("local", "device"), default="local")
    parser.add_argument("--provider", help="cpu veya tidl (deneysel, yalnız device)")
    parser.add_argument("--idle", action="store_true", help="Sentetik başlangıç akışını açma")
    args = parser.parse_args(argv)
    try:
        from .state import DashboardState

        options = {"execution_provider": args.provider} if args.provider is not None else {}
        state = DashboardState(load_engine(RuntimeConfig.load(None, options)), mode=args.mode)
        try:
            with create_server(state, args.host, args.port) as server:
                if not args.idle:
                    state.start({}, warmup=60)
                print(f"RAD-SENTINEL O1 | http://127.0.0.1:{server.server_port} | "
                      f"{args.mode.upper()} | CTRL+C ile çıkış", flush=True)
                server.serve_forever()
                return 0
        finally:
            state.close()
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"Panel başlatılamadı. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
