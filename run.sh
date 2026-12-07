#!/usr/bin/env bash
# Start the edge server on macOS/Linux (same as run.bat on Windows).
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
source .venv/bin/activate
[ -f data/certs/cert.pem ] || python -m edge.gen_cert
python -m edge.app "$@"
