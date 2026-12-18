#!/bin/zsh
# Start the local lab from Finder on macOS. The first run needs internet access.
set -eu
cd "${0:A:h}"
url='http://127.0.0.1:5044/'
is_inklab() {
    curl --silent --fail --max-time 2 "$url" | grep -q '<title>InkLab'
}
if is_inklab; then
    open "$url"
    exit 0
fi
if ! command -v python3 >/dev/null; then
    echo "Install Python 3.13 from python.org, then open this launcher again."
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
if ! .venv/bin/python -c 'import flask, numpy, cv2, PIL, pypdfium2, onnxruntime, spellchecker' >/dev/null 2>&1; then
    .venv/bin/python -m pip install -r requirements.txt
fi
(
    for attempt in {1..45}; do
        if is_inklab; then
            open "$url"
            exit 0
        fi
        sleep 1
    done
) &
echo "InkLab runs at $url. Keep this terminal open. Press Control-C to stop."
exec .venv/bin/python app.py
