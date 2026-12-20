#!/bin/bash
# Run a read-only comparison against a local Qwen CPU bundle.
set -euo pipefail
cd "$(dirname "$0")/../.."
bundle=${1:-build/qwen2-cpu}
layer=${2:-12}
port=${3:-8766}
if [[ ! -f "$bundle/manifest.json" ]]; then
    echo "Missing CPU bundle. Run python3 src/examples/validate_qwen.py --case qwen2-cpu first." >&2
    exit 1
fi
run=$(mktemp -d build/qwen-debug.XXXXXXXX)
mkdir "$run/web"
echo "MorphArc   |   Qwen2-0.5B-Instruct   |   FP32 CPU"
echo "Report directory  $run"
echo "Input  The capital of France is"
echo "Edit   layers.$layer.activation   SiLU -> ReLU"
args=(debug "$bundle" --prompt "The capital of France is" --layer "$layer"
      --replace "layers.$layer.activation=relu" --out "$run/web/index.html")
printf 'src/tools/morpharc %q ' "${args[0]}"
printf '%q ' "${args[@]:1}"
printf '\n\n'
PYTHONUNBUFFERED=1 src/tools/morpharc "${args[@]}" 2>&1 | tee "$run/session.log"
echo "Open http://127.0.0.1:$port/ and use First difference to inspect the edit."
echo "Press Ctrl+C to stop the local viewer."
exec python3 -m http.server "$port" --bind 127.0.0.1 --directory "$run/web"
