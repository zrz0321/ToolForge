#!/usr/bin/env bash
# Run only on Colab. The managed interpreter and venv must return to the same paths.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    cat <<'HELP'
Usage: ./colab/runtime.sh COMMAND [OPTIONS]

  build [--config FILE]    Install with uv, fetch snapshots and prepare splits on CPU
  pack                     Parallel gzip to Drive (TOOLFORGE_PACK_THREADS defaults to nproc)
  restore                  Stream, verify and extract from Drive in one pass
  check                    Check the restored environment and run tests
  prepare-step4 [--audit-only] [--all|--pilot] [--name NAME]
                           Build step4-all on CPU and save it to Drive
  run [--smoke] [--name PREFIX] [--mode lora|full] [--micro-batch-size N] [--config FILE]
      [--train-data STAGE] [--warm-start]
                           Baseline, SFT and comparison, auto-saving each stage
  evaluate --name NAME [--model EXPORT]
                           Evaluate on test sets (zero-shot by default) and save to Drive
  passk --name PREFIX [--limit N] [--reuse-v2 NAME]
                           Sample v2 and v3 on the preference pool and compare exact-match Pass@k
  passk --name PREFIX --temperature-baseline STAGE [--temperature T]
                           Re-sample only the baseline adapter and compare temperatures
  grpo-setup               Use uv to prepare and verify the separate Colab GRPO environment
  grpo --name NAME [--smoke | --evaluate] [--limit N] [--resume-from NAME]
                           Train LoRA-v2 with online GRPO on one GPU and save to Drive
  train --name NAME [--micro-batch-size N] [--train-data STAGE] [--resume-from NAME]
                           Use --train-data step4-all for full-dataset SFT from the base model
  report NAME              Render an offline HTML report for a saved stage
  sync NAME                Retry a completed stage's Drive copy
  python ...               Invoke the managed Python interpreter offline

Use COMMAND --help for experiment options. Paths are relative to the repo root.
HELP
}
action=${1:-help}
case "$action" in
    help|-h|--help) usage; exit 0 ;;
    report) shift; exec python3 -B -m toolforge.report "$@" ;;
    build|pack|restore|check|prepare-step4|run|train|evaluate|passk|grpo-setup|grpo|sync|python) shift ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    case "$action" in
        run|sync) exec python3 -B -m toolforge.experiment "$action" --help ;;
        train|evaluate|passk|grpo) exec python3 -B -m "toolforge.$action" --help ;;
        build) exec python3 -B -m toolforge.prepare --help ;;
        prepare-step4) exec python3 -B -m toolforge.step4 --help ;;
        *) usage; exit 0 ;;
    esac
fi
if [[ "$(uname -sm)" != "Linux x86_64" || ! -d /content ]]; then
    echo "This script requires a Linux x86_64 Colab runtime." >&2
    exit 1
fi
export TOOLFORGE_HOME=/content/toolforge-runtime
export TOOLFORGE_RUNS=/content/toolforge-runs
export UV_PYTHON_INSTALL_DIR="$TOOLFORGE_HOME/python"
export UV_PYTHON_BIN_DIR="$TOOLFORGE_HOME/bin"
export UV_PROJECT_ENVIRONMENT="$TOOLFORGE_HOME/.venv"
export UV_LINK_MODE=copy
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
rt=$TOOLFORGE_HOME
python="$rt/.venv/bin/python"
uv="$rt/bootstrap/bin/uv"
drive="${TOOLFORGE_DRIVE:-/content/drive/MyDrive/ToolForge}"
export TOOLFORGE_DRIVE="$drive"
archive=toolforge-runtime.tar.gz

setup_grpo() {
    local deps=colab/grpo-requirements.txt
    local key
    key=$(cat "$rt/uv.lock" "$deps" pyproject.toml | sha256sum | cut -c1-16)
    local env="/content/toolforge-grpo-$key"
    grpo_python="$env/bin/python"
    export UV_PROJECT_ENVIRONMENT="$env"
    if [[ ! -f "$env/.ready" ]]; then
        echo "Preparing a separate GRPO environment at $env ..."
        if [[ ! -f "$env/.copied" ]]; then
            # A retry can finish a previously interrupted package copy at the same path.
            if [[ ! -x "$grpo_python" || ! -f "$env/pyvenv.cfg" ]]; then
                "$uv" venv --python "$python" "$env"
            fi
            # Avoid a second CUDA download. Never hardlink writable packages to the archive.
            cp -a --reflink=auto "$rt/.venv/lib/python3.11/site-packages/." "$env/lib/python3.11/site-packages/"
            touch "$env/.copied"
        fi
        "$uv" pip install --python "$grpo_python" --no-cache -r pyproject.toml -r "$deps"
        "$uv" pip check --python "$grpo_python"
        "$uv" pip freeze --python "$grpo_python" > "$env/installed.txt"
        "$grpo_python" -u -m toolforge.grpo_policy
        touch "$env/.ready"
    fi
    echo "GRPO environment ready at $env"
}

check_runtime() {
    cmp pyproject.toml "$rt/pyproject.toml" || {
        echo "Dependencies changed. Rebuild the CPU archive." >&2
        exit 1
    }
    "$python" -c 'import sys, pathlib; assert pathlib.Path(sys.base_prefix).resolve().is_relative_to(sys.argv[1]), "Python interpreter must reside inside the archive"' "$rt"
    "$uv" pip check --python "$python"
    "$python" -c 'from trl import SFTTrainer; import torch, peft, yaml, wandb; print("Torch", torch.__version__, "CUDA", torch.version.cuda)'
    "$python" -m unittest discover -s tests -v
}

case "$action" in
    build)
        mkdir -p "$rt"
        if [[ ! -x "$uv" ]]; then
            python3 -m pip install --quiet --no-deps --target "$rt/bootstrap" 'uv==0.8.14'
        fi
        cp pyproject.toml "$rt/"
        "$uv" sync --directory "$rt" --managed-python --python 3.11 --no-cache
        check_runtime
        "$python" -u -m toolforge.prepare "$@"
        ;;
    pack)
        threads=${TOOLFORGE_PACK_THREADS:-$(nproc)}
        if [[ ! "$threads" =~ ^[1-9][0-9]*$ ]]; then
            echo "TOOLFORGE_PACK_THREADS must be a positive integer." >&2
            exit 2
        fi
        test -f "$rt/data/manifest.json"
        test -d "$(dirname "$drive")" || { echo "Mount Google Drive first." >&2; exit 1; }
        mkdir -p "$drive"
        if [[ -e "$drive/$archive" ]]; then
            echo "Archive exists. Choose a new TOOLFORGE_DRIVE directory for another build." >&2
            exit 1
        fi
        check_runtime
        echo "[1/2] Measuring and compressing with $threads worker(s) ..."
        total=$(du -sb --exclude='__pycache__' --exclude="$rt/model/.cache" "$rt" | cut -f1)
        tar -C /content --exclude='__pycache__' --exclude='model/.cache' \
            -cf - toolforge-runtime \
            | "$python" -m toolforge.archive meter "$total" \
            | "$python" -m toolforge.compress "$threads" > "/content/$archive"
        echo "[2/2] Computing SHA-256 while uploading to Drive ..."
        "$python" -m toolforge.archive upload "/content/$archive" "$drive/$archive"
        echo "Saved to $drive/$archive"
        ;;
    restore)
        if [[ -e "$rt" ]]; then
            echo "$rt exists. Use check to reuse it, or restore in a new runtime." >&2
            exit 1
        fi
        echo "[1/2] Streaming from Drive, verifying SHA-256 and extracting ..."
        python3 -B -m toolforge.archive restore "$drive/$archive" "$rt"
        echo "[2/2] SHA-256 verified. Checking the restored environment ..."
        export HF_HUB_OFFLINE=1
        check_runtime
        ;;
    check)
        export HF_HUB_OFFLINE=1
        check_runtime
        ;;
    prepare-step4|run|sync|train|evaluate|passk|grpo-setup|grpo|python)
        if [[ ! -x "$python" ]]; then
            echo "Runtime missing. Run ./colab/runtime.sh restore first." >&2
            exit 1
        fi
        if [[ "$action" == prepare-step4 ]]; then
            # Read the base model and xLAM from disk. Only the separate QA sources need HF.
            exec "$python" -u -m toolforge.step4 "$@"
        fi
        export HF_HUB_OFFLINE=1
        case "$action" in
            grpo-setup|grpo)
                setup_grpo
                if [[ "$action" == grpo ]]; then
                    export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=1
                    exec "$grpo_python" -u -m toolforge.grpo "$@"
                fi
                ;;
            run|sync) exec "$python" -u -m toolforge.experiment "$action" "$@" ;;
            train|evaluate|passk) exec "$python" -u -m "toolforge.$action" "$@" ;;
            python) exec "$python" "$@" ;;
        esac
        ;;
esac
