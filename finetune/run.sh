#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: ./run.sh {gemma|qwen} {check|train|serve|smoke|logs|stop} [training options]" >&2
    exit 2
}

case "${1:-}" in
    gemma)
        export MODEL_ID=unsloth/gemma-3-1b-it
        export MODEL_REVISION=5b11413a10db4e486ef16a20101fd028f8f2499c
        export ADAPTER_NAME=aims-gemma
        ;;
    qwen)
        export MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
        export MODEL_REVISION=7ae557604adf67be50417f59c2c2f167def9a775
        export ADAPTER_NAME=aims-qwen
        ;;
    *) usage ;;
esac

action="${2:-}"
[[ -n "$action" ]] || usage
shift 2
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
export RUN_NAME="${RUN_NAME:-full}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "RUN_NAME must start with a letter or number and use letters, numbers, underscores or hyphens." >&2
    exit 2
fi
run_dir="artifacts/$ADAPTER_NAME/$RUN_NAME"

case "$action" in
    check)
        mkdir -p cache
        docker compose run --rm --build check --check-data "$@"
        ;;
    train)
        if [[ -n "$(docker compose ps --status running -q serve)" ]]; then
            echo "Stop the local vLLM server with ./run.sh gemma stop before training." >&2
            exit 1
        fi
        mkdir -p cache "$run_dir"
        docker compose run --rm --build train "$@"
        ;;
    serve)
        [[ $# -eq 0 ]] || usage
        if [[ ! -f "$run_dir/adapter/adapter_config.json" || ! -f "$run_dir/adapter/adapter_model.safetensors" ]]; then
            echo "No finished adapter in $run_dir/adapter. Train this model and run first." >&2
            exit 1
        fi
        docker compose up --detach --build --wait serve
        ;;
    smoke)
        [[ $# -eq 0 ]] || usage
        docker compose exec -T --env "ADAPTER_NAME=$ADAPTER_NAME" serve python3 smoke.py
        ;;
    logs)
        [[ $# -eq 0 ]] || usage
        docker compose logs --follow serve
        ;;
    stop)
        [[ $# -eq 0 ]] || usage
        docker compose stop serve
        ;;
    *) usage ;;
esac
