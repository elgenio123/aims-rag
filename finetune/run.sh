#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: ./run.sh {gemma|qwen} {check|train|export|serve|smoke|logs|stop} [options]" >&2
    echo "       ./run.sh compare [--gemma-run NAME] [--qwen-run NAME]" >&2
    exit 2
}

export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
model="${1:-}"
case "$model" in
    compare)
        shift
        mkdir -p artifacts
        MODEL_ID= MODEL_REVISION= ADAPTER_NAME= docker compose run --rm --build report "$@"
        exit
        ;;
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
export RUN_NAME="${RUN_NAME:-full}"
if [[ ! "$RUN_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "RUN_NAME must start with a letter or number and use letters, numbers, underscores or hyphens." >&2
    exit 2
fi
run_dir="artifacts/$ADAPTER_NAME/$RUN_NAME"
export OLLAMA_MODEL_DIR="./$run_dir/ollama"
ollama=(docker compose -f ollama.compose.yml)

case "$action" in
    check)
        mkdir -p cache
        docker compose run --rm --build check --check-data "$@"
        ;;
    train)
        mkdir -p cache "$run_dir"
        docker compose run --rm --build train "$@"
        ;;
    export)
        [[ $# -eq 0 ]] || usage
        if [[ -s "$OLLAMA_MODEL_DIR/model.gguf" && -f "$OLLAMA_MODEL_DIR/Modelfile" ]]; then
            echo "Already exported to $OLLAMA_MODEL_DIR."
            exit 0
        fi
        if [[ ! -f "$run_dir/adapter/adapter_config.json" || ! -f "$run_dir/adapter/adapter_model.safetensors" ]]; then
            echo "No finished adapter in $run_dir/adapter. Train this model and run first." >&2
            exit 1
        fi
        mkdir -p cache
        export_work="$(mktemp -d "$PWD/$run_dir/.export.XXXXXXXX")"
        trap 'rm -rf -- "$export_work"' EXIT
        export EXPORT_WORK_DIR="$export_work"
        docker compose run --rm --build export
        converter=(docker run --rm --user "$LOCAL_UID:$LOCAL_GID" --network none
            --mount "type=bind,src=$export_work,dst=/export"
            ghcr.io/ggml-org/llama.cpp:full@sha256:20f13a8eaa1cb7b045ddc7f9a5d275ba860017c2924ebe673310ba761abf65fd)
        "${converter[@]}" --convert /export/merged --outfile /export/model-bf16.gguf --outtype bf16
        mkdir "$export_work/ollama"
        "${converter[@]}" --quantize /export/model-bf16.gguf /export/ollama/model.gguf Q4_K_M
        printf 'FROM ./model.gguf\nPARAMETER num_ctx 1536\n' > "$export_work/ollama/Modelfile"
        mv -T -- "$export_work/ollama" "$OLLAMA_MODEL_DIR"
        echo "Exported to $OLLAMA_MODEL_DIR."
        ;;
    serve)
        [[ $# -eq 0 ]] || usage
        if [[ ! -s "$OLLAMA_MODEL_DIR/model.gguf" || ! -f "$OLLAMA_MODEL_DIR/Modelfile" ]]; then
            echo "No Ollama model in $OLLAMA_MODEL_DIR. Run ./run.sh $model export first." >&2
            exit 1
        fi
        "${ollama[@]}" up --detach --wait serve
        "${ollama[@]}" exec -T serve ollama create "$ADAPTER_NAME" -f /import/Modelfile
        ;;
    smoke)
        [[ $# -eq 0 ]] || usage
        server_id="$("${ollama[@]}" ps --status running -q serve)"
        if [[ -z "$server_id" ]]; then
            echo "Start Ollama before running the smoke check." >&2
            exit 1
        fi
        docker run --rm --network "container:$server_id" --env "ADAPTER_NAME=$ADAPTER_NAME" \
            --mount "type=bind,src=$PWD,dst=/finetune,readonly" \
            --mount "type=bind,src=$PWD/../data/finetune,dst=/dataset,readonly" \
            python:3.12-slim python3 -B /finetune/smoke.py
        ;;
    logs)
        [[ $# -eq 0 ]] || usage
        "${ollama[@]}" logs --follow serve
        ;;
    stop)
        [[ $# -eq 0 ]] || usage
        "${ollama[@]}" stop serve
        ;;
    *) usage ;;
esac
