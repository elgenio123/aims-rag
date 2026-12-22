# Local QLoRA on a 6 GB NVIDIA GPU

| Preset | Checkpoint | Ollama model name |
| --- | --- | --- |
| `gemma` | [Gemma 3 1B Instruct, public Unsloth mirror](https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c) | `aims-gemma` |
| `qwen` | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | `aims-qwen` |

Start with Gemma 3 1B on the RTX 4050. Gemma 4 E2B has a published QLoRA estimate of about 7 GB. [Gemma 4 tuning guide](https://gemma.ai/tuning/)

Training uses a frozen NF4 4-bit base, double quantization, rank-8 LoRA, gradient checkpointing and an 8-bit optimizer. The default microbatch is one example with eight steps of gradient accumulation. Only the assistant continuation contributes to loss. The two existing JSONL files under `data/finetune/` are mounted read-only. Models and adapters stay on your PC.

The export merges the saved adapter with its pinned base revision and writes a Q4_K_M GGUF. Ollama runs that file on the CPU with a 1,536-token context and one request at a time. [Ollama GGUF import](https://docs.ollama.com/import)

## 1. Verify Docker GPU access

Run the host and Docker checks from the repository root.

```bash
nvidia-smi
docker run --rm --device nvidia.com/gpu=0 python:3.12-slim nvidia-smi
```

Both commands should list the RTX 4050. If Docker reports an unknown CDI device, install `nvidia-container-toolkit-base` using NVIDIA’s package repository and use `nvidia-ctk cdi list` to check the device definition. With Toolkit 1.18 or later, `sudo systemctl restart nvidia-cdi-refresh.service` regenerates the definition. [NVIDIA installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) · [NVIDIA CDI setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)

## 2. Check the data and train

Run the data check, short training test, and full training from the repository root.

```bash
./finetune/run.sh gemma check
RUN_NAME=smoke ./finetune/run.sh gemma train --max-steps 2 --grad-accum 1 --eval-limit 8
./finetune/run.sh gemma train
```

`check` downloads the tokenizer and verifies both splits without using the GPU. It reports the longest example. The smoke run checks the training path. The full run trains one epoch and records validation loss. An example that exceeds the 512-token training limit is reported with its file and line number. If needed, pass a higher `--max-length` to both `check` and `train`.

The first training run downloads the CUDA PyTorch image dependencies and the model weights. Hugging Face downloads are cached under `finetune/cache/`. The full Gemma adapter, final metrics, and training history go to `finetune/artifacts/aims-gemma/full/adapter/`. If a full run stops after a checkpoint is written, rerun with `--resume` and the same options. To start another run, set a new `RUN_NAME`.

For the smaller Qwen model, use `qwen` in place of `gemma` in the commands. Keep the same preset through training and serving.

The existing validation split shares some questions with training under different contexts. Use validation loss to monitor the run and use separate, unseen questions and retrieved passages to judge whether grounding improved.

## 3. Compare Gemma and Qwen

```bash
RUN_NAME=metrics ./finetune/run.sh gemma train
RUN_NAME=metrics ./finetune/run.sh qwen train
./finetune/run.sh compare --gemma-run metrics --qwen-run metrics
```

Training logs loss every 10 optimizer steps and validates on a fixed sample every 50 steps. The terminal prints validation loss, ROUGE-1, ROUGE-L, BLEU, chrF, and exact match, along with BERTScore precision, recall, and F1. It also prints how often the model gives the expected fallback or falls back on an answerable question, when the sample contains those cases. Use `--eval-steps` and `--generation-eval-samples` to adjust the interval and sample size.

BERTScore compares answers with their references using contextual embeddings. Both presets use the same multilingual BERT encoder at layer 9 and report raw score averages multiplied by 100. The encoder runs on CPU and downloads about 714 MB of weights into the shared model cache on the first training run. [BERTScore paper](https://arxiv.org/abs/1904.09675) · [Encoder checkpoint](https://huggingface.co/google-bert/bert-base-multilingual-cased/tree/3f076fdb1ab68d5b2880cb87a0886f315b8146f8)

Final evaluation generates answers for the full validation split by default. Use the same settings for both models when comparing. Open `finetune/artifacts/comparison.html` for the final scores and charts of the training history, including BERTScore F1. For a short training test, use `--eval-limit` to limit final validation.

## 4. Export and serve with Ollama

```bash
./finetune/run.sh gemma export
./finetune/run.sh gemma serve
./finetune/run.sh gemma smoke
```

These commands can use the adapter you already trained. Keep the same `RUN_NAME` when exporting and serving an alternate run. The CPU export needs several GB of temporary disk space for the merged weights and unquantized GGUF. The final `ollama/` directory contains only the quantized model and its Modelfile.

The OpenAI-compatible API stays at `http://127.0.0.1:8001/v1` with model name `aims-gemma` or `aims-qwen`. Include retrieved context when asking grounded questions. The smoke command sends examples from the validation file and prints the expected and generated replies. Set `OLLAMA_PORT` if port 8001 is in use.

```bash
./finetune/run.sh gemma logs
./finetune/run.sh gemma stop
```

## 5. Deploy to a CPU server

Copy `finetune/ollama.compose.yml` to a directory on the server. Copy the exported `ollama/` directory into that directory and name it `models/`. From that directory on the server, start Ollama and register the model.

```bash
docker compose -f ollama.compose.yml up -d --wait
docker compose -f ollama.compose.yml exec -T serve ollama create aims-gemma -f /import/Modelfile
```

The server pulls only the [CPU-only Ollama image](https://hub.docker.com/r/alpine/ollama/tags/). The Compose file binds the API to loopback and persists imported models in a Docker volume. Allow disk space for both the copied GGUF and its imported blob. For Qwen, copy its export and register it as `aims-qwen`.
