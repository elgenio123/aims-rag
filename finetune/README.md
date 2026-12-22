# Local QLoRA on a 6 GB NVIDIA GPU

| Preset | Checkpoint | vLLM model name |
| --- | --- | --- |
| `gemma` | [Gemma 3 1B Instruct, public Unsloth mirror](https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c) | `aims-gemma` |
| `qwen` | [Qwen2.5 0.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | `aims-qwen` |

Start with Gemma 3 1B on the RTX 4050. Gemma 4 E2B has a published QLoRA estimate of about 7 GB. [Gemma 4 tuning guide](https://gemma.ai/tuning/)

Training uses a frozen NF4 4-bit base, double quantization, rank-8 LoRA, gradient checkpointing and an 8-bit optimizer. The default microbatch is one example with eight steps of gradient accumulation. Only the assistant continuation contributes to loss. The two existing JSONL files under `data/finetune/` are mounted read-only. Models and adapters stay on your PC.

vLLM serves the saved adapter on its original BF16 base, with eager execution, one active sequence and a 1,536-token limit shared by the prompt and answer. Both checkpoints are pinned to a revision. [vLLM LoRA serving](https://docs.vllm.ai/en/v0.10.2/features/lora.html)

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

The first run downloads the Docker image and model weights. Hugging Face downloads are cached under `finetune/cache/`. The full Gemma adapter and its validation metrics go to `finetune/artifacts/aims-gemma/full/adapter/`. If a full run stops after a checkpoint is written, rerun with `--resume` and the same training options. To start another run, set a new `RUN_NAME`.

For the smaller Qwen model, use `qwen` in place of `gemma` in the commands. Keep the same preset through training and serving.

The existing validation split shares some questions with training under different contexts. Use validation loss to monitor the run and use separate, unseen questions and retrieved passages to judge whether grounding improved.

## 3. Serve the adapter

```bash
./finetune/run.sh gemma serve
./finetune/run.sh gemma smoke
```

The OpenAI-compatible API is at `http://127.0.0.1:8001/v1`. Use `aims-gemma` as the request model, or `aims-qwen` for Qwen. Include retrieved context with your question, as in the training data. The smoke command sends examples from the validation file and prints the expected and generated replies. To try the short-run adapter, start the server with `RUN_NAME=smoke ./finetune/run.sh gemma serve`.

```bash
./finetune/run.sh gemma logs
./finetune/run.sh gemma stop
```

Stop vLLM before training so it releases GPU memory. If vLLM cannot reserve enough memory, close other GPU-heavy applications and retry. You can also start with a shorter context using `VLLM_MAX_MODEL_LEN=1024`. Set `VLLM_PORT` if port 8001 is in use.
