"""Train and save a PEFT adapter using the existing RAG chat datasets."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

MASKED_LABEL = -100
ROLES = ["system", "user", "assistant"]
OUTPUT_DIR = Path("/run-output")


def read_messages(path):
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{location}: Invalid JSON: {exc.msg}") from exc
            messages = row.get("messages") if isinstance(row, dict) else None
            if not isinstance(messages, list) or not all(
                isinstance(message, dict)
                and isinstance(message.get("content"), str)
                and message["content"].strip()
                for message in messages
            ):
                raise ValueError(f"{location}: Expected messages with nonempty text")
            if [message.get("role") for message in messages] != ROLES:
                raise ValueError(f"{location}: Expected roles {ROLES}")
            yield location, messages


def encode_split(path, tokenizer, max_length):
    rows = []
    longest = 0
    for location, messages in read_messages(path):
        prompt = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True
        )
        conversation = tokenizer.apply_chat_template(messages, tokenize=False)
        if not conversation.startswith(prompt) or len(conversation) == len(prompt):
            raise ValueError(f"{location}: Chat template did not produce an assistant continuation")
        encoded = tokenizer(conversation, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        if len(ids) > max_length:
            raise ValueError(
                f"{location}: {len(ids)} tokens exceed --max-length {max_length}. "
                "Increase the limit or shorten the example."
            )
        labels = [
            token_id if end > len(prompt) else MASKED_LABEL
            for token_id, (_, end) in zip(ids, encoded["offset_mapping"], strict=True)
        ]
        if all(label == MASKED_LABEL for label in labels):
            raise ValueError(f"{location}: No trainable assistant tokens")
        rows.append({"input_ids": ids, "labels": labels})
        longest = max(longest, len(ids))
    if not rows:
        raise ValueError(f"{path}: Dataset is empty")
    print(f"{path.name}: {len(rows)} rows, longest sequence {longest} tokens")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--eval-limit", type=int, help="Limit evaluation rows for a short test")
    parser.add_argument("--resume", action="store_true", help="Resume the latest checkpoint")
    args = parser.parse_args()
    if args.max_length < 2 or args.epochs <= 0 or args.grad_accum < 1:
        parser.error("Use --max-length >= 2, --epochs > 0 and --grad-accum >= 1")
    if args.max_steps < 1 and args.max_steps != -1:
        parser.error("Use a positive --max-steps or -1 to train by epoch")
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error("Use a positive --eval-limit")

    import torch
    from transformers import AutoTokenizer

    if not args.check_data and not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable. Check NVIDIA CDI access in Docker.\n")

    model_id = os.environ["MODEL_ID"]
    revision = os.environ["MODEL_REVISION"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_rows = encode_split(Path("/dataset/train.jsonl"), tokenizer, args.max_length)
    val_rows = encode_split(Path("/dataset/val.jsonl"), tokenizer, args.max_length)
    if args.check_data:
        return

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    adapter_dir = OUTPUT_DIR / "adapter"
    checkpoints = OUTPUT_DIR / "checkpoints"
    if adapter_dir.exists():
        parser.error(f"{adapter_dir} already exists. Set RUN_NAME to start another run.")
    checkpoint = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    if args.resume != bool(checkpoint):
        parser.error("Use --resume with an existing checkpoint or set a new RUN_NAME.")

    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name()} ({free / 2**30:.2f}/{total / 2**30:.2f} GiB free)")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    set_seed(42)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=quantization,
        device_map={"": 0},
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    checkpointing = {"use_reentrant": False}
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs=checkpointing)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        revision=revision,
    )
    model.print_trainable_parameters()

    def collate(rows):
        inputs = [torch.tensor(row["input_ids"], dtype=torch.long) for row in rows]
        labels = [torch.tensor(row["labels"], dtype=torch.long) for row in rows]
        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                inputs, batch_first=True, padding_value=tokenizer.pad_token_id
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                [torch.ones_like(ids) for ids in inputs], batch_first=True
            ),
            "labels": torch.nn.utils.rnn.pad_sequence(
                labels, batch_first=True, padding_value=MASKED_LABEL
            ),
        }

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(checkpoints),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs=checkpointing,
            bf16=dtype == torch.bfloat16,
            fp16=dtype == torch.float16,
            learning_rate=1e-4,
            warmup_ratio=0.05,
            optim="paged_adamw_8bit",
            logging_steps=10,
            save_steps=50,
            save_total_limit=2,
            prediction_loss_only=True,
            label_names=["labels"],
            report_to="none",
            seed=42,
        ),
        train_dataset=train_rows,
        eval_dataset=val_rows[:args.eval_limit],
        data_collator=collate,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    eval_metrics = trainer.evaluate()
    with TemporaryDirectory(dir=OUTPUT_DIR) as temp:
        staging = Path(temp) / "adapter"
        model.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        (staging / "eval_metrics.json").write_text(
            json.dumps(eval_metrics, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(adapter_dir)
    print(f"Saved adapter to {adapter_dir}")


if __name__ == "__main__":
    main()
