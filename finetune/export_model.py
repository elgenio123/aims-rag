"""Merge an existing PEFT adapter into its original base model on the CPU."""

import os
from pathlib import Path
from shutil import copyfile

import torch
from huggingface_hub import hf_hub_download
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    model_id = os.environ["MODEL_ID"]
    revision = os.environ["MODEL_REVISION"]
    adapter = PeftConfig.from_pretrained("/adapter")
    if adapter.base_model_name_or_path != model_id or adapter.revision not in (None, revision):
        raise SystemExit("The saved adapter does not match the selected base model and revision.")

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
    )
    model = PeftModel.from_pretrained(base, "/adapter").merge_and_unload(safe_merge=True)
    model.save_pretrained("/export/merged", safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained("/adapter")
    tokenizer.save_pretrained("/export/merged")
    # Gemma's GGUF converter uses the SentencePiece file for the text vocabulary.
    if base.config.model_type == "gemma3_text":
        sentencepiece = Path("/adapter/tokenizer.model")
        if not sentencepiece.is_file():
            sentencepiece = hf_hub_download(model_id, "tokenizer.model", revision=revision)
        copyfile(sentencepiece, "/export/merged/tokenizer.model")


if __name__ == "__main__":
    main()
