"""Reference-based scores for generated validation answers."""

import re
import unicodedata
from statistics import mean

from bert_score import BERTScorer
from huggingface_hub import snapshot_download
from rouge_score.rouge_scorer import RougeScorer
from sacrebleu.metrics import BLEU, CHRF

FALLBACK = "The information is not available in the current documents."
BERTSCORE_MODEL = "google-bert/bert-base-multilingual-cased"
BERTSCORE_REVISION = "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"


def load_bert_scorer():
    print(f"Loading {BERTSCORE_MODEL} for BERTScore on CPU")
    checkpoint = snapshot_download(
        BERTSCORE_MODEL,
        revision=BERTSCORE_REVISION,
        allow_patterns=["config.json", "model.safetensors", "tokenizer*.json", "vocab.txt"],
    )
    return BERTScorer(model_type=checkpoint, num_layers=9, device="cpu")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class WordTokenizer:
    def tokenize(self, text):
        return re.findall(r"\w+", normalize(text))


def score_answers(predictions, references, bert_scorer):
    rouge = RougeScorer(["rouge1", "rougeL"], tokenizer=WordTokenizer())
    pairs = list(zip(predictions, references, strict=True))
    rouge_scores = [rouge.score(reference, prediction) for prediction, reference in pairs]
    expected = [normalize(answer) for answer in references]
    actual = [normalize(answer) for answer in predictions]
    expected_fallback = [answer.strip() == FALLBACK for answer in references]
    actual_fallback = [answer.strip() == FALLBACK for answer in predictions]
    scores = {
        "rouge1": 100 * mean(score["rouge1"].fmeasure for score in rouge_scores),
        "rougeL": 100 * mean(score["rougeL"].fmeasure for score in rouge_scores),
        "bleu": BLEU(tokenize="intl", effective_order=True).corpus_score(predictions, [references]).score,
        "chrf": CHRF().corpus_score(predictions, [references]).score,
        "exact_match": 100 * mean(p == r for p, r in zip(actual, expected, strict=True)),
        "generation_examples": len(pairs),
    }
    precision, recall, f1 = bert_scorer.score(predictions, references, batch_size=8)
    scores.update(
        bertscore_precision=100 * precision.mean().item(),
        bertscore_recall=100 * recall.mean().item(),
        bertscore_f1=100 * f1.mean().item(),
    )
    for name, target in (("fallback_recall", True), ("false_fallback_rate", False)):
        selected = [
            predicted for predicted, expected in zip(actual_fallback, expected_fallback, strict=True)
            if expected == target
        ]
        if selected:
            scores[name] = 100 * mean(selected)
    return scores
