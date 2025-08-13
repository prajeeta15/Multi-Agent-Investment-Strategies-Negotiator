# eval/ragas_eval.py
from datasets import Dataset
from ragas.metrics import faithfulness, context_precision, context_recall
from ragas import evaluate

def build_ragas_dataset(rationales_with_ctx):
    # rationales_with_ctx: List[dict(answer, contexts[List[str]], question)]
    # we can set question = "Why this allocation on {date}?"
    return Dataset.from_list(rationales_with_ctx)

def ragas_scores(items):
    ds = build_ragas_dataset(items)
    result = evaluate(ds, metrics=[faithfulness, context_precision, context_recall])
    return result.to_pandas()
