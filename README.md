# Generative AI Prototype (Tokenization + N-Gram + Jaccard + UltraChat Weights)

This repository contains a production-oriented research prototype in `genai_prototype.py`.

## What is implemented

1. **Preprocessing pipeline**: normalization + tokenization + detokenization.
2. **Configurable n-gram modeling**: supports **bi-gram (`n=2`)** and **tri-gram (`n=3`)**.
3. **Jaccard similarity & distance**: used for retrieval and reranking.
4. **UltraChat-weighted training**: samples tagged with source `"ultrachat"` are boosted by `ultrachat_boost`.
5. **Inference API**: hybrid generation (n-gram draft + similarity-based candidate selection).
6. **Evaluation metrics**:
   - perplexity (LM quality)
   - average top-1 Jaccard similarity on retrieval
7. **Clear modular structure**: all components separated into classes/functions.

## Quick start

```bash
python genai_prototype.py
```

This runs the built-in demo training/evaluation pipeline.

## Programmatic usage

```python
from genai_prototype import UltraChatWeightedGenerator

train_data = [
    {"prompt": "How do I center a div?", "response": "Use margin auto with width.", "source": "ultrachat", "weight": 1.0},
    {"prompt": "What is overfitting?", "response": "It is poor generalization from memorizing data.", "source": "internal", "weight": 1.0},
]

eval_data = [
    {"prompt": "Define overfitting", "response": "Overfitting means weak generalization due to memorization."}
]

model = UltraChatWeightedGenerator(ngram_n=3, ultrachat_boost=1.5)
model.fit(train_data)

result = model.infer("How do I avoid overfitting?")
metrics = model.evaluate(eval_data)

print(result["final_response"])
print(metrics)
```

## Notes for deployment experiments

- For larger corpora, store tokenized data and n-gram counts in persistent storage.
- Replace in-memory lists with streaming dataset readers.
- Add guardrails and policy filters in the inference layer before serving user responses.
