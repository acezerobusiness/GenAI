"""
Production-oriented Generative AI prototype using:
1) text preprocessing + tokenization
2) configurable n-gram language modeling (bi-gram / tri-gram)
3) Jaccard similarity for retrieval/reranking
4) UltraChat-aware instance weighting during training
5) inference API for user input
6) evaluation via perplexity + similarity metrics

Usage:
    python genai_prototype.py

This file is self-contained and can be imported into a larger research stack.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass
class TrainingExample:
    """Container for one training instance."""

    prompt: str
    response: str
    ultrachat_weight: float = 1.0


class TextPreprocessor:
    """Normalization and tokenization pipeline."""

    _token_pattern = re.compile(r"\b\w+\b|[.!?,;:]")

    def __init__(self, lowercase: bool = True) -> None:
        self.lowercase = lowercase

    def normalize(self, text: str) -> str:
        text = text.strip()
        if self.lowercase:
            text = text.lower()
        text = re.sub(r"\s+", " ", text)
        return text

    def tokenize(self, text: str) -> List[str]:
        normalized = self.normalize(text)
        return self._token_pattern.findall(normalized)

    def detokenize(self, tokens: Sequence[str]) -> str:
        text = " ".join(tokens)
        text = re.sub(r"\s+([.!?,;:])", r"\1", text)
        return text.strip()


class NGramLanguageModel:
    """Weighted n-gram LM with add-k smoothing."""

    def __init__(self, n: int = 3, smoothing_k: float = 1.0) -> None:
        if n not in (2, 3):
            raise ValueError("Only bi-gram (2) and tri-gram (3) are supported.")
        self.n = n
        self.smoothing_k = smoothing_k
        self.context_counts: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self.context_totals: Dict[Tuple[str, ...], float] = defaultdict(float)
        self.vocab: set[str] = set()
        self._trained = False

    @property
    def context_size(self) -> int:
        return self.n - 1

    def _pad_tokens(self, tokens: Sequence[str]) -> List[str]:
        return ["<s>"] * self.context_size + list(tokens) + ["</s>"]

    def train(self, token_sequences: Iterable[Sequence[str]], weights: Iterable[float]) -> None:
        for tokens, weight in zip(token_sequences, weights):
            if weight <= 0:
                continue
            padded = self._pad_tokens(tokens)
            self.vocab.update(tokens)
            self.vocab.add("</s>")

            for i in range(self.context_size, len(padded)):
                context = tuple(padded[i - self.context_size : i])
                next_token = padded[i]
                self.context_counts[context][next_token] += weight
                self.context_totals[context] += weight

        if not self.vocab:
            raise ValueError("No valid tokens were provided for training.")
        self._trained = True

    def next_token_distribution(self, context_tokens: Sequence[str]) -> Dict[str, float]:
        self._check_trained()
        context = tuple(((["<s>"] * self.context_size) + list(context_tokens))[-self.context_size :])
        counts = self.context_counts.get(context, Counter())

        vocab = sorted(self.vocab)
        denom = self.context_totals.get(context, 0.0) + self.smoothing_k * len(vocab)
        if denom == 0:
            uniform = 1.0 / len(vocab)
            return {tok: uniform for tok in vocab}

        return {
            tok: (counts.get(tok, 0.0) + self.smoothing_k) / denom
            for tok in vocab
        }

    def sample_next_token(
        self,
        context_tokens: Sequence[str],
        temperature: float = 1.0,
        top_k: int = 8,
        rng: random.Random | None = None,
    ) -> str:
        self._check_trained()
        if rng is None:
            rng = random.Random()

        distribution = self.next_token_distribution(context_tokens)
        ranked = sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:top_k]

        if temperature <= 0:
            return ranked[0][0]

        adjusted = [(tok, prob ** (1.0 / temperature)) for tok, prob in ranked]
        total = sum(p for _, p in adjusted)
        threshold = rng.random() * total

        cdf = 0.0
        for tok, p in adjusted:
            cdf += p
            if cdf >= threshold:
                return tok
        return adjusted[-1][0]

    def generate(
        self,
        prompt_tokens: Sequence[str],
        max_new_tokens: int = 40,
        temperature: float = 0.8,
        top_k: int = 8,
        rng: random.Random | None = None,
    ) -> List[str]:
        self._check_trained()
        generated = list(prompt_tokens)

        for _ in range(max_new_tokens):
            context = generated[-self.context_size :]
            next_tok = self.sample_next_token(context, temperature=temperature, top_k=top_k, rng=rng)
            if next_tok == "</s>":
                break
            generated.append(next_tok)
        return generated

    def sequence_log_probability(self, tokens: Sequence[str]) -> float:
        self._check_trained()
        padded = self._pad_tokens(tokens)
        log_prob = 0.0

        for i in range(self.context_size, len(padded)):
            context = padded[i - self.context_size : i]
            target = padded[i]
            dist = self.next_token_distribution(context)
            prob = max(dist.get(target, 1e-12), 1e-12)
            log_prob += math.log(prob)
        return log_prob

    def perplexity(self, token_sequences: Iterable[Sequence[str]]) -> float:
        self._check_trained()
        total_log_prob = 0.0
        total_tokens = 0

        for tokens in token_sequences:
            total_log_prob += self.sequence_log_probability(tokens)
            total_tokens += len(tokens) + 1  # include </s>

        if total_tokens == 0:
            return float("inf")
        return math.exp(-total_log_prob / total_tokens)

    def _check_trained(self) -> None:
        if not self._trained:
            raise RuntimeError("Model must be trained before inference/evaluation.")


class JaccardSimilarity:
    """Utility for Jaccard-based similarity and distance calculations."""

    @staticmethod
    def similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
        a, b = set(tokens_a), set(tokens_b)
        if not a and not b:
            return 1.0
        union = a | b
        if not union:
            return 0.0
        return len(a & b) / len(union)

    @staticmethod
    def distance(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float:
        return 1.0 - JaccardSimilarity.similarity(tokens_a, tokens_b)


class UltraChatWeightedGenerator:
    """Hybrid retrieval + n-gram generator with UltraChat-weighted training."""

    def __init__(self, ngram_n: int = 3, ultrachat_boost: float = 1.5) -> None:
        self.preprocessor = TextPreprocessor(lowercase=True)
        self.model = NGramLanguageModel(n=ngram_n, smoothing_k=0.5)
        self.ultrachat_boost = ultrachat_boost
        self.examples: List[TrainingExample] = []
        self.prompt_tokens: List[List[str]] = []
        self.response_tokens: List[List[str]] = []

    def fit(self, dataset: Sequence[Dict[str, object]]) -> None:
        """
        Expected dataset item format:
        {
            "prompt": str,
            "response": str,
            "weight": float (optional),
            "source": "ultrachat" or others (optional)
        }
        """
        examples: List[TrainingExample] = []
        token_sequences: List[List[str]] = []
        weights: List[float] = []

        for row in dataset:
            prompt = str(row["prompt"])
            response = str(row["response"])
            base_weight = float(row.get("weight", 1.0))
            source = str(row.get("source", "")).lower()

            # UltraChat-aware weighting: boost those instances during training.
            ultrachat_factor = self.ultrachat_boost if "ultrachat" in source else 1.0
            final_weight = max(base_weight * ultrachat_factor, 0.0)

            ex = TrainingExample(prompt=prompt, response=response, ultrachat_weight=final_weight)
            examples.append(ex)

            p_tokens = self.preprocessor.tokenize(prompt)
            r_tokens = self.preprocessor.tokenize(response)

            # Concatenate prompt+response for conditional next-token modeling.
            sequence = p_tokens + ["<sep>"] + r_tokens
            token_sequences.append(sequence)
            weights.append(final_weight)

            self.prompt_tokens.append(p_tokens)
            self.response_tokens.append(r_tokens)

        self.examples = examples
        self.model.train(token_sequences, weights)

    def retrieve_similar_responses(self, user_input: str, top_k: int = 5) -> List[Tuple[float, str]]:
        user_tokens = self.preprocessor.tokenize(user_input)
        scored: List[Tuple[float, str]] = []

        for p_tokens, r_tokens in zip(self.prompt_tokens, self.response_tokens):
            # similarity against prompt and response for robust retrieval
            sim_prompt = JaccardSimilarity.similarity(user_tokens, p_tokens)
            sim_response = JaccardSimilarity.similarity(user_tokens, r_tokens)
            score = 0.7 * sim_prompt + 0.3 * sim_response
            scored.append((score, self.preprocessor.detokenize(r_tokens)))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def infer(
        self,
        user_input: str,
        max_new_tokens: int = 36,
        retrieval_k: int = 5,
        temperature: float = 0.8,
    ) -> Dict[str, object]:
        user_tokens = self.preprocessor.tokenize(user_input)
        prompt_prefix = user_tokens + ["<sep>"]

        generated_seq = self.model.generate(
            prompt_tokens=prompt_prefix,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=8,
            rng=random.Random(42),
        )

        if "<sep>" in generated_seq:
            sep_idx = generated_seq.index("<sep>")
            generated_response_tokens = generated_seq[sep_idx + 1 :]
        else:
            generated_response_tokens = generated_seq

        generated_response = self.preprocessor.detokenize(generated_response_tokens)

        retrieved = self.retrieve_similar_responses(user_input, top_k=retrieval_k)
        retrieved_texts = [r for _, r in retrieved]

        # Similarity-based reranking: choose candidate with highest Jaccard vs generated draft.
        candidates = [generated_response] + retrieved_texts
        candidate_tokens = [self.preprocessor.tokenize(c) for c in candidates]
        best_idx, best_score = 0, -1.0
        for i, toks in enumerate(candidate_tokens):
            score = JaccardSimilarity.similarity(generated_response_tokens, toks)
            if score > best_score:
                best_idx, best_score = i, score

        return {
            "input": user_input,
            "generated_draft": generated_response,
            "top_retrieved": retrieved,
            "final_response": candidates[best_idx],
            "final_response_similarity_to_draft": best_score,
        }

    def evaluate(self, eval_dataset: Sequence[Dict[str, object]]) -> Dict[str, float]:
        eval_sequences: List[List[str]] = []
        avg_retrieval_similarity = []

        for row in eval_dataset:
            prompt = str(row["prompt"])
            response = str(row["response"])

            p_tokens = self.preprocessor.tokenize(prompt)
            r_tokens = self.preprocessor.tokenize(response)
            eval_sequences.append(p_tokens + ["<sep>"] + r_tokens)

            retrieved = self.retrieve_similar_responses(prompt, top_k=1)
            if retrieved:
                pred_tokens = self.preprocessor.tokenize(retrieved[0][1])
                avg_retrieval_similarity.append(JaccardSimilarity.similarity(pred_tokens, r_tokens))

        ppl = self.model.perplexity(eval_sequences)
        sim = sum(avg_retrieval_similarity) / max(len(avg_retrieval_similarity), 1)
        return {
            "perplexity": ppl,
            "avg_top1_jaccard_similarity": sim,
        }


def demo() -> None:
    """Small demonstration with mixed sources including UltraChat."""
    train_data = [
        {"prompt": "How do I center a div in CSS?", "response": "Use margin auto and set a width on the div.", "source": "ultrachat", "weight": 1.0},
        {"prompt": "What is gradient descent?", "response": "Gradient descent is an optimization algorithm that updates parameters using derivatives.", "source": "ultrachat", "weight": 1.2},
        {"prompt": "How can I speed up Python code?", "response": "Profile first then optimize hotspots and use vectorized libraries.", "source": "internal", "weight": 1.0},
        {"prompt": "Explain overfitting", "response": "Overfitting happens when a model memorizes training data and fails to generalize.", "source": "ultrachat", "weight": 1.1},
    ]

    eval_data = [
        {"prompt": "How do you optimize Python performance?", "response": "Profile bottlenecks and use optimized libraries."},
        {"prompt": "Define overfitting in machine learning", "response": "Overfitting is poor generalization due to memorizing training data."},
    ]

    generator = UltraChatWeightedGenerator(ngram_n=3, ultrachat_boost=1.7)
    generator.fit(train_data)

    result = generator.infer("How do I optimize model training and avoid overfitting?")
    metrics = generator.evaluate(eval_data)

    print("=== Inference ===")
    for key, value in result.items():
        print(f"{key}: {value}")

    print("\n=== Evaluation ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    demo()
