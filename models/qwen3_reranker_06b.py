from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import RerankerBase


class Qwen3Reranker06b(RerankerBase):
    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-Reranker-0.6B", padding_side="left"
        )
        self.model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B").cuda().eval()  # type: ignore
        # We recommend enabling flash_attention_2 for better acceleration and memory saving.
        # model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-Reranker-0.6B", torch_dtype=torch.float16, attn_implementation="flash_attention_2").cuda().eval()
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.max_length = 8192

        prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.prefix_tokens = self.tokenizer.encode(prefix, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(suffix, add_special_tokens=False)

        self.task = (
            "Given a web search query, retrieve relevant passages that answer the query"
        )

    def _format_instruction(self, query: str, doc: str) -> str:
        output = f"<Instruct>: {self.task}\n<Query>: {query}\n<Document>: {doc}"
        return output

    def _process_inputs(self, pairs: list[str]) -> dict[str, Any]:
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length
            - len(self.prefix_tokens)
            - len(self.suffix_tokens),
        )
        for i, ele in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = self.prefix_tokens + ele + self.suffix_tokens
        inputs = self.tokenizer.pad(
            inputs, padding=True, return_tensors="pt", max_length=self.max_length
        )
        for key in inputs:
            inputs[key] = inputs[key].to(self.model.device)
        return inputs

    @torch.no_grad()
    def _compute_logits(self, inputs: dict[str, Any], **kwargs) -> list[float]:
        batch_scores = self.model(**inputs).logits[:, -1, :]
        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]
        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
        scores = batch_scores[:, 1].exp().tolist()
        return scores

    def get_sorted_indexed_scores(
        self, query: str, documents: list[str]
    ) -> list[tuple[int, float]]:
        pairs = [self._format_instruction(query, doc) for doc in documents]

        # Tokenize the input texts
        inputs = self._process_inputs(pairs)
        scores = self._compute_logits(inputs)

        # Create index-score pairs
        indexed_scores = list(enumerate(scores))

        # Sort in descending order by score
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores
