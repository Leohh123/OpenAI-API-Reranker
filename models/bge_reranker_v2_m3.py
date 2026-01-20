from FlagEmbedding import FlagReranker

from .base import RerankerBase


class BgeRerankerV2M3(RerankerBase):
    def __init__(self) -> None:
        self.reranker = FlagReranker(
            "BAAI/bge-reranker-v2-m3", use_fp16=True, devices="cuda"
        )

    def get_sorted_indexed_scores(
        self, query: str, documents: list[str]
    ) -> list[tuple[int, float]]:
        pairs = [(query, doc) for doc in documents]
        scores: list[float] = self.reranker.compute_score(pairs, normalize=True)  # type: ignore

        # Create index-score pairs
        indexed_scores = list(enumerate(scores))

        # Sort in descending order by score
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores
