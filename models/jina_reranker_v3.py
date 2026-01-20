from transformers import AutoModel

from .base import RerankerBase


class JinaRerankerV3(RerankerBase):
    def __init__(self) -> None:
        self.model = AutoModel.from_pretrained(
            "jinaai/jina-reranker-v3",
            dtype="auto",
            trust_remote_code=True,
        ).cuda()
        self.model.eval()

    def get_sorted_indexed_scores(
        self, query: str, documents: list[str]
    ) -> list[tuple[int, float]]:
        # Compute relevance scores
        rerank_results = self.model.rerank(query, documents)

        # Create index-score pairs
        indexed_scores = []
        for result in rerank_results:
            indexed_scores.append((int(result["index"]), result["relevance_score"]))

        # Sort in descending order by score
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores
