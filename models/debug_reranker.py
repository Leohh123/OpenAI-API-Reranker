import random

from .base import RerankerBase


class DebugReranker(RerankerBase):
    def __init__(self) -> None:
        pass

    def get_sorted_indexed_scores(
        self, query: str, documents: list[str]
    ) -> list[tuple[int, float]]:
        random.seed(42)

        indexed_scores = [(i, random.random()) for i in range(len(documents))]
        # [(0, 0.6394267984578837), (1, 0.025010755222666936), (2, 0.27502931836911926),
        #  (3, 0.22321073814882275), (4, 0.7364712141640124), (5, 0.6766994874229113),
        #  (6, 0.8921795677048454), (7, 0.08693883262941615), (8, 0.4219218196852704),
        #  (9, 0.029797219438070344), ...]

        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        return indexed_scores
