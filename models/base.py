from abc import ABC, abstractmethod


class RerankerBase(ABC):
    @abstractmethod
    def __init__(self) -> None:
        pass

    @abstractmethod
    def get_sorted_indexed_scores(
        self, query: str, documents: list[str]
    ) -> list[tuple[int, float]]:
        pass
