from pydantic import BaseModel


class RerankRequest(BaseModel):
    model: str
    query: str
    top_n: int | None = None
    documents: list[str]
    return_documents: bool | None = True


class Document(BaseModel):
    text: str


class Usage(BaseModel):
    total_tokens: int


class ResultItem(BaseModel):
    index: int
    relevance_score: float
    document: Document | None = None


class RerankResponse(BaseModel):
    model: str
    object: str = "list"
    usage: Usage
    results: list[ResultItem]
