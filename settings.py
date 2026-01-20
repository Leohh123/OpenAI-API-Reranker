from models.base import RerankerBase
from models.bge_reranker_v2_m3 import BgeRerankerV2M3
from models.debug_reranker import DebugReranker
from models.jina_reranker_v3 import JinaRerankerV3
from models.qwen3_reranker_06b import Qwen3Reranker06b

all_models: dict[str, type[RerankerBase]] = {
    "debug-reranker": DebugReranker,
    "bge-reranker-v2-m3": BgeRerankerV2M3,
    "jina-reranker-v3": JinaRerankerV3,
    "Qwen3-Reranker-0.6B": Qwen3Reranker06b,
}
