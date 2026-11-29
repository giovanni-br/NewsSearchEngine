"""FlashRank cross-encoder reranker (ONNX, CPU). Default model ms-marco-MiniLM-L-12-v2.

Each candidate is scored on "title. body" with the body cut to ``max_chars`` before
tokenization (the model truncates at ``max_length`` tokens anyway; cutting first
avoids tokenizing long articles). Ties keep the retriever order.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import onnxruntime as ort
from flashrank import Ranker, RerankRequest

from newssearch.index.docstore import Doc
from newssearch.retrieve.base import Hit

DEFAULT_MODEL = "ms-marco-MiniLM-L-12-v2"


def passage_text(doc: Doc, max_chars: int) -> str:
    return f"{doc.title}. {doc.text[:max_chars]}"


class FlashRankReranker:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        cache_dir: Path = Path("models"),
        max_length: int = 256,
        max_chars: int = 1000,
        intra_op_threads: int = 0,
    ) -> None:
        self.name = f"flashrank:{model_name}"
        self.max_chars = max_chars
        self.max_length = max_length
        self._ranker = Ranker(
            model_name=model_name,
            cache_dir=str(cache_dir),
            max_length=max_length,
            log_level="WARNING",
        )
        if intra_op_threads > 0 and hasattr(self._ranker, "session"):
            # FlashRank's session uses one thread per core by default; with N concurrent
            # reranks that oversubscribes the CPU (ADR-019), so cap threads per session.
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_op_threads
            (model_file,) = Path(self._ranker.model_dir).glob("*.onnx")
            self._ranker.session = ort.InferenceSession(str(model_file), opts)

    def rerank(self, query: str, hits: Sequence[Hit], docs: Sequence[Doc]) -> list[Hit]:
        if not hits:
            return []
        passages = [{"id": i, "text": passage_text(d, self.max_chars)} for i, d in enumerate(docs)]
        scored = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        order = sorted(scored, key=lambda r: (-float(r["score"]), int(r["id"])))
        return [Hit(hits[int(r["id"])].doc_id, float(r["score"])) for r in order]
