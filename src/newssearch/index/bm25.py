"""BM25 index over the corpus parquet (ADR-003), built with bm25s.

Title weighting is done by repeating the title ``title_boost`` times in the indexed
text, since bm25s has no field weights. Query and corpus share one tokenizer
(English stopwords + Snowball stemmer).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import bm25s
import numpy as np
import numpy.typing as npt
import Stemmer

_EPOCH = date(1970, 1, 1)


@dataclass(frozen=True, slots=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    title_boost: int = 2
    stem: bool = True


def doc_text(title: str, body: str, title_boost: int) -> str:
    return " ".join([title] * title_boost + [body])


def to_day(d: date) -> int:
    return (d - _EPOCH).days


class CorpusMismatchError(RuntimeError):
    """The index was built from a different corpus file than the one being served."""


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


class BM25Index:
    def __init__(
        self,
        model: bm25s.BM25,
        doc_ids: list[str],
        publish_days: npt.NDArray[np.int32],
        cfg: BM25Config,
        corpus_sha256: str | None = None,
    ) -> None:
        self.corpus_sha256 = corpus_sha256
        self.model = model
        self.doc_ids = doc_ids
        self.publish_days = publish_days
        self.cfg = cfg
        self._stemmer = Stemmer.Stemmer("english") if cfg.stem else None
        self.vocab: dict[str, int] = model.vocab_dict

    def __len__(self) -> int:
        return len(self.doc_ids)

    @classmethod
    def build(
        cls,
        doc_ids: Sequence[str],
        titles: Sequence[str],
        bodies: Sequence[str],
        publish_dates: Sequence[date],
        cfg: BM25Config | None = None,
        corpus_sha256: str | None = None,
    ) -> BM25Index:
        cfg = cfg or BM25Config()
        texts = [doc_text(t, b, cfg.title_boost) for t, b in zip(titles, bodies, strict=True)]
        model = bm25s.BM25(k1=cfg.k1, b=cfg.b)
        stemmer = Stemmer.Stemmer("english") if cfg.stem else None
        tokens = bm25s.tokenize(
            texts, stopwords="english", stemmer=stemmer, show_progress=len(texts) > 10_000
        )
        model.index(tokens, show_progress=len(texts) > 10_000)
        days = np.array([to_day(d) for d in publish_dates], dtype=np.int32)
        return cls(model, list(doc_ids), days, cfg, corpus_sha256)

    def query_tokens(self, query: str) -> list[str]:
        """Tokenize like the corpus; drop tokens the index has never seen."""
        tok = bm25s.tokenize(
            [query],
            stopwords="english",
            stemmer=self._stemmer,
            return_ids=False,
            show_progress=False,
        )
        return [t for t in tok[0] if t in self.vocab]

    def scores(self, query: str) -> npt.NDArray[np.float32]:
        toks = self.query_tokens(query)
        if not toks:
            return np.zeros(len(self), dtype=np.float32)
        return np.asarray(self.model.get_scores(toks), dtype=np.float32)

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "bm25"))
        np.save(path / "publish_days.npy", self.publish_days)
        (path / "doc_ids.json").write_text(json.dumps(self.doc_ids))
        (path / "config.json").write_text(json.dumps(asdict(self.cfg)))
        (path / "meta.json").write_text(json.dumps({"corpus_sha256": self.corpus_sha256}))

    @classmethod
    def load(
        cls, path: Path, expected_corpus_sha256: str | None = None, mmap: bool = False
    ) -> BM25Index:
        """Load an index. If ``expected_corpus_sha256`` is given, refuse an index built
        from a different corpus (row positions would map to the wrong articles)."""
        meta = json.loads((path / "meta.json").read_text())
        stored = meta.get("corpus_sha256")
        if expected_corpus_sha256 is not None and stored != expected_corpus_sha256:
            raise CorpusMismatchError(
                f"index {path} was built from corpus {stored}, "
                f"but the corpus being served is {expected_corpus_sha256}"
            )
        model = bm25s.BM25.load(str(path / "bm25"), mmap=mmap)
        days = np.load(path / "publish_days.npy")
        doc_ids = json.loads((path / "doc_ids.json").read_text())
        cfg = BM25Config(**json.loads((path / "config.json").read_text()))
        return cls(model, doc_ids, days, cfg, stored)
