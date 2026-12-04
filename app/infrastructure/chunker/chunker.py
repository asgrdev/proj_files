"""Structure-aware chunker for plain text, Markdown and Docling output.

Accepts: str (plain/Markdown, e.g. DoclingDocument.export_to_markdown())
         or a DoclingDocument (duck-typed via iterate_items()).

Every text piece is token-counted exactly once (batched); chunk assembly
works on stored counts only.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable, Sequence
from .chunk import Chunk

logger = logging.getLogger(__name__)
try:
    import tiktoken
except Exception:  # ImportError or broken native lib
    tiktoken = None

__all__ = ["AdvancedChunker", "Chunk"]

_SENT_SPLIT = re.compile(r"(?<=[.!?؟؛…])\s+(?=\S)")
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_SKIP = re.compile(r"^\s*<!--\s*image\s*-->\s*$", re.I)
_LETTERS = str.maketrans({"ي": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه"})
_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_JUNK = str.maketrans({"\ufeff": None, "\u200b": None})


@dataclass
class _Block:
    kind: str  # paragraph | list | table | code
    text: str
    headings: tuple[str, ...]
    page: int | None = None


@dataclass
class _Unit:
    text: str
    tokens: int
    kind: str
    headings: tuple[str, ...]
    sep: str  # separator placed before this unit when it is not first in a chunk
    page: int | None
    prefix: str  # table header, re-emitted when a chunk starts mid-table
    prefix_tokens: int
    first_in_block: bool

    @property
    def start_cost(self) -> int:
        """Extra tokens if this unit opens a chunk."""
        return self.prefix_tokens + 1 if (self.prefix and not self.first_in_block) else 0


class AdvancedChunker:
    def __init__(
        self,
        model_name: str = "gpt-4o",
        max_tokens: int = 400,
        overlap_sentences: int = 1,
        overlap_tokens: int | None = None,
        min_chunk_tokens: int = 50,
        chunk_delimiter: str = "\n\n",
        include_headings: bool = True,
        normalize_persian: bool = True,
        normalize_digits: bool = True,
        token_counter: Callable[[str], int] | None = None,
        batch_token_counter: Callable[[Sequence[str]], list[int]] | None = None,
    ):
        """
        token_counter / batch_token_counter: plug in the tokenizer of your
        *embedding model* (e.g. bge-m3) instead of tiktoken for exact limits.
        normalize_digits: map Persian/Arabic-Indic digits to ASCII.
        """
        if max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        self.max_tokens = max_tokens
        self.overlap_sentences = max(0, overlap_sentences)
        # if set, overlap is measured in tokens (whole sentences, <= this budget)
        self.overlap_tokens = None if overlap_tokens is None else max(0, overlap_tokens)
        self.min_chunk_tokens = min_chunk_tokens
        self.chunk_delimiter = chunk_delimiter  # used by chunk_joined()
        self.include_headings = include_headings
        self.normalize_persian = normalize_persian
        self.normalize_digits = normalize_digits
        self._hcache: dict[tuple[str, ...], tuple[str, int]] = {}
        self._enc = None

        if batch_token_counter is not None:
            self._count_many = lambda xs: list(batch_token_counter(xs))
        elif token_counter is not None:
            self._count_many = lambda xs: [token_counter(x) for x in xs]
        else:
            self._enc = self._load_encoding(model_name)
            if self._enc is not None:
                enc = self._enc
                # encode_ordinary*: ignores special-token strings (no ValueError)
                self._count_many = lambda xs: [len(t) for t in enc.encode_ordinary_batch(list(xs))] if xs else []
            else:  # rough fallback: ~words*1.5, never below chars/4
                logger.warning(
                    "AdvancedChunker could not initialize tiktoken encoding for %r; "
                    "using approximate token counts. Exact max-token limits are "
                    "not guaranteed until the tokenizer is available.",
                    model_name,
                )
                self._count_many = lambda xs: [max(1, int(len(x.split()) * 1.5), len(x) // 4) for x in xs]

    @staticmethod
    def _load_encoding(model_name: str):
        if tiktoken is None:
            return None
        try:
            try:
                return tiktoken.encoding_for_model(model_name)
            except KeyError:
                return tiktoken.get_encoding("o200k_base")
        except Exception:  # offline / vocab not downloadable
            return None

    def _count(self, text: str) -> int:
        return self._count_many([text])[0]

    # ───────────────────────── public API ─────────────────────────

    def chunk(self, source: Any) -> list[Chunk]:
        blocks = (
            self._blocks_from_docling(source)
            if hasattr(source, "iterate_items")
            else self._blocks_from_markdown(self._prep(str(source or "")))
        )
        return self._pack(self._units(blocks))

    def chunk_text(self, text: Any) -> list[str]:
        """Backward-compatible: returns plain strings."""
        return [c.text for c in self.chunk(text)]

    def chunk_joined(self, text: Any) -> str:
        return self.chunk_delimiter.join(self.chunk_text(text))

    # ───────────────────────── parsing ─────────────────────────

    def _prep(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n")).translate(_JUNK)
        text = text.replace("\u200c\u200c", "\u200c")
        if self.normalize_persian:
            text = text.translate(_LETTERS)
        if self.normalize_digits:
            text = text.translate(_DIGITS)
        return text

    def _blocks_from_markdown(self, text: str) -> list[_Block]:
        blocks: list[_Block] = []
        path: list[tuple[int, str]] = []
        buf: list[str] = []
        mode = "paragraph"
        fence = ""

        def flush():
            nonlocal buf, mode
            if any(l.strip() for l in buf):
                blocks.append(_Block(mode, "\n".join(buf).strip("\n"), tuple(t for _, t in path)))
            buf, mode = [], "paragraph"

        for line in text.split("\n"):
            if mode == "code":
                buf.append(line)
                if line.strip().startswith(fence):
                    flush()
                continue
            if _SKIP.match(line):
                flush()
                continue
            fm = _FENCE.match(line)
            if fm:
                flush()
                fence, mode = fm.group(1), "code"
                buf.append(line)
                continue
            m = _HEADING.match(line)
            if m:
                flush()
                level = len(m.group(1))
                while path and path[-1][0] >= level:
                    path.pop()
                path.append((level, m.group(2)))
                continue
            if not line.strip():
                flush()
                continue
            kind = "table" if _TABLE_ROW.match(line) else "list" if _LIST_ITEM.match(line) else "paragraph"
            if kind != mode and not (kind == "paragraph" and mode == "list"):
                flush()  # list continuation lines stay in the list
                mode = kind
            buf.append(line)
        flush()
        return blocks

    def _blocks_from_docling(self, doc: Any) -> list[_Block]:
        """Walk a DoclingDocument in reading order (duck-typed)."""
        blocks: list[_Block] = []
        path: list[tuple[int, str]] = []
        for item, level in doc.iterate_items():
            lab = getattr(item, "label", "")
            label = str(getattr(lab, "value", lab)).lower()
            prov = getattr(item, "prov", None) or []
            page = getattr(prov[0], "page_no", None) if prov else None
            if label in ("picture", "chart", "page_header", "page_footer"):
                continue
            if label == "table" and hasattr(item, "export_to_markdown"):
                try:
                    md = item.export_to_markdown(doc=doc)
                except TypeError:
                    md = item.export_to_markdown()
                kind = "table"
            else:
                md = getattr(item, "text", "") or ""
                kind = "code" if label == "code" else "list" if label == "list_item" else "paragraph"
            md = self._prep(md).strip()
            if not md:
                continue
            if label in ("section_header", "title"):
                lv = 0 if label == "title" else (getattr(item, "level", level) or 1)
                while path and path[-1][0] >= lv:
                    path.pop()
                path.append((lv, md))
                continue
            blocks.append(_Block(kind, md, tuple(t for _, t in path), page))
        return blocks

    # ───────────────────────── splitting ─────────────────────────

    def _heading(self, h: tuple[str, ...]) -> tuple[str, int]:
        """(heading text, token cost incl. blank line); capped to max_tokens//4."""
        if not (self.include_headings and h):
            return "", 0
        r = self._hcache.get(h)
        if r is None:
            cap = max(4, self.max_tokens // 4)
            parts = list(h)
            while True:
                text = " > ".join(parts)
                n = self._count(text) + 2
                if n <= cap or len(parts) == 1:
                    break
                parts = parts[1:]  # drop the outermost level first
            if n > cap:
                text = self._split_tokens(text, cap - 2)[0]
                n = self._count(text) + 2
            r = self._hcache[h] = (text, n)
        return r

    def _split_tokens(self, text: str, limit: int) -> list[str]:
        limit = max(1, limit)
        if self._enc is not None:
            ids = self._enc.encode_ordinary(text)
            return [self._enc.decode(ids[i:i + limit]) for i in range(0, len(ids), limit)]
        words = text.split()
        counts = self._count_many(words)  # linear: one batched pass
        out, cur, acc = [], [], 0
        for w, c in zip(words, counts):
            if cur and acc + c + 1 > limit:
                out.append(" ".join(cur))
                cur, acc = [], 0
            cur.append(w)
            acc += c + 1
        if cur:
            out.append(" ".join(cur))
        return out or [text]

    def _units(self, blocks: list[_Block]) -> list[_Unit]:
        # pass 1: collect pieces (no counting yet)
        raw: list[tuple[_Block, str, str, bool, str]] = []  # block, piece, sep, first, prefix
        for b in blocks:
            prefix = ""
            if b.kind == "table":
                lines = [l.rstrip() for l in b.text.split("\n") if l.strip()]
                if len(lines) > 2:
                    prefix = "\n".join(lines[:2])
                    pieces = [(prefix, "\n")] + [(l, "\n") for l in lines[2:]]
                else:
                    pieces = [("\n".join(lines), "\n")]
            elif b.kind in ("list", "code"):
                pieces = [(l.rstrip(), "\n") for l in b.text.split("\n") if l.strip()]
            else:
                pieces = [(s.strip(), " ") for s in _SENT_SPLIT.split(b.text.replace("\n", " ")) if s.strip()]
            first = True
            for piece, sep in pieces:
                raw.append((b, piece, "\n\n" if first else sep, first, prefix))
                first = False

        # pass 2: ONE batched count for all pieces + distinct prefixes
        prefixes = sorted({r[4] for r in raw if r[4]})
        counts = self._count_many([r[1] for r in raw] + prefixes)
        pcount = dict(zip(prefixes, counts[len(raw):]))

        units: list[_Unit] = []
        for (b, piece, sep, first, prefix), n in zip(raw, counts):
            ptok = pcount.get(prefix, 0)
            is_header = bool(prefix) and first
            room = self.max_tokens - 8 - self._heading(b.headings)[1] - (0 if is_header else ptok)
            room = max(4, room)

            def mk(text, tok, s, f):
                return _Unit(text, tok, b.kind, b.headings, s, b.page, prefix, ptok, f)

            if n <= room:
                units.append(mk(piece, n, sep, first))
            else:
                parts = self._split_tokens(piece, room)
                for i, (p, pn) in enumerate(zip(parts, self._count_many(parts))):
                    units.append(mk(p, pn, sep if i == 0 else " ", first and i == 0))
        return units

    # ───────────────────────── packing ─────────────────────────

    @staticmethod
    def _body(us: list[_Unit], lead_prefix: bool = True) -> str:
        out: list[str] = []
        for i, u in enumerate(us):
            if i:
                out.append(u.sep)
            elif lead_prefix and u.prefix and not u.first_in_block:
                out.append(u.prefix + "\n")
            out.append(u.text)
        return "".join(out)

    def _render(self, us: list[_Unit]) -> str:
        text = self._body(us)
        head, _ = self._heading(us[0].headings)
        return head + "\n\n" + text if head else text

    def _make(self, us: list[_Unit], new_from: int, text: str, tok: int) -> Chunk:
        new = us[new_from:]
        return Chunk(
            text=text,
            tokens=tok,
            headings=us[0].headings,
            pages=tuple(sorted({u.page for u in new if u.page is not None})),
            kinds=tuple(dict.fromkeys(u.kind for u in new)),
        )

    def _pack(self, units: list[_Unit]) -> list[Chunk]:
        """Three phases per chunk:
        1. greedy fill using cheap estimates (sum of unit token counts);
        2. exact count of the rendered chunk; pop units while it exceeds max_tokens;
        3. exact top-up: add following units while the exact count still fits.
        So every chunk is <= max_tokens by exact count and is packed close to it.
        """
        mx, n = self.max_tokens, len(units)
        records: list[tuple[Chunk, list[_Unit], int]] = []
        seed: list[_Unit] = []
        i = 0
        while i < n:
            cur = list(seed)
            new_from = len(cur)
            first = units[i]
            budget = mx - self._heading(first.headings)[1]
            est = sum(u.tokens for u in cur) + first.start_cost
            j = i
            # phase 1
            while j < n:
                u = units[j]
                has_new = len(cur) > new_from
                if has_new:
                    if est + u.tokens > budget:
                        break
                    if cur[0].headings != u.headings and est >= self.min_chunk_tokens:
                        break
                cur.append(u)
                est += u.tokens
                j += 1
            # phase 2
            text = self._render(cur)
            tok = self._count(text)
            while tok > mx and len(cur) - new_from > 1:
                cur.pop()
                j -= 1
                text = self._render(cur)
                tok = self._count(text)
            # phase 3
            while j < n and units[j].headings == cur[0].headings and tok + units[j].tokens <= mx:
                t2 = self._render(cur + [units[j]])
                k2 = self._count(t2)
                if k2 > mx:
                    break
                cur.append(units[j])
                text, tok = t2, k2
                j += 1
            records.append((self._make(cur, new_from, text, tok), cur, new_from))
            # overlap seed for next chunk (only when continuing the same section)
            seed = []
            want = self.overlap_tokens != 0 if self.overlap_tokens is not None else self.overlap_sentences > 0
            if j < n and want and units[j].headings == cur[0].headings:
                if self.overlap_tokens is not None:
                    acc = 0
                    for x in reversed(cur):
                        if x.kind != "paragraph" or acc + x.tokens > self.overlap_tokens:
                            break
                        seed.insert(0, x)
                        acc += x.tokens
                else:
                    seed = [x for x in cur[-self.overlap_sentences:] if x.kind == "paragraph"]
                nb = mx - self._heading(units[j].headings)[1]
                while seed and sum(x.tokens for x in seed) + units[j].tokens > nb:
                    seed.pop(0)
            i = j

        # merge a small final fragment into the previous chunk (same headings, exact fit)
        if len(records) >= 2:
            last, lus, lnew = records[-1]
            prev, pus, pnew = records[-2]
            tail = lus[lnew:]
            if (sum(u.tokens for u in tail) < self.min_chunk_tokens
                    and prev.headings == last.headings):
                text = prev.text + tail[0].sep + self._body(tail, lead_prefix=False)
                tok = self._count(text)
                if tok <= mx:
                    prev.text, prev.tokens = text, tok
                    prev.pages = tuple(sorted(set(prev.pages) | set(last.pages)))
                    prev.kinds = tuple(dict.fromkeys(prev.kinds + last.kinds))
                    records.pop()
        return [r[0] for r in records]


# ───────────────────────── cached factory ─────────────────────────
from functools import lru_cache


@lru_cache(maxsize=32)
def get_chunker(
    chunk_size: int = 400,
    overlap: int = 50,
    model_name: str = "gpt-4o",
    normalize_digits: bool = True,
) -> AdvancedChunker:
    """One shared chunker per parameter set (the tokenizer loads only once).

    chunk_size: max tokens per chunk. overlap: tokens (whole sentences) repeated
    at the start of the next chunk; clamped to chunk_size // 2.
    """
    size = max(16, int(chunk_size))
    return AdvancedChunker(
        model_name=model_name,
        max_tokens=size,
        overlap_tokens=min(max(0, int(overlap)), size // 2),
        min_chunk_tokens=min(50, size // 4),
        normalize_digits=normalize_digits,
    )
