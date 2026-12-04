from dataclasses import dataclass

@dataclass
class Chunk:
    text: str
    tokens: int
    headings: tuple[str, ...] = ()
    pages: tuple[int, ...] = ()
    kinds: tuple[str, ...] = ()

    def __str__(self) -> str:
        return self.text

