"""Classical lexical retrieval over pages or fragments."""

import math
import re
from collections import Counter

from nir_project.retrieval.corpus import Fragment, Page


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+", text.casefold().replace("ё", "е"))


class BM25[T: Page | Fragment]:
    def __init__(
        self,
        pages: list[T],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not pages:
            raise ValueError("empty corpus")

        self.pages = pages
        self.k1, self.b = k1, b

        self.counts = [Counter(tokens(page.text)) for page in pages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)

        df: Counter[str] = Counter()

        for c in self.counts:
            df.update(c.keys())

        self.idf = {
            t: math.log(1 + (len(pages) - n + 0.5) / (n + 0.5))
            for t, n in df.items()
        }

    def search(self, query: str, k: int = 5) -> list[tuple[T, float]]:
        if k <= 0:
            raise ValueError("k must be positive")

        result = []

        for page, counts, size in zip(
            self.pages, self.counts, self.lengths, strict=True
        ):
            score = 0.0

            for token in set(tokens(query)):
                tf = counts[token]

                if tf:
                    denominator = tf + self.k1 * (
                        1 - self.b + self.b * size / max(self.average, 1.0)
                    )

                    score += (
                        self.idf[token]
                        * tf
                        * (self.k1 + 1)
                        / denominator
                    )

            if score > 0:
                result.append((page, score))

        return sorted(
            result, key=lambda item: (-item[1], item[0].id)
        )[:k]


