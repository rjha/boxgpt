from __future__ import annotations
import re
from dataclasses import dataclass, field


@dataclass
class ParsedKey:
    raw_key: str
    segments: list[str] = field(default_factory=list)
    composite_key: str = ""
    tokens: list[str] = field(default_factory=list)


class KeyLexer:
    ROMAN_TO_ARABIC: dict[str, str] = {
        "I": "1",
        "II": "2",
    }

    FILLER_WORDS: set[str] = {
        "OF",
        "THE",
        "AND",
        "IN",
        "FOR",
        "AT",
        "TO",
    }

    def __init__(self, drop_fillers: bool = False) -> None:
        self.drop_fillers = drop_fillers

    @classmethod
    def strip_parentheses(cls, text: str) -> str:
        return text.replace("(", " ").replace(")", " ")

    @classmethod
    def normalize_token(cls, raw_token: str) -> str:
        upper = raw_token.strip().upper()
        if not upper:
            return ""

        if upper in cls.ROMAN_TO_ARABIC:
            return cls.ROMAN_TO_ARABIC[upper]

        cleaned = re.sub(r"[^A-Z0-9]+", "", upper)
        if not cleaned:
            return ""

        if cleaned in cls.ROMAN_TO_ARABIC:
            return cls.ROMAN_TO_ARABIC[cleaned]

        return cleaned

    def tokenize_segment(self, segment: str) -> list[str]:
        without_parens = self.strip_parentheses(segment)
        without_colons = without_parens.replace(":", " ")
        parts = re.split(r"[^A-Za-z0-9]+", without_colons)

        tokens: list[str] = []
        for part in parts:
            tok = self.normalize_token(part)
            if not tok:
                continue
            if self.drop_fillers and tok in self.FILLER_WORDS:
                continue
            if tok not in tokens:
                tokens.append(tok)

        return tokens

    def parse(self, raw_key: str) -> ParsedKey:
        if not isinstance(raw_key, str) or not raw_key.strip():
            return ParsedKey(raw_key=raw_key or "", segments=[], composite_key="", tokens=[])

        raw_segments = raw_key.split("/")
        normalized_segments: list[str] = []
        all_tokens: list[str] = []

        for seg in raw_segments:
            seg_tokens = self.tokenize_segment(seg)
            if not seg_tokens:
                continue

            normalized_segments.append("_".join(seg_tokens))

            for tok in seg_tokens:
                if tok not in all_tokens:
                    all_tokens.append(tok)

        return ParsedKey(
            raw_key=raw_key,
            segments=normalized_segments,
            composite_key=":".join(normalized_segments),
            tokens=all_tokens,
        )

