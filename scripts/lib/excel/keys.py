from __future__ import annotations
import re
import hashlib
from datetime import date, datetime
from typing import Any
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class ParsedKey:
    raw_key: str
    segments: list[str] = field(default_factory=list)
    composite_key: str = ""
    tokens: list[str] = field(default_factory=list)


class KeyLexer:
    ROMAN_TO_HINDU: dict[str, str] = {
        "I": "1",
        "II": "2",
        "III": "3",
        "IV": "4", 
        "V": "5"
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

        if upper in cls.ROMAN_TO_HINDU:
            return cls.ROMAN_TO_HINDU[upper]

        cleaned = re.sub(r"[^A-Z0-9]+", "", upper)
        if not cleaned:
            return ""

        if cleaned in cls.ROMAN_TO_HINDU:
            return cls.ROMAN_TO_HINDU[cleaned]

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


def resolve_source(file_name: str) -> str | None:
    if file_name.startswith("quality"):
        return "QUALITY"
    if "stoppage" in file_name:
        return "LOG"
    if file_name.startswith("plant_performance"):
        return "PERFORMANCE"
    return None

def resolve_kv_file_name(kv_file: Path) -> str:
    name = kv_file.name
    source_name = name[: -len(".kv.json")] if name.endswith(".kv.json") else kv_file.stem
    return source_name

def to_norm_field(raw_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_name.strip().upper())
    return re.sub(r"_+", "_", cleaned).strip("_")


def compute_norm_hash(norm_field: str) -> str:
    return hashlib.sha256(norm_field.encode("utf-8")).hexdigest()


def guess_value_type(value: Any) -> str:
    if value is None or value == "":
        return "str"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, (datetime, date)):
        return "datetime"
    if isinstance(value, (dict, list)):
        return "json"

    if isinstance(value, str):
        s = value.strip()
        if not s:
            return "str"
        try:
            int(s)
            return "int"
        except ValueError:
            pass
        try:
            float(s)
            return "float"
        except ValueError:
            pass
        try:
            datetime.fromisoformat(s)
            return "datetime"
        except ValueError:
            pass

    return "str"

def split_tokens(raw_name: str) -> list[str]:
    if "/" not in raw_name:
        cleaned = raw_name.strip()
        return [cleaned] if cleaned else []
    return [part.strip() for part in raw_name.split("/") if part.strip()]
