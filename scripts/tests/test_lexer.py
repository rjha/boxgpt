
from scripts.lib.excel.keys import KeyLexer


def test_lexer() -> None:
    lexer = KeyLexer(drop_fillers=False)
    sample_keys = [
        "CRUSHER : / TOTAL PROD.",
        "CRUSHER : / AVG PROD/DAY",
        "CRUSHER : / PROD PER HOUR",
        "CRUSHER : / NO OF WORKING DAYS",
        "RAW MILL : / AVG HOURS/DAY",
        "VERTICAL ROLLER MILL / TOTAL PROD.",
        "VERTICAL ROLLER MILL / AVG PROD/DAY",
        "COAL MILL-1 / PROD PER HOUR",
        "COAL MILL-2 / AVG HOURS/DAY",
        "COAL MILL-2 / Kiln :(I)",
        "Kiln :(II) / TOTAL PROD.",
        "ROLLER PRESS / AVG PROD/DAY",
        "ROLLER PRESS / TOTAL HOURS",
        "ROLLER PRESS / CEMENT MILL:",
        "ROLLER PRESS / PROD PER HOUR CEMENT MILL / AVG PROD PER HOUR",
        "ROLLER PRESS / PROD PER HOUR CEMENT MILL / NO OF WORKING DAYS",
        "NEW CEMENT VRM (Fine) / TOTAL PROD.",
        "NEW CEMENT VRM (Coarse) / AVG PROD PER HOUR",
        "POWER CONSUMPTION (PER TON OF CLINKER) / RAW MILL",
        "POWER CONSUMPTION (PER TON OF CLINKER) / COAL MILL - UNIT - I",
    ]

    for key in sample_keys:
        parsed = lexer.parse(key)
        print(f"RAW:       {parsed.raw_key}")
        print(f"COMPOSITE: {parsed.composite_key}")
        print(f"TOKENS:    {parsed.tokens}")
        print("-" * 60)


def main() -> None:
   test_lexer()


if __name__ == "__main__":
    main()
