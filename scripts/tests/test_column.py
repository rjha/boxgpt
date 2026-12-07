
from scripts.lib.excel.column import DateTimeColumn


def test_date_time_column():
    test_cases = [
        "H1 / 2017-18",
        "Q4 / 2017-18",
        "TOTAL / 2017-18",
        "FEB-18",
        "Q1 / 2017-18",
    ]

    for sample in test_cases:
        matched = DateTimeColumn.is_date_or_period(sample)
        info = DateTimeColumn.extract_period_info(sample)
        print(f"INPUT:   {sample!r}")
        print(f"MATCHED: {matched}")
        print(f"INFO:    {info}")
        print("-" * 60)


def main() -> None:
   test_date_time_column()


if __name__ == "__main__":
    main()

