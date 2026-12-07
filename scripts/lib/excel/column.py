from __future__ import annotations
import calendar
import re
from datetime import date, datetime, time, timedelta
from typing import Any


class DateTimeColumn:
    MONTHS = {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }
    Q_BOUNDS = {
        1: (4, 6),
        2: (7, 9),
        3: (10, 12),
        4: (1, 3),
    }
    H_BOUNDS = {
        1: (4, 9),
        2: (10, 3),
    }

    RE_TOTAL_FY = re.compile(r"^\s*TOTAL\s*/\s*(\d{2,4})\s*-\s*(\d{2})\s*$", re.IGNORECASE)
    RE_PERIOD_FY = re.compile(r"^\s*(H[12]|Q[1-4])\s*/\s*(\d{2,4})\s*-\s*(\d{2})\s*$", re.IGNORECASE)
    RE_MONTH_YY = re.compile(r"^\s*([A-Z]{3})\s*-\s*(\d{2})\s*$", re.IGNORECASE)

    @classmethod
    def _yr(cls, y_str: str, base: int | None = None) -> int:
        n = int(y_str)
        if len(y_str) >= 3:
            return n
        if base is not None:
            yr = (base // 100) * 100 + n
            return yr + 100 if yr < base else yr
        return 2000 + n if n <= 49 else 1900 + n

    @classmethod
    def _month_end(cls, year: int, month: int) -> str:
        return date(year, month, calendar.monthrange(year, month)[1]).isoformat()

    @classmethod
    def parse_time_delta(cls, val: Any, fallback_hours: Any = None) -> timedelta | None:
        if isinstance(val, str) and ":" in val.strip():
            parts = val.strip().split(":")
            if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                return timedelta(hours=int(parts[0]), minutes=int(parts[1]))
        if isinstance(fallback_hours, (int, float)):
            return timedelta(minutes=round(float(fallback_hours) * 60))
        return None

    @classmethod
    def parse_clock_time(cls, val: Any) -> time | None:
        if not isinstance(val, str):
            return None
        s = val.strip()
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(s, fmt).time()
            except ValueError:
                continue
        return None

    @classmethod
    def parse_value(cls, val: Any) -> datetime | date | None:
        if isinstance(val, datetime):
            return val
        if isinstance(val, date):
            return val
        if not isinstance(val, str):
            return None
        s = val.strip()
        for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(s, fmt)
                return parsed.date() if fmt == "%Y-%m-%d" else parsed
            except ValueError:
                continue
        return None
    
    @classmethod
    def is_date_or_period(cls, val: Any) -> bool:
        if not isinstance(val, str):
            return False
        s = val.strip()
        return bool(
            cls.RE_TOTAL_FY.match(s)
            or cls.RE_PERIOD_FY.match(s)
            or cls.RE_MONTH_YY.match(s)
        )

    @classmethod
    def extract_period_info(cls, val: Any) -> dict[str, Any] | None:
        if not isinstance(val, str):
            return None
        raw = val.strip()

        m = cls.RE_TOTAL_FY.match(raw)
        if m:
            y1 = cls._yr(m.group(1))
            y2 = cls._yr(m.group(2), y1)
            fy = f"{y1}-{str(y2)[-2:]}"
            return {
                "raw": raw,
                "period_type": "fiscal_year",
                "granularity": "year",
                "start_date": f"{y1}-04-01",
                "end_date": f"{y2}-03-31",
                "year_start": y1,
                "year_end": y2,
                "calendar_year": None,
                "fiscal_year": fy,
                "quarter": None,
                "half": None,
                "month": None,
                "is_total": True,
                "tokens": ["TOTAL", str(y1), str(y2), str(y1)[-2:], str(y2)[-2:], f"FY{y1}_{str(y2)[-2:]}"],
            }

        m = cls.RE_PERIOD_FY.match(raw)
        if m:
            tag = m.group(1).upper()
            y1 = cls._yr(m.group(2))
            y2 = cls._yr(m.group(3), y1)
            fy = f"{y1}-{str(y2)[-2:]}"
            idx = int(tag[1])

            if tag.startswith("Q"):
                sm, em = cls.Q_BOUNDS[idx]
                cal_yr = y1 if idx in (1, 2, 3) else y2
                half = 1 if idx in (1, 2) else 2
                return {
                    "raw": raw,
                    "period_type": "quarter",
                    "granularity": "quarter",
                    "start_date": date(cal_yr, sm, 1).isoformat(),
                    "end_date": cls._month_end(cal_yr, em),
                    "year_start": y1,
                    "year_end": y2,
                    "calendar_year": cal_yr,
                    "fiscal_year": fy,
                    "quarter": idx,
                    "half": half,
                    "month": None,
                    "is_total": False,
                    "tokens": [tag, f"H{half}", str(y1), str(y2), str(y1)[-2:], str(y2)[-2:], f"FY{y1}_{str(y2)[-2:]}"],
                }

            sm, em = cls.H_BOUNDS[idx]
            cal_yr = y1 if idx == 1 else y2
            return {
                "raw": raw,
                "period_type": "half_year",
                "granularity": "half_year",
                "start_date": date(cal_yr, sm, 1).isoformat(),
                "end_date": cls._month_end(cal_yr, em),
                "year_start": y1,
                "year_end": y2,
                "calendar_year": cal_yr,
                "fiscal_year": fy,
                "quarter": None,
                "half": idx,
                "month": None,
                "is_total": False,
                "tokens": [tag, str(y1), str(y2), str(y1)[-2:], str(y2)[-2:], f"FY{y1}_{str(y2)[-2:]}"],
            }

        m = cls.RE_MONTH_YY.match(raw)
        if m:
            mon_str = m.group(1).upper()
            month = cls.MONTHS.get(mon_str)
            if not month:
                return None
            yr = cls._yr(m.group(2))
            fy_start = yr if month >= 4 else yr - 1
            fy_end = fy_start + 1
            fy = f"{fy_start}-{str(fy_end)[-2:]}"
            quarter = 1 if month in (4, 5, 6) else 2 if month in (7, 8, 9) else 3 if month in (10, 11, 12) else 4
            half = 1 if month in range(4, 10) else 2
            return {
                "raw": raw,
                "period_type": "month",
                "granularity": "month",
                "start_date": date(yr, month, 1).isoformat(),
                "end_date": cls._month_end(yr, month),
                "year_start": yr,
                "year_end": yr,
                "calendar_year": yr,
                "fiscal_year": fy,
                "quarter": quarter,
                "half": half,
                "month": month,
                "is_total": False,
                "tokens": [mon_str, str(month), str(yr), str(yr)[-2:], f"Q{quarter}", f"H{half}"],
            }

        return None


