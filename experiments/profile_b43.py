"""Profile the raw BTS Schedule B-43 file before writing a loader for it.

WHAT: Prints row count, blanks, distinct values and repeated tail numbers.
WHY:  A loader built on guesses drops or mislabels aircraft without warning.
HOW:  Read every value as text, change nothing, only count.
MATH: blank rate = blank values / rows
DOCS: https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=GEH
"""

import csv
from collections import Counter
from pathlib import Path

RAW_FILE = Path("data/raw/b43/2025/T_F41SCHEDULE_B43.csv")
SHOW_VALUES = ["AIRCRAFT_STATUS", "OPERATING_STATUS", "MANUFACTURER", "MODEL"]


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read the CSV with every value kept as text."""
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main() -> None:
    rows = read_rows(RAW_FILE)
    print(f"Rows: {len(rows):,}\n")

    print(f"{'column':<22}{'blank':>8}{'blank %':>9}{'distinct':>10}")
    for column in rows[0]:
        values = [row[column].strip() for row in rows]
        blank = values.count("")
        print(f"{column:<22}{blank:>8,}{blank / len(rows):>9.1%}{len(set(values)):>10,}")

    for column in SHOW_VALUES:
        print(f"\nTop values of {column}:")
        for value, count in Counter(row[column] for row in rows).most_common(15):
            print(f"  {value!r:<28}{count:>6,}")

    tails = Counter(row["TAIL_NUMBER"] for row in rows)
    repeated = [tail for tail, count in tails.items() if count > 1]
    print(f"\nTail numbers on more than one row: {len(repeated)}")
    for row in rows:
        if row["TAIL_NUMBER"] in repeated[:3]:
            print(f"  {row['TAIL_NUMBER']}  {row['CARRIER_NAME']}  serial {row['SERIAL_NUMBER']}")


if __name__ == "__main__":
    main()
    