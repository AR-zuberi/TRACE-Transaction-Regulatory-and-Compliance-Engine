"""Paper v3 runs R1-R3: a copy of HI-Small_Trans.csv in which Payment Format carries no information.

Every data row keeps its bytes except the Payment Format field, which becomes one constant value
(default "ACH"). Row order, timestamps, accounts, amounts and labels are untouched, so MEGA's split,
account ids and the score export's row matching are the same as for the original file.
Why this removes the feature: MEGA's format_dataset() maps each distinct Payment Format string to an
integer code (here always 0), and z_norm() maps a zero-variance edge-feature column to 0.

Writes <out-root>/AML/Small-HI/raw/HI-Small_Trans.csv (= dataset.dir <out-root> for MEGA) plus a
small JSON report next to it. Never commit the CSV. Do not copy the processed cache: MEGA must build
a fresh one from this file (it does so when <out-root>/AML/Small-HI/processed/ does not exist).

Usage (lab PC, any Python 3):
  python paper_v3_r1_make_hi_small_copy_without_payment_format.py \
      --csv ~/data/AML/Small-HI/raw/HI-Small_Trans.csv --out-root ~/data_no_payment_format
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

PAYMENT_FORMAT_COLUMN = 9  # Timestamp, From Bank, Account, To Bank, Account, Amount Received,
                           # Receiving Currency, Amount Paid, Payment Currency, Payment Format, Is Laundering


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--constant", default="ACH")
    args = ap.parse_args()

    raw_dir = args.out_root.expanduser() / "AML" / "Small-HI" / "raw"
    if (raw_dir.parent / "processed").exists():
        raise SystemExit(f"{raw_dir.parent / 'processed'} exists: delete it so MEGA rebuilds the cache from the copy")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "HI-Small_Trans.csv"

    before = collections.Counter()
    h_in, h_out = hashlib.sha256(), hashlib.sha256()
    rows = 0
    with open(args.csv.expanduser(), "rb") as fin, open(out_path, "wb") as fout:
        header = fin.readline()
        h_in.update(header)
        names = header.decode().rstrip("\r\n").split(",")
        if names[PAYMENT_FORMAT_COLUMN] != "Payment Format" or len(names) != 11:
            raise SystemExit(f"unexpected header: {names}")
        fout.write(header)
        h_out.update(header)
        for line in fin:
            h_in.update(line)
            end = line[len(line.rstrip(b"\r\n")):]
            f = line[: len(line) - len(end)].split(b",")
            if len(f) != 11:
                raise SystemExit(f"row {rows}: {len(f)} fields (quoted commas?)")
            before[f[PAYMENT_FORMAT_COLUMN].decode()] += 1
            f[PAYMENT_FORMAT_COLUMN] = args.constant.encode()
            new = b",".join(f) + end
            fout.write(new)
            h_out.update(new)
            rows += 1

    report = {
        "what": "HI-Small_Trans.csv with Payment Format set to one constant (paper v3 R1-R3)",
        "source_csv": str(args.csv), "source_sha256": h_in.hexdigest(),
        "output_csv": str(out_path), "output_sha256": h_out.hexdigest(),
        "data_rows": rows, "constant": args.constant,
        "payment_format_counts_before": dict(before.most_common()),
    }
    (raw_dir / "payment_format_removed_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
