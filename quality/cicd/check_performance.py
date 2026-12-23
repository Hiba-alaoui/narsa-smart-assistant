import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(
        description="NARSA JMeter performance quality gate"
    )

    parser.add_argument("jtl", type=Path)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    max_error_rate = 1.0
    max_p95_ms = 500.0

    if not args.jtl.is_file():
        raise SystemExit("JMeter results file not found")

    times = []
    errors = 0

    with args.jtl.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required = {"elapsed", "success"}

        if not required.issubset(reader.fieldnames or []):
            raise SystemExit("Invalid JMeter CSV columns")

        for row in reader:
            elapsed = int(row["elapsed"])
            success = row["success"].strip().lower()

            if elapsed < 0 or success not in {"true", "false"}:
                raise SystemExit("Invalid JMeter sample")

            times.append(elapsed)

            if success == "false":
                errors += 1

    if not times:
        raise SystemExit("No JMeter samples found")

    times.sort()

    total = len(times)
    error_rate = 100 * errors / total

    p95 = times[math.ceil(0.95 * total) - 1]

    samples_ok = args.expected_samples is None or total == args.expected_samples

    passed = samples_ok and error_rate <= max_error_rate and p95 <= max_p95_ms

    report = {
        "samples": total,
        "expected_samples": args.expected_samples,
        "errors": errors,
        "error_rate_percent": error_rate,
        "average_ms": mean(times),
        "minimum_ms": min(times),
        "maximum_ms": max(times),
        "p95_ms": p95,
        "max_error_rate_percent": max_error_rate,
        "max_p95_ms": max_p95_ms,
        "status": "PASSED" if passed else "FAILED",
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("===== NARSA PERFORMANCE QUALITY GATE =====")
    print(f"Total requests : {total}")
    print(f"Errors         : {errors}")
    print(f"Error rate     : {error_rate:.2f} %")
    print(f"Average        : {mean(times):.2f} ms")
    print(f"Minimum        : {min(times)} ms")
    print(f"Maximum        : {max(times)} ms")
    print(f"P95            : {p95} ms")
    print(f"Error threshold: {max_error_rate} %")
    print(f"P95 threshold  : {max_p95_ms} ms")
    print(f"Sample count OK: {samples_ok}")
    print(f"Quality Gate   : {report['status']}")

    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
