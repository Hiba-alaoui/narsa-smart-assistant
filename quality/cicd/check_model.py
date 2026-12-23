import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "qa-out" / "mlflow"


def main():
    parser = argparse.ArgumentParser(description="NARSA ML model quality gate")

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.90,
    )

    args = parser.parse_args()
    threshold = args.threshold

    if not 0.90 <= threshold <= 1.0:
        parser.error("Threshold must be between 0.90 and 1.0")

    result_path = OUTPUT / "final_evaluation.json"

    if not result_path.is_file():
        raise SystemExit("Final evaluation report not found")

    result = json.loads(result_path.read_text(encoding="utf-8"))

    metrics = result.get("metrics", result)
    f1 = float(metrics["f1_macro"])

    if not math.isfinite(f1) or not 0.0 <= f1 <= 1.0:
        raise SystemExit("Invalid F1-score")

    passed = f1 >= threshold

    report = {
        "metric": "f1_macro",
        "value": f1,
        "threshold": threshold,
        "status": "PASSED" if passed else "FAILED",
    }

    (OUTPUT / "quality_gate.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("===== NARSA MODEL QUALITY GATE =====")
    print(f"F1-score : {f1:.6f}")
    print(f"Threshold: {threshold:.6f}")
    print(f"Status   : {report['status']}")

    if not passed:
        print("Model registration blocked.")
        raise SystemExit(1)

    print("Model eligible for registration.")


if __name__ == "__main__":
    main()
