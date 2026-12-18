"""Run every practical scenario and print a summary or JSON."""
import argparse
import json
import sys

from . import USE_CASES, run_all


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m use_cases", description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the full results as JSON")
    parser.add_argument("--only", choices=[m.SLUG for m in USE_CASES],
                        help="run a single scenario")
    args = parser.parse_args(argv)
    if args.only:
        report = {"use_cases": [m.run() for m in USE_CASES if m.SLUG == args.only]}
    else:
        report = run_all()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True))
        return 0
    for case in report["use_cases"]:
        print(f"{case['title']} [{case['slug']}]")
        print(f"  {case['summary']}")
        for key, value in case["metrics"].items():
            if isinstance(value, dict):
                value = ", ".join(f"{k}={v}" for k, v in value.items())
            print(f"  {key:28} {value}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
