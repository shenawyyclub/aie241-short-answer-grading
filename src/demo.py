"""Check a complete prediction from the command line using the live grading path."""
import argparse

from .encoder import SentenceEncoder
from .live import examples, explain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", help="English reference answer")
    parser.add_argument("--answer", help="Student response")
    args = parser.parse_args()
    if (args.answer is None) != (args.reference is None):
        parser.error("Provide both --reference and --answer, or neither for the worked example.")
    if args.reference is None:
        _, reference, answer, _ = examples()["Access specifiers"]
    else:
        reference, answer = args.reference, args.answer
    try:
        trace = explain(SentenceEncoder(), None, reference, answer)
    except ValueError as exc:
        parser.error(str(exc))
    print("Cleaned response:", trace["cleaned"][1])
    if not trace["skipped"]:
        for key in trace["parameters"]["weights"]:
            print(f"{key}: {trace['features'][key]:.4f}")
    print(f"Predicted grade: {trace['grade']:.2f} / 5")
    for warning in trace["warnings"]:
        print("Review:", warning)


if __name__ == "__main__":
    main()
