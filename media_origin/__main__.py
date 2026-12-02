"""Analyze one local visual from the command line."""

import argparse
import json
from pathlib import Path

from .files import write_json
from .media import MediaError, read_local
from .model import Detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/model-bundle.json"))
    parser.add_argument("--output", type=Path, help="Also save the report as JSON")
    args = parser.parse_args()
    try:
        result = Detector(args.bundle).analyze(read_local(args.media)).report
    except (MediaError, ValueError, OSError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    if args.output:
        if args.output.resolve() == args.media.resolve():
            parser.exit(1, "Choose a different path for the report.\n")
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
