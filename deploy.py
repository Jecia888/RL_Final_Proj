"""Deploy ACT alone or the learned ACT/expert switch.

Use --mode act --help or --mode expert-act --help for controller options.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--mode", choices=("act", "expert-act", "switch"))
    args, remaining = parser.parse_known_args()
    if args.mode is None:
        if "--help" in remaining or "-h" in remaining:
            parser.print_help()
            return
        parser.error("--mode act or --mode expert-act is required")
    if args.mode == "act":
        from shared.act_deployment import main as deploy
    else:
        from shared.launch import ensure_torch
        ensure_torch()
        from shared.switch_deployment import main as deploy
    sys.argv = [sys.argv[0], *remaining]
    deploy()


if __name__ == "__main__":
    main()
