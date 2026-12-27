import argparse
import sys

from filters import FILTERS, apply_chain
from imageio_utils import load_image, save_image, side_by_side


def build_parser():
    parser = argparse.ArgumentParser(description="Apply image filters built on a hand-written convolution.")
    parser.add_argument("input", help="path to the input image")
    parser.add_argument("--filter", required=True,
                        help="one filter or a comma-separated chain, e.g. gaussian,edges. Options: "
                             + ", ".join(sorted(FILTERS)))
    parser.add_argument("--out", default="result.png", help="where to save the result")
    parser.add_argument("--compare", action="store_true", help="save original and result side by side")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        image = load_image(args.input)
        names = [n.strip() for n in args.filter.split(",") if n.strip()]
        if not names:
            raise ValueError("no filter given")
        result = apply_chain(image, names)
        if args.compare:
            result = side_by_side(image, result)
        save_image(result, args.out)
    except (FileNotFoundError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 1
    print("saved %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
