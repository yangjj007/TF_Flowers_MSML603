"""Command-line entry point for the TF Flowers project."""
import argparse
from pathlib import Path

from .common import fail
from .publication import get_run


def positive_integer(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    unpack = commands.add_parser("extract", help="Extract the official TGZ archive")
    unpack.add_argument("--archive", type=Path, required=True)
    unpack.add_argument("--destination", type=Path, required=True)

    for command in ("prepare", "classic", "resnet", "package"):
        stage = commands.add_parser(command)
        stage.add_argument("--results", type=Path, default=Path("results"))
        stage.add_argument("--run-id", required=True)
        if command != "package":
            stage.add_argument("--data-root", type=Path, required=True)
        if command == "prepare":
            stage.add_argument("--archive", type=Path)
            stage.add_argument("--near-distance", type=int, default=6)
        if command in ("classic", "resnet"):
            stage.add_argument("--jobs", type=positive_integer, default=4)
            stage.add_argument("--smoke", action="store_true")
        if command == "resnet":
            stage.add_argument("--weights", type=Path)
            stage.add_argument("--device", choices=("cpu", "cuda"), required=True)
        if command == "package":
            stage.add_argument("--publish", action="store_true", help="Also make a public copy of the CSV and JSON files")

    course = commands.add_parser("course-package", help="Bundle the project source and actual data for course submission")
    course.add_argument("--archive", type=Path, required=True)
    course.add_argument("--output", type=Path, required=True)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "extract":
        from .data import extract
        extract(args.archive, args.destination)
        return 0
    if args.command == "course-package":
        from .publication import package_course
        print(package_course(Path(__file__).resolve().parents[1], args.archive, args.output))
        return 0

    run = get_run(args.results, args.run_id)
    if args.command == "prepare":
        from .data import prepare
        prepare(args.data_root, run, args.archive, args.near_distance)
    elif args.command == "classic":
        from .classic import run_classic
        run_classic(args.data_root, run, args.jobs, args.smoke)
    elif args.command == "resnet":
        from .resnet import run_resnet
        run_resnet(args.data_root, run, args.weights, args.device, args.jobs, args.smoke)
    elif args.command == "package":
        from .publication import package
        print(package(run, args.results, args.publish))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        raise SystemExit(fail(str(error))) from error
