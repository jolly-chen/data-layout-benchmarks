import sys
import argparse
import importlib
from pathlib import Path

def find_modules(folder):
    """
    Map names to the modules in folder, e.g. struct names to dataset_generators/ modules.

    The name is derived from the file name (snake_case -> CamelCase, e.g. sub_particle.py ->
    SubParticle; CamelCase names like InvariantMassSequential.py are kept as they are)
    instead of read from the module, so that listing the choices does not import every
    module and its dependencies.
    """
    package_dir = Path(__file__).resolve().parent / folder
    return {
        "".join(part[:1].upper() + part[1:] for part in path.stem.split("_")): f"{folder}.{path.stem}"
        for path in sorted(package_dir.glob("*.py"))
        # Skips __init__.py and private helper modules
        if not path.stem.startswith("_")
    }


# struct name -> module in dataset_generators/ with its generator
DATASET_MODULES = find_modules("dataset_generators")

# benchmark name -> module in validation/ with its reference implementation
VALIDATION_MODULES = find_modules("validation")

def generate_dataset(args):
    # Imported here, so that generating validation data does not need numpy/scipy
    module = importlib.import_module(DATASET_MODULES[args.struct])

    print(f"Generating dataset with {args.ngen} {args.struct} elements to {args.output}")
    with open(args.output, "w") as dataset_file:
        dataset_file.write(",".join(module.COLUMNS) + "\n")
        for row in module.generate(args.ngen, args.seed):
            dataset_file.write(",".join(str(v) for v in row) + "\n")
            dataset_file.flush()


def generate_validation(args):
    for benchmark in args.benchmark:
        # Imported here, so that generating datasets does not need ROOT
        module = importlib.import_module(VALIDATION_MODULES[benchmark])

        # Same list file format as main's --input: relative paths are relative to the list file
        list_dir = Path(args.input).parent
        with open(args.input, "r") as input_files:
            inputs = [str(list_dir / line.strip()) for line in input_files if line.strip()]
        if len(inputs) < module.NUM_INPUTS:
            sys.exit(f"{benchmark} needs {module.NUM_INPUTS} input datasets, {args.input} lists {len(inputs)}")
        inputs = inputs[: module.NUM_INPUTS]
        module.generate(inputs, args.input_size)


def parse_args(args):
    parser = argparse.ArgumentParser(
        description="Generate benchmark input datasets and validation data"
    )
    subparsers = parser.add_subparsers(dest="mode")

    gen_dataset = subparsers.add_parser("dataset", help="Generate dataset")
    gen_dataset.add_argument(
        "-s",
        "--struct",
        choices=DATASET_MODULES.keys(),
        required=True,
        help="Struct to generate elements of"
    )
    gen_dataset.add_argument(
        "-n",
        "--ngen",
        type=int,
        default=int(10e5),
        help="Number of elements to generate (default: 1000000)",
    )
    gen_dataset.add_argument(
        "-o",
        "--output",
        type=str,
        default="dataset.csv",
        help="Output file name (default: dataset.csv)",
    )
    gen_dataset.add_argument(
        "--seed", type=int, default=123, help="Random seed (default: 123)"
    )

    gen_validation = subparsers.add_parser(
        "validation", help="Generate validation data (needs ROOT)"
    )
    gen_validation.add_argument(
        "-n",
        "--input_size",
        type=int,
        default=None,
        metavar=("<size>"),
        help="Maximum number of input entries to use (default: all)",
    )
    gen_validation.add_argument(
        "-i", "--input", type=str, help="Input list file", required=True
    )
    gen_validation.add_argument(
        "-b",
        "--benchmark",
        nargs="+",
        choices=VALIDATION_MODULES.keys(),
        help="Benchmark to generate validation for. InvariantMassRandom is validated against "
        "InvariantMassSequential.",
        required=True,
    )

    return parser.parse_args(args)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])

    print(f"Configuration:")

    if args.mode == "dataset":
        print(
            f"\tMode: Dataset Generation\n\t--struct: {args.struct}\n\t-n: {args.ngen}\n\t-o: {args.output}\n\t--seed: {args.seed}"
        )
        generate_dataset(args)
    elif args.mode == "validation":
        print(
            f"\tMode: Validation Data Generation\n\t-i1: {args.input1}\n\t-i2: {args.input2}\n\t--input_size: {args.input_size}\n\t-b: {args.benchmark}"
        )
        generate_validation(args)
