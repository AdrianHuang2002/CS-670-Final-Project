"""Run one stage for one or more sequences: python -m motion_eval STAGE [--method M] [--sequence ID ...]"""
import argparse
import sys
import traceback

from .common import METHODS, REFERENCE, human_path, metrics_path, native_path, robot_path, sequences, video_path

STAGES = ("ground-truth", "video", "infer", "adapt", "retarget", "evaluate", "summary")


def output_of(stage, method, sequence):
    return {
        "ground-truth": lambda: human_path(REFERENCE, sequence), "video": lambda: video_path(sequence),
        "infer": lambda: native_path(method, sequence), "adapt": lambda: human_path(method, sequence),
        "retarget": lambda: robot_path(method, sequence), "evaluate": lambda: metrics_path(sequence),
    }[stage]()


def run(stage, method, sequence):
    if stage in ("ground-truth", "video"):
        from . import ground_truth

        (ground_truth.human if stage == "ground-truth" else ground_truth.video)(sequence)
    elif stage in ("infer", "adapt"):
        from . import inference

        getattr(inference, stage)(method, sequence)
    elif stage == "retarget":
        from .retarget import retarget

        retarget(method, sequence)
    else:
        from .evaluate import evaluate

        evaluate(sequence)


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="motion_eval", description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--method", choices=(REFERENCE, *METHODS), help="needed for infer, adapt and retarget")
    parser.add_argument("--sequence", nargs="+", metavar="ID", help="default: every sequence in configs/sequences.txt")
    parser.add_argument("--overwrite", action="store_true", help="repeat work that already has an output")
    options = parser.parse_args(arguments)
    known = sequences()
    selected = options.sequence or list(known)
    if set(selected) - set(known):
        parser.error(f"unknown sequence: {', '.join(sorted(set(selected) - set(known)))}")
    if options.stage in ("infer", "adapt", "retarget") and not options.method:
        parser.error(f"{options.stage} needs --method")
    if options.stage in ("infer", "adapt") and options.method == REFERENCE:
        parser.error(f"{options.stage} does not apply to {REFERENCE}")
    if options.stage == "summary":
        from .evaluate import summarize

        summarize(selected)
        return 0
    failed = []
    for sequence in selected:
        # Evaluation is quick and depends on every earlier file, so it always runs again.
        done = output_of(options.stage, options.method, sequence).exists()
        if options.stage != "evaluate" and done and not options.overwrite:
            print(f"{options.stage} {options.method or ''} {sequence}: already done", flush=True)
            continue
        try:
            run(options.stage, options.method, sequence)
        except Exception:  # One bad sequence must not stop the others.
            traceback.print_exc()
            failed.append(sequence)
    if failed:
        print(f"FAILED {options.stage} {options.method or ''}: {' '.join(failed)}", file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
