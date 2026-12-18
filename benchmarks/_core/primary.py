"""Training for fixed-profile H, A, S and K cases."""

from pathlib import Path
from types import SimpleNamespace
from .profiles import PROFILES
import sys
import json

ROOT = Path(__file__).resolve().parents[2]


def reference_path(case, smoke):
    return ROOT / "references" / ("smoke" if smoke else "formal") / case / "reference.npz"


def train(args):
    import torch

    torch.set_num_threads(args.threads)
    config = PROFILES[args.case]
    steps = 2 if args.smoke else args.steps
    root = (args.output or ROOT / ("smoke_runs" if args.smoke else "runs")).resolve()
    output = root / args.case / f"seed_{args.seed}"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use device='cpu'")
    ref = reference_path(args.case, args.smoke)
    output.mkdir(parents=True)
    invocation = dict(
        config=config,
        seed=args.seed,
        device=str(device),
        threads=args.threads,
        torch_version=torch.__version__,
        python_version=sys.version,
        cuda_version=torch.version.cuda,
        steps=steps,
        smoke=args.smoke,
        formal_protocol=not args.smoke and steps == 3000,
    )
    (output / "invocation.json").write_text(json.dumps(invocation, indent=2) + "\n")
    if config["backend"] == "cosine":
        from . import selected as train_selected

        train_selected.run(config, output, device, args.seed, steps, args.smoke)
    elif config["backend"] == "transport":
        from . import slab_training as native

        options = SimpleNamespace(**config["native"])
        options.families = [options.fixed_family]
        options.probe_steps = 0
        options.refine_steps = steps
        options.reference = ref
        options.seed, options.device, options.output = args.seed, str(device), output
        options.variant = "fixed_profile"
        if args.smoke:
            options.batch_x = options.validation_x = 8
            options.eval_every = 1
        native.run(options)
    elif config["backend"] == "layer":
        from . import cdr as native

        options = SimpleNamespace(**config["native"])
        options.output, options.device, options.seed, options.steps = (
            output,
            str(device),
            args.seed,
            steps,
        )
        options.resume = None
        if args.smoke:
            options.batch = options.validation = 32
            options.evaluation = 128
            options.boundary_batch, options.eval_every = 8, 1
        native.run(options)
    else:
        from . import hk as native

        options = SimpleNamespace(**config["native"])
        options.output, options.device, options.seed, options.steps = (
            output,
            str(device),
            args.seed,
            steps,
        )
        options.capacity_routing, options.variant = "none", "fixed_profile"
        if args.smoke:
            options.collocation = options.physics_validation = 32
            options.evaluation, options.boundary, options.eval_every = 128, 16, 1
        native.run(options)
    summaries = list(output.rglob("summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(f"Expected one completed summary, found {summaries}")
    result = json.loads(summaries[0].read_text())
    parameters = next(
        (
            result[k]
            for k in (
                "effective_active_parameters",
                "effective_parameters",
                "trainable_parameters",
            )
            if k in result
        ),
        None,
    )
    if parameters != config["expected_parameters"]:
        raise RuntimeError(f"Parameter count differs from manuscript: {parameters}")
    (output / "completed.json").write_text(
        json.dumps(
            dict(
                summary=str(summaries[0].relative_to(output)),
                parameters=parameters,
                smoke=args.smoke,
                formal_protocol=invocation["formal_protocol"],
            ),
            indent=2,
        )
        + "\n"
    )
