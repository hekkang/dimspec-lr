"""Residuals and evaluation metrics for manufactured H and K cases."""

from __future__ import annotations

from dataclasses import replace

import torch

from .equations import get_case, parameterize_case


def with_amplitude(case, amplitude: float):
    """Create a parameter-family member without using interior target data."""
    if abs(amplitude - 1.0) < 1e-12:
        return case
    base_exact, base_forcing = case.exact, case.forcing

    def exact(x):
        return amplitude * base_exact(x)

    if case.family == "helmholtz":

        def forcing(x):
            return amplitude * base_forcing(x)

    else:

        def forcing(x):
            query = x.detach().clone().requires_grad_(True)
            value = exact(query)
            first = torch.autograd.grad(value.sum(), query, create_graph=True)[0]
            second = [
                torch.autograd.grad(first[:, axis].sum(), query, create_graph=True)[0][:, axis]
                for axis in range(case.dimension)
            ]
            result = (
                second[case.time_axis]
                - sum(item for axis, item in enumerate(second) if axis != case.time_axis)
                + value.square()
            )
            return result.detach()

    return replace(case, exact=exact, forcing=forcing)


def build_target_case(args):
    """Build one transfer task while preserving old amplitude experiments."""
    case = get_case(args.case)
    task_value = args.task_value
    if args.task_kind == "amplitude":
        task_value = args.amplitude if task_value is None else task_value
        case = with_amplitude(case, task_value)
    else:
        if task_value is None:
            raise ValueError("task_value is required for non-amplitude tasks")
        if abs(args.amplitude - 1.0) > 1e-12:
            raise ValueError("do not combine --amplitude with a non-amplitude task")
        case = parameterize_case(case, args.task_kind, task_value)
    return case, float(task_value)


def sample(bounds, count, device, requires_grad=True):
    unit = torch.rand(count, len(bounds), device=device)
    lower = torch.tensor([value[0] for value in bounds], device=device)
    upper = torch.tensor([value[1] for value in bounds], device=device)
    return (lower + unit * (upper - lower)).requires_grad_(requires_grad)


def midpoint_tensor_grid(bounds, points_per_axis, device):
    """Deterministic axis-balanced grid used by the spectral PDE objective."""
    coordinates = []
    for lower, upper in bounds:
        unit = (torch.arange(points_per_axis, device=device) + 0.5) / points_per_axis
        coordinates.append(lower + unit * (upper - lower))
    return torch.cartesian_prod(*coordinates).reshape(-1, len(bounds))


def second_derivatives(value, x):
    first = torch.autograd.grad(value.sum(), x, create_graph=True)[0]
    second = []
    for axis in range(x.shape[1]):
        second.append(
            torch.autograd.grad(first[:, axis].sum(), x, create_graph=True)[0][:, axis]
        )
    return second


def residual(case, model, x):
    # The proposed dictionary model exposes analytic diagonal derivatives.
    # Dense and neural SPINN baselines use the ordinary autograd path; keeping
    # both here lets every representation share exactly the same PDE operator.
    if hasattr(model, "forward_with_diagonal_second"):
        prediction, second = model.forward_with_diagonal_second(x)
    else:
        prediction = model(x)
        second = second_derivatives(prediction, x)
    if case.family == "helmholtz":
        coefficient = (
            case.coefficient(x) if case.coefficient is not None else torch.ones_like(prediction)
        )
        operator = sum(second) + coefficient * prediction
    else:
        operator = (
            second[case.time_axis]
            - sum(value for axis, value in enumerate(second) if axis != case.time_axis)
            + prediction.square()
        )
    forcing = case.forcing(x)
    return prediction, operator - forcing, operator, forcing


def helmholtz_spectral_loss(case, model, points_per_axis):
    """PDE-only inverse-symbol-preconditioned residual for 2-D Helmholtz.

    Projecting the strong residual onto the fixed sine dictionary and dividing
    each component by its Helmholtz eigenvalue produces a relative solution-
    error surrogate.  This removes the O(k^2) bias that otherwise makes Adam
    fit high-frequency residuals with poorly conditioned coefficient updates.
    No reference solution or interior data are used.
    """
    if case.dimension != 2 or any(kind != "sine_pi" for kind in case.feature_kinds):
        raise ValueError("spectral Helmholtz loss currently requires 2-D sine dictionaries")
    device = next(model.parameters()).device
    x = midpoint_tensor_grid(case.bounds, points_per_axis, device)
    _, equation_residual, _, forcing = residual(case, model, x)
    q = points_per_axis
    residual_grid = equation_residual.reshape(q, q)
    forcing_grid = forcing.reshape(q, q)
    bases = [
        branch.dictionary(
            x.new_tensor(
                [
                    (
                        case.bounds[axis][0]
                        + (index + 0.5) * (case.bounds[axis][1] - case.bounds[axis][0]) / q
                    )
                    for index in range(q)
                ]
            )
        )
        for axis, branch in enumerate(model.branches)
    ]
    # The common normalization cancels in the relative objective.
    residual_modes = bases[0].T @ residual_grid @ bases[1] / float(q * q)
    forcing_modes = bases[0].T @ forcing_grid @ bases[1] / float(q * q)
    k0 = torch.arange(1, bases[0].shape[1] + 1, device=device)[:, None]
    k1 = torch.arange(1, bases[1].shape[1] + 1, device=device)[None, :]
    eigenvalue = 1.0 - (torch.pi * k0).square() - (torch.pi * k1).square()
    preconditioned = residual_modes / eigenvalue
    forcing_solution = forcing_modes / eigenvalue
    return preconditioned.square().sum() / forcing_solution.detach().square().sum().clamp_min(
        1e-12
    )


def boundary_initial_loss(case, model, count, device):
    if case.family == "helmholtz":
        # sine dictionaries impose homogeneous boundaries exactly.
        return torch.zeros((), device=device)
    dimension = case.dimension
    time_axis = case.time_axis
    spatial_axes = [axis for axis in range(dimension) if axis != time_axis]
    per_face = max(8, count // (2 * len(spatial_axes) + 2))
    losses = []
    for axis in spatial_axes:
        for endpoint in case.bounds[axis]:
            x = sample(case.bounds, per_face, device, requires_grad=False)
            x[:, axis] = endpoint
            losses.append((model(x) - case.exact(x)).square().mean())
    x0 = sample(case.bounds, per_face * 2, device, requires_grad=True)
    x0_data = x0.detach().clone()
    x0_data[:, time_axis] = case.bounds[time_axis][0]
    x0 = x0_data.requires_grad_(True)
    pred0 = model(x0)
    exact0_graph = case.exact(x0)
    pred_dt = torch.autograd.grad(pred0.sum(), x0, create_graph=True)[0][:, time_axis]
    exact_dt = torch.autograd.grad(exact0_graph.sum(), x0, create_graph=False)[0][
        :, time_axis
    ].detach()
    exact0 = exact0_graph.detach()
    losses.extend(((pred0 - exact0).square().mean(), (pred_dt - exact_dt).square().mean()))
    return torch.stack(losses).mean()


def deterministic_boundary_initial_loss(case, model, count, device, seed):
    """Evaluate constraints on a reproducible batch (needed by L-BFGS)."""
    cuda_devices = (
        [device.index if device.index is not None else 0] if device.type == "cuda" else []
    )
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        return boundary_initial_loss(case, model, count, device)


@torch.no_grad()
def metrics(case, model, count, device, seed=20260724):
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    x = sample(case.bounds, count, device, requires_grad=False)
    reference = case.exact(x)
    prediction = model(x)
    relative = torch.linalg.vector_norm(prediction - reference) / torch.linalg.vector_norm(
        reference
    ).clamp_min(1e-12)
    torch.random.set_rng_state(generator_state)
    return {
        "relative_l2": float(relative),
        "max_abs": float((prediction - reference).abs().max()),
    }


def derivative_unit_test(case, device):
    x = sample(case.bounds, 128, device, requires_grad=True)
    exact = case.exact(x)
    second = second_derivatives(exact, x)
    if case.family == "helmholtz":
        coefficient = (
            case.coefficient(x) if case.coefficient is not None else torch.ones_like(exact)
        )
        reconstructed = sum(second) + coefficient * exact
    else:
        reconstructed = (
            second[case.time_axis]
            - sum(value for axis, value in enumerate(second) if axis != case.time_axis)
            + exact.square()
        )
    error = float((reconstructed - case.forcing(x)).abs().max())
    if error > 2e-3:
        raise RuntimeError(f"manufactured forcing check failed: {error}")
    return error


def load_mapping(model, path, initialization, parameter):
    """Replace random maps by a learned frozen bank and initialize latents."""
    if not path:
        return None
    bank = torch.load(path, map_location="cpu", weights_only=False)
    for axis, branch in enumerate(model.branches):
        key = f"axis{axis}"
        learned = bank["mappings"][key]
        if branch.mapping.shape != learned.shape:
            raise ValueError(
                f"{key} Mapping shape {tuple(learned.shape)} != "
                f"model shape {tuple(branch.mapping.shape)}"
            )
        branch.mapping.copy_(learned.to(branch.mapping))
        if initialization == "mean":
            initial = bank["initial_latents"][key]
        elif initialization == "parameter":
            decoder = bank["parameter_decoders"][key]
            powers = torch.as_tensor(parameter).pow(
                torch.arange(decoder.shape[0], dtype=decoder.dtype)
            )
            initial = powers @ decoder
        else:
            continue
        branch.latent.data.copy_(initial.to(branch.latent))
    return bank


def configure_adaptive(model, fraction, count=0):
    for branch in model.branches:
        if count > 0:
            branch.active_latent_size.fill_(min(count, branch.latent.numel()))
        else:
            branch.set_active_latent_fraction(fraction)


def grow_adaptive(model, fraction, count=0):
    grew = False
    for branch in model.branches:
        if count > 0:
            old = int(branch.active_latent_size)
            new = min(branch.latent.numel(), old + count)
            branch.active_latent_size.fill_(new)
        else:
            old, new = branch.grow_active_latent(fraction)
        grew = grew or new > old
    return grew


def active_latent_count(model):
    return sum(branch.active_latent_count for branch in model.branches)


def maximum_latent_count(model):
    return sum(branch.latent.numel() for branch in model.branches if branch.latent is not None)


def assert_strict_latent_only(model, mapping_bank):
    """Fail loudly if a main-method target can update anything but latents."""
    if mapping_bank is None:
        return []
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    illegal = [name for name in trainable if not name.endswith(".latent")]
    if illegal:
        raise RuntimeError(f"strict latent-only contract violated by {illegal}")
    if not trainable:
        raise RuntimeError("mapping target has no trainable latent vectors")
    return trainable


def validation_pde(case, model, x):
    _, equation_residual, operator, forcing = residual(case, model, x)
    scale = (operator.detach().square().mean() + forcing.detach().square().mean()).clamp_min(
        1e-8
    )
    return equation_residual.square().mean() / scale
