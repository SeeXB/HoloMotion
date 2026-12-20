"""Open-loop error on identical physical windows."""

import torch

from holomotion.scripts.weave_hoi.inputs import DT
from holomotion.scripts.weave_hoi.model import predict
from holomotion.src.env.reference_tracking.rotations import so3_log

HORIZONS = (1, 8, 16, 32)


def cohorts(data, rows):
    # Measured future labels and displacement are for scoring only.
    touch = data.contact.gt(0).any(-1)
    sustained = touch.unfold(0, 33, 1).all(-1)[rows]
    first = torch.zeros_like(sustained)
    # rows contains exactly (length - 32) candidates from each clip.
    offset = 0
    for count in data.lengths - 32:
        block = sustained[offset : offset + count]
        first[offset : offset + count] = block & (block.cumsum(0) == 1)
        offset += count
    delta = data.state[0][rows + 32] - data.state[0][rows]
    return {
        "all": torch.ones_like(sustained),
        "moving_5cm": delta.norm(dim=1) >= 0.05,
        "contact_32": sustained,
        "first_contact_32": first,
    }


@torch.no_grad()
def evaluate(model, data):
    rows = data.windows(32)
    groups = cohorts(data, rows)
    results = []
    if data.plan is not None:
        hands, labels = data.plan[:2]
        delta = hands.mean(1).diff(dim=0)
        delta = delta * (labels[:-1] > 0).any(1, keepdim=True)
        displacement = torch.cat(
            (torch.zeros_like(delta[:1]), delta.cumsum(0))
        )
    for idx in rows.split(4096):
        xyz, rot, *_ = predict(model, data, idx, 32)
        steps = idx.new_tensor(HORIZONS)
        dst = idx[:, None] + steps
        p, rotation, v = data.state[:3]
        target = p[dst]
        error = 100 * (xyz[:, steps - 1] - target).norm(dim=-1)
        angle = torch.rad2deg(
            so3_log(rot[:, steps - 1].transpose(-2, -1) @ rotation[dst]).norm(
                dim=-1
            )
        )
        held = 100 * (p[idx, None] - target).norm(dim=-1)
        linear = 100 * (
            p[idx, None] + v[idx, None] * (DT * steps[None, :, None]) - target
        ).norm(dim=-1)
        columns = [error, angle, held, linear]
        if data.plan is not None:
            shift = displacement[dst] - displacement[idx, None]
            columns.append(100 * (p[idx, None] + shift - target).norm(dim=-1))
        results.append(torch.stack(columns, dim=-1))
    metric = torch.cat(results)
    if not torch.isfinite(metric).all():
        raise FloatingPointError("Nonfinite evaluation")
    report = {}
    for name, mask in groups.items():
        values = metric[mask]
        report[name] = {"windows": len(values)}
        if len(values):
            means = values.mean(0).tolist()
            tails = torch.quantile(values[:, :, 0], 0.9, dim=0).tolist()
            for i, h in enumerate(HORIZONS):
                position, angle, held, linear = means[i][:4]
                report[name][str(h)] = {
                    "position_cm": position,
                    "rotation_deg": angle,
                    "stationary_cm": held,
                    "constant_velocity_cm": linear,
                    "p90_cm": tails[i],
                }
                if data.plan is not None:
                    report[name][str(h)]["hand_shift_cm"] = means[i][4]
    return report
