"""Validate every proposed full policy snapshot."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PHASES = dict(
    approach=(0, 99),
    crouch=(100, 147),
    contact=(148, 154),
    grasp=(155, 166),
    initial_lift=(167, 176),
    lift=(177, 216),
    hold=(217, 262),
    lower=(263, 342),
    release=(343, 379),
)
BOX = ("box_position", "box_rotation", "box_velocity")
HAND = ("hand_contact", "grip_strength", "grip_radius", "hand_slip")
SKILLS = BOX + HAND + ("failure_direction",)
LANES = {
    "solo": ("shared_box", "solo.left", "solo.right"),
    "co": ("shared_box", "co_A.left", "co_A.right", "co_B.left", "co_B.right"),
}
ORIGINS = ("natural_execution", "reference_initialized")
SOURCES = ("physx", "imagined")
SIGNS = ("positive", "negative")
CONDITIONS = (
    "recipient_height_lag_cm",
    "recipient_position_error_cm",
    "recipient_rotation_deg",
    "recipient_hand_offset_cm",
    "recipient_grip_n",
    "recipient_contact",
    "recipient_slip_mm",
)
SLOTS = 8
Id = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")]
Short = Annotated[str, Field(min_length=1, max_length=512)]


class Strict(BaseModel):
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
    )


def group_id(donor, source, origin, phase, lane, sign):
    return ":".join([donor, source, origin, phase, lane, sign])


def parse_group(value):
    d, s, o, p, source_lane, k = value.split(":")
    if (
        d not in LANES
        or s not in SOURCES
        or o not in ORIGINS
        or p not in PHASES
        or source_lane not in LANES[d]
        or k not in SIGNS
    ):
        raise ValueError("Invalid donor/source/origin/phase/lane/sign")
    return d, s, o, p, source_lane, k


def available(lane, sign):
    if sign == "negative":
        return ("failure_direction",)
    return BOX if lane == "shared_box" else HAND


class Condition(Strict):
    field: Literal[
        "recipient_height_lag_cm",
        "recipient_position_error_cm",
        "recipient_rotation_deg",
        "recipient_hand_offset_cm",
        "recipient_grip_n",
        "recipient_contact",
        "recipient_slip_mm",
    ]
    op: Literal["gt", "ge", "lt", "le"]
    value: float = Field(ge=-1000, le=1000)


class Rule(Strict):
    rule_id: Id
    direction: Literal["solo_to_co", "co_to_solo"]
    group_id: str = Field(
        min_length=8,
        max_length=105,
        description=(
            "Use the exact id from list_experience_groups. One donor, "
            "source, origin, phase, role.hand and sign."
        ),
    )
    target: Literal[
        "shared_box",
        "solo.left",
        "solo.right",
        "co_A.left",
        "co_A.right",
        "co_B.left",
        "co_B.right",
    ]
    skill: Literal[
        "box_position",
        "box_rotation",
        "box_velocity",
        "hand_contact",
        "grip_strength",
        "grip_radius",
        "hand_slip",
        "failure_direction",
    ]
    frame_range: list[Annotated[int, Field(ge=0, le=379)]] = Field(
        min_length=2, max_length=2
    )
    accept_probability: float = Field(ge=0, le=1)
    weight_multiplier: float = Field(ge=0, le=3)
    conditions: list[Condition] = Field(default_factory=list, max_length=3)
    expected_effect: Short

    @model_validator(mode="after")
    def valid(self):
        d, s, o, p, source_lane, k = parse_group(self.group_id)
        donor, receiver = self.direction.split("_to_")
        a, b = self.frame_range
        if (
            donor != d
            or self.target not in LANES[receiver]
            or source_lane.split(".")[-1] != self.target.split(".")[-1]
        ):
            raise ValueError(
                "Match donor direction, box to box, and the same local "
                "left/right hand"
            )
        if self.skill not in available(source_lane, k):
            raise ValueError("Unsupported skill for lane and sign")
        if not PHASES[p][0] <= a <= b <= PHASES[p][1]:
            raise ValueError("Frame range outside group phase")
        if self.target == "shared_box" and any(
            x.field in CONDITIONS[3:] for x in self.conditions
        ):
            raise ValueError(
                "Box conditions must use lag, position or rotation"
            )
        return self


class Decision(Strict):
    decision_id: Id
    base_version: int = Field(ge=0)
    issued_at_step: int = Field(ge=0)
    review_after_steps: int = Field(ge=1, le=1000)
    valid_for_steps: int = Field(ge=1, le=2000)
    hypothesis: Short
    rules: list[Rule] = Field(
        max_length=2 * SLOTS,
        description="Complete replacement. Empty pauses all transfer.",
    )
    metrics_to_watch: list[Short] = Field(min_length=1, max_length=6)
    decision_summary: Short
    reflection: Short
    action: Literal[
        "KEEP", "MODIFY", "EXPAND", "REDUCE", "DISABLE", "ROLLBACK", "EXPLORE"
    ]
    confidence: float = Field(ge=0, le=1)
    rollback_version: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check(self):
        if len(set(r.rule_id for r in self.rules)) != len(self.rules):
            raise ValueError("Duplicate rule ID")
        if any(
            sum(r.direction == d for r in self.rules) > SLOTS
            for d in ("solo_to_co", "co_to_solo")
        ):
            raise ValueError("At most 8 rules per direction")
        if self.action == "DISABLE" and self.rules:
            raise ValueError("DISABLE needs empty rules")
        if (self.action == "ROLLBACK") != (self.rollback_version is not None):
            raise ValueError("Specify rollback_version only for rollback")
        if self.review_after_steps > self.valid_for_steps:
            raise ValueError("Review before expiry")
        return self


def condition_error(rule):
    """Check joint physical support without changing a proposed action."""
    import math
    import operator

    needs_slip = rule.skill == "hand_slip"
    contacts = {0, 1}
    bounds = {}
    for condition in rule.conditions:
        field = condition.field
        value = condition.value
        op = condition.op
        if field == "recipient_contact":
            test = getattr(operator, op)
            contacts = {c for c in contacts if test(c, value)}
            continue
        if field == "recipient_slip_mm":
            needs_slip = True
        lo, hi = bounds.get(
            field,
            (
                -math.inf if field == "recipient_height_lag_cm" else 0.0,
                5.0 if field == "recipient_grip_n" else math.inf,
            ),
        )
        if op == "gt":
            lo = max(lo, math.nextafter(value, math.inf))
        elif op == "ge":
            lo = max(lo, value)
        elif op == "lt":
            hi = min(hi, math.nextafter(value, -math.inf))
        else:
            hi = min(hi, value)
        if lo > hi:
            return f"Empty interval for {field}"
        bounds[field] = (lo, hi)
    if not contacts:
        return "recipient_contact is binary, either 0 or 1"
    if "recipient_grip_n" in bounds:
        low, high = bounds["recipient_grip_n"]
        if high <= 1:
            contacts.discard(1)
        if low > 1:
            contacts.discard(0)
    if needs_slip and 1 not in contacts:
        return "Slip requires consecutive contact, including current contact=1"
    if not contacts:
        return "Contact requires grip above 1 N"
    if rule.skill == "hand_contact" and (needs_slip or 0 not in contacts):
        return "Contact loss vanishes on held hands. Slip needs contact."
    return None


def validate(d, version, step, cfg, groups=None):
    if d.base_version != version or d.issued_at_step != step:
        raise ValueError("Stale decision")
    if not cfg["review_min"] <= d.review_after_steps <= cfg["review_max"]:
        raise ValueError("Review interval outside limits")
    for rule in d.rules:
        reason = condition_error(rule)
        if reason:
            raise ValueError(f"{rule.rule_id}: {reason}")
    if groups is not None:
        for rule in d.rules:
            if rule.group_id not in groups:
                raise ValueError("Group has no valid donor samples")
            if not any(
                rule.frame_range[0] <= f <= rule.frame_range[1]
                for f in groups[rule.group_id]["frames"]
            ):
                raise ValueError("No evidence in frame range")
    return d
