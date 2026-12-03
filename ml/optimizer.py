"""Prescriptive solver: pick the cheapest mitigation plans for a predicted delay.

Formulation (mixed-integer LP solved with ``scipy.optimize.milp``)::

    x_i in [0, cap_i]   share of the shipment volume handled by action i
    y_i in {0, 1}       action i is part of the plan
    min_share*y_i <= x_i <= cap_i*y_i
    sum_i x_i = 1                        (all volume is covered by some action)
    sum_i y_i <= MAX_ACTIONS_PER_PLAN
    sum_i cost_i*calib_i*x_i <= budget   (HARD budget cap)
    sum_i residual_i*x_i <= max_delay    (expected residual delay)

    minimise  sum_i (cost_i*calib_i + daily_delay_penalty*residual_i) * x_i

where ``residual_i`` is the expected residual delay (days) if the whole volume
used action i, derived from ``expected = predicted_delay_days * delay_probability``.
Top-k distinct plans are produced by re-solving with "no-good" cuts on ``y``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

MAX_ACTIONS_PER_PLAN = 2
MIN_SHARE = 0.25  # an action in a plan handles at least 25% of the volume
_TOL = 0.006  # tighten constraints so 2-decimal rounding can never break them


@dataclass(frozen=True)
class Action:
    key: str
    label: str
    description: str
    fixed_cost: float = 0.0  # USD for 100% of the volume
    order_value_rate: float = 0.0  # extra cost as a fraction of order_value (100% volume)
    delay_reduction: float = 0.0  # fraction of the expected delay removed
    flat_days_saved: float = 0.0  # additional fixed days removed
    capacity: float = 1.0  # max share of the volume this action can handle

    def cost(self, order_value: float) -> float:
        return self.fixed_cost + self.order_value_rate * order_value

    def residual_days(self, expected_delay: float) -> float:
        return max(0.0, expected_delay * (1.0 - self.delay_reduction) - self.flat_days_saved)


ACTIONS: dict[str, Action] = {
    "air_freight": Action(
        key="air_freight",
        label="Air Freight",
        description="Re-route the shipment by air: fastest recovery, highest spend (~$15k).",
        fixed_cost=15000.0,
        delay_reduction=0.9,
    ),
    "secondary_supplier": Action(
        key="secondary_supplier",
        label="Secondary Supplier",
        description="Source from a qualified backup supplier at a ~10% price premium; covers at most 60% of volume.",
        order_value_rate=0.10,
        delay_reduction=0.7,
        capacity=0.6,
    ),
    "split_shipment": Action(
        key="split_shipment",
        label="Split Shipment",
        description="Split the order and ship the ready portion early on a faster lane.",
        fixed_cost=4500.0,
        delay_reduction=0.45,
    ),
    "expedite_customs": Action(
        key="expedite_customs",
        label="Expedite Customs",
        description="Pay for priority customs brokerage: cheap, saves about two days.",
        fixed_cost=1200.0,
        flat_days_saved=2.0,
    ),
    "delay_launch": Action(
        key="delay_launch",
        label="Delay Launch",
        description="Accept the delay: no mitigation spend, the launch slips by the full delay.",
    ),
}
ACTION_KEYS = list(ACTIONS)


@dataclass
class Constraints:
    budget: float = 20000.0  # HARD cap on action spend (USD)
    max_delay_days: float = 7.0  # max acceptable residual delay (days)
    daily_delay_penalty: float = 2500.0  # cost of each residual delay day (USD)
    order_value: float = 100000.0  # scales cost of premium sourcing


def _expected_delay(predicted_delay_days: float, delay_probability: float) -> float:
    probability = min(max(float(delay_probability), 0.0), 1.0)
    return max(float(predicted_delay_days), 0.0) * probability


def baseline_cost(predicted_delay_days: float, delay_probability: float, constraints: Constraints) -> float:
    """Cost of doing nothing: the full expected delay at the daily penalty."""
    expected = _expected_delay(predicted_delay_days, delay_probability)
    return round(expected * constraints.daily_delay_penalty, 2)


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _plan_label(actions: list[dict]) -> str:
    if len(actions) == 1:
        return actions[0]["label"]
    return " + ".join(f"{a['label']} ({a['share'] * 100:.0f}%)" for a in actions)


def _rationale(option: dict, expected: float, baseline: float) -> str:
    keys = {a["key"] for a in option["actions"]}
    spend = option["action_cost"]
    residual = option["expected_delay_days"]
    if keys == {"delay_launch"}:
        return (
            f"Spend nothing and accept the full expected delay of {residual:.1f} days; "
            f"the launch slips and absorbs {_money(option['delay_penalty_cost'])} of delay cost."
        )
    net = baseline - option["total_cost"]
    trade = "net saving" if net >= 0 else "net extra cost"
    text = (
        f"Pay {_money(spend)} to cut the expected delay from {expected:.1f} to {residual:.1f} days "
        f"(saves {option['days_saved']:.1f} days, avoiding "
        f"{_money(baseline - option['delay_penalty_cost'])} of delay penalty) -- "
        f"{trade} of {_money(abs(net))} versus doing nothing."
    )
    if "delay_launch" in keys:
        text += " Part of the volume simply waits, trading speed for lower spend."
    elif spend >= 0.7 * max(option.get("_budget", spend), 1.0):
        text += " Fastest recovery, but uses most of the budget."
    return text


def prescribe(
    predicted_delay_days: float,
    delay_probability: float,
    constraints: Constraints,
    calibration: dict[str, float] | None = None,
    top_k: int = 3,
) -> list[dict]:
    """Return up to ``top_k`` distinct, budget-feasible plans ranked by total cost."""
    calibration = calibration or {}
    expected = _expected_delay(predicted_delay_days, delay_probability)
    budget = float(constraints.budget)
    max_delay = float(constraints.max_delay_days)
    penalty = float(constraints.daily_delay_penalty)
    if top_k <= 0 or budget < 0 or max_delay < 0:
        return []

    n = len(ACTION_KEYS)
    costs = np.array(
        [ACTIONS[k].cost(constraints.order_value) * max(float(calibration.get(k, 1.0)), 0.0) for k in ACTION_KEYS]
    )
    residuals = np.array([ACTIONS[k].residual_days(expected) for k in ACTION_KEYS])
    caps = np.array([ACTIONS[k].capacity for k in ACTION_KEYS])

    objective = np.concatenate([costs + penalty * residuals, np.zeros(n)])
    eye = np.eye(n)
    rows = [
        (np.concatenate([np.ones(n), np.zeros(n)]), 1.0, 1.0),  # sum x = 1
        (np.concatenate([np.zeros(n), np.ones(n)]), 1.0, MAX_ACTIONS_PER_PLAN),  # 1..2 actions
        (np.concatenate([costs, np.zeros(n)]), -np.inf, max(0.0, budget - _TOL)),  # budget
        (np.concatenate([residuals, np.zeros(n)]), -np.inf, max(0.0, max_delay - _TOL)),  # delay
    ]
    linking = [
        LinearConstraint(np.hstack([eye, -np.diag(caps)]), -np.inf, 0.0),  # x <= cap*y
        LinearConstraint(np.hstack([eye, -MIN_SHARE * eye]), 0.0, np.inf),  # x >= min*y
    ]
    bounds = Bounds(np.zeros(2 * n), np.concatenate([caps, np.ones(n)]))
    integrality = np.concatenate([np.zeros(n), np.ones(n)])

    options: list[dict] = []
    cuts: list[tuple[np.ndarray, float]] = []
    max_iterations = top_k + 10
    for _ in range(max_iterations):
        if len(options) >= top_k:
            break
        a = np.array([r[0] for r in rows] + [c[0] for c in cuts])
        lb = np.array([r[1] for r in rows] + [-np.inf for _ in cuts])
        ub = np.array([r[2] for r in rows] + [c[1] for c in cuts])
        result = milp(
            objective,
            constraints=[LinearConstraint(a, lb, ub), *linking],
            bounds=bounds,
            integrality=integrality,
        )
        if result.status != 0 or result.x is None:
            break  # infeasible / no more plans
        x = np.clip(result.x[:n], 0.0, None)
        pattern = result.x[n:] > 0.5
        # No-good cut on the exact y pattern: the next plan must use a different action set.
        cut = np.concatenate([np.zeros(n), np.where(pattern, 1.0, -1.0)])
        cuts.append((cut, float(pattern.sum()) - 1.0))

        active = [i for i in range(n) if pattern[i] and x[i] > 1e-9]
        total_share = sum(x[i] for i in active)
        if not active or total_share <= 0:
            continue
        shares = {i: x[i] / total_share for i in active}
        action_cost = round(float(sum(costs[i] * shares[i] for i in active)), 2)
        residual = round(float(sum(residuals[i] * shares[i] for i in active)), 2)
        if action_cost > budget or residual > max_delay:
            continue  # numerical guard: never return a constraint-violating plan
        delay_penalty_cost = round(residual * penalty, 2)
        actions = [
            {"key": ACTION_KEYS[i], "label": ACTIONS[ACTION_KEYS[i]].label, "share": round(float(shares[i]), 4)}
            for i in sorted(active, key=lambda i: -shares[i])
        ]
        option = {
            "rank": 0,
            "label": _plan_label(actions),
            "actions": actions,
            "action_cost": action_cost,
            "expected_delay_days": residual,
            "days_saved": round(max(expected - residual, 0.0), 2),
            "delay_penalty_cost": delay_penalty_cost,
            "total_cost": round(action_cost + delay_penalty_cost, 2),
            "within_budget": True,
            "_budget": budget,
        }
        option["rationale"] = _rationale(option, expected, expected * penalty)
        del option["_budget"]
        options.append(option)

    options.sort(key=lambda o: (o["total_cost"], o["action_cost"]))
    for rank, option in enumerate(options, start=1):
        option["rank"] = rank
    return options
