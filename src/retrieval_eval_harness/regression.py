"""Compare two result files and flag any metric that dropped by more than a threshold."""

from dataclasses import dataclass


@dataclass
class Change:
    dataset: str
    stage: str
    metric: str
    old: float
    new: float

    @property
    def delta(self) -> float:
        return self.new - self.old


METRICS = ("ndcg@10", "recall@100", "mrr@10")


def compare(
    old: dict, new: dict, max_drop: float, metrics: tuple[str, ...] = METRICS
) -> tuple[list[Change], list[Change], list[str]]:
    """Return (all changes, regressions, problems).

    Both inputs are result files: {"datasets": {name: {"stages": {stage: {"metrics": {...}}}}}}.
    A regression is a drop larger than max_drop (absolute, on the 0 to 1 scale). A dataset,
    stage or metric present in the old file but missing from the new one is a problem.
    """
    changes, regressions, problems = [], [], []
    for ds, old_ds in old["datasets"].items():
        new_ds = new["datasets"].get(ds)
        if new_ds is None:
            problems.append(f"dataset {ds} missing from new results")
            continue
        for stage, old_stage in old_ds["stages"].items():
            new_stage = new_ds["stages"].get(stage)
            if new_stage is None:
                problems.append(f"{ds}/{stage} missing from new results")
                continue
            for m in metrics:
                if m not in old_stage["metrics"]:
                    continue
                if m not in new_stage["metrics"]:
                    problems.append(f"{ds}/{stage}/{m} missing from new results")
                    continue
                c = Change(ds, stage, m, old_stage["metrics"][m], new_stage["metrics"][m])
                changes.append(c)
                if -c.delta > max_drop:
                    regressions.append(c)
    return changes, regressions, problems
