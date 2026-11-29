import math
from dataclasses import asdict, dataclass


SCHEDULER_NAMES = ("constant", "cosine", "log")


@dataclass(frozen=True)
class UpdateLRSchedule:
    name: str
    base_lr: float
    min_lr: float
    log_strength: float
    start_step: int
    total_steps: int

    def lr_at(self, completed_steps: int) -> float:
        elapsed = completed_steps - self.start_step
        if self.name == "constant" or elapsed <= 0:
            return self.base_lr
        if elapsed >= self.total_steps - 1:
            return self.min_lr

        progress = elapsed / (self.total_steps - 1)
        if self.name == "cosine":
            fraction = (1.0 + math.cos(math.pi * progress)) / 2.0
        else:
            fraction = 1.0 - math.log1p(self.log_strength * progress) / math.log1p(self.log_strength)
        return self.min_lr + (self.base_lr - self.min_lr) * fraction

    def state_dict(self) -> dict:
        return asdict(self)


def build_lr_schedule(config: dict, remaining_steps: int, completed_steps: int, saved_state=None) -> UpdateLRSchedule:
    options = config.get("scheduler", {})
    name = str(options.get("name", "constant")).lower()
    if name not in SCHEDULER_NAMES:
        raise ValueError(f"Unknown scheduler.name: {name}. Choose {'/'.join(SCHEDULER_NAMES)}")

    base_lr = float(config["optimizer"]["lr"])
    min_lr = base_lr if name == "constant" else float(options.get("min_lr", 1e-6))
    log_strength = float(options.get("log_strength", 9.0)) if name == "log" else 9.0
    if not math.isfinite(base_lr) or not 0 <= min_lr <= base_lr:
        raise ValueError("Learning rates must satisfy 0 <= scheduler.min_lr <= optimizer.lr")
    if not math.isfinite(log_strength) or log_strength <= 0:
        raise ValueError("scheduler.log_strength must be finite and greater than zero")

    parameters = dict(name=name, base_lr=base_lr, min_lr=min_lr, log_strength=log_strength)
    if saved_state and all(saved_state.get(key) == value for key, value in parameters.items()):
        # Keep the original decay horizon when continuing the same schedule.
        return UpdateLRSchedule(**parameters, start_step=saved_state["start_step"], total_steps=saved_state["total_steps"])
    return UpdateLRSchedule(**parameters, start_step=completed_steps, total_steps=max(1, remaining_steps))
