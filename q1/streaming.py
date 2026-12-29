from dataclasses import dataclass, field


@dataclass
class StreamingHysteresis:
    beta: float
    on: float
    off: float
    persistence: int
    score: float = field(init=False, default=0.0)
    active: bool = field(init=False, default=False)
    count: int = field(init=False, default=0)

    def __post_init__(self):
        if not (
            0 < self.beta <= 1
            and 0 <= self.off < self.on <= 1
            and self.persistence >= 1
        ):
            raise ValueError("Invalid hysteresis parameters")

    def step(self, p):
        if not 0 <= p <= 1:
            raise ValueError(p)
        self.score = self.beta * p + (1 - self.beta) * self.score
        if self.active:
            if self.score <= self.off:
                self.active = False
        else:
            self.count = self.count + 1 if self.score >= self.on else 0
            if self.count >= self.persistence:
                self.active = True
                self.count = 0
        return self.active
