"""Public records used by the Python API."""

from typing import Literal, TypedDict


class Query(TypedDict):
    id: str
    text: str
    slice: str
    grades: dict[str, int]
    runs: dict[str, list[str]]


class Study(TypedDict):
    version: int
    name: str
    evidence: Literal["measured", "synthetic"]
    queries: list[Query]


Metrics = dict[str, float]


class Row(TypedDict):
    id: str
    text: str
    slice: str
    grades: dict[str, int]
    before: list[str]
    after: list[str]
    base: Metrics
    trial: Metrics
    delta: float
    unjudged: int
    judgment_range: list[float]


class Summary(TypedDict):
    n: int
    wins: int
    ties: int
    losses: int
    ci: list[float]
    lost_hits: int
    lost_upper: float
    unjudged: int
    judgment_range: list[float]
    base: Metrics
    trial: Metrics
    delta: Metrics


class Gate(TypedDict):
    status: Literal["pass", "fail", "disabled", "inconclusive"]
    margin: float
    min_queries: int
    max_lost_rate: float
    reasons: list[str]
    require_judged: bool


class Report(TypedDict):
    version: int
    name: str
    evidence: str
    sha256: str
    k: int
    baseline: str
    challenger: str
    gate: Gate
    summary: Summary
    slices: dict[str, Summary]
    rows: list[Row]


class Review(TypedDict):
    query: str
    document: str
    grade: int | None


class Queue(TypedDict):
    sha256: str
    items: list[Review]
