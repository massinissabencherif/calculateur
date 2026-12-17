"""Types publics du Calculateur."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class Resultat:
    statistique: float
    p: float
    exact: bool


@dataclass(frozen=True)
class Intervalle:
    bas: float
    haut: float
    moyenne: float


Decision = Literal["promouvoir", "rejeter", "equivalents", "indecis", "instable"]


@dataclass(frozen=True)
class Verdict:
    decision: Decision
    explications: list[str]
    details: dict[str, Any]
