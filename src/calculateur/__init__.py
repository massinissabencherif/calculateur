"""Statistiques appariées et verdicts du Banc d'essai."""

from .modeles import Intervalle, Resultat, Verdict
from .statistiques import (
    bootstrap_apparie,
    cas_instables,
    mcnemar_exact,
    permutation_appariee,
)
from .verdicts import verdict_non_regression, verdict_statistique

__all__ = [
    "Intervalle",
    "Resultat",
    "Verdict",
    "bootstrap_apparie",
    "cas_instables",
    "mcnemar_exact",
    "permutation_appariee",
    "verdict_non_regression",
    "verdict_statistique",
]
