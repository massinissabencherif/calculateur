"""Statistiques appariées utilisées par le Banc d'essai."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product
from math import isfinite

import numpy as np
from scipy.stats import binomtest

from .modeles import Intervalle, Resultat


def _donnees(
    differences: Sequence[float], poids: Sequence[float] | None
) -> tuple[np.ndarray, np.ndarray]:
    valeurs = np.asarray(differences, dtype=float)
    if valeurs.ndim != 1 or valeurs.size == 0:
        raise ValueError("differences doit être une séquence non vide")
    if not np.all(np.isfinite(valeurs)):
        raise ValueError("les différences doivent être finies")
    if poids is None:
        ponderations = np.ones(valeurs.size, dtype=float)
    else:
        ponderations = np.asarray(poids, dtype=float)
        if ponderations.ndim != 1 or ponderations.size != valeurs.size:
            raise ValueError("poids doit avoir la même longueur que differences")
        if not np.all(np.isfinite(ponderations)):
            raise ValueError("les poids doivent être finis")
        if np.any(ponderations <= 0):
            raise ValueError("les poids doivent être strictement positifs")
    return valeurs, ponderations


def _moyenne_ponderee(valeurs: np.ndarray, poids: np.ndarray) -> float:
    return float(np.average(valeurs, weights=poids))


def permutation_appariee(
    differences: Sequence[float],
    poids: Sequence[float] | None = None,
    tirages: int = 10_000,
    graine: int = 0,
) -> Resultat:
    """Test bilatéral par retournement des signes des différences."""

    valeurs, ponderations = _donnees(differences, poids)
    if not isinstance(tirages, int) or isinstance(tirages, bool) or tirages <= 0:
        raise ValueError("tirages doit être un entier strictement positif")
    observee = _moyenne_ponderee(valeurs, ponderations)
    if np.all(valeurs == 0):
        return Resultat(0.0, 1.0, valeurs.size <= 15)

    seuil = abs(observee)
    tolerance = np.finfo(float).eps * max(1.0, seuil) * 8
    if valeurs.size <= 15:
        statistiques = (
            _moyenne_ponderee(valeurs * np.asarray(signes), ponderations)
            for signes in product((-1.0, 1.0), repeat=valeurs.size)
        )
        extremes = sum(abs(stat) >= seuil - tolerance for stat in statistiques)
        return Resultat(observee, float(extremes / (2 ** valeurs.size)), True)

    generateur = np.random.default_rng(graine)
    extremes = 0
    restants = tirages
    while restants:
        taille = min(restants, 10_000)
        signes = generateur.integers(0, 2, size=(taille, valeurs.size)) * 2 - 1
        statistiques = (signes * valeurs) @ ponderations / ponderations.sum()
        extremes += int(np.count_nonzero(np.abs(statistiques) >= seuil - tolerance))
        restants -= taille
    return Resultat(observee, float((extremes + 1) / (tirages + 1)), False)


def bootstrap_apparie(
    differences: Sequence[float],
    poids: Sequence[float] | None = None,
    niveau: float = 0.95,
    tirages: int = 10_000,
    graine: int = 0,
) -> Intervalle:
    """Intervalle percentile sur la moyenne pondérée des paires."""

    valeurs, ponderations = _donnees(differences, poids)
    if not 0 < niveau < 1:
        raise ValueError("niveau doit être strictement compris entre 0 et 1")
    if not isinstance(tirages, int) or isinstance(tirages, bool) or tirages <= 0:
        raise ValueError("tirages doit être un entier strictement positif")

    generateur = np.random.default_rng(graine)
    moyennes = np.empty(tirages, dtype=float)
    restants = tirages
    debut = 0
    while restants:
        taille = min(restants, 10_000)
        indices = generateur.integers(0, valeurs.size, size=(taille, valeurs.size))
        valeurs_tirees = valeurs[indices]
        poids_tires = ponderations[indices]
        moyennes[debut : debut + taille] = np.sum(
            valeurs_tirees * poids_tires, axis=1
        ) / np.sum(poids_tires, axis=1)
        debut += taille
        restants -= taille
    risque = 1 - niveau
    bas, haut = np.quantile(moyennes, [risque / 2, 1 - risque / 2])
    return Intervalle(float(bas), float(haut), _moyenne_ponderee(valeurs, ponderations))


def mcnemar_exact(gagnes: int, perdus: int) -> float:
    """P-valeur bilatérale binomiale exacte de McNemar."""

    for nom, valeur in (("gagnes", gagnes), ("perdus", perdus)):
        if not isinstance(valeur, int) or isinstance(valeur, bool) or valeur < 0:
            raise ValueError(f"{nom} doit être un entier positif ou nul")
    discordants = gagnes + perdus
    if discordants == 0:
        return 1.0
    return float(binomtest(gagnes, discordants, p=0.5).pvalue)


def cas_instables(passages: Mapping[str, Sequence[float]]) -> list[str]:
    """Liste triée des cas dont les scores varient entre passages."""

    instables: list[str] = []
    for cas, scores in passages.items():
        valeurs = list(scores)
        if not valeurs:
            raise ValueError(f"le cas {cas!r} ne contient aucun passage")
        if any(not isfinite(float(score)) for score in valeurs):
            raise ValueError(f"le cas {cas!r} contient un score non fini")
        if any(score != valeurs[0] for score in valeurs[1:]):
            instables.append(cas)
    return sorted(instables)
