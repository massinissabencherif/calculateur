"""Règles de verdict du Banc d'essai."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

import numpy as np

from .modeles import Verdict
from .statistiques import bootstrap_apparie, cas_instables, permutation_appariee


def _score_stable(scores: Sequence[float], cas: str) -> float:
    valeurs = list(scores)
    if not valeurs:
        raise ValueError(f"le cas {cas!r} ne contient aucun passage")
    if any(not isfinite(float(score)) for score in valeurs):
        raise ValueError(f"le cas {cas!r} contient un score non fini")
    return float(valeurs[0])


def verdict_non_regression(
    champion: Mapping[str, Sequence[float]],
    challenger: Mapping[str, Sequence[float]],
) -> Verdict:
    """Applique la règle de dominance aux scores binaires stables."""

    instables = sorted(set(cas_instables(champion)) | set(cas_instables(challenger)))
    if instables:
        return Verdict(
            "instable",
            ["Décision bloquée : les cas suivants varient entre les passages : " + ", ".join(instables) + "."],
            {"cas_instables": instables, "cas_gagnes": [], "cas_perdus": []},
        )

    gagnes: list[str] = []
    perdus: list[str] = []
    for nom in sorted(set(champion) | set(challenger)):
        reussi_champion = _score_stable(champion[nom], nom) >= 0.5 if nom in champion else False
        reussi_challenger = _score_stable(challenger[nom], nom) >= 0.5 if nom in challenger else False
        if reussi_challenger and not reussi_champion:
            gagnes.append(nom)
        elif reussi_champion and not reussi_challenger:
            perdus.append(nom)

    details = {"cas_instables": [], "cas_gagnes": gagnes, "cas_perdus": perdus}
    if perdus:
        return Verdict(
            "rejeter",
            [f"Le challenger perd {len(perdus)} cas auparavant réussi par le champion : " + ", ".join(perdus) + "."],
            details,
        )
    if gagnes:
        return Verdict(
            "promouvoir",
            [f"Le challenger ne régresse sur aucun cas et gagne {len(gagnes)} cas : " + ", ".join(gagnes) + "."],
            details,
        )
    return Verdict(
        "equivalents",
        ["Les deux concurrents réussissent exactement les mêmes cas."],
        details,
    )


def _moyennes_par_cas(
    passages: Mapping[str, Sequence[float]], cas: Sequence[str]
) -> np.ndarray:
    moyennes: list[float] = []
    for nom in cas:
        valeurs = np.asarray(passages[nom], dtype=float)
        if valeurs.ndim != 1 or valeurs.size == 0:
            raise ValueError(f"le cas {nom!r} doit contenir au moins un passage")
        if not np.all(np.isfinite(valeurs)):
            raise ValueError(f"le cas {nom!r} contient un score non fini")
        moyennes.append(float(np.mean(valeurs)))
    return np.asarray(moyennes)


def verdict_statistique(
    champion: Mapping[str, Sequence[float]],
    challenger: Mapping[str, Sequence[float]],
    sens: str,
    poids: Sequence[float] | None,
    gain_minimal: float,
    garde_fous_ok: bool,
    alpha: float = 0.05,
    graine: int = 0,
) -> Verdict:
    """Compare les moyennes par cas avec permutation et bootstrap appariés."""

    if sens not in {"max", "min"}:
        raise ValueError("sens doit valoir 'max' ou 'min'")
    if set(champion) != set(challenger):
        raise ValueError("champion et challenger doivent contenir les mêmes cas")
    if not champion:
        raise ValueError("au moins un cas est requis")
    if not isfinite(float(gain_minimal)) or gain_minimal < 0:
        raise ValueError("gain_minimal doit être un nombre fini positif ou nul")
    if not 0 < alpha < 1:
        raise ValueError("alpha doit être strictement compris entre 0 et 1")
    if not isinstance(garde_fous_ok, bool):
        raise ValueError("garde_fous_ok doit être un booléen")

    cas = list(champion)
    scores_champion = _moyennes_par_cas(champion, cas)
    scores_challenger = _moyennes_par_cas(challenger, cas)
    differences = scores_challenger - scores_champion if sens == "max" else scores_champion - scores_challenger
    permutation = permutation_appariee(differences, poids=poids, graine=graine)
    intervalle = bootstrap_apparie(differences, poids=poids, graine=graine)
    cas_gagnes = [nom for nom, difference in zip(cas, differences) if difference > 0]
    cas_perdus = [nom for nom, difference in zip(cas, differences) if difference < 0]
    details = {
        "p": permutation.p,
        "intervalle": intervalle,
        "nombre_cas": len(cas),
        "cas_gagnes": cas_gagnes,
        "cas_perdus": cas_perdus,
    }
    resume = (
        f"Gain moyen orienté : {intervalle.moyenne:.6g} ; p = {permutation.p:.6g} ; "
        f"intervalle à 95 % [{intervalle.bas:.6g}, {intervalle.haut:.6g}]."
    )
    if len(cas) < 6:
        return Verdict(
            "indecis",
            [f"Seulement {len(cas)} cas : il en faut au moins 6 pour rendre un verdict statistique.", resume],
            details,
        )
    if permutation.p < alpha and intervalle.moyenne < 0:
        return Verdict("rejeter", ["La perte du challenger est statistiquement significative.", resume], details)
    if permutation.p < alpha and intervalle.moyenne > 0 and intervalle.bas >= gain_minimal:
        if not garde_fous_ok:
            return Verdict(
                "indecis",
                ["Le gain statistique est suffisant, mais un garde-fou est violé : la promotion est bloquée.", resume],
                details,
            )
        return Verdict(
            "promouvoir",
            [f"Le gain est significatif et sa borne basse atteint le gain minimal de {gain_minimal:.6g}.", resume],
            details,
        )
    return Verdict(
        "indecis",
        ["Les données ne démontrent ni un gain suffisant ni une perte significative.", resume],
        details,
    )
