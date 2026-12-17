from dataclasses import FrozenInstanceError

import pytest

from calculateur import Resultat, bootstrap_apparie, cas_instables, mcnemar_exact, permutation_appariee


def test_permutation_exacte_valeurs_connues() -> None:
    assert permutation_appariee([1] * 6).p == pytest.approx(0.03125)
    assert permutation_appariee([1] * 5).p == pytest.approx(0.0625)
    assert permutation_appariee([1] * 6).exact is True


def test_permutation_toutes_les_differences_nulles() -> None:
    resultat = permutation_appariee([0] * 6)
    assert resultat.p == 1
    assert resultat.statistique == 0


def test_permutation_monte_carlo_reproductible() -> None:
    differences = list(range(1, 17))
    premier = permutation_appariee(differences, tirages=2_000, graine=42)
    second = permutation_appariee(differences, tirages=2_000, graine=42)
    assert premier == second
    assert premier.exact is False


def test_poids_changent_la_moyenne() -> None:
    assert permutation_appariee([10, -1]).statistique == pytest.approx(4.5)
    assert permutation_appariee([10, -1], poids=[1, 20]).statistique == pytest.approx(-10 / 21)


def test_bootstrap_contient_la_moyenne_et_est_reproductible() -> None:
    premier = bootstrap_apparie([1, 2, 3, 4, 5, 6], tirages=2_000, graine=7)
    second = bootstrap_apparie([1, 2, 3, 4, 5, 6], tirages=2_000, graine=7)
    assert premier == second
    assert premier.bas <= 3.5 <= premier.haut
    assert premier.moyenne == pytest.approx(3.5)


def test_mcnemar_valeurs_connues() -> None:
    assert mcnemar_exact(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact(1, 0) == pytest.approx(1.0)
    assert mcnemar_exact(0, 0) == pytest.approx(1.0)


def test_detection_des_cas_instables() -> None:
    assert cas_instables({"stable": [1, 1], "z": [0, 1], "a": [2, 3]}) == ["a", "z"]


@pytest.mark.parametrize("appel", [
    lambda: permutation_appariee([]),
    lambda: permutation_appariee([1, float("nan")]),
    lambda: permutation_appariee([1, 2], poids=[1]),
    lambda: bootstrap_apparie([1], niveau=1),
    lambda: mcnemar_exact(-1, 0),
])
def test_entrees_invalides_refusees(appel) -> None:
    with pytest.raises(ValueError):
        appel()


def test_les_types_publics_sont_figes() -> None:
    resultat = Resultat(1, 0.5, True)
    with pytest.raises(FrozenInstanceError):
        resultat.p = 1  # type: ignore[misc]
