import pytest

from calculateur import verdict_non_regression, verdict_statistique


def test_non_regression_promotion() -> None:
    verdict = verdict_non_regression({"a": [1, 1], "b": [0, 0]}, {"b": [1], "a": [1]})
    assert verdict.decision == "promouvoir"
    assert verdict.details["cas_gagnes"] == ["b"]


def test_non_regression_rejet_equivalence_absence_et_instabilite() -> None:
    assert verdict_non_regression({"a": [1], "b": [0]}, {"a": [0], "b": [1]}).decision == "rejeter"
    assert verdict_non_regression({"a": [0.5]}, {"a": [1]}).decision == "equivalents"
    assert verdict_non_regression({"a": [1]}, {}).decision == "rejeter"
    instable = verdict_non_regression({"a": [1, 0]}, {"a": [1, 1], "b": [0, 1]})
    assert instable.decision == "instable"
    assert instable.details["cas_instables"] == ["a", "b"]


def test_non_regression_un_cas_nouveau_est_un_gain() -> None:
    verdict = verdict_non_regression({}, {"nouveau": [1, 1]})
    assert verdict.decision == "promouvoir"
    assert verdict.details["cas_gagnes"] == ["nouveau"]


def _scores(valeur: float, nombre: int = 6) -> dict[str, list[float]]:
    return {f"cas-{indice}": [valeur, valeur] for indice in range(nombre)}


def test_statistique_moins_de_six_cas_est_indecis() -> None:
    verdict = verdict_statistique(_scores(0, 5), _scores(1, 5), "max", None, 0, True)
    assert verdict.decision == "indecis"
    assert verdict.details["p"] == pytest.approx(0.0625)


def test_statistique_promotion_garde_fou_et_gain_minimal() -> None:
    assert verdict_statistique(_scores(0), _scores(1), "max", None, 0.5, True).decision == "promouvoir"
    assert verdict_statistique(_scores(0), _scores(1), "max", None, 0, False).decision == "indecis"
    assert verdict_statistique(_scores(0), _scores(1), "max", None, 1.01, True).decision == "indecis"


def test_statistique_rejet_et_sens_min() -> None:
    assert verdict_statistique(_scores(1), _scores(0), "max", None, 0, True).decision == "rejeter"
    verdict = verdict_statistique(_scores(10), _scores(9), "min", None, 0, True)
    assert verdict.decision == "promouvoir"
    assert verdict.details["intervalle"].moyenne == pytest.approx(1)


def test_statistique_moyenne_les_passages() -> None:
    champion = {f"c{i}": [0, 2] for i in range(6)}
    challenger = {f"c{i}": [2, 4] for i in range(6)}
    verdict = verdict_statistique(champion, challenger, "max", None, 0, True)
    assert verdict.details["intervalle"].moyenne == pytest.approx(2)


def test_statistique_poids_changent_le_gain_moyen() -> None:
    champion = {f"c{i}": [0] for i in range(6)}
    challenger = {"c0": [10], **{f"c{i}": [-1] for i in range(1, 6)}}
    sans = verdict_statistique(champion, challenger, "max", None, 0, True)
    avec = verdict_statistique(champion, challenger, "max", [1, 20, 20, 20, 20, 20], 0, True)
    assert sans.details["intervalle"].moyenne > 0
    assert avec.details["intervalle"].moyenne < 0


def test_statistique_differences_nulles() -> None:
    verdict = verdict_statistique(_scores(1), _scores(1), "max", None, 0, True)
    assert verdict.decision == "indecis"
    assert verdict.details["p"] == 1


def test_statistique_exige_les_memes_cas() -> None:
    with pytest.raises(ValueError, match="mêmes cas"):
        verdict_statistique({"a": [1]}, {"b": [1]}, "max", None, 0, True)
