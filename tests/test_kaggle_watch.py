"""File d'attente Kaggle (D049) : décisions et journal, sans aucun appel réseau."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("kaggle_watch", Path("scripts/kaggle_watch.py"))
kw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kw)

T0 = 1_000_000.0
MIN = 60


@pytest.mark.parametrize("status,now,pushed,started,attendu", [
    ("QUEUED", T0 + 4 * MIN, T0, False, "attendre"),          # 4 min : on attend
    ("QUEUED", T0 + 6 * MIN, T0, False, "annuler"),           # plus de 5 min : annuler, relancer
    ("QUEUED", T0 + 9 * MIN, T0 + 6 * MIN, False, "attendre"),  # 2e tentative, 3 min
    ("QUEUED", T0 + 30 * MIN, T0 + 26 * MIN, False, "abandon"),  # t + 30 min : on arrête
    (None, T0 + 31 * MIN, T0 + 26 * MIN, False, "abandon"),    # statut illisible, même règle
    ("RUNNING", T0 + 40 * MIN, T0, False, "surveiller"),      # démarré : plus d'annulation
    ("QUEUED", T0 + 50 * MIN, T0, True, "surveiller"),        # déjà vu RUNNING : jamais annuler
    ("COMPLETE", T0 + 99 * MIN, T0, True, "fini"),
    ("ERROR", T0 + 9 * MIN, T0, True, "erreur"),
    ("CANCEL_ACKNOWLEDGED", T0 + 9 * MIN, T0, False, "annule"),
])
def test_decision(status, now, pushed, started, attendu):
    assert kw.decide(status, now, T0, pushed, started) == attendu


def test_lecture_des_sorties_kaggle():
    assert kw.parse_status('x has status "KernelWorkerStatus.QUEUED"') == "QUEUED"
    assert kw.parse_status("erreur réseau") is None
    assert kw.parse_version("Kernel version 23 successfully pushed.  Please check") == 23


def _source(tmp_path):
    src = tmp_path / "kaggle"
    src.mkdir()
    (src / "sawti_run.ipynb").write_text('{"cells": []}', encoding="utf-8")
    (src / "kernel-metadata.json").write_text(json.dumps({"enable_gpu": True}), encoding="utf-8")
    return src


def test_journal_instantane_et_rapport(tmp_path):
    src = _source(tmp_path)
    j = kw.Journal(tmp_path / "etat")
    j.new("moi/sawti-run", src, T0)
    (src / "sawti_run.ipynb").write_text('{"cells": ["changé"]}', encoding="utf-8")
    assert kw.fingerprint(j.snapshot) == j.data["empreinte"]   # instantané figé
    j.add_attempt(22, T0)
    assert j.note("QUEUED", T0 + 10) and not j.note("QUEUED", T0 + 70)  # seulement les changements
    j.note("CANCEL_ACKNOWLEDGED", T0 + 400)
    j.add_attempt(23, T0 + 420)
    j.note("RUNNING", T0 + 430)
    j.save()
    j2 = kw.Journal(tmp_path / "etat")
    assert j2.started() and len(j2.data["tentatives"]) == 2
    r = j2.report()
    assert "2 tentative(s)" in r and "version 22" in r and "version 23" in r and "RUNNING" in r


def test_relance_refusee_si_configuration_changee(tmp_path, monkeypatch):
    j = kw.Journal(tmp_path / "etat")
    j.new("moi/sawti-run", _source(tmp_path), T0)
    (j.snapshot / "kernel-metadata.json").write_text("{}", encoding="utf-8")  # ex. autre GPU
    monkeypatch.setattr(kw, "kaggle", lambda *a: pytest.fail("aucun appel réseau attendu"))
    with pytest.raises(SystemExit, match="Instantané modifié"):
        kw.push(j)


def test_surveiller_demande_l_annulation(tmp_path, monkeypatch):
    j = kw.Journal(tmp_path / "etat")
    j.new("moi/sawti-run", _source(tmp_path), T0)
    j.add_attempt(22, T0)
    j.save()
    monkeypatch.setattr(kw, "get_status", lambda k: "QUEUED")
    monkeypatch.setattr(kw.time, "time", lambda: T0 + 6 * MIN)
    args = type("A", (), {"state_dir": tmp_path / "etat", "poll": 0})()
    assert kw.cmd_surveiller(args) == kw.EXIT["annuler"]
