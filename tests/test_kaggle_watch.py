"""File d'attente Kaggle (D049) : décisions et journal, sans aucun appel réseau."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("kaggle_watch", Path("scripts/kaggle/kaggle_watch.py"))
kw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kw)

T0 = 1_000_000.0
MIN = 60


@pytest.mark.parametrize("status,now,pushed,started,relances,attendu", [
    ("QUEUED", T0 + 14 * MIN, T0, False, 0, "attendre"),           # 14 min : on attend
    ("QUEUED", T0 + 16 * MIN, T0, False, 0, "annuler"),            # plus de 15 min : annuler, relancer
    ("QUEUED", T0 + 30 * MIN, T0 + 16 * MIN, False, 1, "attendre"),  # 2e tentative, 14 min
    ("QUEUED", T0 + 119 * MIN, T0 + 100 * MIN, False, 6, "annuler"),
    ("QUEUED", T0 + 120 * MIN, T0 + 110 * MIN, False, 7, "abandon"),  # t + 2 h : on arrête
    (None, T0 + 121 * MIN, T0 + 110 * MIN, False, 7, "abandon"),    # statut illisible, même règle
    ("QUEUED", T0 + 100 * MIN, T0 + 80 * MIN, False, 8, "abandon"),  # déjà 8 relances
    ("QUEUED", T0 + 90 * MIN, T0 + 80 * MIN, False, 8, "attendre"),  # 8 relances, 10 min : on attend
    ("RUNNING", T0 + 40 * MIN, T0, False, 0, "surveiller"),         # démarré : plus d'annulation
    ("QUEUED", T0 + 200 * MIN, T0, True, 0, "surveiller"),          # déjà vu RUNNING : jamais annuler
    ("COMPLETE", T0 + 99 * MIN, T0, True, 0, "fini"),
    ("ERROR", T0 + 9 * MIN, T0, True, 0, "erreur"),
    ("CANCEL_ACKNOWLEDGED", T0 + 9 * MIN, T0, False, 0, "annule"),
])
def test_decision(status, now, pushed, started, relances, attendu):
    assert kw.decide(status, now, T0, pushed, started, relances) == attendu


def test_reglages_d049():
    assert kw.QUEUE_LIMIT_S == 15 * MIN and kw.TOTAL_LIMIT_S == 120 * MIN and kw.MAX_RELAUNCHES == 8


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
    assert j2.started() and len(j2.data["tentatives"]) == 2 and j2.relaunches() == 1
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
    monkeypatch.setattr(kw.time, "time", lambda: T0 + 16 * MIN)
    args = type("A", (), {"state_dir": tmp_path / "etat", "poll": 0})()
    assert kw.cmd_surveiller(args) == kw.EXIT["annuler"]
