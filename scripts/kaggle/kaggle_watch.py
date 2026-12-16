"""File d'attente Kaggle : lancement, surveillance et relance automatiques (D049, consignes de l'agent règle 13).

Règle (t = heure du premier lancement ; réglages du 30/11/2026) :
  - QUEUED depuis plus de 15 min -> annuler puis relancer la MÊME configuration ; recommencer
    tant que le notebook n'a pas démarré, au plus 8 relances ;
  - à t + 2 h sans démarrage (ou après la 8e relance) -> annuler la dernière version, ne plus
    relancer, prévenir Amine (tentatives ; options : réessayer plus tard ou Colab Pro) ;
  - dès RUNNING : plus aucune annulation, surveillance seulement jusqu'à la fin.
Sécurités : une seule version active (relance seulement après l'annulation confirmée) ;
configuration figée au premier lancement (copie + empreinte SHA-256, donc même GPU T4) ;
chaque tentative est notée dans le journal. L'API Kaggle ne sait pas annuler : l'annulation
se fait sur kaggle.com dans Chrome (règle 11) ; ce script dit QUAND annuler.

  python scripts/kaggle/kaggle_watch.py lancer      # copie kaggle/ -> instantané figé, pousse, journal neuf
  python scripts/kaggle/kaggle_watch.py surveiller  # code 0 fini, 1 erreur, 10 à annuler et relancer, 20 abandon, 3 annulé
  python scripts/kaggle/kaggle_watch.py relancer    # après l'annulation : vérifie, repousse l'instantané
  python scripts/kaggle/kaggle_watch.py rapport     # tentatives : heure, version, statuts
Journal et instantané : kaggle/output/attente/ (hors Git).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

KERNEL = "mohamedaminebelasri7/sawti-run"
KERNEL_DIR = Path("kaggle")
STATE_DIR = Path("kaggle/output/attente")
FILES = ("sawti_run.ipynb", "kernel-metadata.json")  # la configuration poussée
QUEUE_LIMIT_S = 15 * 60     # relance après 15 min en file (D049, 30/11/2026)
TOTAL_LIMIT_S = 2 * 3600    # arrêt total à t + 2 h
MAX_RELAUNCHES = 8          # au plus 8 relances
POLL_S = 60

QUEUED, RUNNING, COMPLETE, ERROR = "QUEUED", "RUNNING", "COMPLETE", "ERROR"
CANCELLED = ("CANCEL_REQUESTED", "CANCEL_ACKNOWLEDGED")
EXIT = {"fini": 0, "erreur": 1, "annule": 3, "annuler": 10, "abandon": 20}


# ------------------------------------------------------------------ logique pure (testée)
def decide(status: str | None, now: float, t0: float, pushed_at: float, started: bool,
           relaunches: int = 0, queue_limit: float = QUEUE_LIMIT_S,
           total_limit: float = TOTAL_LIMIT_S, max_relaunches: int = MAX_RELAUNCHES) -> str:
    """Action à faire : attendre, surveiller, annuler (puis relancer), abandon, fini, erreur, annule.

    `started` : le notebook a déjà été vu en RUNNING (alors plus jamais d'annulation).
    `relaunches` : relances déjà faites (tentatives − 1).
    """
    if status == COMPLETE:
        return "fini"
    if status == ERROR:
        return "erreur"
    if status in CANCELLED:
        return "annule"
    if started or status == RUNNING:
        return "surveiller"
    if status == QUEUED or status is None:  # None : statut illisible cette fois-ci (réseau)
        if now - t0 >= total_limit:
            return "abandon"
        if now - pushed_at > queue_limit:
            return "abandon" if relaunches >= max_relaunches else "annuler"
    return "attendre"


def parse_status(text: str) -> str | None:
    m = re.search(r"KernelWorkerStatus\.([A-Z_]+)", text or "")
    return m.group(1) if m else None


def parse_version(text: str) -> int | None:
    m = re.search(r"[Vv]ersion (\d+) successfully pushed", text or "")
    return int(m.group(1)) if m else None


def fingerprint(folder: Path) -> str:
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode())
        h.update((folder / name).read_bytes())
    return h.hexdigest()


def hhmm(t: float | None) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M:%S") if t else "-"


# ------------------------------------------------------------------ journal
class Journal:
    def __init__(self, state_dir: Path = STATE_DIR):
        self.dir = Path(state_dir)
        self.path = self.dir / "journal.json"
        self.snapshot = self.dir / "instantane"
        self.data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    def new(self, kernel: str, source: Path, t0: float) -> None:
        if self.snapshot.exists():
            shutil.rmtree(self.snapshot)
        self.snapshot.mkdir(parents=True)
        for name in FILES:
            shutil.copy2(source / name, self.snapshot / name)
        self.data = {"kernel": kernel, "t0": t0, "empreinte": fingerprint(self.snapshot),
                     "tentatives": [], "fin": None}

    def add_attempt(self, version: int | None, pushed_at: float) -> None:
        self.data["tentatives"].append({"version": version, "lancee": pushed_at, "statuts": []})

    @property
    def last(self) -> dict:
        return self.data["tentatives"][-1]

    def note(self, status: str | None, t: float) -> bool:
        """Ajoute un statut s'il change ; vrai si nouveau."""
        st = self.last["statuts"]
        if status and (not st or st[-1][1] != status):
            st.append([t, status])
            return True
        return False

    def relaunches(self) -> int:
        return max(len(self.data.get("tentatives", [])) - 1, 0)

    def started(self) -> bool:
        return any(s == RUNNING for a in self.data["tentatives"] for _, s in a["statuts"])

    def report(self) -> str:
        d = self.data
        lines = [f"Kernel {d.get('kernel')} ; premier lancement t = {hhmm(d.get('t0'))} ; "
                 f"{len(d.get('tentatives', []))} tentative(s) ; fin : {d.get('fin') or 'en cours'}"]
        for i, a in enumerate(d.get("tentatives", []), 1):
            st = ", ".join(f"{hhmm(t)} {s}" for t, s in a["statuts"]) or "aucun statut lu"
            lines.append(f"  {i}. version {a['version']} lancée à {hhmm(a['lancee'])} : {st}")
        return "\n".join(lines)


# ------------------------------------------------------------------ appels Kaggle
def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle") or str(Path.home() / "AppData/Roaming/Python/Python311/Scripts/kaggle.exe")
    r = subprocess.run([exe, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "") + (r.stderr or "")


def get_status(kernel: str) -> str | None:
    return parse_status(kaggle("kernels", "status", kernel))


def push(journal: Journal) -> int:
    if fingerprint(journal.snapshot) != journal.data["empreinte"]:
        raise SystemExit("Instantané modifié : la configuration n'est plus la même, relance refusée.")
    out = kaggle("kernels", "push", "-p", str(journal.snapshot))
    version = parse_version(out)
    if version is None:
        raise SystemExit(f"Échec du push : {out.strip()[-300:]}")
    journal.add_attempt(version, time.time())
    journal.save()
    print(f"{hhmm(time.time())} version {version} poussée")
    return version


# ------------------------------------------------------------------ commandes
def cmd_lancer(a) -> int:
    j = Journal(a.state_dir)
    st = get_status(a.kernel)
    if st in (QUEUED, RUNNING):
        raise SystemExit(f"Une version est déjà active ({st}) : une seule à la fois.")
    j.new(a.kernel, Path(a.kernel_dir), time.time())
    push(j)
    return 0


def cmd_surveiller(a) -> int:
    j = Journal(a.state_dir)
    if not j.data.get("tentatives"):
        raise SystemExit("Aucun lancement dans le journal : utiliser « lancer ».")
    while True:
        now = time.time()
        st = get_status(j.data["kernel"])
        if j.note(st, now):
            j.save()
            print(f"{hhmm(now)} version {j.last['version']} {st}", flush=True)
        action = decide(st, now, j.data["t0"], j.last["lancee"], j.started(), j.relaunches())
        if action in ("annuler", "abandon"):
            if action == "abandon":
                why = ("t + 2 h" if now - j.data["t0"] >= TOTAL_LIMIT_S
                       else f"{MAX_RELAUNCHES} relances")
                j.data["fin"] = f"abandon : pas démarré ({why}) ; options : réessayer plus tard ou Colab Pro"
                j.save()
            print(f"{hhmm(now)} ACTION {action.upper()} version {j.last['version']}", flush=True)
            return EXIT[action]
        if action in ("fini", "erreur", "annule"):
            j.data["fin"] = action
            j.save()
            return EXIT[action]
        time.sleep(a.poll)


def cmd_relancer(a) -> int:
    j = Journal(a.state_dir)
    if j.data.get("fin"):
        raise SystemExit(f"Journal clos ({j.data['fin']}) : pas de relance.")
    if time.time() - j.data["t0"] >= TOTAL_LIMIT_S:
        raise SystemExit("t + 2 h dépassé : pas de relance (D049).")
    if j.relaunches() >= MAX_RELAUNCHES:
        raise SystemExit(f"{MAX_RELAUNCHES} relances déjà faites : pas de relance (D049).")
    deadline = time.time() + 180
    while True:  # l'annulation doit être prise en compte : jamais deux versions actives
        st = get_status(j.data["kernel"])
        j.note(st, time.time())
        if st in CANCELLED or st in (COMPLETE, ERROR):
            break
        if time.time() > deadline:
            j.save()
            raise SystemExit(f"Annulation non confirmée (statut {st}) : pas de relance.")
        time.sleep(10)
    if st in (COMPLETE, ERROR):
        j.data["fin"] = st.lower()
        j.save()
        raise SystemExit(f"La version a fini ({st}) : pas de relance.")
    push(j)
    return 0


def cmd_rapport(a) -> int:
    print(Journal(a.state_dir).report())
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("commande", choices=["lancer", "surveiller", "relancer", "rapport"])
    ap.add_argument("--kernel", default=KERNEL)
    ap.add_argument("--kernel-dir", default=str(KERNEL_DIR))
    ap.add_argument("--state-dir", default=str(STATE_DIR))
    ap.add_argument("--poll", type=int, default=POLL_S)
    a = ap.parse_args()
    return {"lancer": cmd_lancer, "surveiller": cmd_surveiller,
            "relancer": cmd_relancer, "rapport": cmd_rapport}[a.commande](a)


if __name__ == "__main__":
    sys.exit(main())
