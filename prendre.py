"""prendre(case, prise) : point d'entree unique de la saisie.

    import prendre
    r = prendre.prendre(2, prendre.PRISES["flacon"])
    print(r["etat"])        # "ok" ou une cause d'echec explicite

    python3 prendre.py                 # les sept cases du banc
    python3 prendre.py 2 flacon --vue  # une case, un objet, avec le viewer

Signature
---------
`case` est un numero de compartiment, pas un objet. C'est la vision qui dit
quel objet est dans quelle case, et c'est le plateau qui dit ou est la case.
`prise` est la fiche de l'objet : diametre de prehension, demi hauteur,
hauteur de prise, marge, direction d'approche, roulis du poignet. Un
dictionnaire par reference d'objet, PRISES ci-dessous.

Pourquoi la pose vient du compartiment et pas de l'objet
--------------------------------------------------------
Le banc lisait jusqu'ici la position vraie de l'objet dans la scene MuJoCo.
Cette information n'existe pas sur le robot : il n'y a que la pose du
compartiment, connue par construction parce que le plateau est sangle au
torse, et la fiche de l'objet. Du code qui plannifie depuis la pose vraie
valide donc quelque chose qui ne tournera jamais mercredi.

`pose_case` reconstruit donc le centre de l'objet depuis le site du
compartiment et la demi hauteur declaree, exactement comme `build_scene.py`
place les objets. Verifie : l'ecart avec la position vraie est nul sur les
sept cases du banc, et les verdicts sont identiques. Le cout est que la
tolerance au mauvais placement d'un objet dans sa case est maintenant
mesurable, au lieu d'etre masquee.

Etats renvoyes
--------------
    ok                 objet en main
    case_inconnue      numero de case hors du plateau et de la ceinture
    hors_plage_main    diametre hors de ce que la main peut empoigner
    ik_inatteignable   le bras ne peut pas se placer, erreur en mm fournie
    pas_de_contact     trajectoire jouee, main vide a l'arrivee
    objet_perdu        contact mais objet renverse ou retombe (mesure de banc)

Chaque etape sort une cause, jamais un simple faux : la machine a etats doit
pouvoir dire a l'operateur ce qui a rate.
"""
from dataclasses import dataclass, asdict
import sys
import numpy as np
import mujoco
import tars as T

# Enfoncement de l'objet dans un compartiment et jeu de pose, reprises de
# build_scene.py. Si la geometrie du plateau change, c'est le seul couplage.
CREUX = 0.010
JEU = 0.001

SEUIL_IK = 0.010        # au-dela, la pose n'est pas atteinte
SEUIL_LEVEE = 0.050     # levee minimale pour parler de prise, en metres
SEUIL_INCL = 25.0       # inclinaison maxi de l'objet en main, en degres

# Numero de case vers site. Les sites sont solidaires du plateau et de la
# ceinture, donc leur pose est connue par construction des deux cotes.
CASES = {1: "comp_1", 2: "comp_2", 3: "comp_3", 4: "comp_4",
         11: "ceint_1", 12: "ceint_2", 13: "ceint_3"}


@dataclass
class Prise:
    """Fiche de prise d'une reference d'objet. Tout ce que la saisie doit
    savoir de l'objet, et rien de ce que seule la simulation connait."""
    diam: float                 # diametre de prehension, m
    demi_h: float               # demi hauteur, m, fixe les hauteurs de survol
    dzg: float = 0.03           # hauteur de prise au-dessus du centre, m
    marge: float = 0.008        # marge laterale a l'approche, m
    approche: str = "lateral"   # "lateral" ou "epaule"
    roulis: float = 0.0         # roulis de la main autour de l'axe des doigts
    poche: tuple = None         # (dx, dy, dz) mesure avec carte.py, optionnel
    serrage: float = 0.0        # surplus de fermeture, 0 = valeur globale


def prises_du_banc():
    """Fiches des objets du banc, reconstituees depuis config.py pour qu'il n'y
    ait pas deux jeux de valeurs qui derivent l'un de l'autre."""
    return {n: Prise(**T.prise_de_config(n)) for n in T.DIAM}


PRISES = prises_du_banc()

# Case ou se trouve chaque objet du banc, pour les essais. En vrai c'est la
# vision qui fournit ce lien.
CASE_DE = {"bistouri": 1, "gaze": 4, "garrot": 3, "flacon": 2,
           "canette_1": 11, "canette_2": 12, "canette_3": 13}


def pose_case(case, prise):
    """Centre nominal de l'objet dans la case, en repere monde. None si la case
    n'existe pas. Aucune lecture de la pose vraie de l'objet."""
    nom = CASES.get(case)
    if nom is None:
        return None
    s = T.sid(nom)
    if s < 0:
        return None
    mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
    mujoco.mj_forward(T.M, T.D)
    p = T.D.site_xpos[s].copy()
    creux = CREUX if nom.startswith("comp") else 0.0
    return np.array([p[0], p[1], p[2] - creux + prise.demi_h + JEU])


def prendre(case, prise, vue=False, objet=None, apres_reset=None):
    """Saisit l'objet de la case. `objet` est optionnel et sert uniquement a la
    mesure de banc, levee et inclinaison ; sans lui le verdict est le contact.
    `apres_reset` est un crochet de banc pour decaler l'objet, voir campagne.py."""
    pos = pose_case(case, prise)
    if pos is None:
        return dict(etat="case_inconnue", case=case)
    pl = T.plan_prise(pos, asdict(prise))
    base = dict(case=case, objet=objet, side=pl["side"])
    if not pl["ok"]:
        return dict(base, etat="hors_plage_main", detail=pl["etat"])
    base.update(err_mm=pl["err"] * 1000.0,
                ori_deg=float(np.degrees(pl["erro"])))
    if pl["err"] > SEUIL_IK:
        return dict(base, etat="ik_inatteignable")
    r = T.executer(pl, vue=vue, objet=objet, apres_reset=apres_reset)
    base.update(contact=r["contact"], pts=r["pts"], touche=r["touche"])
    if not r["contact"]:
        return dict(base, etat="pas_de_contact")
    if objet is not None:
        base.update(levee_mm=r["levee"] * 1000.0, incl=r["incl"])
        if r["pts"] == 0 or r["levee"] < SEUIL_LEVEE or r["incl"] > SEUIL_INCL:
            return dict(base, etat="objet_perdu")
    return dict(base, etat="ok")


if __name__ == "__main__":
    vue = "--vue" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if len(args) == 2:
        essais = [(int(args[0]), args[1])]
    else:
        essais = [(CASE_DE[n], n) for n in T.DIAM]
    print(f"{'case':6}{'objet':11}{'bras':7}{'ecart_nominal_mm':>18}{'err_mm':>8}"
          f"{'ori_deg':>9}{'levee_mm':>10}{'incl':>7}{'pts':>5}  etat")
    for case, nom in essais:
        pr = PRISES[nom]
        pn = pose_case(case, pr)
        mujoco.mj_resetDataKeyframe(T.M, T.D, 0)
        mujoco.mj_forward(T.M, T.D)
        pv = T.D.xpos[T.bid(nom)].copy()
        ecart = float(np.linalg.norm(pn - pv)) * 1000.0 if pn is not None else float("nan")
        r = prendre(case, pr, vue=vue, objet=nom)
        g = lambda k, d="-": (f"{r[k]:.1f}" if k in r else d)
        print(f"{case:<6}{nom:11}{r.get('side','-'):7}{ecart:18.3f}"
              f"{g('err_mm'):>8}{g('ori_deg'):>9}{g('levee_mm'):>10}"
              f"{g('incl'):>7}{str(r.get('pts','-')):>5}  {r['etat']}")
