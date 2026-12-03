#!/usr/bin/env python3
"""Point d'entree unique du banc, pour le pipeline voix et vision.

    import os
    os.environ["SCENE"] = "scene_medicale.xml"   # AVANT le premier import
    import api

    r = api.saisir({"nom": "rouleau", "case": 8,
                    "xyz": [0.016, 0.184, 0.554], "angle": 0.0})
    if r["tenu"]:
        ...

Un seul appel fait tout : approche, descente, fermeture, levee, puis le bras
tend l'objet devant le robot. Rien n'est imprime, tout est dans le dictionnaire
rendu. Aucune exception n'est levee pour un echec de saisie, c'est `etat` qui
le dit ; les exceptions sont reservees aux erreurs de programmation, reference
inconnue ou scene mal montee.

Le contrat d'entree est celui de vision.py :

    nom     la reference, telle qu'ecrite dans fiches_objets.json
    case    le numero de compartiment, 1 a 9
    xyz     le CENTRE de l'objet dans le repere camera, en metres
    angle   le lacet de l'objet dans le repere plateau, en degres

Le point de prise, la largeur de prise et le serrage ne viennent pas de la
vision : ce sont des proprietes de la reference et ils sortent de la fiche.

Contraintes heritees du banc, a connaitre avant de brancher quoi que ce soit :

  - la scene est chargee a l'import de `tars`, donc la variable
    d'environnement SCENE doit etre posee avant le premier import et ne peut
    plus changer ensuite dans le meme processus ;
  - l'etat MuJoCo est global et partage. Un seul robot par processus, et
    aucune lecture concurrente de la scene pendant un `saisir`, sinon on lit
    des poses de milieu de trajectoire ;
  - `saisir` est bloquant et dure quelques secondes.
"""
import vision as _v
import prendre as _p
import config as _c

# Tous les etats possibles de `saisir`, du plus precoce au plus tardif.
ETATS = {
    "case_inconnue": "le numero de case n'est pas dans config.CASES",
    "hors_plage_main": "aucun bras ne peut planifier cette prise",
    "ik_inatteignable": "la pose de prise est hors de portee",
    "pas_de_contact": "la pince s'est fermee sans rien toucher",
    "objet_absent": "aucun corps de ce nom dans la scene, "
                    "config.CASES et la scene generee se contredisent",
    "objet_perdu": "touche puis perdu, ou leve moins que le seuil",
    "ok": "objet saisi et leve au-dessus du seuil",
}

REUSSIS = ("ok",)


def references():
    """Les references que le banc sait saisir, avec leur case par defaut."""
    return {n: d["case"] for n, d in _v.NOMINAL.items()}


def cases():
    """La table case -> nom d'objet telle que le banc la connait aujourd'hui.
    C'est cette table que la vision est censee remplacer a terme : elle est
    figee dans config.CASES et lue a l'import."""
    return {k: d["nom"] for k, d in sorted(_c.CASES.items())}


def saisir(detection, vue=False, z_vision=False):
    """Saisit l'objet d'une detection et le tend devant le robot.

    Rend un dictionnaire :

        etat        une des cles d'ETATS
        tenu        True si l'objet est encore dans la pince a la fin du
                    geste de presentation. C'est le seul booleen qui dit si
                    la personne peut prendre l'objet.
        case, objet, bras
        err_mm      erreur d'IK a la pose de prise
        levee_mm    hauteur gagnee par l'objet au-dessus de sa case
        pts         contacts pince/objet apres la levee
        pts_tendu   contacts pince/objet apres la presentation
        incl_tendu  inclinaison de l'objet a la fin, en degres

    Leve KeyError si la reference est inconnue, avec la liste des connues.
    """
    r = _v.prendre_vu(detection, vue=vue, objet=detection["nom"],
                      z_vision=z_vision)
    return _normalise(r, detection["nom"], detection.get("case"))


def saisir_case(case, vue=False):
    """Variante sans vision : saisit ce que config.CASES dit etre dans la
    case, a sa position nominale. Sert aux essais et aux demos quand la
    vision n'est pas branchee."""
    nom = _c.CASES[case]["nom"]
    return _normalise(_p.prendre(case, _p.PRISES[nom], vue=vue, objet=nom),
                      nom, case)


def _normalise(r, nom, case):
    """Memes cles quel que soit l'etat, pour que l'appelant n'ait pas a
    tester la presence de chacune. `side` devient `bras`."""
    out = dict(etat=r.get("etat", "inconnu"), objet=nom,
               case=r.get("case", case), bras=r.get("side"),
               tenu=bool(r.get("pts_tendu", 0)),
               pts=r.get("pts", 0), pts_tendu=r.get("pts_tendu", 0))
    for k in ("err_mm", "levee_mm", "incl", "incl_tendu", "err_tendu",
              "touche", "detail"):
        out[k] = r.get(k)
    return out
