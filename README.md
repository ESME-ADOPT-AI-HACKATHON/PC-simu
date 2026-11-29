# Banc de saisie MuJoCo — T.A.R.S.-Med

## Lancer

    python3 build_scene.py          # apres toute modification de config.py
    python3 tars.py                 # table de resultats sur les 7 objets
    python3 tars.py flacon --vue    # un objet avec le viewer

## Fichiers

- `config.py`      toutes les cotes et parametres. Seul fichier a editer.
- `build_scene.py` genere plateau/ceinture/objets/canettes.xml et recale la keyframe.
- `ik.py`          solveurs IK. `solve_ik6` = position + orientation complete.
- `tars.py`        planification et execution.
- `g1_tars.xml`    G1 29 ddl + mains Dex3, avec includes et sites TCP.
- `scene_tars.xml` monde, sol, harnais mocap.

Les xml de geometrie sont generes, ne pas les editer a la main.

## Etat au 27/11/2026

flacon saisi et leve de 148 mm. bistouri et gaze hors plage de la main.
garrot et canettes : poses inatteignables, direction d'approche a revoir.

## Regles de conception mesurees

- Dex3-1 : ouverture 86 mm max, 30 mm min. Poignees imprimees >= 35 mm de diametre.
- Prise laterale dans un bac a rebord 30 mm : objet >= 110 mm de haut.
- Elancement > 3 : l'objet bascule au frolement. Poignees trapues.
- Fermeture utile entre 40 et 60 % de course. Au-dela l'objet est chasse.
- Une main par cote, pas de croisement.
- Rangee arriere du plateau inatteignable.

## Piege principal

Les segments verticaux doivent etre echantillonnes en cartesien, pas interpoles
en espace articulaire, sinon la descente arrive en diagonale sur l'objet.

Analyse complete : document "Banc MuJoCo, etat et reprise" dans le projet.
