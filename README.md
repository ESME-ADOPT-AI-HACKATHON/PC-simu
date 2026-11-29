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

## Installation sur une autre machine

Le depot ne contient pas les meshes du G1. Ils viennent de mujoco_menagerie et sont
references par un lien symbolique `assets` que chaque machine cree elle-meme.

Reference : Ubuntu 22.04, Python 3.10, MuJoCo 3.3.7.

    git clone https://github.com/ESME-ADOPT-AI-HACKATHON/PC-simu.git
    cd PC-simu
    python3 -m venv .venv
    source .venv/bin/activate
    pip install mujoco==3.3.7 numpy
    git clone https://github.com/google-deepmind/mujoco_menagerie.git ../mujoco_menagerie
    ln -s "$(cd ../mujoco_menagerie/unitree_g1/assets && pwd)" assets
    python3 build_scene.py
    python3 tars.py

`build_scene.py` regenere plateau.xml, ceinture.xml, objets.xml et canettes.xml, puis
recale la keyframe. A relancer apres toute modification de config.py.

### Verifier l'installation

    python3 -c "import mujoco; print(mujoco.__version__)"
    ls -l assets/

Le second doit lister les .stl du G1. Si le lien pointe dans le vide, le chargement de
g1_tars.xml echoue sur un mesh introuvable.

### Windows

Passer par WSL2 sous Ubuntu 22.04. Le viewer s'ouvre via WSLg sur Windows 11. Sans
serveur graphique, `python3 tars.py` tourne quand meme et affiche la table de resultats :
seule l'option `--vue` a besoin de l'affichage.

### macOS Apple Silicon

MuJoCo fonctionne. Les scripts qui ouvrent une fenetre doivent etre lances avec
`mjpython` au lieu de `python3`, c'est une contrainte de MuJoCo sur macOS.

### Dependance optionnelle

`ikmink.py` est une variante du solveur d'IK basee sur la bibliotheque mink. Elle n'est
pas utilisee par `tars.py` et n'est pas necessaire pour faire tourner le banc. Pour
l'essayer : `pip install mink`.
