"""Planification et execution d'une saisie sur le banc T.A.R.S.-Med.

    python3 tars.py                   les 7 objets, table, sans affichage
    python3 tars.py flacon --vue      un objet, avec le viewer
    python3 tars.py flacon garrot     plusieurs objets, sans affichage

Sequence : T-pose, degagement lateral, pre-approche au-dessus de l'objet,
descente verticale echantillonnee, fermeture, levee echantillonnee.
Les segments verticaux sont echantillonnes en cartesien : interpoler en espace
articulaire donne un chemin courbe et la main percute l'objet par le cote.
"""
import mujoco, mujoco.viewer, numpy as np, ik, mains, pilote_corps, config as C, sys, time

M = mujoco.MjModel.from_xml_path("scene_tars.xml")
D = mujoco.MjData(M)
njn = lambda j: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
nbn = lambda i: mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, i) or ""
bid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_BODY, n)
sid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_SITE, n)
gid = lambda n: mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, n)
ACT = {M.actuator_trnid[a, 0]: a for a in range(M.nu)}
FLEX = ("thumb_2", "index_0", "index_1", "middle_0", "middle_1")
COTES = ("left", "right")


def _g1(c):
    b = bid(c)
    return [g for g in range(M.ngeom) if M.geom_bodyid[g] == b and M.geom_contype[g]][0]


# La main passe par un pilote, voir mains.py : c'est lui qui sait convertir un
# taux de fermeture en consignes et ou la main se referme. Changer de main se
# fait dans config.PILOTE_MAIN, sans toucher a ce fichier.
MAINS = {s: mains.main(M, D, s) for s in COTES}
DOIGTS = {s: MAINS[s].joints for s in COTES}
BOUTS = {s: tuple(MAINS[s].bouts) for s in COTES}
GMAIN = {s: MAINS[s].geoms for s in COTES}
BRAS = {s: ik.arm_joints(M, f"{s}_wrist_yaw_link") for s in COTES}
SITE = {s: M.site_pos[sid(f"{s}_tcp")].copy() for s in COTES}
DIAM = {o["nom"]: o["diam"] for o in C.OBJETS}
DIAM.update({f"canette_{i}": 2 * C.CANETTES["r"] for i in range(1, C.CANETTES["n"] + 1)})

for _s in COTES:
    for _g in GMAIN[_s]:
        M.geom_friction[_g] = C.CONTACT_MAIN["friction"]
        M.geom_condim[_g] = C.CONTACT_MAIN["condim"]

# Trois raccourcis vers le pilote, gardes pour que les outils de mesure
# existants continuent de marcher sans retouche.
def main_a(side, frac):
    """(centre de prise, ouverture, signe du cote pouce) dans le repere du poignet."""
    return MAINS[side].geometrie(frac)


def frac_prise(side, diam):
    """Taux de fermeture auquel l'ouverture de la main egale le diametre."""
    return MAINS[side].serrer_a(diam)


def c_doigts(side, frac):
    """Consignes de doigts pour un taux de fermeture, sans les appliquer."""
    return MAINS[side].consignes(frac)


def c_ouverte(side):
    """T-pose : epaule ouverte vers l'exterieur, bras degage du plateau."""
    o, s = {}, (1.0 if side == "left" else -1.0)
    for j in BRAS[side]:
        q = float(M.key_qpos[0][M.jnt_qposadr[j]])
        if "shoulder_roll" in njn(j):
            lo, hi = M.jnt_range[j]
            q = float(np.clip(q + s * C.PRISE["ouverture_bras"], lo, hi))
        o[ACT[j]] = q
    return o


def prise_de_config(cible, dzg=None):
    """Enregistrement de prise d'un objet du banc, reconstitue depuis config.py.
    Pont tant que le dictionnaire de prises n'est pas la seule source."""
    P = C.PRISE
    G = gid(f"{cible}_g")
    demi = float(M.geom_size[G][2] if M.geom_type[G] == mujoco.mjtGeom.mjGEOM_BOX
                 else M.geom_size[G][1])
    return dict(diam=DIAM[cible], demi_h=demi,
                dzg=(getattr(C, "DZG", {}).get(cible, P["dzg"])
                     if dzg is None else dzg),
                marge=getattr(C, "MARGE", {}).get(cible, P["marge"]),
                approche=getattr(C, "APPROCHE", {}).get(cible, "lateral"),
                roulis=0.0, poche=getattr(C, "POCHE", {}).get(cible),
                serrage=getattr(C, "SERRAGE", {}).get(cible, 0.0))


def plan_prise(pos, pr, side=None):
    """Planifie une saisie depuis une position de centre d'objet et un
    enregistrement de prise.

    Ne lit rien sur l'objet lui-meme : tout ce qui le concerne est dans pr.
    C'est ce qui rend le plan valable sur le robot, ou la position vraie de
    l'objet n'existe pas et ou la seule chose connue est la pose du
    compartiment plus la fiche de l'objet.
    """
    P = C.PRISE
    pos = np.asarray(pos, float)
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    side = side or ("left" if pos[1] > 0 else "right")
    fp, etat = frac_prise(side, pr["diam"])
    if fp is None:
        return dict(ok=False, side=side, etat=etat)
    # 0 ou absent = valeur globale PRISE["serrage"]. Ecrit en deux lignes
    # exprès : en une seule, la precedence de `or` donnait ff = fp.
    ser = pr.get("serrage") or P["serrage"]
    ff = min(0.95, fp + ser)
    cp, _, sgy = main_a(side, fp)
    c0, _, _ = main_a(side, 0.0)
    pg = pos + np.array([0.0, 0.0, pr["dzg"]])
    app = pr.get("approche", "lateral")
    if app == "epaule":
        u = pg - D.xpos[bid(f"{side}_shoulder_yaw_link")]
        u[2] = 0.0
    else:
        u = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
    u /= np.linalg.norm(u)
    # "dessus" : doigts vers le bas, u devient la direction d'ouverture de la
    # pince. Le poignet se place alors au-dessus de l'objet et non 13 cm en
    # arriere, ce qui est la raison pour laquelle la rangee arriere echouait.
    Rd = ik.repere_dessus(u) if app == "dessus" else ik.repere(u)
    ax_transit = np.array([0.0, 0.0, -1.0]) if app == "dessus" else u
    if pr.get("roulis"):
        # roulis de la main autour de son propre axe de doigts : ciseaux a plat
        # et flacon debout ne se prennent pas dans la meme orientation.
        co, si = np.cos(pr["roulis"]), np.sin(pr["roulis"])
        Rd = Rd @ np.array([[1.0, 0.0, 0.0], [0.0, co, -si], [0.0, si, co]])
    s = 1.0 if side == "left" else -1.0
    poche = pr.get("poche")
    if poche is not None:
        pd = pg - Rd @ np.asarray(poche, float)
        pp = pd.copy()
    else:
        pd = pg + Rd @ (SITE[side] - c0
                        + np.array([0.0, sgy * pr["marge"], 0.0]))
        pp = pg + Rd @ (SITE[side] - cp)
    haut = pos[2] + pr["demi_h"]
    NS = int(C.TRAJ["points"])
    e_lat = np.array([pos[0], pos[1] + s * P["deport"], haut + P["h_survol"]])
    e_pre = np.array([pd[0], pd[1], haut + P["h_pre"]])
    e_lev = pp + np.array([0, 0, P["h_levee"]])
    desc = [e_pre + (pd - e_pre) * (k / NS) for k in range(1, NS + 1)]
    mont = [pp + (e_lev - pp) * (k / NS) for k in range(1, NS + 1)]
    # Le degagement lateral est un point de transit : y imposer l'orientation de
    # prise complete sur-contraint le bras, qui s'y vrille puis se detord d'un
    # coup au point suivant. Seul l'axe des doigts y est contraint, la rotation
    # autour de cet axe reste libre, ce qui rend le point atteignable.
    etapes = ([(e_lat, None, (ik.AX_DOIGTS, ax_transit)), (e_pre, Rd, None)]
              + [(x, Rd, None) for x in desc] + [(pp, Rd, None)]
              + [(x, Rd, None) for x in mont])
    dd = mujoco.MjData(M)
    mujoco.mj_resetDataKeyframe(M, dd, 0)
    TP = c_ouverte(side)
    JDE = {ACT[j]: j for j in BRAS[side]}
    for a, x in TP.items():
        dd.qpos[M.jnt_qposadr[JDE[a]]] = x
    mujoco.mj_forward(M, dd)
    br = ik.bras(M, side)
    poses, err, erro, qp, diag = [], 0.0, 0.0, None, []
    for p, Rdi, axi in etapes:
        r = ik.solve(M, dd, br, p, Rd=Rdi, axe=axi, q_prec=qp)
        err, erro, qp = max(err, r["ep"]), max(erro, r["er"]), r["q"]
        diag.append(r)
        poses.append({ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]})
    return dict(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP,
                poses=poses, err=err, erro=erro, Rd=Rd, diag=diag,
                etapes=[x[0] for x in etapes])


def plan(cible, dzg=None):
    """Compatibilite banc : prise reconstituee depuis config.py et position
    vraie de l'objet lue dans la scene. Le robot passe par plan_prise."""
    mujoco.mj_resetDataKeyframe(M, D, 0)
    mujoco.mj_forward(M, D)
    return plan_prise(D.xpos[bid(cible)].copy(), prise_de_config(cible, dzg))


def executer(pl, vue=False, objet=None, corps=None, apres_reset=None):
    """Joue un plan. Renvoie l'etat de la main a l'arrivee.

    `objet` est une mesure de banc uniquement : levee et inclinaison demandent
    de connaitre la pose vraie de l'objet, qui n'existe pas sur le robot. Sans
    lui, le seul verdict est le contact, qui est justement ce que les deux
    mondes savent dire.
    """
    side, TP, po = pl["side"], pl["TP"], pl["poses"]
    B = bid(objet) if objet else -1
    mujoco.mj_resetDataKeyframe(M, D, 0)
    D.ctrl[:] = M.key_ctrl[0]
    # Crochet pose apres la remise a la keyframe : c'est la seule facon de
    # decaler un objet dans sa case sans que le planificateur le sache, voir
    # campagne.py. Le plan est deja fait, il ne peut pas en tenir compte.
    if apres_reset is not None:
        apres_reset(M, D)
    mujoco.mj_forward(M, D)
    z0 = float(D.xpos[B][2]) if B >= 0 else 0.0
    # L'execution passe par un pilote de corps : le banc ecrit dans d.ctrl et
    # fait avancer la physique, le robot publie sur rt/arm_sdk. Les durees sont
    # en pas de simulation des deux cotes, voir pilote_corps.py.
    mien = corps is None
    c = pilote_corps.corps(M, D, vue=vue) if mien else corps
    c.engager()
    rampe = c.rampe
    N = pl["ns"]
    rampe({**TP, **c_doigts(side, 0.0)}, 400, 100)
    rampe(po[0], 350, 150)
    rampe(po[1], 350, 150)
    for q in po[2:N + 2]:
        rampe(q, 45, 0)
    rampe(po[N + 2], 200, 150)
    rampe(c_doigts(side, pl["ff"]), 350, 250)
    for q in po[N + 3:]:
        rampe(q, 45, 0)
    rampe(po[-1], 10, 400)

    tous = MAINS[side].contacts()
    pts = sum(1 for _g, quoi in tous if quoi == objet) if objet else len(tous)
    if mien:
        c.liberer()
        if hasattr(c, "fermer"):
            c.fermer()
    r = dict(etat="ok", side=side, fp=pl["fp"], ff=pl["ff"], err=pl["err"],
             contact=bool(tous), pts=pts, touche=sorted({c for _g, c in tous}))
    if B >= 0:
        z = D.xmat[B].reshape(3, 3)[:, 2]
        r.update(objet=objet, levee=float(D.xpos[B][2] - z0),
                 incl=float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0)))))
    return r


def jouer(cible, vue=False, dzg=None):
    """Compatibilite banc : planifie et joue une saisie par nom d'objet."""
    pl = plan(cible, dzg)
    if not pl["ok"]:
        return dict(objet=cible, etat=pl["etat"], side=pl["side"])
    return executer(pl, vue=vue, objet=cible)


if __name__ == "__main__":
    vue = "--vue" in sys.argv
    cibles = [a for a in sys.argv[1:] if not a.startswith("-")] or list(DIAM)
    print(f"{'objet':11}{'bras':7}{'diam':>5}{'f_pri':>7}{'f_fer':>7}{'ik_mm':>7}"
          f"{'levee_mm':>10}{'incl':>7}{'pts':>5}  verdict")
    for c in cibles:
        r = jouer(c, vue=vue)
        if r["etat"] != "ok":
            print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{'-':>7}{'-':>7}{'-':>7}"
                  f"{'-':>10}{'-':>7}{'-':>5}  {r['etat']}")
            continue
        ok = r["levee"] > 0.05 and r["incl"] < 25 and r["pts"] > 0
        print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{r['fp']:7.2f}{r['ff']:7.2f}"
              f"{r['err']*1000:7.1f}{r['levee']*1000:10.1f}{r['incl']:7.1f}{r['pts']:5d}"
              f"  {'OK' if ok else 'echec'}")
