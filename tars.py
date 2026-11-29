import mujoco, mujoco.viewer, numpy as np, ik, config as C, sys, time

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

DOIGTS = {s: [j for j in range(M.njnt) if f"{s}_hand" in njn(j)
              and any(k in njn(j) for k in FLEX)] for s in COTES}
BOUTS = {s: (_g1(f"{s}_hand_thumb_2_link"), _g1(f"{s}_hand_index_1_link"),
             _g1(f"{s}_hand_middle_1_link")) for s in COTES}
BRAS = {s: ik.arm_joints(M, f"{s}_wrist_yaw_link") for s in COTES}
SITE = {s: M.site_pos[sid(f"{s}_tcp")].copy() for s in COTES}
GMAIN = {s: [g for g in range(M.ngeom) if M.geom_contype[g] and
             (f"{s}_hand" in nbn(M.geom_bodyid[g]) or f"{s}_wrist" in nbn(M.geom_bodyid[g]))]
         for s in COTES}
DIAM = {o["nom"]: o["diam"] for o in C.OBJETS}
DIAM.update({f"canette_{i}": 2 * C.CANETTES["r"] for i in range(1, C.CANETTES["n"] + 1)})

for _s in COTES:
    for _g in GMAIN[_s]:
        M.geom_friction[_g] = C.CONTACT_MAIN["friction"]
        M.geom_condim[_g] = C.CONTACT_MAIN["condim"]

_CA = {}

def main_a(side, frac):
    k = (side, round(frac, 3))
    if k not in _CA:
        dd = mujoco.MjData(M); mujoco.mj_resetDataKeyframe(M, dd, 0)
        for j in DOIGTS[side]:
            lo, hi = M.jnt_range[j]
            dd.qpos[M.jnt_qposadr[j]] = frac * (lo if abs(lo) > abs(hi) else hi)
        mujoco.mj_forward(M, dd)
        W = bid(f"{side}_wrist_yaw_link")
        R, p = dd.xmat[W].reshape(3, 3), dd.xpos[W]
        loc = lambda g: R.T @ (dd.geom_xpos[g] - p)
        t = loc(BOUTS[side][0])
        f = (loc(BOUTS[side][1]) + loc(BOUTS[side][2])) / 2
        _CA[k] = ((t + f) / 2, float(np.linalg.norm(t - f)), float(np.sign(t[1] - f[1])))
    return _CA[k]

def frac_prise(side, diam):
    fr = np.arange(0.0, 1.0001, 0.02)
    ouv = np.array([main_a(side, f)[1] for f in fr])
    if diam > ouv[0]:
        return None, f"trop gros {diam*1000:.0f}>{ouv[0]*1000:.0f}mm"
    k = np.nonzero(ouv <= diam)[0]
    if len(k) == 0:
        return None, f"trop fin {diam*1000:.0f}<{ouv.min()*1000:.0f}mm"
    return float(fr[k[0]]), "ok"

def c_doigts(side, frac):
    o = {}
    for j in DOIGTS[side]:
        lo, hi = M.jnt_range[j]
        o[ACT[j]] = frac * (lo if abs(lo) > abs(hi) else hi)
    return o

def c_ouverte(side):
    o, s = {}, (1.0 if side == "left" else -1.0)
    for j in BRAS[side]:
        q = float(M.key_qpos[0][M.jnt_qposadr[j]])
        if "shoulder_roll" in njn(j):
            lo, hi = M.jnt_range[j]
            q = float(np.clip(q + s * C.PRISE["ouverture_bras"], lo, hi))
        o[ACT[j]] = q
    return o

def plan(cible, dzg=None):
    P = C.PRISE
    dzg = getattr(C, "DZG", {}).get(cible, P["dzg"]) if dzg is None else dzg
    mujoco.mj_resetDataKeyframe(M, D, 0); mujoco.mj_forward(M, D)
    pobj = D.xpos[bid(cible)].copy()
    side = "left" if pobj[1] > 0 else "right"
    fp, etat = frac_prise(side, DIAM[cible])
    if fp is None:
        return dict(ok=False, side=side, etat=etat)
    ff = min(0.95, fp + P["serrage"])
    cp, _, sgy = main_a(side, fp)
    c0, _, _ = main_a(side, 0.0)
    pg = pobj + np.array([0.0, 0.0, dzg])
    if getattr(C, "APPROCHE", {}).get(cible, "lateral") == "epaule":
        u = pg - D.xpos[bid(f"{side}_shoulder_yaw_link")]; u[2] = 0.0
    else:
        u = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
    u /= np.linalg.norm(u)
    Rd = ik.repere(u)
    poche = getattr(C, "POCHE", {}).get(cible)
    if poche is not None:
        pd = pg - Rd @ np.asarray(poche, float)
        pp = pd.copy()
    else:
        pd = pg + Rd @ (SITE[side] - c0 + np.array(
            [0.0, sgy * getattr(C, "MARGE", {}).get(cible, P["marge"]), 0.0]))
        pp = pg + Rd @ (SITE[side] - cp)
    s = 1.0 if side == "left" else -1.0
    G = gid(f"{cible}_g")
    demi = float(M.geom_size[G][2] if M.geom_type[G] == mujoco.mjtGeom.mjGEOM_BOX
                 else M.geom_size[G][1])
    haut = pobj[2] + demi
    NS = 12
    e_lat = np.array([pobj[0], pobj[1] + s * P["deport"], haut + P["h_survol"]])
    e_pre = np.array([pd[0], pd[1], haut + P["h_pre"]])
    e_lev = pp + np.array([0, 0, P["h_levee"]])
    desc = [e_pre + (pd - e_pre) * (k / NS) for k in range(1, NS + 1)]
    mont = [pp + (e_lev - pp) * (k / NS) for k in range(1, NS + 1)]
    etapes = [e_lat, e_pre] + desc + [pp] + mont
    dd = mujoco.MjData(M); mujoco.mj_resetDataKeyframe(M, dd, 0)
    TP = c_ouverte(side); JDE = {ACT[j]: j for j in BRAS[side]}
    for a, x in TP.items(): dd.qpos[M.jnt_qposadr[JDE[a]]] = x
    mujoco.mj_forward(M, dd)
    poses, err = [], 0.0
    for p in etapes:
        ep, er, _ = ik.solve_ik6(M, dd, f"{side}_tcp", p, Rd, BRAS[side])
        err = max(err, ep)
        poses.append({ACT[j]: float(dd.qpos[M.jnt_qposadr[j]]) for j in BRAS[side]})
    return dict(ok=True, side=side, etat="ok", fp=fp, ff=ff, ns=NS, TP=TP, poses=poses, err=err)

def jouer(cible, vue=False, dzg=None):
    pl = plan(cible, dzg)
    B = bid(cible)
    if not pl["ok"]:
        return dict(objet=cible, etat=pl["etat"], side=pl["side"])
    side, TP, po = pl["side"], pl["TP"], pl["poses"]
    mujoco.mj_resetDataKeyframe(M, D, 0); D.ctrl[:] = M.key_ctrl[0]; mujoco.mj_forward(M, D)
    z0 = float(D.xpos[B][2])
    v = None
    if vue:
        v = mujoco.viewer.launch_passive(M, D)

    def rampe(c, n, tenue):
        s, t = D.ctrl.copy(), D.ctrl.copy()
        for a, x in c.items(): t[a] = x
        for i in range(n + tenue):
            D.ctrl[:] = s + (t - s) * min(1.0, (i + 1) / n)
            mujoco.mj_step(M, D)
            if v: v.sync(); time.sleep(0.004)

    N = pl["ns"]
    rampe({**TP, **c_doigts(side, 0.0)}, 400, 100)
    rampe(po[0], 350, 150)
    rampe(po[1], 350, 150)
    for q in po[2:N + 2]: rampe(q, 45, 0)
    rampe(po[N + 2], 200, 150)
    rampe(c_doigts(side, pl["ff"]), 350, 250)
    for q in po[N + 3:]: rampe(q, 45, 0)
    rampe(po[-1], 10, 400)
    G = gid(f"{cible}_g")
    pts = sum(1 for k in range(D.ncon)
              if G in (D.contact[k].geom1, D.contact[k].geom2)
              and any(f"{side}_hand" in nbn(M.geom_bodyid[g])
                      or f"{side}_wrist" in nbn(M.geom_bodyid[g])
                      for g in (D.contact[k].geom1, D.contact[k].geom2)))
    z = D.xmat[B].reshape(3, 3)[:, 2]
    if v: v.close()
    return dict(objet=cible, etat="ok", side=side, fp=pl["fp"], ff=pl["ff"],
                levee=float(D.xpos[B][2] - z0), pts=pts, err=pl["err"],
                incl=float(np.degrees(np.arccos(np.clip(z[2], -1.0, 1.0)))))

if __name__ == "__main__":
    vue = "--vue" in sys.argv
    cibles = [a for a in sys.argv[1:] if not a.startswith("-")] or list(DIAM)
    print(f"{'objet':11}{'bras':7}{'diam':>5}{'f_pri':>7}{'f_fer':>7}"
          f"{'ik_mm':>7}{'levee_mm':>10}{'incl':>7}{'pts':>5}  verdict")
    for c in cibles:
        r = jouer(c, vue=vue)
        if r["etat"] != "ok":
            print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{'-':>7}{'-':>7}"
                  f"{'-':>7}{'-':>10}{'-':>7}{'-':>5}  {r['etat']}")
            continue
        ok = r["levee"] > 0.05 and r["incl"] < 25 and r["pts"] > 0
        print(f"{c:11}{r['side']:7}{DIAM[c]*1000:5.0f}{r['fp']:7.2f}{r['ff']:7.2f}"
              f"{r['err']*1000:7.1f}{r['levee']*1000:10.1f}{r['incl']:7.1f}{r['pts']:5d}  "
              f"{'OK' if ok else 'echec'}")
