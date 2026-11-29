import mujoco, numpy as np

def arm_joints(m, wrist, stop="torso_link"):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, stop)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, wrist)
    js = []
    while b > 0 and b != sid:
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                js.append(j)
        b = m.body_parentid[b]
    return sorted(js)

def solve_ik(m, d, site, target, joints, iters=300, damp=1e-2, step=0.6, tol=2e-3):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    dofs = np.array([m.jnt_dofadr[j] for j in joints])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    lim = m.jnt_limited[joints].astype(bool)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    k = 0
    for k in range(iters):
        mujoco.mj_forward(m, d)
        err = target - d.site_xpos[sid]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(3), err)
        q = d.qpos[qadr] + step * dq
        d.qpos[qadr] = np.where(lim, np.clip(q, lo, hi), q)
    mujoco.mj_forward(m, d)
    qf = d.qpos[qadr]
    sat = int(np.sum(lim & ((qf <= lo + 1e-4) | (qf >= hi - 1e-4))))
    return float(np.linalg.norm(target - d.site_xpos[sid])), k, sat

def arm_contacts(m, d, side):
    keys = (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist", f"{side}_hand")
    bn = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or ""
    out = []
    for c in d.contact[:d.ncon]:
        b1, b2 = bn(m.geom_bodyid[c.geom1]), bn(m.geom_bodyid[c.geom2])
        if any(k in b1 for k in keys) != any(k in b2 for k in keys):
            out.append((b1, b2))
    return out

def solve_ik2(m, d, site, target, joints, q_rest=None, iters=300,
              damp=1e-2, step=0.6, tol=2e-3, kns=0.4):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    dofs = np.array([m.jnt_dofadr[j] for j in joints])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    lim = m.jnt_limited[joints].astype(bool)
    qr = d.qpos[qadr].copy() if q_rest is None else q_rest
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    n, I = len(joints), np.eye(len(joints))
    for k in range(iters):
        mujoco.mj_forward(m, d)
        err = target - d.site_xpos[sid]
        if np.linalg.norm(err) < tol:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = jp[:, dofs]
        Jp = J.T @ np.linalg.inv(J @ J.T + damp * np.eye(3))
        dq = Jp @ err + (I - Jp @ J) @ (kns * (qr - d.qpos[qadr]))
        q = d.qpos[qadr] + step * dq
        d.qpos[qadr] = np.where(lim, np.clip(q, lo, hi), q)
    mujoco.mj_forward(m, d)
    return float(np.linalg.norm(target - d.site_xpos[sid])), k

def solve_ik3(m, d, site, target, joints, q_rest=None, iters=400,
              damp=1e-4, step=0.6, tol=1e-3, kns=0.5, band=0.03):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    dofs = np.array([m.jnt_dofadr[j] for j in joints])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    lim = m.jnt_limited[joints].astype(bool)
    qr = d.qpos[qadr].copy() if q_rest is None else q_rest
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    I = np.eye(len(joints))
    for k in range(iters):
        mujoco.mj_forward(m, d)
        err = target - d.site_xpos[sid]
        ne = np.linalg.norm(err)
        if ne < tol:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = jp[:, dofs]
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(3), err)
        P = I - np.linalg.pinv(J, rcond=1e-4) @ J
        dq += P @ (kns * min(1.0, ne / band) * (qr - d.qpos[qadr]))
        q = d.qpos[qadr] + step * dq
        d.qpos[qadr] = np.where(lim, np.clip(q, lo, hi), q)
    mujoco.mj_forward(m, d)
    return float(np.linalg.norm(target - d.site_xpos[sid])), k

def solve_ik5(m, d, site, target, joints, axe_loc, axe_mon, iters=500,
              damp=1e-4, step=0.5, tol=1e-3, w=0.4, kns=0.4, band=0.03):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    dofs = np.array([m.jnt_dofadr[j] for j in joints])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    lim = m.jnt_limited[joints].astype(bool)
    qr = d.qpos[qadr].copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    I = np.eye(len(joints))
    al = np.asarray(axe_loc, float)
    am = np.asarray(axe_mon, float); am /= np.linalg.norm(am)
    k = 0
    for k in range(iters):
        mujoco.mj_forward(m, d)
        R = d.site_xmat[sid].reshape(3, 3)
        ep = target - d.site_xpos[sid]
        er = np.cross(R @ al, am)
        ne = np.linalg.norm(ep)
        if ne < tol and np.linalg.norm(er) < 0.02:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, dofs], w * jr[:, dofs]])
        e = np.concatenate([ep, w * er])
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
        dq += (I - np.linalg.pinv(J, rcond=1e-4) @ J) @ \
              (kns * min(1.0, ne / band) * (qr - d.qpos[qadr]))
        q = d.qpos[qadr] + step * dq
        d.qpos[qadr] = np.where(lim, np.clip(q, lo, hi), q)
    mujoco.mj_forward(m, d)
    R = d.site_xmat[sid].reshape(3, 3)
    return (float(np.linalg.norm(target - d.site_xpos[sid])),
            float(np.linalg.norm(np.cross(R @ al, am))), k)

def repere(u):
    ax = np.asarray(u, float); ax = ax / np.linalg.norm(ax)
    az = np.array([0.0, 0.0, 1.0]); az = az - np.dot(az, ax) * ax
    az /= np.linalg.norm(az)
    return np.column_stack([ax, np.cross(az, ax), az])

def solve_ik6(m, d, site, p, Rd, joints, iters=600, damp=1e-4, step=0.5,
              tolp=1e-3, tolr=0.02, w=0.5, kns=0.3, band=0.03):
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)
    dofs = np.array([m.jnt_dofadr[j] for j in joints])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    lo, hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
    lim = m.jnt_limited[joints].astype(bool)
    qr = d.qpos[qadr].copy()
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    I = np.eye(len(joints))
    k = 0
    for k in range(iters):
        mujoco.mj_forward(m, d)
        R = d.site_xmat[sid].reshape(3, 3)
        ep = np.asarray(p, float) - d.site_xpos[sid]
        er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1])
                    + np.cross(R[:, 2], Rd[:, 2]))
        ne, nr = np.linalg.norm(ep), np.linalg.norm(er)
        if ne < tolp and nr < tolr:
            break
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp[:, dofs], w * jr[:, dofs]])
        e = np.concatenate([ep, w * er])
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
        dq += (I - np.linalg.pinv(J, rcond=1e-4) @ J) @ \
              (kns * min(1.0, ne / band) * (qr - d.qpos[qadr]))
        q = d.qpos[qadr] + step * dq
        d.qpos[qadr] = np.where(lim, np.clip(q, lo, hi), q)
    mujoco.mj_forward(m, d)
    R = d.site_xmat[sid].reshape(3, 3)
    er = 0.5 * (np.cross(R[:, 0], Rd[:, 0]) + np.cross(R[:, 1], Rd[:, 1])
                + np.cross(R[:, 2], Rd[:, 2]))
    return (float(np.linalg.norm(np.asarray(p, float) - d.site_xpos[sid])),
            float(np.linalg.norm(er)), k)
