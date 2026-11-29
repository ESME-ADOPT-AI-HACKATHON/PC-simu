import re, pathlib, mujoco, numpy as np, config as C

GRIS, GRIS2, NOIR = "0.75 0.76 0.78 1", "0.65 0.66 0.68 1", "0.22 0.23 0.26 1"

def boite(n, s, p, rgba, dn):
    return (f'<geom name="{n}" type="box" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" '
            f'pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" rgba="{rgba}" density="{dn}"/>')

def ecrire(fichier, nom, corps, pos, elems):
    pathlib.Path(fichier).write_text(
        f'<mujoco model="{nom}">\n  <body name="{corps}" '
        f'pos="{pos[0]} {pos[1]} {pos[2]}">\n    ' + "\n    ".join(elems)
        + "\n  </body>\n</mujoco>\n")

def gen_plateau():
    P = C.PLATEAU; hx, hy, r, w, dn = P["hx"], P["hy"], P["rebord"], P["paroi"], P["densite"]
    e = [boite("plat_fond", (hx, hy, 0.005), (0, 0, -0.005), GRIS, dn),
         boite("plat_av", (w, hy, r), (hx + w, 0, r), GRIS, dn),
         boite("plat_ar", (w, hy, r), (-hx - w, 0, r), GRIS, dn),
         boite("plat_g", (hx, w, r), (0, hy + w, r), GRIS, dn),
         boite("plat_d", (hx, w, r), (0, -hy - w, r), GRIS, dn),
         boite("plat_sx", (0.004, hy, r * .8), (0, 0, r * .8), GRIS2, dn),
         boite("plat_sy", (hx, 0.004, r * .8), (0, 0, r * .8), GRIS2, dn)]
    for i, (sx, sy) in enumerate([(hx / 2, hy / 2), (hx / 2, -hy / 2),
                                  (-hx / 2, hy / 2), (-hx / 2, -hy / 2)]):
        e.append(f'<site name="comp_{i+1}" pos="{sx:.4f} {sy:.4f} 0.010" '
                 f'size="0.012" group="0"/>')
    ecrire("plateau.xml", "plateau", "plateau", P["pos"], e)

def gen_ceinture():
    B = C.CEINTURE; W, D, w, dn = B["demi"], B["prof"], B["paroi"], B["densite"]
    e = [boite("ceint_dos", (0.010, 0.140, D), (W + w, 0, 0), NOIR, dn)]
    for i, y in enumerate(B["ys"], 1):
        e += [boite(f"ceint{i}_fond", (W, W, w), (0, y, -D), NOIR, dn),
              boite(f"ceint{i}_av", (w, W, D), (-(W + w), y, 0), NOIR, dn),
              boite(f"ceint{i}_g", (W, w, D), (0, y + W + w, 0), NOIR, dn),
              boite(f"ceint{i}_d", (W, w, D), (0, y - W - w, 0), NOIR, dn)]
        e.append(f'<site name="ceint_{i}" pos="0 {y:.4f} {-D + w:.4f}" '
                 f'size="0.010" group="0"/>')
    ecrire("ceinture.xml", "ceinture", "ceinture", B["pos"], e)

def demi_h(o):
    return o["dims"][2] if o["forme"] == "box" else o["dims"][1]

def libres():
    """Renvoie la liste [(nom, chaine_geom, demi_hauteur, site_cible)]."""
    L = []
    for o in C.OBJETS:
        s = " ".join(f"{x}" for x in o["dims"])
        L.append((o["nom"], f'type="{o["forme"]}" size="{s}"', demi_h(o),
                  o["comp"], o["masse"], o["rgba"]))
    K = C.CANETTES
    for i in range(1, K["n"] + 1):
        L.append((f"canette_{i}", f'type="cylinder" size="{K["r"]} {K["demi_h"]}"',
                  K["demi_h"], f"ceint_{i}", K["masse"], K["rgba"]))
    return L

def gen_libres(positions):
    co = C.CONTACT_OBJET
    f = " ".join(str(x) for x in co["friction"])
    blocs = {"objets.xml": [], "canettes.xml": []}
    for (nom, geom, _, _, masse, rgba), p in zip(libres(), positions):
        cible = "canettes.xml" if nom.startswith("canette") else "objets.xml"
        blocs[cible].append(
            f'  <body name="{nom}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">\n'
            f'    <freejoint name="{nom}_free"/>\n'
            f'    <geom name="{nom}_g" {geom} mass="{masse}" rgba="{rgba}"\n'
            f'          condim="{co["condim"]}" friction="{f}"/>\n  </body>')
    for fich, b in blocs.items():
        pathlib.Path(fich).write_text(
            f'<mujoco model="{fich[:-4]}">\n' + "\n".join(b) + "\n</mujoco>\n")

def gen_keyframe(positions):
    q = C.QPOS_ROBOT + " " + " ".join(
        f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} 1 0 0 0" for p in positions)
    p = pathlib.Path("g1_tars.xml"); s = p.read_text()
    s2 = re.sub(r'(qpos=")[^"]*(")', lambda mo: mo.group(1) + q + mo.group(2), s, count=1)
    assert s2 != s, "keyframe introuvable dans g1_tars.xml"
    p.write_text(s2)

def build():
    gen_plateau(); gen_ceinture()
    n = len(libres())
    provisoire = [(0.60, 0.0, 1.50 + 0.1 * i) for i in range(n)]
    gen_libres(provisoire); gen_keyframe(provisoire)
    m = mujoco.MjModel.from_xml_path("scene_tars.xml")
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
    final = []
    for nom, geom, hh, site, masse, rgba in libres():
        sp = d.site_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site)].copy()
        creux = 0.010 if site.startswith("comp") else 0.0
        final.append((sp[0], sp[1], sp[2] - creux + hh + 0.001))
    gen_libres(final); gen_keyframe(final)
    m = mujoco.MjModel.from_xml_path("scene_tars.xml")
    print(f"scene reconstruite : nq={m.nq} nu={m.nu} {len(final)} corps libres")
    for (nom, *_), p in zip(libres(), final):
        print(f"  {nom:10} {np.round(p, 3)}")

if __name__ == "__main__":
    build()
