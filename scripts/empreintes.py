"""Alternative aux règles : reconnaissance par empreinte de pics (« peak matching »).

Au lieu d'une cascade de si/alors sur le pic principal, on compare TOUS les pics mesurés à la liste des pics
connus de chaque matériau (littérature), avec un décalage global autorisé (calibration ±10 cm-1). Le matériau
qui explique le mieux les pics gagne ; si aucun n'explique assez, la réponse est « inconnu ». Deux matériaux
qui expliquent chacun leurs pics = hétérostructure (ex. MoSe2/WSe2).

Même préparation et même détection de pics que regles_fiche.py, pour que la comparaison ne porte que sur la
décision.
"""
import numpy as np

from regles_fiche import calibrer_si, mesurer_pics, preparer

# (position cm-1, poids, tolérance cm-1) ; poids 1 = pic principal. Littérature, 532 nm, 295 K.
# Tolérance large pour les bandes D et 2D du carbone : elles se déplacent avec le laser (~50 et ~100 cm-1/eV).
EMPREINTES = {
    "MoS2": [(384, 1, 5), (406, 1, 5), (455, 0.3, 8)],
    "WS2": [(355, 1, 5), (419, 1, 5), (297, 0.3, 5), (324, 0.3, 5)],
    "MoSe2": [(242, 1, 4), (287, 0.5, 5), (170, 0.3, 5)],
    "WSe2": [(250, 1, 4), (260, 0.7, 5), (308, 0.3, 5), (375, 0.3, 5)],
    "graphite": [(1582, 1, 8), (2700, 0.8, 70), (2450, 0.2, 20)],
    "graphene": [(1582, 1, 8), (2680, 1, 70)],
    "oxyde de graphene": [(1350, 1, 40), (1600, 1, 15)],
    "h-BN": [(1366, 1, 6)],
    "MoO3": [(820, 1, 6), (995, 1, 6), (666, 0.5, 8), (285, 0.5, 8)],
}
FAMILLE = {"MoS2": "TMD", "WS2": "TMD", "MoSe2": "TMD", "WSe2": "TMD", "graphite": "carbone",
           "graphene": "carbone", "oxyde de graphene": "carbone", "h-BN": "h-BN", "MoO3": "autre"}


def _score(pics, emp, lo, hi):
    """Meilleur score sur les décalages globaux -10..+10. Renvoie (score, décalage, indices expliqués)."""
    pos = np.array([p[0] for p in pics])
    h = np.array([p[2] for p in pics]) ** 2   # choix : poids au carré, les petits pics de bruit comptent peu
    attendus = [(c, wt, t) for c, wt, t in emp if lo - 5 <= c <= hi + 5]
    if not attendus or sum(wt for _, wt, _ in attendus) < 0.99:  # pic principal hors plage : on ne juge pas
        return 0.0, 0.0, set()
    best = (0.0, 0.0, set())
    for d in np.arange(-12, 12.5, 0.5):
        cov, expl = 0.0, set()
        for c, wt, t in attendus:
            j = np.where(np.abs(pos - (c + d)) <= t)[0]
            if len(j):
                cov += wt
                expl.add(int(j[np.argmax(h[j])]))
        cov /= sum(wt for _, wt, _ in attendus)
        part = h[list(expl)].sum() / h.sum() if expl else 0.0
        s = cov * part
        if s > best[0] + 1e-9 or (abs(s - best[0]) < 1e-9 and abs(d) < abs(best[1])):
            best = (s, d, expl)
    return best


def classer(x, y, seuil=0.35, calibrer=True):
    x, y, sigma = preparer(np.asarray(x, float), np.asarray(y, float))
    pics = mesurer_pics(x, y, sigma)
    if calibrer:
        pics, _ = calibrer_si(pics)
    pics = [p for p in pics if not 505 <= p[0] <= 535]  # silicium déjà utilisé pour calibrer
    out = dict(famille="inconnu", materiau="inconnu", score=0.0, second="", decalage=0.0)
    if not pics:
        return out
    lo, hi = x[0], x[-1]
    sc = {m: _score(pics, e, lo, hi) for m, e in EMPREINTES.items()}
    # graphène vs graphite : même empreinte ; on tranche par la forme de la 2D (comme C3)
    rang = sorted(sc, key=lambda m: -sc[m][0])
    m1 = rang[0]
    if sc[m1][0] < seuil:
        return out
    if m1 in ("graphite", "graphene"):
        G = max((p for p in pics if 1560 <= p[0] <= 1615), key=lambda p: p[2], default=None)
        D2 = max((p for p in pics if 2600 <= p[0] <= 2770), key=lambda p: p[2], default=None)
        if G and D2:
            m1 = "graphene" if (D2[1] < 40 and D2[2] / G[2] > 1.2) else "graphite"
        if G and G[1] > 50:
            m1 = "oxyde de graphene"
    out.update(famille=FAMILLE[m1], materiau=m1, score=round(sc[rang[0]][0], 3), decalage=sc[rang[0]][1])
    # hétérostructure : un 2e matériau de la même famille explique d'autres pics, à part égale
    for m2 in rang[1:]:
        if FAMILLE[m2] == FAMILLE[m1] and {m1, m2} != {"graphite", "graphene"} \
                and sc[m2][0] >= 0.5 * sc[rang[0]][0] and not (sc[m2][2] & sc[rang[0]][2]):
            out["second"] = m2
            break
    return out
