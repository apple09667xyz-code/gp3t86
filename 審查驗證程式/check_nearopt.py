# Appendix 1 sec.2: near-optimal simulated participants, expected at-risk/stop counts by forward recursion,
# then the survival model (no block, no random effects): logit = phi_p + beta_p*d + nu*ln(n/4), per scoring rule.
import numpy as np, sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
MAXB = 30
def c(p): return np.log(p/(1-p))
def solve(p, cost, maxb=MAXB):
    D = np.arange(-maxb, maxb+1); q = 1/(1+np.exp(-D*c(p))); G = np.maximum(q, 1-q)
    pi = q*p + (1-q)*(1-p); V = G.copy(); adv = np.full((maxb+1, 2*maxb+1), np.inf)
    for n in range(maxb-1, 0, -1):
        up = np.append(V[1:], V[-1]); dn = np.insert(V[:-1], 0, V[0])
        cont = -cost(n+1) + pi*up + (1-pi)*dn
        adv[n] = (G - cont)*100      # points
        V = np.maximum(G, cont)
    return D, adv
cost_fixed  = lambda n: 0.02 if n >= 2 else 0.0
cost_rising = lambda n: 0.01*max(0, n-4)
def rows(p, cost, bsim, lam=.05):
    D, adv = solve(p, cost)
    prob = np.zeros(len(D)); prob[D == 1] = p; prob[D == -1] = 1-p
    out = []
    for n in range(1, MAXB):                     # bead 30 censored
        h = lam/2 + (1-lam)/(1+np.exp(-bsim*adv[n]))
        risk = {}
        for i, d in enumerate(D):
            if prob[i] > 0:
                a = abs(d); r, s = risk.get(a, (0., 0.)); risk[a] = (r + prob[i], s + prob[i]*h[i])
        for a, (r, s) in risk.items(): out.append((p, n, a, r, s))
        go = prob*(1-h); prob = np.append(0, go[:-1])*p + np.append(go[1:], 0)*(1-p)
    return out
def fit(data):
    X = np.array([[1 if p == .6 else 0, 1 if p == .8 else 0, a*(p == .6), a*(p == .8), np.log(n/4)] for p, n, a, r, s in data], float)
    R = np.array([r for *_, r, s in data]); S = np.array([s for *_, r, s in data])
    b = np.zeros(5)
    for _ in range(200):
        eta = X @ b; mu = 1/(1+np.exp(-eta)); W = R*mu*(1-mu)
        z = eta + (S - R*mu)/np.maximum(R*mu*(1-mu), 1e-300)
        bn = np.linalg.solve(X.T @ (W[:, None]*X), X.T @ (W*z))
        if np.max(np.abs(bn - b)) < 1e-12: b = bn; break
        b = bn
    return b
for bsim in (.3, 1.0):
    r = {}
    for name, cf in (("fixed", cost_fixed), ("rising", cost_rising)):
        b = fit(rows(.6, cf, bsim) + rows(.8, cf, bsim))
        r[name] = b[4] / -((b[0] + b[1])/2)
    print(f"beta_sim={bsim}: r_fixed={r['fixed']:.3f}, r_rising={r['rising']:.3f}, diff={r['rising']-r['fixed']:.3f}")
