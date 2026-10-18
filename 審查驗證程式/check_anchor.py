import numpy as np, math
MAXB = 30; N0 = 4
def c(p): return np.log(p/(1-p))
CST = math.sqrt(c(.6)*c(.8))
def plogis(x): return 1/(1+np.exp(-x))

def mean_beads_one(p, logth, gam, kap=2, lam=.05, rho=0., maxb=MAXB):
    D = np.arange(-maxb, maxb+1); w = (c(p)/CST)**gam
    prob = np.zeros(len(D)); prob[D == 1] = p; prob[D == -1] = 1-p
    mb = 0; first = None
    for n in range(1, maxb+1):
        th = math.exp(logth)*(n/N0)**(-rho)
        h = np.ones(len(D)) if n == maxb else lam/2 + (1-lam)*plogis(kap*(np.abs(D)*w - th))
        st = prob*h; mb += n*st.sum()
        if n == 1: first = st.sum()
        go = prob - st
        prob = np.append(0, go[:-1])*p + np.append(go[1:], 0)*(1-p)
    return mb, first

def group(p, mu, gam, g, dth=.075, sd0=.4, sd1=.145, rho=0., maxb=MAXB):
    sd = math.sqrt(sd0**2 + (sd1*g)**2)
    # Gauss-Hermite (probabilists') with 60 nodes
    x, w = np.polynomial.hermite_e.hermegauss(60); w = w/w.sum()
    vals = [mean_beads_one(p, mu + dth*g + sd*z, gam, rho=rho, maxb=maxb) for z in x]
    return sum(wi*v[0] for wi, v in zip(w, vals)), sum(wi*v[1] for wi, v in zip(w, vals))

mu, gam = 1.044, .164
a85 = group(.85, mu, gam, .5)[0]; a60 = group(.6, mu, gam, .5)[0]
print(f"anchor (accurate): 85:15 -> {a85:.3f} (target 4.08); 60:40 -> {a60:.3f} (target 8.31)")
h1 = np.mean([group(p, mu, gam, -.5)[0] - group(p, mu, gam, .5)[0] for p in (.6, .8)])
print(f"H1 population effect (fast - accurate, mean of .6/.8): {h1:.3f} (target -0.50)")
fb = [group(p, mu, gam, g)[1] for p in (.6,.8) for g in (-.5,.5)]
print("first-bead rates F6,A6,F8,A8:", [round(v,3) for v in fb])
# Exp 2: mu_C = .721, delta_theta = 0 -> mean over .6/.8 (same for both scorings)
e2 = np.mean([group(p, .721, gam, .5, dth=0)[0] for p in (.6, .8)])
print(f"exp2 mu=.721: mean beads (avg .6/.8) = {e2:.3f} (target ~4.35)")
for p in (.6, .8): print("   exp2", p, round(group(p, .721, gam, .5, dth=0)[0], 3))
# 20-bead anchoring check of reported alternative parameters
a85_20 = group(.85, 1.087, .222, .5, maxb=20)[0]; a60_20 = group(.6, 1.087, .222, .5, maxb=20)[0]
print(f"20-cap anchor params (1.087,.222): 85:15 -> {a85_20:.3f}; 60:40 -> {a60_20:.3f}")
