# Independent re-implementation (not translated from the R code) of Appendix 1 DP claims.
import numpy as np
MAXB = 30
def c(p): return np.log(p/(1-p))

def solve(p, cost, maxb=MAXB):
    # value over signed d in [-maxb, maxb]; cost(n) = cost of drawing bead n (reward = 1)
    D = np.arange(-maxb, maxb+1)
    q = 1/(1+np.exp(-D*c(p)))          # P(A | d)
    G = np.maximum(q, 1-q)
    pi = q*p + (1-q)*(1-p)              # P(next bead = A-majority)
    V = G.copy()
    adv = np.full((maxb+1, 2*maxb+1), np.inf)  # adv[n, d] = stop - continue at bead n
    for n in range(maxb-1, 0, -1):
        up = np.append(V[1:], V[-1]); dn = np.insert(V[:-1], 0, V[0])
        cont = -cost(n+1) + pi*up + (1-pi)*dn
        adv[n] = G - cont
        V = np.maximum(G, cont)
    return D, adv, V

def forward(p, D, stop_rule, maxb=MAXB):
    # true jar A. stop_rule(n, Dvec) -> stop prob vector. returns mean beads, acc, expected cost paid list
    prob = np.zeros_like(D, dtype=float); prob[D == 1] = p; prob[D == -1] = 1-p
    out = []
    for n in range(1, maxb+1):
        h = np.ones_like(prob) if n == maxb else stop_rule(n, D)
        out.append((n, prob.copy(), h))
        go = prob*(1-h)
        if n == maxb: break
        prob = np.append(0, go[:-1])*p + np.append(go[1:], 0)*(1-p)
    return out

cost_fixed  = lambda n: 0.02 if n >= 2 else 0.0
cost_rising = lambda n: 0.01*max(0, n-4)

def summary(p, cost):
    D, adv, V = solve(p, cost)
    rule = lambda n, Dv: (adv[n][Dv + MAXB] >= 0).astype(float)
    res = forward(p, D, rule)
    mb = acc = spent = 0.0; paid = 0.0
    for n, prob, h in res:
        st = prob*h
        mb += n*st.sum(); acc += st[D > 0].sum() + .5*st[D == 0].sum(); spent += st.sum()*paid
        paid += cost(n+1)
    return mb, acc, 100*(acc - spent), adv

print("== 附表 2 ==")
tot = 0
for name, cf in [("固定", cost_fixed), ("遞增", cost_rising)]:
    for p in (.6, .8):
        mb, acc, sc, adv = summary(p, cf)
        tot += 28*sc
        # stop thresholds for beads 3..15 (min |d| that stops at bead n)
        th = []
        for n in range(3, 16):
            ds = [d for d in range(0, n+1) if (d % 2 == n % 2) and adv[n][d+MAXB] >= 0]
            th.append(min(ds) if ds else None)
        print(f"{name} {p}: mean beads {mb:.3f} acc {acc:.4f} score {sc:.2f}; stop |d| beads3-15 {th}")
tot += 8*50
print(f"session expected total (optimal) = {tot:.2f}")

def const_score(p, cost, k):
    D, _, _ = solve(p, cost)
    rule = lambda n, Dv: (np.abs(Dv) >= k).astype(float)
    res = forward(p, D, rule)
    acc = spent = paid = 0.0
    for n, prob, h in res:
        st = prob*h; acc += st[D > 0].sum() + .5*st[D == 0].sum(); spent += st.sum()*paid; paid += cost(n+1)
    return 100*(acc - spent)
tot_c = 0
for cf in (cost_fixed, cost_rising):
    for p in (.6, .8):
        scs = [const_score(p, cf, k) for k in range(1, 9)]
        k = int(np.argmax(scs)) + 1; tot_c += 28*max(scs)
        print("best constant k", p, k)
tot_c += 8*50
print(f"session expected total (best constant) = {tot_c:.2f}; gap = {tot - tot_c:.2f}")

print("== 附表 1 ==")
for w in (.002, .005, .01, .02, .03, .05, .08):
    cf = (lambda w: (lambda n: w if n >= 2 else 0.0))(w)
    th = {}
    for p in (.6, .8):
        D, adv, V = solve(p, cf)
        ds = [d for n in range(1, 16) for d in range(0, n+1) if d % 2 == n % 2 and adv[n][d+MAXB] >= 0]
        th[p] = min(ds)
    S = np.log(th[.6]/th[.8])/np.log(c(.8)/c(.6)) if th[.6] > 0 and th[.8] > 0 else float('nan')
    print(f"cost {w}: .6 -> {th[.6]}, .8 -> {th[.8]}, S = {S:.2f}")
# cost .05: .8 mean beads; range where .6 stops at bead 1 but .8 continues at bead1
cf05 = lambda n: .05 if n >= 2 else 0
print("cost .05 .8 mean beads:", round(summary(.8, lambda n: 5*cost_fixed(n)/2)[0], 3))
lo = hi = None
for w in np.round(np.arange(.001, .2, .001), 3):
    cf = (lambda w: (lambda n: w if n >= 2 else 0.0))(w)
    s6 = solve(.6, cf)[1][1][1+MAXB] >= 0; s8 = solve(.8, cf)[1][1][1+MAXB] >= 0
    if s6 and not s8:
        lo = w if lo is None else lo; hi = w
print("cost range where .6 stops at bead 1 and .8 continues:", lo, hi)
