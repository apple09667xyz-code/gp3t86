from math import comb
def sf(k, n, p):  # P(X > k), log-space
    from math import lgamma, log, exp
    return sum(exp(lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1)+j*log(p)+(n-j)*log(1-p)) for j in range(k+1, n+1))
import math
print("== 有效性判準（.6: >30%, .8: >25%）==")
for n in (40, 45, 50, 56):
    k6 = math.floor(.30*n); k8 = math.floor(.25*n)
    p6 = sf(k6, n, .10); p8 = sf(k8, n, .10)
    print(f"n={n}: 偶爾選錯一成被判無效 P = {1-(1-p6)*(1-p8):.5f}  (.6:{p6:.2e}, .8:{p8:.2e});"
          f" 隨意按鍵 (p=.5) 被判無效 P = {1-(1-sf(k6,n,.5))*(1-sf(k8,n,.5)):.6f}")
print("== Bradley 蒙地卡羅誤判 ==")
p1 = sf(75, 1000, .05); print(f"R=1000, true .05: P(rate > .075) = {p1:.5f}; 7 scenarios at least one: {1-(1-p1)**7:.4f}; 8 scenarios: {1-(1-p1)**8:.4f}")
p2 = sf(75, 1000, .09); print(f"R=1000, true .09: P(rate > .075) = {p2:.3f}")
p3 = sf(150, 2000, .05); print(f"R=2000, true .05: P(rate > .075) = {p3:.2e}")
# main + confirmation batch, both must pass; probability of falsely failing at least one of 8 scenarios in either batch
print(f"main+confirm (16 scenario-batches): {1-(1-p1)**16:.4f}")
# power side: true power .80 exactly -> P(point estimate >= .80) at R=500
pw = sf(399, 500, .8)
print(f"R=500, true power .80: P(est >= .80) = {pw:.3f}; true .78: {sf(399,500,.78):.3f}")
print("== 其他數值 ==")
print("1-2^-.1 =", round(1-2**-.1, 4), "; 8^-.1 (bead1->8 ratio) =", round(8**-.1, 3), "; 2.5-3 units x (1-ratio) =", round(2.5*(1-8**-.1),2), round(3*(1-8**-.1),2))
print(".10/.80 =", .10/.80, "; .10/.51 =", round(.10/.51,3))
print("E3 ±:", round(1.96/math.sqrt(61), 3))
