"""Numerical checks for "Limit laws for the convoy in the ASEP speed process".

The chain: P(Q_1 = a) = (q;q)_inf q^a / (q;q)_a; from a it goes up with
probability c, stays unmarked with probability 1 - 2c, stays and is marked with
probability c q^a, goes down with probability c (1 - q^a).  N_n counts the marks
up to time n.

Test 1 compares E q^{-k N_n} (computed from the chain) with the closed formula.
Test 2 compares E N_n / sqrt(n) for q = exp(-gamma / sqrt(n)) with the mean of
the limit, 4 c gamma int_0^inf x exp(-c gamma^2 x^2) / sinh(pi x) dx.
Test 3 checks the identity for the conditional expectation given the walk.
Test 4 compares the law of V with the chain.
Test 5 prints E N_n - (sqrt(4 c n / pi) - 1/2), which should tend to 0.
Standard library only.
"""
import math
import random


def poch(q, n):
    p = 1.0
    for i in range(1, n + 1):
        p *= 1.0 - q ** i
    return p


def initial(q, size):
    w = poch(q, 2000)
    law = []
    for a in range(size):
        if a:
            w *= q / (1.0 - q ** a)
        law.append(w)
    return law


def direct_moment(q, c, k, n, top=200):
    """E q^{-k N_n}: push the initial law forward, weighting each mark by q^{-k}."""
    law = initial(q, top) + [0.0] * (n + 1)
    size = len(law)
    for _ in range(n):
        new = [0.0] * size
        for a, m in enumerate(law):
            if m == 0.0:
                continue
            down = c * (1.0 - q ** a)
            new[a] += m * ((1.0 - 2.0 * c) + c * q ** (a - k))
            if a + 1 < size:
                new[a + 1] += c * m
            if a:
                new[a - 1] += down * m
        law = new
    return sum(law)


def formula_moment(q, c, k, n):
    total = 0.0
    for j in range(1, k + 1):
        coefficient = (q ** (k - j) * (1 - q ** (2 * j)) * poch(q, k) * poch(q, k - 1)
                       / (poch(q, k - j) * poch(q, k + j)))
        total += coefficient * (1 + c * (1 - q ** j) ** 2 / q ** j) ** n
    return total


def window_mean(c, gamma, n):
    """E N_n / sqrt(n) from the chain: E N_n is the sum of c E q^{Q_m}."""
    q = math.exp(-gamma / math.sqrt(n))
    top = int(14 * math.sqrt(n) / gamma * max(1.0, math.log(n))) + int(6 * math.sqrt(n))
    law = initial(q, top)
    power = [q ** a for a in range(top)]
    total = 0.0
    for _ in range(n):
        total += c * sum(m * p for m, p in zip(law, power))
        new = [0.0] * top
        for a in range(top):
            m = law[a]
            new[a] += m * ((1.0 - 2.0 * c) + c * power[a])
            if a + 1 < top:
                new[a + 1] += c * m
            if a:
                new[a - 1] += c * (1.0 - power[a]) * m
        law = new
    return total / math.sqrt(n)


def limit_mean(c, gamma, step=1e-3, end=40.0):
    """Simpson's rule; the integrand tends to 1/pi at 0."""
    def f(x):
        if x == 0.0:
            return 1.0 / math.pi
        return x * math.exp(-c * gamma * gamma * x * x) / math.sinh(math.pi * x)
    n = int(end / step)
    s = f(0.0) + f(end)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * f(i * step)
    return 4.0 * c * gamma * s * step / 3.0


def phi(q, z):
    """Phi(z) = sum (-z)^m q^(m^2) / (q;q)_m^2."""
    return sum((-z) ** m * q ** (m * m) / poch(q, m) ** 2 for m in range(40))


def v_formula(q, size):
    """P(V = v) from the formula of the paper, for v < size."""
    beta = [1.0 / (poch(q, k) * phi(q, -q ** k) * phi(q, -q ** (k + 1))) for k in range(size)]
    return [sum((-1) ** (v - k) * q ** ((v - k) * (v - k - 1) // 2) / poch(q, v - k) * beta[k]
                for k in range(v + 1)) for v in range(size)]


def v_chain(q, c, n, size=14):
    """Law of N_n - M_n for the chain started at level 0; the state is (S+M, N-M)."""
    top = int(8 * math.sqrt(2 * c * n)) + 30
    p = [[0.0] * size for _ in range(top)]
    p[0][0] = 1.0
    for i in range(n):
        new = [[0.0] * size for _ in range(top)]
        for r in range(min(top, i + 1)):
            for v in range(size):
                m = p[r][v]
                if m == 0.0:
                    continue
                new[r][v] += (1.0 - 2.0 * c) * m
                if r + 1 < top:
                    new[r + 1][v] += c * m
                down, up = max(r - 1, 0), v + (r > 0)
                marked = c * q ** (r + v) * m
                if up < size:
                    new[down][up] += marked
                if r > 0:
                    new[down][v] += c * m - marked
                elif v > 0:
                    new[0][v - 1] += c * m - marked
        p = new
    return [sum(p[r][v] for r in range(top)) for v in range(size)]


def identity_gap(q, z, a, steps):
    """Both sides of the identity for one path of the walk, started at level a."""
    law = {0: 1.0}
    s, right = 0, 1.0
    for step in steps:
        if step == -1:
            right *= 1.0 + z * q ** (a + s)
            new = {}
            for count, m in law.items():
                p = q ** (a + s + count)
                new[count + 1] = new.get(count + 1, 0.0) + m * p
                new[count] = new.get(count, 0.0) + m * (1.0 - p)
            law = new
        s += step
    left = 0.0
    for count, m in law.items():
        product = 1.0
        for i in range(count):
            product *= 1.0 + z * q ** (-i)
        left += m * product
    return left, right


if __name__ == "__main__":
    print("Test 1: E q^{-kN_n}")
    worst = 0.0
    for q, x, k, n in [(0.5, 0.3, 1, 12), (0.5, 0.3, 2, 12), (0.5, 0.3, 3, 12),
                       (0.3, 0.45, 4, 12), (0.8, 0.5, 5, 12), (0.6, 0.2, 2, 40)]:
        c = x * (1 - x)
        d, f = direct_moment(q, c, k, n), formula_moment(q, c, k, n)
        worst = max(worst, abs(d - f) / f)
        print(f"  q={q} x={x} k={k} n={n}: chain {d:.10g}  formula {f:.10g}")
    print(f"  largest relative difference {worst:.2e}")
    print("Test 2: E N_n / sqrt(n) in the window, c = 1/4")
    for gamma in (1.0, 3.0):
        row = "  ".join(f"n={n}: {window_mean(0.25, gamma, n):.5f}" for n in (100, 400, 900))
        print(f"  gamma={gamma}: {row}  limit: {limit_mean(0.25, gamma):.5f}")
    print("Test 3: the identity for E[l_z(N_n) | Q_1, xi] on random paths")
    rng, worst = random.Random(5), 0.0
    for _ in range(200):
        q, z = rng.uniform(0.2, 0.9), rng.uniform(-1.0, 1.0)
        a = rng.randrange(0, 4)
        steps = [rng.choice((-1, -1, 0, 1)) for _ in range(30)]
        left, right = identity_gap(q, z, a, steps)
        worst = max(worst, abs(left - right) / max(1.0, abs(right)))
    print(f"  largest difference {worst:.2e}")
    print("Test 4: the law of V, c = 1/4; chain at n = 400 and 1600, extrapolated in n^(-1/2)")
    for q in (0.3, 0.5):
        low, high = v_chain(q, 0.25, 400), v_chain(q, 0.25, 1600)
        chain = [2.0 * h - l for l, h in zip(low, high)]
        formula = v_formula(q, len(chain))
        gap = max(abs(x - y) for x, y in zip(chain, formula))
        moment = sum(p * q ** (-v) for v, p in enumerate(formula))
        mean = sum(v * p for v, p in enumerate(formula))
        level = sum(q ** k / (1.0 - q ** k) for k in range(1, 200))
        print(f"  q={q}: largest difference {gap:.2e}; E q^-V {moment:.6f} against {2 / (1 - q):.6f};"
              f" E V {mean:.6f}, mean of pi {level:.6f}")
    print("Test 5: E N_n against sqrt(4 c n / pi) - 1/2, c = 1/4")
    for q in (0.3, 0.6, 0.8):
        for n in (100, 400, 900):
            gamma = -math.log(q) * math.sqrt(n)
            mean = window_mean(0.25, gamma, n) * math.sqrt(n)
            print(f"  q={q} n={n}: {mean - (math.sqrt(n / math.pi) - 0.5):+.5f}")
