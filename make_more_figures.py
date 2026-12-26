"""Write fig_chain, fig_walk, fig_moments, fig_vq, fig_one, fig_window and fig_ld.

All use c = 1/4.  fig_moments, fig_vq, fig_ld and the points of fig_one and fig_window are
computed exactly (from the chain or the formulas of the paper); fig_walk is one random path,
and the lines of fig_one and fig_window come from samples.  Seeds are fixed.  Needs numpy.
"""
import ctypes
import math
import random
from decimal import Decimal, localcontext

import numpy as np

from check import direct_moment, formula_moment, initial, v_formula
from make_figures import C, axes, exact_law, path, write

if hasattr(ctypes, "windll"):  # run below normal priority
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def legend(x, y, rows):
    out = []
    for k, (style, label) in enumerate(rows):
        h = y - 0.45 * k
        if style == "circle":
            out.append(f"\\draw ({x + 0.45},{h}) circle (2.4pt);\\node[right] at ({x + 0.9},{h}) {{\\small {label}}};")
        elif style == "dot":
            out.append(f"\\fill ({x + 0.45},{h}) circle (2.0pt);\\node[right] at ({x + 0.9},{h}) {{\\small {label}}};")
        else:
            out.append(f"\\draw[{style}] ({x},{h}) -- ({x + 0.9},{h}) node[right] {{\\small {label}}};")
    return out


def figure_chain():
    body = []
    for x, name in ((0, "0"), (2, "1"), (5.2, "a-1"), (7.8, "a"), (10.4, "a+1")):
        body.append(f"\\node[draw,circle,minimum size=9mm,inner sep=0pt] (n{int(x * 10)}) at ({x},0) {{\\small ${name}$}};")
    body.append("\\node at (3.6,0) {$\\cdots$};\\node at (12,0) {$\\cdots$};")
    body.append("\\draw[->,thick] (n78) to[bend left=30] node[above] {\\small $c$} (n104);")
    body.append("\\draw[->,thick] (n78) to[bend left=30] node[below] {\\small $c\\,(1-q^a)$} (n52);")
    body.append("\\draw[->,thick] (n78) to[out=120,in=60,looseness=7] node[above] {\\small $c\\,q^a$, mark} (n78);")
    body.append("\\draw[->] (n78) to[out=240,in=300,looseness=7] node[below] {\\small $1-2c$} (n78);")
    body.append("\\draw[->,thick] (n0) to[bend left=30] node[above] {\\small $c$} (n20);")
    body.append("\\draw[->,thick] (n0) to[out=120,in=60,looseness=7] node[above] {\\small $c$, mark} (n0);")
    body.append("\\draw[->] (n0) to[out=240,in=300,looseness=7] node[below] {\\small $1-2c$} (n0);")
    write("fig_chain.tex", body)


def sample_walk(q, n, seed):
    """Levels Q_1..Q_{n+1}, walk S, running maximum M of -S and mark count N."""
    rng = random.Random(seed)
    law = initial(q, 200)
    r, a = rng.random(), 0
    while r > law[a]:
        r -= law[a]
        a += 1
    q1, level, s, m, count = a, [a], [0], [0], [0]
    for _ in range(n):
        u = rng.random()
        step = 1 if u < C else (-1 if u < 2 * C else 0)
        marked = step == -1 and rng.random() <= q ** a
        if not marked:
            a += step
        level.append(a)
        s.append(s[-1] + step)
        m.append(max(m[-1], -s[-1]))
        count.append(count[-1] + marked)
        assert a == q1 + s[-1] + count[-1]
    return level, s, m, count


def figure_walk(q=0.6, n=200, seed=3):
    level, s, m, count = sample_walk(q, n, seed)
    reflected = [a + b for a, b in zip(s, m)]
    top = max(max(level), max(reflected)) + 2
    body, sx, sy = axes(12.0, 3.2, n, top, range(40, n + 1, 40), range(0, top, 4), "$i$", "level")
    body.append(path(list(enumerate(level)), sx, sy, "very thick"))
    body.append(path(list(enumerate(reflected)), sx, sy, "thin"))
    body += legend(9.6, 3.6, (("very thick", "$Q_{i+1}$"), ("thin", "$S_i+M_i$")))
    height = max(max(count), max(m)) + 2
    lower, sx, sy = axes(12.0, 3.0, n, height, range(40, n + 1, 40), range(0, height, 4), "$i$", "")
    lower.append(path(list(enumerate(count)), sx, sy, "very thick"))
    lower.append(path(list(enumerate(m)), sx, sy, "thin"))
    lower += legend(0.6, 2.9, (("very thick", "$N_i$"), ("thin", "$M_i$")))
    body += ["\\begin{scope}[yshift=-4.6cm]"] + lower + ["\\end{scope}"]
    write("fig_walk.tex", body)
    return count[-1], m[-1], level[0]


def figure_moments(q=0.5, nmax=60):
    xmax, ymax = nmax, 60
    body, sx, sy = axes(11.0, 5.0, xmax, ymax, range(10, nmax + 1, 10), range(10, ymax + 1, 10),
                        "$n$", "$\\log\\mathbb E[q^{-kN_n}]$")
    gap = 0.0
    for k, style in ((1, "thick"), (2, "thick, dashed"), (3, "thick, densely dotted")):
        points = [(n, math.log(formula_moment(q, C, k, n))) for n in range(0, nmax + 1)]
        assert points[-1][1] < ymax
        body.append(path(points, sx, sy, style))
        for n in range(6, nmax + 1, 6):
            direct = direct_moment(q, C, k, n)
            gap = max(gap, abs(direct / formula_moment(q, C, k, n) - 1))
            body.append(f"\\draw ({n * sx:.3f},{math.log(direct) * sy:.3f}) circle (2.4pt);")
    body += legend(0.6, 4.8, (("thick", "$k=1$"), ("thick, dashed", "$k=2$"), ("thick, densely dotted", "$k=3$"),
                              ("circle", "from the chain")))
    write("fig_moments.tex", body)
    return gap


def diff_laws(q, levels, n, size=48):
    """For each start level a < levels, the law of N_n - M_n + a; the state is (a, S+M, Q-S-M).

    Entries below 1e-30 are dropped: they cannot be seen in the figure and slow the arithmetic.
    """
    top = int(7 * math.sqrt(2 * C * n)) + 30
    p = np.zeros((levels, top, size))
    p[np.arange(levels), 0, np.arange(levels)] = 1.0
    mark = q ** (np.arange(top)[:, None] + np.arange(size)[None, :])
    for i in range(n):
        new = (1.0 - 2.0 * C) * p
        new[:, 1:, :] += C * p[:, :-1, :]
        marked = C * mark * p
        unmarked = C * p - marked
        new[:, :-1, 1:] += marked[:, 1:, :-1]
        new[:, 0, :] += marked[:, 0, :]
        new[:, :-1, :] += unmarked[:, 1:, :]
        new[:, 0, :-1] += unmarked[:, 0, 1:]
        if i % 25 == 0:
            new[new < 1e-30] = 0.0
        p = new
    return p.sum(axis=1)


def figure_vq(n=1600, low=-4, high=6):
    xmax, ymax = high - low, 0.5
    body, sx, sy = axes(11.0, 4.8, xmax, ymax, (), (0.1, 0.2, 0.3, 0.4), "$w$", "probability")
    for v in range(low, high + 1):
        x = (v - low) * sx
        body.append(f"\\draw ({x:.3f},0) -- ({x:.3f},-0.08) node[below] {{\\small ${v}$}};")
    worst = 0.0
    for q, style, mark in ((0.3, "thick", "\\draw ({x},{y}) circle (2.6pt);"),
                           (0.6, "thick, dashed", "\\fill ({x},{y}) circle (2.0pt);")):
        start = initial(q, 30)
        law_v = v_formula(q, 30)
        limit = {w: sum(law_v[w + a] * start[a] for a in range(30) if 0 <= w + a < 30) for w in range(low, high + 1)}
        chain = {w: 0.0 for w in limit}
        levels = sum(1 for a in range(30) if start[a] >= 1e-7)
        for a, law in enumerate(diff_laws(q, levels, n)):
            for w in chain:
                if 0 <= w + a < len(law):
                    chain[w] += start[a] * law[w + a]
        body.append(path([(w - low, limit[w]) for w in range(low, high + 1)], sx, sy, style))
        for w in chain:
            worst = max(worst, abs(chain[w] - limit[w]))
            body.append(mark.format(x=f"{(w - low) * sx:.3f}", y=f"{chain[w] * sy:.3f}"))
    body += legend(7.6, 4.6, (("thick", "$V-Q$, $q=0.3$"), ("circle", "chain, $q=0.3$"),
                              ("thick, dashed", "$V-Q$, $q=0.6$"), ("dot", "chain, $q=0.6$")))
    write("fig_vq.tex", body)
    return worst


def zeros_j0(count):
    first = [2.404825557695773, 5.520078110286311, 8.653727912911013, 11.791534439014281, 14.930917708487785]
    out = first[:count]
    for k in range(len(out) + 1, count + 1):
        b = (k - 0.25) * math.pi
        out.append(b + 1 / (8 * b) - 124 / (3 * (8 * b) ** 3) + 120928 / (15 * (8 * b) ** 5))
    return np.array(out)


def sample_log_xy(samples, rng, terms=60):
    weight = 4.0 / zeros_j0(terms) ** 2
    tail = 2.0 - 2.0 * weight.sum()  # E X = 2, since the sum of 1/j_k^2 is 1/4
    out = []
    for _ in range(samples // 10000):
        x = rng.gamma(2.0, 1.0, size=(10000, terms)) @ weight + tail
        out.append(np.log(x * rng.exponential(1.0, size=10000)))
    return np.concatenate(out)


def histogram(values, low, width, bins):
    counts, _ = np.histogram(values, bins=bins, range=(low, low + width * bins))
    return counts / (len(values) * width)


def law_of_difference(text, size=480):
    """P(V - Q = w) for w >= -size/2 from the formula of the paper, in 120-digit arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 120
        q = Decimal(text)
        tiny = Decimal(10) ** -100
        poch = [Decimal(1)]
        for m in range(1, 4000):
            poch.append(poch[-1] * (1 - q ** m))
            if q ** m < tiny:
                break
        infinite = poch[-1]

        def qq(m):
            return poch[m] if m < len(poch) else infinite

        def phi(k):  # Phi(-q^k), a sum of positive terms
            total, m, term = Decimal(1), 0, Decimal(1)
            while term > tiny * total:
                term *= q ** (2 * m + 1 + k) / (1 - q ** (m + 1)) ** 2
                m += 1
                total += term
            return total

        values = [phi(k) for k in range(size + 1)]
        beta = [1 / (qq(k) * values[k] * values[k + 1]) for k in range(size)]
        weight = [(-1) ** j * q ** (j * (j - 1) // 2) / qq(j) for j in range(size)]
        law_v = [sum(weight[v - k] * beta[k] for k in range(v + 1)) for v in range(size)]
        nu = [infinite * q ** a / qq(a) for a in range(size // 2)]
        assert abs(sum(law_v) - 1) < 1e-9 and abs(sum(nu) - 1) < 1e-9
        law = {w: float(sum(law_v[w + a] * nu[a] for a in range(len(nu)) if 0 <= w + a < size))
               for w in range(-size // 2, size // 2)}
    assert abs(sum(law.values()) - 1) < 1e-8 and abs(sum(w * p for w, p in law.items())) < 1e-6
    return law


def figure_one():
    rng = np.random.default_rng(12)
    limit = sample_log_xy(1000000, rng)
    low, width, bins = -5.0, 0.25, 40
    xmax, ymax = width * bins, 0.5
    body, sx, sy = axes(11.0, 4.8, xmax, ymax, (), (0.1, 0.2, 0.3, 0.4, 0.5), "$w$", "density")
    for v in range(-4, 5, 2):
        x = (v - low) * sx
        body.append(f"\\draw ({x:.3f},0) -- ({x:.3f},-0.08) node[below] {{\\small ${v}$}};")
    centres = [(i + 0.5) * width for i in range(bins)]
    body.append(path(list(zip(centres, histogram(limit, low, width, bins))), sx, sy, "very thick"))
    peaks = {}
    for text, mark in (("0.5", "\\draw ({x},{y}) circle (2.8pt);"), ("0.75", "\\fill ({x},{y}) circle (2.0pt);"),
                       ("0.9", "\\fill ({x},{y}) circle (1.0pt);")):
        q = float(text)
        law = law_of_difference(text)
        for w, p in law.items():
            x, y = (1 - q) * w - low, p / (1 - q)
            if 0 <= x <= xmax and y > 1e-3:
                peaks[text] = max(peaks.get(text, 0.0), round(y, 3))
                body.append(mark.format(x=f"{x * sx:.3f}", y=f"{y * sy:.3f}"))
    assert max(peaks.values()) < ymax, peaks
    body += legend(7.4, 4.6, (("very thick", "$\\log(XY)$"), ("circle", "$q=0.5$"), ("dot", "$q=0.75$")))
    body += ["\\fill (7.85,3.25) circle (1.0pt);\\node[right] at (8.3,3.25) {\\small $q=0.9$};"]
    write("fig_one.tex", body)
    return peaks


def figure_window(gamma=2.0):
    rng = np.random.default_rng(21)
    steps, chunk, chunks = 1000, 2000, 100
    horizon = C * gamma * gamma
    dt = horizon / steps
    values = []
    for _ in range(chunks):
        b = np.cumsum(rng.normal(0.0, math.sqrt(dt), size=(chunk, steps)), axis=1)
        e = np.exp(math.sqrt(2.0) * b)
        integral = dt * (0.5 + e[:, :-1].sum(axis=1) + 0.5 * e[:, -1])
        values.append(np.log1p(rng.exponential(1.0, size=chunk) * integral) / gamma)
    limit = np.concatenate(values)
    xmax, ymax = 2.4, 3.2
    body, sx, sy = axes(11.0, 4.8, xmax, ymax, (0.5, 1, 1.5, 2), (0.5, 1, 1.5, 2, 2.5, 3), "$y$", "density")
    width, bins = 0.05, 48
    centres = [(i + 0.5) * width for i in range(bins)]
    density = histogram(limit, 0.0, width, bins)
    assert density.max() < ymax
    body.append(path(list(zip(centres, density)), sx, sy, "very thick"))
    means = {"limit": float(limit.mean())}
    for n, mark in ((100, "\\draw ({x},{y}) circle (2.6pt);"), (400, "\\fill ({x},{y}) circle (2.0pt);")):
        q = math.exp(-gamma / math.sqrt(n))
        law = exact_law(q, n, 260)
        root = math.sqrt(n)
        means[n] = float(sum(m * p for m, p in enumerate(law)) / root)
        for m in range(0, int(xmax * root) + 1, max(1, int(root) // 10)):
            body.append(mark.format(x=f"{m / root * sx:.3f}", y=f"{root * law[m] * sy:.3f}"))
    body += legend(7.4, 4.6, (("very thick", "limit"), ("circle", "$n=100$"), ("dot", "$n=400$")))
    write("fig_window.tex", body)
    return means


def figure_ld(q=0.5):
    xmax, ymax = 1.0, 1.0
    body, sx, sy = axes(11.0, 4.8, xmax, ymax, (0.2, 0.4, 0.6, 0.8, 1), (0.2, 0.4, 0.6, 0.8, 1), "$v$", "rate")

    def rate(v):
        return 2 * v * math.atanh(v) + math.log(1 - v * v)

    body.append(path([(v / 200, rate(v / 200)) for v in range(0, 179)], sx, sy, "very thick"))
    out = {}
    for n, mark in ((100, "\\draw ({x},{y}) circle (2.6pt);"), (400, "\\fill ({x},{y}) circle (2.0pt);")):
        law = exact_law(q, n, 260)
        for i in range(2, 18, 2):
            v = i / 20
            value = -math.log(law[int(round(v * n)):].sum()) / n
            out[(n, v)] = round(value - rate(v), 4)
            if value <= ymax:
                body.append(mark.format(x=f"{v * sx:.3f}", y=f"{value * sy:.3f}"))
    body += legend(0.6, 4.6, (("very thick", "$I(v)$"), ("circle", "$n=100$"), ("dot", "$n=400$")))
    write("fig_ld.tex", body)
    return out


if __name__ == "__main__":
    import sys

    want = sys.argv[1:] or ["chain", "walk", "moments", "vq", "one", "window", "ld"]
    for name in want:
        print(name, globals()["figure_" + name](), flush=True)
