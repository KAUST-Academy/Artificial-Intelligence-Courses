"""Figures, traces and measured costs for the deck "Hash Tables and Collisions".

Run from the repository root:
    python LaTeX/images/_scripts/hash_tables_collisions.py
Needs numpy and Matplotlib. It runs in well under a minute and downloads nothing.

Three kinds of numbers appear on the slides.
1. Worked traces (keys 2, 9, 16 at capacity 7, string folding, the rolling
   update, the universal family) are recomputed here and checked with assert.
2. Simulated probe counts use seeded random keys. A probe is the inspection of
   one slot, or of one chain node for chaining.
3. The slot counts of real words were measured once and are stored in
   WORD_SLOTS. Repeat them, in an environment with pyarrow, with
    python hash_tables_collisions.py --measure TRAIN.parquet
   where TRAIN.parquet is Salesforce/wikitext, file
   wikitext-2-raw-v1/train-00000-of-00001.parquet, revision
   b08601e04326c79dfdd32d625aee71d232d685c3, SHA-256
   e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7
   (CC BY-SA 3.0 and GFDL). A word is a lower-cased run of the letters a to z;
   the keys are the first 2,000 distinct words in file order.
"""
import re
import sys
from collections import Counter
from math import comb, gcd

import numpy as np

from style import BLUE, CYAN, GRAY, GREEN, ORANGE, RED, plt, save, setup

TOPIC = "hash-tables-collisions"
SLOTS = 1009                                # a prime
N_KEYS = 2000


def code_sum(word, m):
    """Add the character codes."""
    return sum(ord(c) for c in word) % m


def fold(word, m, base=31):
    """Fold one character at a time: h = (base * h + code) mod m."""
    h = 0
    for c in word:
        h = (base * h + ord(c)) % m
    return h


# Number of slots that hold k of the 2,000 words, for k = 0, 1, 2, ... (see --measure).
WORD_SLOTS = {
    "code sum": [384, 212, 122, 68, 58, 53, 37, 35, 20, 5, 6, 4, 2, 2, 0, 0, 0, 1],
    "fold": [132, 288, 261, 186, 96, 34, 7, 4, 1],
}


def measure(path):
    import hashlib

    import pyarrow.parquet as pq

    print("SHA-256", hashlib.sha256(open(path, "rb").read()).hexdigest())
    words = {}
    for line in pq.read_table(path)["text"].to_pylist():
        for w in re.findall(r"[a-z]+", line.lower()):
            words.setdefault(w)
        if len(words) >= N_KEYS:
            break
    keys = list(words)[:N_KEYS]
    for name, h in (("code sum", code_sum), ("fold", fold)):
        load = Counter(h(w, SLOTS) for w in keys)
        hist = Counter(load.values())
        hist[0] = SLOTS - len(load)
        print(name, [hist[k] for k in range(max(hist) + 1)], "| longest", max(load.values()), "| empty", hist[0],
              "| nodes met by a search for each stored word, mean",
              round(sum(k * (k + 1) / 2 for k in load.values()) / N_KEYS, 3))


# Worked traces

def h1(k, m=7):
    return k % m


def h2(k):
    return 1 + k % 5


def traces():
    assert [h1(k) for k in (2, 9, 16)] == [2, 2, 2]
    linear, double = {}, {}
    for k in (2, 9, 16):
        i = 0
        while (h1(k) + i) % 7 in linear:
            i += 1
        linear[(h1(k) + i) % 7] = k
        i = 0
        while (h1(k) + i * h2(k)) % 7 in double:
            i += 1
        double[(h1(k) + i * h2(k)) % 7] = k
    assert linear == {2: 2, 3: 9, 4: 16} and double == {2: 2, 0: 9, 4: 16}
    print("linear probing", linear, "| double hashing", double, "| h2", {k: h2(k) for k in (2, 9, 16)})
    print("capacity 17:", {k: k % 17 for k in (2, 9, 16)})
    for m, step in ((7, 3), (8, 2), (8, 3)):
        seen = [(step * i) % m for i in range(m)]
        assert len(set(seen)) == m // gcd(m, step)
        print(f"probe slots, m {m}, step {step}:", seen)
    # Folding, and the rolling update of a window of three digits, base 10, modulus 13.
    h, rows = 0, []
    for c in "cab":
        h = (31 * h + ord(c)) % 101
        rows.append((c, ord(c), h))
    print("fold cab, base 31, m 101:", rows, "| bca", fold("bca", 101), "| abc", fold("abc", 101),
          "| code sums", {w: code_sum(w, 101) for w in ("cab", "bca", "abc")})
    digits = "314152"
    windows = [int(digits[i:i + 3]) % 13 for i in range(4)]
    r = windows[0]
    for i in range(1, 4):
        r = (10 * (r - int(digits[i - 1]) * (100 % 13)) + int(digits[i + 2])) % 13
        assert r == windows[i]
    print("windows of", digits, [digits[i:i + 3] for i in range(4)], "mod 13:", windows, "| 100 mod 13 =", 100 % 13)
    # Multiplication method with A = 0.6180339887, m = 8.
    A = 0.6180339887
    print("multiplication, m 8:", {k: (round(k * A % 1, 3), int(8 * (k * A % 1))) for k in (2, 9, 16)})
    # Universal family h(k) = ((a k + b) mod p) mod m with p = 17, m = 7: collisions of 2 and 9 over all (a, b).
    p, m = 17, 7
    hits = sum(((a * 2 + b) % p) % m == ((a * 9 + b) % p) % m for a in range(1, p) for b in range(p))
    print("universal family p 17, m 7: keys 2 and 9 collide for", hits, "of", p * (p - 1), "pairs,", round(hits / (p * (p - 1)), 4), "bound", round(1 / m, 4))
    assert hits / (p * (p - 1)) <= 1 / m

    # The word counter with linear probing at capacity 7.
    table, probes, compared = [None] * 7, 0, 0
    for w in "to be or not to be".split():
        i = fold(w, 7)
        probes += 1
        while table[i] is not None:
            compared += 1
            if table[i][0] == w:
                break
            i = (i + 1) % 7
            probes += 1
        table[i] = (w, 1 if table[i] is None else table[i][1] + 1)
    print("word counter:", table, "| probes", probes, "| comparisons", compared)
    assert (probes, compared) == (7, 3) and table[3:] == [("be", 2), ("to", 2), ("not", 1), ("or", 1)]
    # Searches in the three tables of the keys 2, 9 and 16.
    chain = [16, 9, 2]

    def search(slots, k, step):
        compared = 0
        for i in range(7):
            j = (h1(k) + i * step) % 7
            if j not in slots:
                return i + 1, compared
            compared += 1
            if slots[j] == k:
                return i + 1, compared

    for k in (2, 9, 16, 23, 3, 5):
        met = 0 if h1(k) != 2 else chain.index(k) + 1 if k in chain else len(chain)
        print("search", k, "| chaining", met, "| linear", search(linear, k, 1), "| double", search(double, k, h2(k)))
    # Growth at load limit 1/2, prime capacities.
    capacity, caps, moved, log = 7, iter((17, 37, 79, 163)), 0, []
    for n in range(40):
        if 2 * (n + 1) > capacity:
            capacity = next(caps)
            moved += n
            log.append((n + 1, capacity, n, moved))
    print("growth (insertion, new capacity, reinserted, total):", log)
    assert log == [(4, 17, 3, 3), (9, 37, 8, 11), (19, 79, 18, 29), (40, 163, 39, 68)]
    # Expected number of slots with k of n keys when every slot is equally likely.
    expected = [SLOTS * comb(N_KEYS, k) * (1 / SLOTS) ** k * (1 - 1 / SLOTS) ** (N_KEYS - k) for k in range(5)]
    print("expected slots with 0 to 4 keys:", [round(v) for v in expected], "| 5 or more:", round(SLOTS - sum(expected)))


# Figures

def residue_classes():
    fig, ax = plt.subplots(figsize=(6.2, 2.0))
    colours = {2: RED, 0: CYAN}
    for k in range(0, 28):
        r, q = k % 7, k // 7
        ax.add_patch(plt.Rectangle((r, 3 - q), 0.94, 0.9, fc=colours.get(r, "#E8EDF2"), ec="white"))
        ax.text(r + 0.47, 3.45 - q, str(k), ha="center", va="center", color="white" if r in colours else "black", fontsize=10)
    for r in range(7):
        ax.text(r + 0.47, 4.15, str(r), ha="center", va="bottom", fontsize=9, color=GRAY)
    ax.text(-0.25, 4.15, "remainder", ha="right", va="bottom", fontsize=9, color=GRAY)
    for q in range(4):
        ax.text(-0.25, 3.45 - q, f"quotient {q}", ha="right", va="center", fontsize=9, color=GRAY)
    ax.set(xlim=(-1.7, 7.05), ylim=(-0.05, 4.7))
    ax.axis("off")
    save(fig, TOPIC, "residue_classes")


def birthday():
    """Probability that n keys, placed independently and uniformly in m slots, do not all differ."""
    def p(n, m):
        return 1 - np.prod(1 - np.arange(n) / m)
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    for m, c in ((101, RED), (365, ORANGE), (1009, BLUE)):
        ns = np.arange(1, 81)
        ax.plot(ns, [p(n, m) for n in ns], color=c, label=f"{m:,} slots")
        half = next(n for n in ns if p(n, m) >= 0.5)
        print("birthday: m", m, "| first n with probability 1/2:", half, "| load", round(half / m, 3), "| p(25)", round(p(25, m), 3))
    ax.axhline(0.5, color=GRAY, lw=0.8, ls=":")
    ax.set(xlabel="keys", ylabel="P(at least one collision)", ylim=(0, 1.02), xlim=(0, 80))
    ax.legend(loc="lower right")
    save(fig, TOPIC, "birthday")


def modulus_choice():
    keys = np.arange(0, 2000, 20)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 1.9), sharey=True)
    for ax, m, c in zip(axes, (100, 101), (RED, BLUE)):
        load = np.bincount(keys % m, minlength=m)
        ax.bar(range(m), load, color=c, width=1.0)
        ax.set(title=f"m = {m}", xlabel="slot")
        print(f"multiples of 20, m {m}: slots used {np.count_nonzero(load)}, fullest {load.max()}")
    axes[0].set_ylabel("keys in the slot")
    save(fig, TOPIC, "modulus_choice")


def word_slots():
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    top = max(len(v) for v in WORD_SLOTS.values())
    for shift, (name, hist), c in zip((-0.2, 0.2), WORD_SLOTS.items(), (RED, BLUE)):
        assert sum(hist) == SLOTS and sum(k * n for k, n in enumerate(hist)) == N_KEYS
        ax.bar(np.arange(len(hist)) + shift, hist, width=0.4, color=c, label={"code sum": "sum of the codes", "fold": "fold with base 31"}[name])
    ax.set(xlabel="words in a slot", ylabel="number of slots")
    ax.set_xticks(range(0, top, 2))
    ax.legend()
    save(fig, TOPIC, "word_slots")


class Open:
    """Open addressing with linear probing or double hashing on a prime number of slots."""
    EMPTY, GONE = -1, -2

    def __init__(self, m, double):
        self.slot, self.m, self.double = np.full(m, self.EMPTY, dtype=np.int64), m, double

    def path(self, k):
        step = 1 + k % (self.m - 1) if self.double else 1
        for i in range(self.m):
            yield (k + i * step) % self.m

    def insert(self, k):
        free = None
        for j in self.path(k):
            if self.slot[j] == self.GONE and free is None:
                free = j
            if self.slot[j] == self.EMPTY:
                self.slot[j if free is None else free] = k
                return
        assert free is not None, "the table is full"
        self.slot[free] = k

    def probes(self, k):
        """Slots inspected by a search for k."""
        for count, j in enumerate(self.path(k), 1):
            if self.slot[j] in (k, self.EMPTY):
                return count
        return self.m

    def delete(self, k):
        for j in self.path(k):
            if self.slot[j] == k:
                self.slot[j] = self.GONE
                return


def probes_against_load():
    rng = np.random.default_rng(42)
    loads = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    runs, misses = 20, 400
    result = {"linear probing": [], "double hashing": [], "chaining": []}
    for a in loads:
        n, tally = int(round(a * SLOTS)), {k: [] for k in result}
        for _ in range(runs):
            keys = rng.choice(10 ** 9, n + misses, replace=False)
            for name, double in (("linear probing", False), ("double hashing", True)):
                t = Open(SLOTS, double)
                for k in keys[:n]:
                    t.insert(int(k))
                tally[name].append(np.mean([t.probes(int(k)) for k in keys[n:]]))
            load = np.bincount(keys[:n] % SLOTS, minlength=SLOTS)
            tally["chaining"].append(np.mean(load[keys[n:] % SLOTS]))
        for name in result:
            result[name].append(np.mean(tally[name]))
    x = np.linspace(0.02, 0.92, 200)
    fig, ax = plt.subplots(figsize=(4.5, 2.9))
    ax.plot(x, (1 + 1 / (1 - x) ** 2) / 2, color=RED, lw=1.1)
    ax.plot(x, 1 / (1 - x), color=BLUE, lw=1.1)
    ax.plot(x, x, color=GREEN, lw=1.1)
    for name, c, mk in (("linear probing", RED, "o"), ("double hashing", BLUE, "s"), ("chaining", GREEN, "^")):
        ax.plot(loads, result[name], mk, color=c, ms=4.5, label=f"{name}, measured")
        print("miss:", name, dict(zip(loads.tolist(), np.round(result[name], 2).tolist())))
    print("formulas at 0.5, 0.7, 0.9: linear", [round((1 + 1 / (1 - v) ** 2) / 2, 2) for v in (.5, .7, .9)], "double", [round(1 / (1 - v), 2) for v in (.5, .7, .9)])
    ax.set(xlabel=r"load factor $\alpha$", ylabel="probes or nodes per miss", ylim=(0.07, 130), xlim=(0, 0.95), yscale="log")
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.legend(loc="upper left")
    save(fig, TOPIC, "probes_load")


def longest_run(used):
    """Longest circular run of occupied slots."""
    if used.all():
        return len(used)
    start = int(np.argmin(used))
    best = run = 0
    for v in np.roll(used, -start):
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def clustering():
    rng = np.random.default_rng(42)
    m, n = 101, 71
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 1.25), sharex=True)
    keys = rng.choice(10 ** 9, n, replace=False)
    for ax, (name, double), c in zip(axes, (("linear probing", False), ("double hashing", True)), (RED, BLUE)):
        t = Open(m, double)
        for k in keys:
            t.insert(int(k))
        used = t.slot >= 0
        ax.bar(range(m), np.ones(m), width=0.9, color=[c if u else "#E3E6EA" for u in used])
        ax.set(yticks=[], xlim=(-0.6, m - 0.4))
        ax.set_title(name, fontsize=8.5, pad=2)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
        print("clusters shown:", name, "| longest run", longest_run(used))
    axes[1].set_xlabel("slot")
    fig.subplots_adjust(hspace=0.75)
    save(fig, TOPIC, "clustering")
    for name, double in (("linear probing", False), ("double hashing", True)):
        runs = []
        for _ in range(400):
            t = Open(m, double)
            for k in rng.choice(10 ** 9, n, replace=False):
                t.insert(int(k))
            runs.append(longest_run(t.slot >= 0))
        print("longest run, mean of 400 tables of 71 keys in 101 slots:", name, round(float(np.mean(runs)), 1))


def tombstones():
    """Miss cost while the number of stored keys stays at half the slots and keys are replaced."""
    rng = np.random.default_rng(42)
    m, n, misses = SLOTS, SLOTS // 2, 400
    checks = list(range(0, 2001, 200))
    total = np.zeros(len(checks))
    runs = 10
    for _ in range(runs):
        pool = [int(k) for k in rng.choice(10 ** 9, n + checks[-1] + misses, replace=False)]
        absent, t = pool[-misses:], Open(m, False)
        live = pool[:n]
        for k in live:
            t.insert(k)
        done = 0
        for c, goal in enumerate(checks):
            while done < goal:
                i = int(rng.integers(n))
                t.delete(live[i])
                live[i] = pool[n + done]
                t.insert(live[i])
                done += 1
            total[c] += np.mean([t.probes(k) for k in absent])
    total /= runs
    fresh = (1 + 1 / (1 - n / m) ** 2) / 2
    fig, ax = plt.subplots(figsize=(4.3, 2.6))
    ax.plot(checks, total, "o-", color=RED, ms=4, label="with tombstones")
    ax.axhline(fresh, color=BLUE, ls="--", label="freshly built table, formula")
    ax.set(xlabel="replacements (one deletion, one insertion)", ylabel="probes per unsuccessful search", ylim=(0, None))
    ax.legend(loc="upper left")
    save(fig, TOPIC, "tombstones")
    print("tombstones: stored", n, "of", m, "|", dict(zip(checks, np.round(total, 1).tolist())), "| fresh", round(fresh, 2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--measure":
        measure(sys.argv[2])
        sys.exit()
    setup()
    traces()
    residue_classes()
    birthday()
    modulus_choice()
    word_slots()
    probes_against_load()
    clustering()
    tombstones()
