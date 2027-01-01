"""Figures and counted costs for the deck "Linked Lists, Stacks and Queues".

Run from the repository root:
    python LaTeX/images/_scripts/linked_lists_stacks_queues.py
Needs numpy and Matplotlib. It runs in a few seconds and downloads nothing.

Every cost is a count made by running the operation, so it does not depend on
the computer:
    moves     an element is written to another array slot
    steps     a next reference is followed
    writes    a next, head or tail reference is assigned
    reads     an array slot is read by index
The byte counts of a node and a list come from sys.getsizeof and depend on the
Python version, which is printed with them.
"""
import platform
import sys

import numpy as np

from style import BLUE, CYAN, GRAY, ORANGE, RED, plt, save, setup

TOPIC = "linked-lists-stacks-queues"


class Node:
    __slots__ = ("value", "next")

    def __init__(self, value, next=None):
        self.value = value
        self.next = next


def chain(values):
    """Head of a singly linked list that holds the values in order."""
    head = None
    for v in reversed(values):
        head = Node(v, head)
    return head


def insert_array(a, i, v):
    """Insert v at index i by shifting, and return the number of moves."""
    a.append(None)
    moves = 0
    for j in range(len(a) - 1, i, -1):
        a[j] = a[j - 1]
        moves += 1
    a[i] = v
    return moves


def insert_linked(head, i, v):
    """Insert v at index i >= 1 of a linked list. Returns (steps, writes)."""
    p, steps = head, 0
    for _ in range(i - 1):
        p = p.next
        steps += 1
    p.next = Node(v, p.next)
    return steps, 2


def position_cost(n=1000):
    xs = np.arange(1, n + 1, 37)
    moves = [insert_array(list(range(n)), int(i), -1) for i in xs]
    steps, writes = zip(*(insert_linked(chain(range(n)), int(i), -1) for i in xs))
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.plot(xs, moves, color=RED, label="array: moves")
    ax.plot(xs, steps, color=BLUE, label="linked list: steps to find the place")
    ax.plot(xs, writes, color=CYAN, ls="--", label="linked list: link writes")
    ax.set(xlabel="position of the new element", ylabel="count", ylim=(-30, 1330))
    ax.legend(loc="upper center", ncol=1)
    save(fig, TOPIC, "position_cost")
    print("position cost, n =", n, "| first", (moves[0], steps[0], writes[0]), "| last", (moves[-1], steps[-1], writes[-1]))


def drain_shifting(n):
    """Dequeue n elements from the front of an array by shifting. Returns moves."""
    a, size, moves = list(range(n)), n, 0
    while size:
        for j in range(1, size):
            a[j - 1] = a[j]
            moves += 1
        size -= 1
    return moves


def drain_circular(n):
    """Dequeue n elements from a circular buffer. Returns reads."""
    a, front, size, reads = list(range(n)), 0, n, 0
    while size:
        assert a[front] == n - size
        reads += 1
        front = (front + 1) % n
        size -= 1
    return reads


def drain_linked(n):
    """Dequeue n elements from a linked queue. Returns head and tail writes."""
    head, writes = chain(range(n)), 0
    while head is not None:
        head = head.next
        writes += 1
    return writes + 1                       # the tail is cleared with the last node


def queue_drain():
    ns = [100, 200, 400, 800, 1600]
    shift = [drain_shifting(n) for n in ns]
    ring = [drain_circular(n) for n in ns]
    linked = [drain_linked(n) for n in ns]
    assert shift == [n * (n - 1) // 2 for n in ns]
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.loglog(ns, shift, "o-", color=RED, label="array with shifting: moves")
    ax.loglog(ns, linked, "^-", color=BLUE, label="linked queue: reference writes")
    ax.loglog(ns, ring, "s--", color=ORANGE, ms=4, label="circular buffer: reads")
    ax.set(xlabel="elements in the queue, all removed", ylabel="total count", ylim=(50, 6e7))
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.legend(loc="upper left")
    save(fig, TOPIC, "queue_drain")
    print("drain: n, shifting, circular, linked", list(zip(ns, shift, ring, linked)))


def search_array(a, key):
    """Binary search by index. Returns the number of reads."""
    lo, hi, reads = 0, len(a), 0
    while lo < hi:
        mid = (lo + hi) // 2
        value = a[mid]
        reads += 1
        if value == key:
            return reads
        if value < key:
            lo = mid + 1
        else:
            hi = mid
    return reads


def search_linked(head, n, key):
    """Binary search in a linked list, walking from the node at lo. Returns (steps, comparisons)."""
    lo, hi, start, steps, compared = 0, n, head, 0, 0
    while lo < hi:
        mid = (lo + hi) // 2
        p = start
        for _ in range(mid - lo):
            p = p.next
            steps += 1
        compared += 1
        if p.value == key:
            return steps, compared
        if p.value < key:
            lo, start = mid + 1, p.next
            steps += 1
        else:
            hi = mid
    return steps, compared


def indexing():
    ns = [2 ** k for k in range(4, 13)]
    reads, steps, compared, scan = [], [], [], []
    for n in ns:
        a, head = list(range(n)), chain(range(n))
        reads.append(np.mean([search_array(a, k) for k in range(n)]))
        cost = np.mean([search_linked(head, n, k) for k in range(n)], axis=0)
        steps.append(cost[0])
        compared.append(cost[1])
        scan.append(np.mean(range(n)))         # key k is k steps away from the head
        assert scan[-1] == (n - 1) / 2 and compared[-1] == reads[-1]
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.loglog(ns, steps, "^-", color=BLUE, label="binary search, linked list: steps")
    ax.loglog(ns, scan, "s--", color=GRAY, ms=4, label="scan from the head: steps")
    ax.loglog(ns, reads, "o-", color=RED, label="binary search, array: reads")
    ax.set(xlabel="sorted elements", ylabel="mean count per lookup", ylim=(2, 3e5))
    ax.set_xticks(ns[::2], [str(n) for n in ns[::2]])
    ax.minorticks_off()
    ax.legend(loc="upper left")
    save(fig, TOPIC, "indexing_cost")
    for row in zip(ns, reads, steps, compared, scan, [s + 1 for s in scan]):
        print("lookup: n %5d | array reads %6.2f | linked steps %8.1f, comparisons %6.2f | scan steps %8.1f, comparisons %8.1f" % row)


def memory(n=1000):
    """Bytes used by the structure alone; the n values are shared and not counted."""
    exact = [None] * n
    grown = []
    for _ in range(n):
        grown.append(None)
    print(f"CPython {platform.python_version()}, {8 * (sys.maxsize.bit_length() + 1) // 8} bit")
    print("bytes: node", sys.getsizeof(Node(None)), "| list of n by size", sys.getsizeof(exact),
          "| list of n by append", sys.getsizeof(grown), "| linked list of n", n * sys.getsizeof(Node(None)),
          "| empty list", sys.getsizeof([]))


def traces():
    """Recompute the worked examples of the slides."""
    # Stack and queue: 5, 8, 3 pushed or enqueued.
    stack, seen = [], []
    for op in (5, 8, 3, None, 6, None, None):
        seen.append(stack.pop()) if op is None else stack.append(op)
    assert seen == [3, 6, 8] and stack == [5]
    # Brackets.
    def check(text):
        pairs, open_ = {")": "(", "]": "[", "}": "{"}, []
        for i, c in enumerate(text):
            if c in "([{":
                open_.append((c, i))
            elif c in pairs:
                if not open_:
                    return i, "nothing open"
                o, at = open_.pop()
                if o != pairs[c]:
                    return i, f"{o} at {at} is open"
        return open_ or "balanced"
    for text in ("f(a))", "f(a]", "f(a[0]", "([]{)}"):
        print("brackets:", text, check(text))
    # Circular buffer of capacity 5.
    slot, front, size = [None] * 5, 0, 0
    for op in (12, 31, 47, 58, None, None, None, 63, 70, None):
        if op is None:
            slot[front], front, size = None, (front + 1) % 5, size - 1
        else:
            slot[(front + size) % 5], size = op, size + 1
    assert (slot, front, size) == ([70, None, None, None, 63], 4, 2)
    # Growing: element j moves from slot (3 + j) mod 5 to slot j.
    old = [70, 81, 92, 58, 63]
    assert [old[(3 + j) % 5] for j in range(5)] == [58, 63, 70, 81, 92]
    # Reads and insertions at the front, n = 1000.
    for r, w in ((100, 1), (20, 10), (10, 100)):
        print("workload: reads", r, "insertions", w, "| array", r + 1000 * w, "| linked", 500 * r + 2 * w)


if __name__ == "__main__":
    setup()
    traces()
    position_cost()
    queue_drain()
    indexing()
    memory()
