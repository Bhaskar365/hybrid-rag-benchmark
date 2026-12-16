
"""
Stratified dev/test split.

Pure: no LLM clients, no I/O, no config imports. Extracted from
DatasetBuilder so it can be tested without constructing three LLMClients
and a SentenceTransformer.
"""

import logging
import math
import random
from collections import Counter, defaultdict
from collections.abc import Sequence

logger = logging.getLogger(__name__)

def _allocate(counts: dict[str, int], n:int) -> dict[str, int]:
    """
    Proportionally allocate n items across pools of the given sizes.

    Uses largest-remainder: floor every exact share, then hand the leftover
    to whichever pools were rounded down hardest. This sums to n exactly,
    unlike round(), and has no positional bias toward whichever key happens
    to be last in the dict.

    Never allocates more than a pool actually holds.
    """
    total = sum(counts.values())
    if total == 0 or n <= 0:
        return { key: 0 for key in counts }

    n = min(n, total)
    exact = { key: counts[key] * n / total for key in counts }
    alloc = { key: int(math.floor(value)) for key, value in exact.items() }
    order = sorted(counts, key=lambda k: exact[k] - alloc[k],reverse=True)

    remainder = n - sum(alloc.values())
    guard = 0
    while remainder > 0 and guard < 10 * (len(order) + n):
        key = order[guard % len(order)]
        if alloc[key] < counts[key]:
            alloc[key] += 1
            remainder -= 1
        guard += 1

    return alloc

def stratified_split(questions: Sequence, test_fraction: float, rng: random.Random) -> tuple[list,list]:
    """
    Split by question_type proportionally. Returns (dev, test).

    Everything not allocated to test goes to dev, so no question is
    discarded. The previous implementation allocated an absolute TEST_FRACTION
    first and DEV_FRACTION from the remainder, so any run with fewer than
    TEST_FRACTION + DEV_FRACTION questions silently produced an empty dev set.
    """

    n = len(questions)
    if n == 0:
        return [], []
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if n < 20:
        logger.warning("only %d questions; the split will be unreliable", n)

    pools: dict[str,list] = defaultdict(list)
    for question in questions:
        pools[question.question_type].append(question)
    for pool in pools.values():
        rng.shuffle(pool)

    counts = { key: len(value) for key,value in pools.items() }
    test_alloc = _allocate(counts, round(n * test_fraction))

    test:list = []
    dev:list = []
    for qtype, pool in pools.items():
        take = test_alloc.get(qtype, 0)
        test.extend(pool[:take])
        dev.extend(pool[take:])

    rng.shuffle(test)
    rng.shuffle(dev)

    assert len(dev) + len(test) == n, "split must not drop questions"
    logger.info(
        "Split %d questions -> dev=%d test=%d | dev mix=%s | test mix=%s",
        n, len(dev), len(test), _mix(dev), _mix(test),
    )

    return dev,test



def _mix(questions: Sequence) -> dict[str, int]:
    return dict(Counter(q.question_type for q in questions))
