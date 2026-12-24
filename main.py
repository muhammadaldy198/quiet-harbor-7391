"""Exact minimum set cover, least CPU.

Method: keep only maximal subsets, relabel elements rarest-first, take a
greedy cover as the upper bound, then iterative-deepening depth-first
search from a lower bound (the larger of a greedy element packing and a
largest-subsets size bound), branching on the rarest uncovered element
with memoised uncovered masks.
"""

import os


def solve_one(universe, subsets):
    """Return the minimum number of subsets covering the universe, or -1."""
    full = (1 << universe) - 1
    union = 0
    for mask in subsets:
        union |= mask
    if union != full:
        return -1

    # Deduplicate, drop empty subsets, and keep only maximal ones: a subset
    # contained in another is never needed in a minimum cover.
    masks = sorted({m for m in subsets if m}, key=int.bit_count, reverse=True)
    maximal = []
    for mask in masks:
        for kept in maximal:
            if mask | kept == kept:
                break
        else:
            maximal.append(mask)
    masks = maximal

    # Relabel elements rarest-first so the lowest set bit of an uncovered
    # mask is always a rarest uncovered element.
    frequency = [0] * universe
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            frequency[bit.bit_length() - 1] += 1
            rest ^= bit
    order = sorted(range(universe), key=lambda e: frequency[e])
    position = [0] * universe
    for index, element in enumerate(order):
        position[element] = index
    relabelled = []
    for mask in masks:
        moved = 0
        rest = mask
        while rest:
            bit = rest & -rest
            moved |= 1 << position[bit.bit_length() - 1]
            rest ^= bit
        relabelled.append(moved)
    masks = relabelled

    # conflict[e]: elements sharing some subset with e (for packing bound).
    # containing[e]: subsets that cover e (branch candidates).
    conflict = [0] * universe
    containing = [[] for _ in range(universe)]
    for mask in masks:
        rest = mask
        while rest:
            bit = rest & -rest
            element = bit.bit_length() - 1
            rest ^= bit
            conflict[element] |= mask
            containing[element].append(mask)
    for candidates in containing:
        # Ascending size: the search stack pops the largest candidate first.
        candidates.sort(key=int.bit_count)

    # size_bound[pop]: fewest subsets whose sizes can add up to pop.
    prefix = [0]
    for size in sorted((m.bit_count() for m in masks), reverse=True):
        prefix.append(prefix[-1] + size)
    size_bound = [0] * (universe + 1)
    for pop in range(1, universe + 1):
        count = 1
        while prefix[count] < pop:
            count += 1
        size_bound[pop] = count

    def lower_bound(uncovered):
        # Greedy packing: elements no two of which share a subset each need
        # a distinct subset in any cover.
        rest = uncovered
        packing = 0
        while rest:
            element = (rest & -rest).bit_length() - 1
            rest &= ~conflict[element]
            packing += 1
        by_size = size_bound[uncovered.bit_count()]
        return packing if packing > by_size else by_size

    # Greedy cover: an upper bound on the optimum.
    uncovered = full
    upper = 0
    while uncovered:
        best_gain = 0
        best_mask = 0
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = mask
        uncovered &= ~best_mask
        upper += 1

    bound = lower_bound(full)
    if bound >= upper:
        return upper

    # A narrow beam search usually closes the gap to the optimum, which
    # leaves the exact search only the proof that one fewer cannot work.
    if upper - bound > 1:
        states = {full}
        depth = 0
        while True:
            if 0 in states:
                break
            following = set()
            for uncovered in states:
                element = (uncovered & -uncovered).bit_length() - 1
                for mask in containing[element]:
                    following.add(uncovered & ~mask)
            depth += 1
            if 0 in following:
                break
            if len(following) > 30:
                following = set(sorted(following, key=int.bit_count)[:30])
            states = following
        if depth < upper:
            upper = depth
        if bound >= upper:
            return upper

    # Branch and bound from the beam upper bound downwards: a branch
    # dies when its depth plus a lower bound cannot beat the best
    # cover found so far.
    best = upper
    seen = {}
    # State packs the uncovered mask and the depth in one integer.
    stack = [full]
    while stack:
        state = stack.pop()
        uncovered = state & full
        depth = state >> 40
        if not uncovered:
            if depth < best:
                best = depth
            continue
        if depth + size_bound[uncovered.bit_count()] >= best:
            continue
        rest = uncovered
        packing = 0
        while rest:
            element = (rest & -rest).bit_length() - 1
            rest &= ~conflict[element]
            packing += 1
        if depth + packing >= best:
            continue
        # A second greedy packing from the common end often finds
        # one more pairwise-incompatible element than the first.
        rest = uncovered
        packing = 0
        while rest:
            element = rest.bit_length() - 1
            rest &= ~conflict[element]
            packing += 1
        if depth + packing >= best:
            continue
        previous = seen.get(uncovered)
        if previous is not None and previous <= depth:
            continue
        seen[uncovered] = depth
        element = (uncovered & -uncovered).bit_length() - 1
        child_depth = (depth + 1) << 40
        for mask in containing[element]:
            stack.append((uncovered & ~mask) | child_depth)
    return best


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        numbers = list(map(int, handle.read().split()))
    answers = []
    index = 1
    for _ in range(numbers[0]):
        universe, count = numbers[index], numbers[index + 1]
        index += 2
        subsets = []
        for _ in range(count):
            size = numbers[index]
            index += 1
            mask = 0
            for element in numbers[index:index + size]:
                mask |= 1 << element
            index += size
            subsets.append(mask)
        answers.append(str(solve_one(universe, subsets)))
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(output_dir, stem + ".out"), "w") as handle:
        handle.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
