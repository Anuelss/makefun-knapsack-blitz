"""Exact 0/1 knapsack solver.

Reads a batch of cases from the only file in /input and writes one answer
per case to the matching file in /output.  Each case is solved by whichever
exact method fits its shape: the plain sum when every usable item fits,
branch and bound (with a node budget) when the fractional bound is tight,
a DP over capacities or over values when one of those tables is small, and
meet in the middle for few items with huge weights and values.
"""

import os
from bisect import bisect_right


def packed_layout(cells, limit, step=1):
    """Cell width and masks for packing a DP table into one big integer.

    Every cell holds a value below 2**(width-1); the top bit of each cell
    is a guard bit that lets one subtraction compare all cells at once
    without borrows crossing between them.  Python's big-integer arithmetic
    then updates the whole table in C instead of one Python step per cell.
    """
    width = step
    while (1 << (width - 1)) <= limit:
        width += step
    ones = ((1 << (cells * width)) - 1) // ((1 << width) - 1)
    return width, ones, ones << (width - 1), (1 << (cells * width)) - 1


def dp_capacity(pairs, capacity, total_value):
    """Max value for each capacity, table packed into a single integer.

    Shifting the packed table by weight cells aligns dp[c-weight] under
    dp[c]; adding value to every cell gives the candidate table, and the
    guard bits select, cell by cell, whichever of candidate or current
    is larger.  Every cell carries an offset of the largest item value,
    so in cells below the item's weight -- where the shifted table
    contributes nothing and the candidate is just the item's value --
    the current cell always wins and the item is never taken there.
    """
    offset = max(value for _, value in pairs)
    width, ones, high, full = packed_layout(
        capacity + 1, total_value + offset
    )
    cell_mask = (1 << width) - 1
    dp = offset * ones
    for weight, value in pairs:
        candidate = ((dp << (weight * width)) + value * ones) & full
        chosen = ((candidate | high) - dp) & high
        mask = (chosen >> (width - 1)) * cell_mask
        dp = (candidate & mask) | (dp & ~mask)
    return ((dp >> (capacity * width)) & cell_mask) - offset


def dp_value(pairs, capacity, total_value, total_weight):
    """Min weight for each total value, table packed into one integer.

    As above, but the guard bits select the smaller weight per value.
    Cells below the item's value get the unreachable weight in the
    candidate, since the item cannot be taken there.
    """
    unreachable = total_weight + 1
    heaviest = max(weight for weight, _ in pairs)
    width, ones, high, full = packed_layout(
        total_value + 1, unreachable + heaviest, step=8
    )
    dp = unreachable * (ones - 1)  # cell 0 is 0, the rest unreachable
    for weight, value in pairs:
        shift = value * width
        low = (1 << shift) - 1
        candidate = ((dp << shift) + weight * ones) & full & ~low
        candidate |= unreachable * (ones & low)
        chosen = ((dp | high) - candidate) & high
        mask = chosen | (chosen - (chosen >> (width - 1)))
        dp = (candidate & mask) | (dp & ~mask)
    cell_bytes = width // 8
    table = dp.to_bytes((total_value + 1) * cell_bytes, "little")
    for value in range(total_value, -1, -1):
        start = value * cell_bytes
        if int.from_bytes(table[start:start + cell_bytes], "little") <= capacity:
            return value
    return 0


def branch_and_bound(pairs, capacity, node_limit):
    """Depth-first search in value-density order.

    The upper bound at a node is the fractional-knapsack fill of the
    remaining items, found with one binary search over prefix sums.
    Returns None when the node budget runs out, so the caller can fall
    back to a table method instead of trusting a heuristic answer.
    """
    items = sorted(pairs, key=lambda p: p[1] / p[0], reverse=True)
    weights, values = zip(*items)
    count = len(items)
    prefix_weight = [0] * (count + 1)
    prefix_value = [0] * (count + 1)
    for i in range(count):
        prefix_weight[i + 1] = prefix_weight[i] + weights[i]
        prefix_value[i + 1] = prefix_value[i] + values[i]

    room = capacity
    best = max(values)
    greedy = 0
    for weight, value in items:
        if weight <= room:
            room -= weight
            greedy += value
    if greedy > best:
        best = greedy

    stack = [(0, capacity, 0)]
    nodes = 0
    while stack:
        index, room, taken = stack.pop()
        nodes += 1
        if nodes > node_limit:
            return None
        if taken > best:
            best = taken
        if index >= count:
            continue
        # Furthest item the fractional fill reaches from here.
        reach = bisect_right(
            prefix_weight, prefix_weight[index] + room, index + 1, count + 1
        ) - 1
        bound = taken + prefix_value[reach] - prefix_value[index]
        if reach < count:
            leftover = room - (prefix_weight[reach] - prefix_weight[index])
            bound += leftover * values[reach] // weights[reach]
        if bound <= best:
            continue
        stack.append((index + 1, room, taken))
        weight = weights[index]
        if weight <= room:
            stack.append((index + 1, room - weight, taken + values[index]))
    return best


def subset_sums(items):
    weights = [0]
    values = [0]
    for weight, value in items:
        weights += [total + weight for total in weights]
        values += [total + value for total in values]
    return weights, values


def meet_in_the_middle(pairs, capacity):
    half = len(pairs) // 2
    left_weights, left_values = subset_sums(pairs[:half])
    right_weights, right_values = subset_sums(pairs[half:])

    # Keep only right subsets that no lighter subset matches or beats.
    frontier_weights = []
    frontier_values = []
    best_value = -1
    for weight, value in sorted(zip(right_weights, right_values)):
        if weight > capacity:
            break
        if value > best_value:
            frontier_weights.append(weight)
            frontier_values.append(value)
            best_value = value

    best = 0
    for weight, value in zip(left_weights, left_values):
        if weight <= capacity:
            spot = bisect_right(frontier_weights, capacity - weight) - 1
            total = value + frontier_values[spot]
            if total > best:
                best = total
    return best


def trim_by_weight(pairs, capacity):
    """Drop items that can never all be taken together.

    At most capacity // weight items of one weight fit, so for each weight
    only that many of the most valuable ones can appear in an optimum.
    This collapses huge batches of light items before any table is built.
    """
    by_weight = [[] for _ in range(capacity + 1)]
    for weight, value in pairs:
        by_weight[weight].append(value)
    trimmed = [(0, value) for value in by_weight[0]]
    for weight in range(1, capacity + 1):
        values = by_weight[weight]
        keep = capacity // weight
        if len(values) > keep:
            values = sorted(values, reverse=True)[:keep]
        trimmed += [(weight, value) for value in values]
    return trimmed


def solve(pairs, capacity, total_weight, total_value):
    if not pairs:
        return 0
    if total_weight <= capacity:
        return total_value

    if capacity <= 4000 and len(pairs) > 8 * capacity + 200:
        pairs = trim_by_weight(pairs, capacity)
        weights, values = zip(*pairs)
        total_weight = sum(weights)
        total_value = sum(values)
        if total_weight <= capacity:
            return total_value

    count = len(pairs)
    capacity_cost = count * capacity
    value_cost = count * total_value

    if count <= 30 and capacity > 80:
        answer = branch_and_bound(pairs, capacity, 4000)
        if answer is not None:
            return answer
        return meet_in_the_middle(pairs, capacity)

    if min(capacity_cost, value_cost) > 8000:
        answer = branch_and_bound(pairs, capacity, 1200)
        if answer is not None:
            return answer

    if capacity_cost <= value_cost:
        return dp_capacity(pairs, capacity, total_value)
    return dp_value(pairs, capacity, total_value, total_weight)


def run(data):
    numbers = list(map(int, data.split()))
    if not numbers:
        return b""
    answers = []
    index = 1
    for _ in range(numbers[0]):
        count = numbers[index]
        capacity = numbers[index + 1]
        index += 2
        stop = index + 2 * count
        weights = numbers[index:stop:2]
        values = numbers[index + 1:stop:2]
        index = stop
        if count >= 1000 and sum(weights) <= capacity and min(values) >= 0:
            # Every item fits: C-speed sums answer the case outright.
            answers.append(str(sum(values)))
            continue
        pairs = [
            (weight, value)
            for weight, value in zip(weights, values)
            if weight <= capacity and value > 0
        ]
        if pairs:
            weights, values = zip(*pairs)
            answers.append(
                str(solve(pairs, capacity, sum(weights), sum(values)))
            )
        else:
            answers.append("0")
    return ("\n".join(answers) + "\n").encode()


def main():
    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if not names:
        import sys

        sys.stdout.buffer.write(run(sys.stdin.buffer.read()))
        return
    name = names[0]
    with open("/input/" + name, "rb") as handle:
        result = run(handle.read())
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name[:-3] + ".out", "wb") as handle:
        handle.write(result)


if __name__ == "__main__":
    main()
