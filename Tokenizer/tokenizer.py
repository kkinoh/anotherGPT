ids = [] # ...

def get_stats(ids: list[str]):
    counts = {}
    for consec in zip(ids, ids[1:]):
        counts[consec] = 1 if consec not in counts.items() else counts[consec] + 1

    return counts

stats = get_stats(ids)
sorted_counts = sorted(((v, k) for k, v in stats.items()), reverse=True)

top_pair = max(stats, key=stats.get)

def merge(ids, pair, idx):
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1

    return newids