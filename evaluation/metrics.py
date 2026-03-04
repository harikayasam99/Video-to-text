def wer(ref, hyp):
    r = ref.split()
    h = hyp.split()
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]

    for i in range(len(r)+1):
        d[i][0] = i
    for j in range(len(h)+1):
        d[0][j] = j

    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            cost = 0 if r[i-1] == h[j-1] else 1
            d[i][j] = min(
                d[i-1][j] + 1,
                d[i][j-1] + 1,
                d[i-1][j-1] + cost
            )

    return d[-1][-1] / len(r)
