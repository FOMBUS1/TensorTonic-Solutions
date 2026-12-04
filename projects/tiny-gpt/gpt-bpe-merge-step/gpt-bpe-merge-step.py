def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    frequencies = {}
    for i in range(len(ids)-1):
        sequence = (ids[i], ids[i+1])
        frequencies[sequence] = frequencies.get(sequence, 0) + 1

    most_frequent = max(frequencies, key=frequencies.get)

    new_ids = []
    skip = False
    for i in range(len(ids)-1):
        if skip:
          skip = False
          if i == len(ids) - 2:
            new_ids.append(ids[i+1])
          continue
        sequence = (ids[i], ids[i+1])
        if sequence == most_frequent:
            new_ids.append(new_id)
            skip = True
        else:
            new_ids.append(ids[i])
            if i == len(ids) - 2:
                new_ids.append(ids[i+1])
    return ((most_frequent[0], most_frequent[1]), new_ids)