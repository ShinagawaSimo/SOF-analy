"""Numba kernels for exact document-block pruning."""

from heapq import heappop, heappush, heapreplace

import numpy as np
from numba import njit


@njit(cache=True)
def block_index(posting_offsets, documents, values, block_size):
    term_blocks = np.zeros(len(posting_offsets), dtype=np.int64)
    for term in range(len(posting_offsets) - 1):
        last_block = -1
        count = 0
        for position in range(posting_offsets[term], posting_offsets[term + 1]):
            block = documents[position] // block_size
            if block != last_block:
                count += 1
                last_block = block
        term_blocks[term + 1] = term_blocks[term] + count

    blocks = np.empty(term_blocks[-1], dtype=np.int32)
    starts = np.empty(len(blocks) + 1, dtype=np.int64)
    maximums = np.empty(len(blocks), dtype=np.float32)
    for term in range(len(posting_offsets) - 1):
        last_block = -1
        current = term_blocks[term] - 1
        for position in range(posting_offsets[term], posting_offsets[term + 1]):
            block = documents[position] // block_size
            if block != last_block:
                current += 1
                blocks[current] = block
                starts[current] = position
                maximums[current] = values[position]
                last_block = block
            elif values[position] > maximums[current]:
                maximums[current] = values[position]
    starts[-1] = posting_offsets[-1]
    return term_blocks, blocks, starts, maximums


@njit(cache=True)
def rank_blocks(query_offsets, query_terms, query_weights, posting_offsets, documents, values, block_size, limit):
    term_blocks, blocks, starts, maximums = block_index(posting_offsets, documents, values, block_size)
    document_count = len(query_offsets) - 1
    block_count = (document_count + block_size - 1) // block_size
    max_query_terms = 0
    for query in range(document_count):
        max_query_terms = max(max_query_terms, query_offsets[query + 1] - query_offsets[query])
    contributions = np.empty((block_count, max_query_terms), dtype=np.int64)
    contribution_weights = np.empty(contributions.shape, dtype=np.float32)
    counts = np.zeros(block_count, dtype=np.int64)
    upper_scores = np.empty(block_count, dtype=np.float32)
    active = np.empty(block_count, dtype=np.int32)
    scores = np.empty(block_size, dtype=np.float32)
    rankings = np.full((document_count, limit), -1, dtype=np.int32)
    stats = np.zeros(4, dtype=np.int64)

    for query in range(document_count):
        active_count = 0
        for position in range(query_offsets[query], query_offsets[query + 1]):
            term, weight = query_terms[position], query_weights[position]
            stats[2] += posting_offsets[term + 1] - posting_offsets[term]
            for posting_block in range(term_blocks[term], term_blocks[term + 1]):
                block = blocks[posting_block]
                slot = counts[block]
                if slot == 0:
                    active[active_count] = block
                    active_count += 1
                    upper_scores[block] = 0
                # Positive float32 operations in query order bound every score in the block.
                upper_scores[block] += maximums[posting_block] * weight
                contributions[block, slot] = posting_block
                contribution_weights[block, slot] = weight
                counts[block] += 1

        stats[0] += active_count
        order = np.argsort(upper_scores[active[:active_count]])
        # Heap entries order the worst hit first and break score ties by lower document offset.
        top = [(np.float32(0), np.int64(0))]
        top.pop()
        for order_position in range(active_count - 1, -1, -1):
            block = active[order[order_position]]
            begin = np.int64(block) * block_size
            if len(top) == limit:
                bound = upper_scores[block]
                if bound < top[0][0]:
                    break
                if bound == top[0][0] and -begin <= top[0][1]:
                    continue
            stats[1] += 1
            scores.fill(0)
            for slot in range(counts[block]):
                posting_block = contributions[block, slot]
                weight = contribution_weights[block, slot]
                start, stop = starts[posting_block], starts[posting_block + 1]
                stats[3] += stop - start
                for position in range(start, stop):
                    offset = documents[position] - begin
                    scores[offset] += values[position] * weight

            for offset in range(min(block_size, document_count - begin)):
                document = begin + offset
                score = scores[offset]
                if document == query or score <= 0:
                    continue
                hit = score, -document
                if len(top) < limit:
                    heappush(top, hit)
                elif hit > top[0]:
                    heapreplace(top, hit)

        for index in range(active_count):
            counts[active[index]] = 0
        for position in range(len(top) - 1, -1, -1):
            rankings[query, position] = -heappop(top)[1]
    return rankings, stats
