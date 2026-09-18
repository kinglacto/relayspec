"""Deterministic half-coverage of the explicitly declared token population."""
import hashlib
import random


def select_positions(token_hash, prompt_length, length, segment):
    if not 0 <= prompt_length < length:
        raise ValueError('Expected a nonempty response')
    if segment not in ('response', 'prompt_response'):
        raise ValueError('Declare response or prompt_response')
    # Include the final response position, matching the historical prompt/response scope.
    spans = [('response', prompt_length, length)]
    if segment == 'prompt_response':
        spans.insert(0, ('prompt', 0, prompt_length))
    selected = []
    for name, start, stop in spans:
        population = list(range(start, stop))
        seed = int(hashlib.sha256(f'42:{token_hash}:mse50:{name}'.encode()).hexdigest()[:16], 16)
        # ceil(N/2) is explicit for odd populations; no fixed maximum.
        selected.extend(random.Random(seed).sample(population, (len(population) + 1) // 2))
    return sorted(selected)
