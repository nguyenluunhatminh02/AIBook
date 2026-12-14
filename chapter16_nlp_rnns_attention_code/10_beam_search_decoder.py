"""Generic beam search decoder; includes a deterministic toy next-token model."""
import numpy as np


def beam_search(step_fn, start_tokens, end_id, beam_width=3, max_length=20, length_penalty=0.0):
    """step_fn(prefix) returns next-token probabilities; prefix is a list of token IDs."""
    beams = [(list(start_tokens), 0.0, False)]
    for _ in range(max_length):
        candidates = []
        all_finished = True
        for seq, logp, finished in beams:
            if finished:
                candidates.append((seq, logp, True))
                continue
            all_finished = False
            probs = np.asarray(step_fn(seq), dtype=np.float64)
            probs = np.clip(probs, 1e-12, 1.0)
            probs /= probs.sum()
            top_ids = np.argsort(probs)[-beam_width:][::-1]
            for token_id in top_ids:
                new_seq = seq + [int(token_id)]
                new_logp = logp + float(np.log(probs[token_id]))
                candidates.append((new_seq, new_logp, int(token_id) == end_id))
        if all_finished:
            break
        def rank(item):
            seq, score, _ = item
            denom = ((5 + max(1, len(seq))) / 6) ** length_penalty
            return score / denom
        beams = sorted(candidates, key=rank, reverse=True)[:beam_width]
        if all(b[2] for b in beams):
            break
    return sorted(beams, key=lambda b: b[1], reverse=True)


def main():
    # Vocabulary: 0=SOS, 1=EOS, 2=red, 3=blue, 4=bird
    transitions = {
        0: np.array([.01, .01, .55, .35, .08]),
        2: np.array([.01, .05, .05, .10, .79]),
        3: np.array([.01, .08, .10, .05, .76]),
        4: np.array([.01, .85, .05, .05, .04]),
    }
    step = lambda prefix: transitions.get(prefix[-1], np.array([.01, .95, .01, .01, .02]))
    results = beam_search(step, [0], end_id=1, beam_width=3, max_length=6)
    for seq, score, done in results:
        print(seq, f"log_probability={score:.3f}", "finished=" + str(done))


if __name__ == "__main__":
    main()
