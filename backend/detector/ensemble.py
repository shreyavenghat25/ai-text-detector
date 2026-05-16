import math


def perplexity_to_ai_prob(ppl: float) -> float:
    if ppl == float("inf") or ppl != ppl:
        return 0.5
    midpoint = 45.0
    steepness = 0.08
    return 1.0 / (1.0 + math.exp(steepness * (ppl - midpoint)))


def burstiness_to_ai_prob(burst: float) -> float:
    b = max(0.0, min(burst, 1.2))
    return max(0.0, min(1.0, 0.9 - 0.8 * b))


def combine(perplexity: float, feats: dict, classifier_ai_prob: float = None,
            classifier_loaded: bool = False) -> dict:
    ppl_ai = perplexity_to_ai_prob(perplexity)
    burst_ai = burstiness_to_ai_prob(feats["burstiness"])

    components = {
        "perplexity_ai_prob": ppl_ai,
        "burstiness_ai_prob": burst_ai,
    }

    if classifier_loaded and classifier_ai_prob is not None:
        # The trained classifier is kept in the response for transparency,
        # but it does not contribute to the final score. Its outputs proved
        # too compressed on our HC3-trained model to add useful signal beyond
        # what perplexity and burstiness already provide.
        components["classifier_ai_prob"] = classifier_ai_prob

    # Final score uses perplexity + burstiness only
    weights = {"perplexity": 0.6, "burstiness": 0.4}
    total_w = sum(weights.values())
    ai_score = (weights["perplexity"] * ppl_ai + weights["burstiness"] * burst_ai) / total_w

    ai_score = max(0.0, min(1.0, ai_score))
    confidence = abs(ai_score - 0.5) * 2

    return {
        "ai_probability": ai_score,
        "human_probability": 1 - ai_score,
        "confidence": confidence,
        "components": components,
    }