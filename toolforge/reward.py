"""Fixed, CPU-only outcome reward. Loadable by file path without importing the training stack."""

REWARD_VERSION = "exact_match_v1"


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    """Scalar callback for verl's custom reward interface.

    ground_truth is the canonical text produced by protocol.response(row["calls"]).
    The decoder must remove only the terminal EOS. Preserve all remaining characters.
    """
    if not isinstance(ground_truth, str) or not ground_truth:
        raise ValueError("Expected a non-empty serialized ground truth, including <no_call/> for no calls")
    if not isinstance(solution_str, str):
        raise TypeError("Expected decoded response text")
    return float(solution_str == ground_truth)
