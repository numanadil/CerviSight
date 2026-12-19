"""
Clinical scoring utilities.
"""

from typing import Dict


def calculate_total_score(predictions: Dict[str, int]) -> int:
    """
    Calculate total clinical score.

    Parameters
    ----------
    predictions : dict
        Clinical predictions.

    Returns
    -------
    int
    """

    return (
        predictions["acetowhite"]
        + predictions["lesion_margin"]
        + predictions["lesion_size"]
        + predictions["scj"]
        + predictions["surface_lesion"]
        + predictions["contact_bleeding"]
    )


def calculate_final_class(total_score: int) -> int:
    """
    Clinical decision rule.

    0-3  -> Negative
    4-8  -> Positive
    >=9  -> Suspicious
    """

    if total_score <= 3:
        return 0

    if total_score <= 8:
        return 1

    return 2