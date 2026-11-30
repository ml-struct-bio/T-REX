"""Cyclic relabelling of a configured hotspot cleft over interchangeable target chains."""
from __future__ import annotations


def cleft_images(hotspots, chains) -> list[list[tuple[str, int]]]:
    # The cyclic relabelling, and therefore the ``cleft_index`` that ``af2_site_status``
    # reports as ``@c3_image_k``, must not depend on the order in which the caller passes
    # the chains. Sorting canonicalises it for every caller at once; shift 0 is the
    # identity relabel, so image 0 is the configured cleft.
    order = sorted(chains)
    images = []
    for shift in range(len(order)):
        relabel = {order[i]: order[(i + shift) % len(order)] for i in range(len(order))}
        images.append([(relabel[c], k) for c, k in hotspots])
    return images
