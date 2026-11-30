"""Collection-time window validation with no trex imports (a qualification-closure leaf)."""
from math import isfinite


def validate(window):
    if (not isinstance(window,dict) or set(window)!={"start","end"}
            or any(type(window[k]) not in (int,float) or not isfinite(window[k]) for k in window)
            or window['end']<window['start']):
        raise ValueError("Invalid collection-time window")
    return dict(window)
