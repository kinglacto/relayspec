"""Shared cell styling for the main-text tables: best value bold, second best underlined.
Ranking uses the displayed (rounded) values, so displayed ties share the style."""
import re


def shown(s):
    return float(re.search(r'-?\d+(\.\d+)?', s).group(0))


def ranked(values, fmt, higher=True, underline_min=2):
    """Format a list of comparable values (None -> '--'). Bold the best; underline the second best
    when at least `underline_min` values are compared."""
    values = [None if v is None else shown(fmt(v)) for v in values]
    live = sorted({v for v in values if v is not None}, reverse=higher)
    out = []
    for v in values:
        if v is None:
            out.append('--'); continue
        s = fmt(v)
        if len(live) > 1 and v == live[0]:
            s = r'\textbf{' + s + '}'
        elif len([x for x in values if x is not None]) >= underline_min and len(live) > 1 and v == live[1]:
            s = r'\underline{' + s + '}'
        out.append(s)
    return out
