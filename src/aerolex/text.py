"""Text cleaning shared by the fleet and AD code.

WHAT: Turns look-alike dashes into the plain "-" found on a keyboard.
WHY:  Official documents write "737-8" and "2023-13156" with different dashes,
      and an exact comparison then fails without any visible reason.
HOW:  Replace three Unicode dashes. Use it for comparing, never for storing.
DOCS: https://docs.python.org/3/library/stdtypes.html#str.translate
"""

# Hyphen, non-breaking hyphen and en dash all become the plain "-".
_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2013": "-"})


def plain_dashes(text: str) -> str:
    """Return the text with every look-alike dash replaced by "-"."""
    return text.translate(_DASHES)
