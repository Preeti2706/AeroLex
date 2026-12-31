"""The words AeroLex uses for its answers.

WHAT: The possible answers to "does it apply?" and "is the work done?".
WHY:  The rules engine and the answer key must use the same words.
HOW:  Two enums. "unknown" is a normal answer, not an error.
MATH: none
DOCS: https://docs.python.org/3/library/enum.html#enum.StrEnum
"""

from enum import StrEnum


class Applies(StrEnum):
    """Does the AD apply to this aircraft?"""

    YES = "applicable"
    NO = "not applicable"
    UNKNOWN = "unknown"


class WorkState(StrEnum):
    """Is the work of the AD done?"""

    DONE = "done"
    NOT_DUE = "not due yet"
    OVERDUE = "overdue"  # the limit has passed and no accepted record shows the work
    NOT_NEEDED = "not needed"
    UNKNOWN = "unknown"
