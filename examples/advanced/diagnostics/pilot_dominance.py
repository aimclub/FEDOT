"""H124. Require a second pilot to lose on cumulative step and paid rounds."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pilot_race as race

progress = race.abandon


def dominated(incumbent, baseline, challenger):
    if not progress(incumbent, baseline, challenger):
        return False
    # Compare against a model that spent no more rounds or cumulative step.
    paid = min(len(challenger), 30)
    return challenger[-1] >= baseline[paid-1]


def summarize(root):
    with patch.object(race, 'abandon', dominated):
        return race.summarize(root)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(sys.argv[1])
    with (root/'h124-summary.json').open('x') as out:
        json.dump(summarize(root), out, indent=2, allow_nan=False)
