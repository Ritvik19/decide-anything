import re

import decide_anything


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", decide_anything.__version__)
