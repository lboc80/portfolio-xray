from __future__ import annotations

import portfolio_analyzer


def test_version_is_a_string() -> None:
    assert isinstance(portfolio_analyzer.__version__, str)
