from __future__ import annotations

import portfolio_xray


def test_version_is_a_string() -> None:
    assert isinstance(portfolio_xray.__version__, str)
