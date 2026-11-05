"""Interface drivers.

Everything here renders `Turn`s and feeds utterances back in. No pipeline logic
lives in this package — see `s2r.clarification.turns` for why that boundary
exists.
"""

from s2r.ui.app import build_app, launch

__all__ = ["build_app", "launch"]
