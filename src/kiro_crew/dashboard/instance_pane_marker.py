"""The header the pane relay sets on every request it forwards to a remote.

Its own module so the remote's owner-view seam (``source_providers``) can read
it without importing the relay route.
"""

from __future__ import annotations

#: Present on a request the pane relay forwarded for a capability holder. The
#: remote reads such a request as no owner view (see
#: ``source_providers.owner_view_for_request``), so a relayed pane always reads
#: credential-redacted.
PANE_RELAY_MARKER = "X-Kirocrew-Pane-Relay"
