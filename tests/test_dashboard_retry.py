"""Offline checks for transient public dashboard errors and receipt integrity."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch
from urllib.error import HTTPError

from website import refresh_snapshot as refresh


def error(status, headers=None):
    return HTTPError(refresh.SOURCE, status, "unavailable", headers or {}, io.BytesIO())


@patch("website.refresh_snapshot.time.sleep")
@patch("website.refresh_snapshot.urllib.request.urlopen")
class DashboardRetryTests(unittest.TestCase):
    def test_retry_then_observe_once(self, get, sleep):
        get.side_effect = [error(502), error(504), io.BytesIO(b'{"latest":{}}')]
        with patch.object(refresh, "build_snapshot", return_value={"ok": True}) as build:
            self.assertEqual(refresh.fetch_snapshot(include_latest=True), ({"ok": True}, {}))
            build.assert_called_once()
        self.assertEqual(sleep.call_args_list, [call(5), call(20)])
        self.assertEqual([c.args[0].full_url for c in get.call_args_list], [refresh.SOURCE]*3)

    def test_persistent_502_preserves_previous_and_creates_no_receipt(self, get, sleep):
        get.side_effect = [error(502) for _ in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / "snapshot.json"
            receipts = Path(folder) / "receipts"
            snapshot.write_bytes(b'{"old":true}')
            with patch("sys.argv", ["refresh", str(snapshot), "--seal-dir", str(receipts)]):
                self.assertEqual(refresh.main(), 1)
            self.assertEqual(snapshot.read_bytes(), b'{"old":true}')
            self.assertFalse(receipts.exists())
        self.assertEqual(get.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_no_retries_on_restrictions_or_bad_data(self, get, sleep):
        for failure in [error(401), error(403), error(429), error(503, {"Retry-After": "120"})]:
            get.side_effect = failure
            with self.assertRaises(HTTPError):
                refresh.fetch_snapshot()
        get.side_effect = [io.BytesIO(b"malformed")]
        with self.assertRaises(ValueError):
            refresh.fetch_snapshot()
        sleep.assert_not_called()
        self.assertEqual(get.call_count, 5)
