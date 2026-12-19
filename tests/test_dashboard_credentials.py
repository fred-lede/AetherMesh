from __future__ import annotations

from unittest.mock import MagicMock

import dashboard.dashboard_server as dashboard_server


class TestCredentialsPutNotifiesRouters:
    def test_credentials_put_notifies_routers_after_save(self, monkeypatch):
        save_mock = MagicMock()
        monkeypatch.setattr(type(dashboard_server.settings), "save_cloud_credentials", save_mock)
        reload_mock = MagicMock()
        monkeypatch.setattr(dashboard_server, "reload_credential_pools", reload_mock)
        notify_mock = MagicMock(return_value=[])
        monkeypatch.setattr(dashboard_server, "_notify_routers_custom_providers_reload", notify_mock)

        result = dashboard_server.credentials_put("UM890-Basalt-5090", [{"api_key": "sk-x", "label": "a1"}])

        assert result["ok"] is True
        save_mock.assert_called_once()
        reload_mock.assert_called_once()
        notify_mock.assert_called_once()