import os

from infrastructure.external_auth.providers.base import AuthProvider


DEFAULT_SCOPES = (
    "current_user:read",
    "file_metadata:read",
    "file_content:read",
    "file_comments:read",
    "file_comments:write",
    "file_versions:read",
    "folders:read",
    "folder_metadata:read",
    "library_content:read",
    "library_assets:read",
    "selections:read",
)

DEFAULT_REDIRECT_URI = "http://localhost:8434/auth/figma/callback"


class FigmaProvider(AuthProvider):
    supports_device_flow = False
    supports_installation = False
    supports_remote_revoke = False

    def __init__(self) -> None:
        client_id = os.getenv("FIGMA_CLIENT_ID", "").strip()
        client_secret = os.getenv("FIGMA_CLIENT_SECRET", "").strip()
        allowed_scopes = tuple(
            item for item in os.getenv("FIGMA_ALLOWED_SCOPES", "").replace(",", " ").split() if item
        )
        redirect_uri = os.getenv("FIGMA_REDIRECT_URI", "").strip() or DEFAULT_REDIRECT_URI
        super().__init__(
            {
                "authorize_url": "https://www.figma.com/oauth",
                "token_url": "https://api.figma.com/v1/oauth/token",
                "refresh_url": "https://api.figma.com/v1/oauth/refresh",
                "client_id": client_id,
                "client_secret": client_secret,
                "client_auth_method": "basic",
                "redirect_uri": redirect_uri,
                "allowed_scopes": list(allowed_scopes),
            }
        )
        self.allowed_scopes = set(allowed_scopes)
        self.default_scopes = tuple(DEFAULT_SCOPES)

    def validate_configuration(self) -> None:
        if not self.config.get("client_id") or not self.config.get("client_secret"):
            raise ValueError("figma_oauth_client_not_configured")
        if not self.allowed_scopes:
            raise ValueError("figma_allowed_scopes_not_configured")
        if not set(self.default_scopes).issubset(self.allowed_scopes):
            raise ValueError("figma_default_scopes_not_allowed")

    def validate_redirect_uri(self, redirect_uri: str) -> None:
        if redirect_uri != self.config["redirect_uri"]:
            raise ValueError("figma_redirect_uri_mismatch")
