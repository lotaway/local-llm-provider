from clients.agents.untrusted_context import UntrustedContextFormatter


def test_untrusted_context_redacts_nested_secret_keys_and_embedded_tokens():
    formatted = UntrustedContextFormatter().format_data(
        "mcp:search",
        {
            "apiKey": "secret-key-value",
            "content": "Authorization: Bearer access-token-value",
            "nested": {"refreshToken": "refresh-token-value"},
        },
    )

    assert "secret-key-value" not in formatted
    assert "access-token-value" not in formatted
    assert "refresh-token-value" not in formatted
    assert "[REDACTED]" in formatted
