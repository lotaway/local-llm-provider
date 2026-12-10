import pytest


def test_adapter_accepts_vendor_cloner_hook():
    pytest.importorskip("torch")
    pytest.importorskip("redis")

    from model_providers.tts.style_tts2_adapter import StyleTTS2Adapter
    from services.emotion_parser import EmotionParser

    class FakeRedis:
        def get(self, key):
            return None

        def set(self, key, value):
            return None

    async def fake_cloner(audio_data, alias):
        return {"cloned": True, "alias": alias, "size": len(audio_data)}

    adapter = StyleTTS2Adapter(
        redis_client=FakeRedis(),
        emotion_parser=EmotionParser(),
        vendor_cloner=fake_cloner,
    )

    import asyncio

    result = asyncio.run(adapter.clone_voice(b"audio", user_id="u1", alias="voice-a"))
    assert result["status"] == "ok"
    assert result["result"]["cloned"] is True
    assert result["result"]["size"] == 5
