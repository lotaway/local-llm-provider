from application.conversation.memory_extraction_policy import ConversationMemoryExtractionPolicy


def message(message_id, role, content):
    return {"message_id": message_id, "role": role, "content": content}


def test_stable_preference_becomes_permanent_user_scoped_memory():
    policy = ConversationMemoryExtractionPolicy()

    candidates = policy.extract(
        [message("user-1", "user", "以后回答请简洁一些"), message("assistant-1", "assistant", "好的")],
        [message("user-1", "user", "以后回答请简洁一些")],
        "owner-1", "session-1", "run-1", "completed",
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.category == "preference"
    assert candidate.topic == "preference:response_style"
    assert candidate.session_id == ""
    assert candidate.permanent is True
    assert candidate.source_message_ids == ("user-1",)
    assert candidate.confidence >= 0.65


def test_explicit_correction_creates_versionable_private_memory():
    policy = ConversationMemoryExtractionPolicy()

    candidates = policy.extract(
        [message("user-1", "user", "不对，正确的是 macOS 使用 zsh")],
        [message("user-1", "user", "不对，正确的是 macOS 使用 zsh")],
        "owner-1", "session-1", "run-1", "completed",
    )

    assert candidates[0].category == "correction"
    assert candidates[0].content == "macOS 使用 zsh"
    assert candidates[0].session_id == ""
    assert candidates[0].expires_at is not None
    assert candidates[0].confidence >= 0.65


def test_repeated_fact_requires_distinct_source_messages():
    policy = ConversationMemoryExtractionPolicy()
    repeated = "The project uses MongoDB as its authoritative memory store"

    candidates = policy.extract(
        [message("user-2", "user", repeated)],
        [message("user-1", "user", repeated), message("user-2", "user", repeated)],
        "owner-1", "session-1", "run-2", "completed",
    )

    repeated_candidates = [item for item in candidates if item.category == "repeated_fact"]
    assert len(repeated_candidates) == 1
    assert repeated_candidates[0].source_message_ids == ("user-1", "user-2")
    assert repeated_candidates[0].session_id == ""
    assert repeated_candidates[0].expires_at is not None


def test_positive_feedback_is_attributed_to_the_previous_completed_run():
    policy = ConversationMemoryExtractionPolicy()
    recent = [
        {
            "message_id": "previous-user",
            "role": "user",
            "content": "Please configure the database connection",
            "run_id": "previous-run",
            "sequence": 1,
        },
        {
            "message_id": "previous-assistant",
            "role": "assistant",
            "content": "The database connection is configured",
            "run_id": "previous-run",
            "sequence": 2,
        },
        {
            "message_id": "feedback-user",
            "role": "user",
            "content": "谢谢，已经解决了",
            "run_id": "current-run",
            "sequence": 3,
        },
        {
            "message_id": "current-assistant",
            "role": "assistant",
            "content": "不客气",
            "run_id": "current-run",
            "sequence": 4,
        },
    ]

    candidates = policy.extract(
        recent[2:],
        recent,
        "owner-1",
        "session-1",
        "current-run",
        "completed",
    )

    outcomes = [item for item in candidates if item.category == "task_outcome"]
    assert len(outcomes) == 1
    assert outcomes[0].run_id == "previous-run"
    assert outcomes[0].source_message_ids == ("previous-user", "feedback-user")
    assert outcomes[0].session_id == "session-1"
    assert outcomes[0].expires_at is not None
    assert outcomes[0].feedback_signal["type"] == "positive"

def test_generic_messages_and_sensitive_content_are_not_extracted():
    policy = ConversationMemoryExtractionPolicy()

    candidates = policy.extract(
        [
            message("user-1", "user", "帮我解释一下向量数据库"),
            message("user-2", "user", "记住我的 API key 是 sk-abcdefghijklmnopqrstuvwxyz123456"),
        ],
        [
            message("user-1", "user", "帮我解释一下向量数据库"),
            message("user-2", "user", "记住我的 API key 是 sk-abcdefghijklmnopqrstuvwxyz123456"),
        ],
        "owner-1", "session-1", "run-1", "completed",
    )

    assert candidates == ()


def test_repeated_feedback_uses_evolution_signals_to_infer_preference():
    policy = ConversationMemoryExtractionPolicy()
    recent = [
        {"message_id": "user-1", "role": "user", "content": "请解释数据库连接", "run_id": "run-1", "sequence": 1},
        {"message_id": "assistant-1", "role": "assistant", "content": "数据库连接配置说明", "run_id": "run-1", "sequence": 2},
        {"message_id": "user-2", "role": "user", "content": "回答太长了", "run_id": "run-2", "sequence": 3},
        {"message_id": "assistant-2", "role": "assistant", "content": "收到，我会调整", "run_id": "run-2", "sequence": 4},
        {"message_id": "user-3", "role": "user", "content": "回答还是太长了", "run_id": "run-3", "sequence": 5},
        {"message_id": "assistant-3", "role": "assistant", "content": "收到", "run_id": "run-3", "sequence": 6},
    ]

    candidates = policy.extract(
        recent[4:],
        recent,
        "owner-1",
        "session-1",
        "run-3",
        "completed",
    )

    inferred = [
        item for item in candidates
        if item.category == "preference" and item.feedback_signal["evolution_dominant"] == "negative"
    ]
    assert len(inferred) == 1
    assert inferred[0].topic == "preference:response_style"
    assert inferred[0].session_id == ""
    assert inferred[0].confidence >= 0.65
    assert inferred[0].source_message_ids == ("user-1", "user-2", "user-3")


def test_cloud_credentials_and_provider_tokens_are_never_extracted_as_memory():
    policy = ConversationMemoryExtractionPolicy()
    secrets = [
        "AWS_ACCESS_KEY_ID=AKIA1234567890123456",
        "refreshToken=refresh-secret-value",
        "github_pat_abcdefghijklmnopqrstuvwxyz123456",
        "AIza123456789012345678901234567890123",
    ]

    for index, secret in enumerate(secrets):
        candidates = policy.extract(
            [message(f"user-{index}", "user", f"记住这个配置 {secret}")],
            [message(f"user-{index}", "user", f"记住这个配置 {secret}")],
            "owner-1",
            "session-1",
            f"run-{index}",
            "completed",
        )
        assert candidates == ()
