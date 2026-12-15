from domain.conversation.message import ConversationMessage, ConversationMessageDraft
from domain.conversation.ports import ConversationMessagePage, ConversationMessageRepository


class ConversationMessageService:
    def __init__(self, repository: ConversationMessageRepository):
        self._repository = repository

    def append(self, draft: ConversationMessageDraft) -> ConversationMessage:
        if not isinstance(draft, ConversationMessageDraft):
            raise ValueError("draft must be a ConversationMessageDraft")
        return self._repository.append(draft)

    def list_messages(
        self,
        session_id: str,
        owner_id: str,
        after_sequence: int | None = None,
        before_sequence: int | None = None,
        limit: int = 50,
        visibility: str = "user",
    ) -> ConversationMessagePage:
        self._validate_query(
            session_id, owner_id, after_sequence, before_sequence, limit, visibility
        )
        return self._repository.list_messages(
            session_id, owner_id, after_sequence, before_sequence, limit, visibility
        )

    def recent_messages(
        self, session_id: str, owner_id: str, limit: int = 20
    ) -> tuple[ConversationMessage, ...]:
        self._validate_query(session_id, owner_id, None, None, limit, "user")
        return self._repository.recent_messages(session_id, owner_id, limit, "user")

    def messages_in_range(
        self, session_id: str, owner_id: str, start: int, end: int, limit: int = 100
    ) -> ConversationMessagePage:
        if (
            isinstance(start, bool) or not isinstance(start, int)
            or isinstance(end, bool) or not isinstance(end, int)
            or start < 1 or end < start
        ):
            raise ValueError("sequence range must be positive and ordered")
        return self.list_messages(
            session_id, owner_id, after_sequence=start - 1, before_sequence=end + 1,
            limit=limit,
        )

    @staticmethod
    def _validate_query(
        session_id: str,
        owner_id: str,
        after_sequence: int | None,
        before_sequence: int | None,
        limit: int,
        visibility: str,
    ) -> None:
        if (
            not isinstance(session_id, str) or not session_id.strip()
            or session_id != session_id.strip()
            or not isinstance(owner_id, str) or not owner_id.strip()
            or owner_id != owner_id.strip()
        ):
            raise ValueError("session_id and owner_id are required")
        if after_sequence is not None and (
            isinstance(after_sequence, bool) or not isinstance(after_sequence, int)
            or after_sequence < 0
        ):
            raise ValueError("after_sequence must be a non-negative integer")
        if before_sequence is not None and (
            isinstance(before_sequence, bool) or not isinstance(before_sequence, int)
            or before_sequence < 1
        ):
            raise ValueError("before_sequence must be a positive integer")
        if not isinstance(visibility, str) or visibility not in {"user", "internal", "audit"}:
            raise ValueError("visibility is invalid")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
