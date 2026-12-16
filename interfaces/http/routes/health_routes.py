import logging

from fastapi import APIRouter, HTTPException

from bootstrap.container import get_container

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health/live")
async def liveness():
    return {"status": "ok"}


@router.get("/health/ready")
def readiness():
    try:
        get_container().mongo_client().admin.command("ping")
    except Exception as error:
        logger.warning(
            "Conversation Store readiness check failed",
            extra={"dependency": "conversation_store", "error_type": type(error).__name__},
        )
        raise HTTPException(status_code=503, detail="conversation_store_unavailable") from error
    return {"status": "ready", "checks": {"conversation_store": "ok"}}
