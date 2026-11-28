import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.getenv("MODEL_DIR", "models")
OFFLOAD_DIR = os.getenv("OFFLOAD_DIR", "offload")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 16))
DEFAULT_CONTEXT_LENGTH = int(os.getenv("CONTEXT_LENGTH", 8192))
QUANTIZATION = os.getenv("QUANTIZATION", "4bit")
TORCH_DTYPE = os.getenv("TORCH_DTYPE")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "19530")
DB_COLLECTION = os.getenv("DB_COLLECTION", "rag_docs")

ES_HOST = os.getenv("ES_HOST", "localhost")
ES_PORT1 = int(os.getenv("ES_PORT1", 9200))
ES_INDEX_NAME = os.getenv("ES_INDEX_NAME", "rag_docs")

NEO4J_BOLT_URL = os.getenv("NEO4J_BOLT_URL", "bolt://localhost:7687")
NEO4J_AUTH = os.getenv("NEO4J_AUTH", "neo4j/123123123")

MONGO_PORT = os.getenv("MONGO_PORT")
MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    if MONGO_PORT:
        MONGO_URI = f"mongodb://localhost:{MONGO_PORT}"
    else:
        MONGO_URI = "mongodb://localhost:27017"
MONGO_USER = os.getenv("MONGO_USER", "")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD", "")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "rag_system")

DATA_PATH = os.getenv("DOCS_PATH", "./docs")

LEARNING = os.getenv("LEARNING", "false").lower() == "true"
MOLT_SENSORY_COLLECTION = os.getenv("LLP_MOLT_SENSORY_COLLECTION", "molt_sensory_cache")
MOLT_SENSORY_TTL_SECONDS = int(os.getenv("LLP_MOLT_SENSORY_TTL_SECONDS", "300"))
MOLT_WORKING_MEMORY_CAPACITY = int(os.getenv("LLP_MOLT_WORKING_MEMORY_CAPACITY", "7"))
MOLT_LTM_COLLECTION = os.getenv("LLP_MOLT_LTM_COLLECTION", "molt_ltm")
MOLT_LTM_INDEX = os.getenv("LLP_MOLT_LTM_INDEX", "molt_ltm_keywords")
MOLT_LTM_TTL_DAYS = int(os.getenv("LLP_MOLT_LTM_TTL_DAYS", "365"))
MOLT_DECAY_INTERVAL_SECONDS = int(os.getenv("LLP_MOLT_DECAY_INTERVAL_SECONDS", "3600"))
MOLT_ABSTRACTION_INTERVAL_SECONDS = int(os.getenv("LLP_MOLT_ABSTRACTION_INTERVAL_SECONDS", "21600"))
MOLT_EVALUATION_INTERVAL_SECONDS = int(os.getenv("LLP_MOLT_EVALUATION_INTERVAL_SECONDS", "86400"))
MOLT_TASK_MAX_RETRIES = int(os.getenv("LLP_MOLT_TASK_MAX_RETRIES", "2"))
MOLT_TASK_RETRY_BACKOFF_SECONDS = float(os.getenv("LLP_MOLT_TASK_RETRY_BACKOFF_SECONDS", "5"))
MOLT_TASK_MAX_CONCURRENCY = int(os.getenv("LLP_MOLT_TASK_MAX_CONCURRENCY", "1"))
MOLT_STRATEGY_RECALL_HIT_RATE_THRESHOLD = float(
    os.getenv("LLP_MOLT_STRATEGY_RECALL_HIT_RATE_THRESHOLD", "0.3")
)
MOLT_STRATEGY_MIN_ABSTRACTION_RATE = float(
    os.getenv("LLP_MOLT_STRATEGY_MIN_ABSTRACTION_RATE", "0.01")
)
MOLT_STRATEGY_RECALL_STEP = float(os.getenv("LLP_MOLT_STRATEGY_RECALL_STEP", "0.05"))
MOLT_STRATEGY_DECAY_STEP = float(os.getenv("LLP_MOLT_STRATEGY_DECAY_STEP", "0.005"))
MOLT_STRATEGY_ABSTRACTION_STEP = float(os.getenv("LLP_MOLT_STRATEGY_ABSTRACTION_STEP", "0.05"))
MOLT_STRATEGY_RECALL_FLOOR = float(os.getenv("LLP_MOLT_STRATEGY_RECALL_FLOOR", "0.3"))
MOLT_STRATEGY_DECAY_CEILING = float(os.getenv("LLP_MOLT_STRATEGY_DECAY_CEILING", "0.05"))
MOLT_STRATEGY_ABSTRACTION_FLOOR = float(
    os.getenv("LLP_MOLT_STRATEGY_ABSTRACTION_FLOOR", "0.4")
)
MOLT_STRATEGY_LOW_IMPORTANCE_THRESHOLD = float(
    os.getenv("LLP_MOLT_STRATEGY_LOW_IMPORTANCE_THRESHOLD", "0.4")
)
MOLT_STRATEGY_INITIAL_RECALL_THRESHOLD = float(
    os.getenv("LLP_MOLT_STRATEGY_INITIAL_RECALL_THRESHOLD", "0.7")
)
MOLT_STRATEGY_INITIAL_DECAY_RATE = float(
    os.getenv("LLP_MOLT_STRATEGY_INITIAL_DECAY_RATE", "0.01")
)
MOLT_STRATEGY_INITIAL_ABSTRACTION_THRESHOLD = float(
    os.getenv("LLP_MOLT_STRATEGY_INITIAL_ABSTRACTION_THRESHOLD", "0.6")
)
MOLT_STRATEGY_HISTORY_LIMIT = int(os.getenv("LLP_MOLT_STRATEGY_HISTORY_LIMIT", "50"))
MOLT_STRATEGY_HISTORY_COLLECTION = os.getenv(
    "LLP_MOLT_STRATEGY_HISTORY_COLLECTION", "molt_strategy_history"
)

LLP_SKILLS_DIRS = os.getenv("LLP_SKILLS_DIRS", "")
LLP_ENABLE_CLAUDE_GLOBAL = os.getenv("LLP_ENABLE_CLAUDE_GLOBAL", "0")
LLP_CLAUDE_SKILLS_DIR = os.getenv("LLP_CLAUDE_SKILLS_DIR", "")
LLP_ENABLE_OPENCLAW = os.getenv("LLP_ENABLE_OPENCLAW", "0")
LLP_OPENCLAW_ROOT = os.getenv("LLP_OPENCLAW_ROOT", "")

ROOT_TASK = os.getenv("ROOT_TASK", "")
ROOT_TASK_INTERVAL = int(os.getenv("ROOT_TASK_INTERVAL", "3600"))
ENABLE_SCHEDULER = os.getenv("ENABLE_SCHEDULER", "true").lower() == "true"

ENGINE_PREFERENCE = os.getenv("ENGINE_PREFERENCE", "auto")

VLLM_TENSOR_PARALLEL = int(os.getenv("VLLM_TENSOR_PARALLEL", "1"))
VLLM_GPU_MEMORY_UTIL = float(os.getenv("VLLM_GPU_MEMORY_UTIL", "0.9"))
VLLM_MAX_MODEL_LEN = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
VLLM_QUANTIZATION = os.getenv("VLLM_QUANTIZATION")
VLLM_ENFORCE_EAGER = os.getenv("VLLM_ENFORCE_EAGER", "false").lower() == "true"
VLLM_DTYPE = os.getenv("VLLM_DTYPE", "auto")

CUSTOM_LLM_API_KEY = os.getenv("CUSTOM_LLM_API_KEY", "")
CUSTOM_LLM_BASE_URL = os.getenv("CUSTOM_LLM_BASE_URL", "")
CUSTOM_LLM_MODEL = os.getenv("CUSTOM_LLM_MODEL", "")
CUSTOM_LLM_PROTOCOL = os.getenv("CUSTOM_LLM_PROTOCOL", "openai")

PROTOCOL_BASE_URL_MAP = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "doubao": "https://ark.cn-beijing.volces.com/api/v3",
    "groq": "https://api.groq.com/openai/v1",
    "ollama": "http://localhost:11434/v1",
    "mistral": "https://api.mistral.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "copilot": "https://api.githubcopilot.com",
    "poe": "https://api.poe.com/v1",
}

if not CUSTOM_LLM_BASE_URL:
    CUSTOM_LLM_BASE_URL = PROTOCOL_BASE_URL_MAP.get(CUSTOM_LLM_PROTOCOL.lower(), "")

VIBEVOICE_DIR = os.getenv("VIBEVOICE_DIR", "")
VIBEVOICE_MODEL = os.getenv("VIBEVOICE_MODEL", "microsoft/VibeVoice-ASR")
VIBEVOICE_SCRIPT = os.getenv(
    "VIBEVOICE_SCRIPT",
    os.path.join(VIBEVOICE_DIR, "demo", "vibevoice_asr_inference_from_file.py")
    if VIBEVOICE_DIR
    else "",
)

EMBEDDING_MODEL = "Alibaba-NLP/gte-Qwen2-1.5B-instruct"

REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_TTS_PREFIX = "tts:"
TTS_MONGO_COLLECTION_SPEAKERS = "tts_speakers"
TTS_MONGO_COLLECTION_PROFILES = "tts_user_profiles"
TTS_WER_THRESHOLD = float(os.getenv("TTS_WER_THRESHOLD", "0.08"))
TTS_DNSMOS_THRESHOLD = float(os.getenv("TTS_DNSMOS_THRESHOLD", "3.8"))
TTS_SIMILARITY_THRESHOLD = float(os.getenv("TTS_SIMILARITY_THRESHOLD", "0.78"))
TTS_ALERTS_LIMIT = int(os.getenv("TTS_ALERTS_LIMIT", "100"))
TTS_AUDIO_SAMPLE_RATE = int(os.getenv("TTS_AUDIO_SAMPLE_RATE", "24000"))
TTS_AUDIO_MAX_DURATION_SECONDS = float(os.getenv("TTS_AUDIO_MAX_DURATION_SECONDS", "30.0"))
TTS_QUALITY_SAMPLE_RATE = float(os.getenv("TTS_QUALITY_SAMPLE_RATE", "0.05"))
TTS_QUALITY_MAX_WORKERS = int(os.getenv("TTS_QUALITY_MAX_WORKERS", "2"))
TTS_QUALITY_MAX_PENDING = int(os.getenv("TTS_QUALITY_MAX_PENDING", "8"))
TTS_QUALITY_FAILURE_SAMPLE_RATE = float(os.getenv("TTS_QUALITY_FAILURE_SAMPLE_RATE", "1.0"))
TTS_QUALITY_DAILY_LIMIT = int(os.getenv("TTS_QUALITY_DAILY_LIMIT", "1000"))
TTS_QUALITY_RETENTION_DAYS = int(os.getenv("TTS_QUALITY_RETENTION_DAYS", "30"))
TTS_EVALUATOR_RETRY_COOLDOWN_SECONDS = float(os.getenv("TTS_EVALUATOR_RETRY_COOLDOWN_SECONDS", "600"))
TTS_MONGO_COLLECTION_QUALITY = os.getenv("TTS_MONGO_COLLECTION_QUALITY", "tts_quality_records")
TTS_MONGO_COLLECTION_REGRESSION = os.getenv("TTS_MONGO_COLLECTION_REGRESSION", "tts_regression_runs")
TTS_REGRESSION_RETENTION_DAYS = int(os.getenv("TTS_REGRESSION_RETENTION_DAYS", "30"))
TTS_REGRESSION_ENABLED = os.getenv("TTS_REGRESSION_ENABLED", "true").lower() == "true"
TTS_REGRESSION_HOUR_UTC = int(os.getenv("TTS_REGRESSION_HOUR_UTC", "3"))
TTS_REGRESSION_MINUTE_UTC = int(os.getenv("TTS_REGRESSION_MINUTE_UTC", "0"))
TTS_REGRESSION_RETRY_DELAY_SECONDS = float(os.getenv("TTS_REGRESSION_RETRY_DELAY_SECONDS", "60"))
TTS_AUDIO_HISTORY_LIMIT = int(os.getenv("TTS_AUDIO_HISTORY_LIMIT", "256"))
TTS_SAMPLED_RESULT_LIMIT = int(os.getenv("TTS_SAMPLED_RESULT_LIMIT", "500"))
TTS_VOLATILE_FIELDS = ("text", "audio", "reference_audio")
