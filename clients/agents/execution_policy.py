import re
from typing import Any, Dict

CLIENT_ONLY_TOOLS = {
    "filesystem",
    "local_fs",
    "file_system",
    "shell",
    "terminal",
    "desktop",
    "create_file",
    "write_file",
    "read_file",
    "list_dir",
    "check_dir",
}

LOCAL_RESOURCE_HINTS = (
    "local_file",
    "filesystem",
    "file_system",
    "directory",
    "folder",
    "path",
    "desktop",
    "shell",
    "terminal",
    "local_process",
    "localhost_app",
    "native_app",
    "workspace",
    "repository",
    "repo",
    "project",
    "工作区",
    "仓库",
    "项目",
    "文件",
    "目录",
    "文件夹",
    "路径",
    "本地",
    "桌面",
    "应用",
    "进程",
)

LOCAL_ACTION_HINTS = (
    "create",
    "check",
    "list",
    "read",
    "write",
    "open",
    "delete",
    "exists",
    "run",
    "compile",
    "build",
    "package",
    "test",
    "lint",
    "benchmark",
    "deploy",
    "编译",
    "构建",
    "打包",
    "测试",
    "部署",
    "执行",
    "创建",
    "检查",
    "查看",
    "列出",
    "读取",
    "写入",
    "删除",
    "打开",
    "是否存在",
)


def requires_external_execution(goal: Any) -> bool:
    if isinstance(goal, list):
        goal = " ".join(
            item.get("content", "")
            for item in goal
            if isinstance(item, dict) and isinstance(item.get("content"), str)
        )
    if not isinstance(goal, str):
        return False
    text = goal.lower()
    instructional = re.search(
        r"\b(?:how to|how do i|what is|why|explain|describe|tutorial)\b|如何|怎么|什么是|是什么|为什么|原理|教程|解释|说明|介绍",
        text,
    )
    action = re.search(
        r"^\s*(?:please\s+)?(?:compile|build|package|run tests?|execute tests?|deploy|lint|benchmark)\s*$|\b(?:compile|build|package|run tests?|execute tests?|test|deploy|lint|benchmark|download|crawl|index)\b.{0,100}\b(?:project|repository|repo|code|source|file|tests?|test suite|dataset|api|interface|app|application|package|binary|artifact|container|image|video|this|that|it)\b|\b(?:project|repository|repo|code|source|file|tests?|test suite|dataset|api|interface|app|application|package|binary|artifact|container|image|video|this|that|it)\b.{0,100}\b(?:compile|build|package|run tests?|execute tests?|test|deploy|lint|benchmark|download|crawl|index)\b|编译|构建|打包|运行.*测试|执行测试|测试.*(?:项目|代码|用例|套件|接口)|部署|静态分析|基准测试|下载|爬取|索引",
        text,
    )
    if instructional and (action is None or instructional.start() < action.start()):
        return False
    return action is not None


def is_client_only_task(task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    if not isinstance(task, dict):
        return False
    if str(task.get("agent_type") or "").lower() != "mcp":
        return False
    if str(task.get("execution_location") or "").lower() == "client":
        return True
    tool = str(task.get("tool_name") or "").lower()
    if tool in CLIENT_ONLY_TOOLS:
        return True
    return _matches_local_action(task, context)


def _matches_local_action(task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    if str(task.get("agent_type") or "").lower() != "mcp" or task.get("tool_name"):
        return False
    text = _task_text(task)
    if not _has_hint(text, LOCAL_RESOURCE_HINTS) or not _has_hint(text, LOCAL_ACTION_HINTS):
        return False
    return _has_no_server_capability(task, context)


def _task_text(task: Dict[str, Any]) -> str:
    return " ".join(
        [str(task.get("description") or ""), str(task.get("tool_name") or ""), str(task.get("agent_type") or "")]
    ).lower()


def _has_hint(text: str, hints: tuple[str, ...]) -> bool:
    return any(hint in text for hint in hints)


def _has_no_server_capability(task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    tool = str(task.get("tool_name") or "")
    available = set(context.get("available_mcp_tools") or [])
    if tool and tool in available:
        return False
    for capability in context.get("capabilities") or []:
        if not isinstance(capability, dict):
            continue
        if str(capability.get("name") or "") == tool and str(capability.get("kind") or "").lower() in {"mcp", "rest", "skill"}:
            return False
    return True


def required_client_capability(task: Dict[str, Any]) -> str:
    text = _task_text(task)
    if _has_hint(text, ("shell", "terminal", "process", "command", "compile", "build", "package", "test", "lint", "benchmark", "deploy", "编译", "构建", "打包", "测试", "部署", "命令", "终端", "进程")):
        return "shell"
    if _has_hint(text, ("desktop", "app", "应用", "窗口", "桌面")):
        return "desktop"
    return "filesystem"


def client_capability_allowed(task: Dict[str, Any], context: Dict[str, Any]) -> bool:
    declared = set(str(value) for value in (context.get("client_capabilities") or []))
    required = required_client_capability(task)
    if required not in declared:
        return False
    authorized = context.get("authorized_capabilities")
    if context.get("run_id") and not isinstance(authorized, list):
        return False
    return not isinstance(authorized, list) or "*" in authorized or required in set(authorized)


def build_client_execution_payload(task: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    payload = {
        "kind": "client_execution_required",
        "action": "client_execution_required",
        "tool": str(task.get("tool_name") or "local_action"),
        "task": str(task.get("description") or ""),
        "arguments": task.get("arguments") or {"description": str(task.get("description") or "")},
        "execution_location": "client",
        "required_capability": required_client_capability(task),
        "effect": str(task.get("effect") or "unknown"),
        "client_capabilities": list(context.get("client_capabilities") or []),
        "original_query": str(context.get("original_query") or ""),
    }
    task_id = task.get("task_id") or context.get("active_task_id") or context.get("current_task_id")
    if task_id:
        payload["task_id"] = str(task_id)
    return payload
