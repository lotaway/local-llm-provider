# TODO — 未完成任务列表

## 7. GitHub 智能访问接入

- [ ] 接入 GitHub MCP 与账号授权链路
  - [ ] 增加本地 GitHub MCP Server 的 stdio 连接配置（Docker 镜像、PAT 注入、工具集限制）
  - [ ] 增加远端 GitHub MCP 端点的 HTTP/SSE 连接支持
  - [ ] 将 initialize 协议版本改为可协商
  - [ ] 实现 401 / RFC9728 授权发现与 WWW-Authenticate 解析
  - [ ] 确认 OAuth App 与 GitHub App 的注册方式及权限范围
  - [ ] 实现 Web 端 Authorization Code + PKCE
  - [ ] 实现 CLI 端 Device Code Flow 与轮询换 token
  - [ ] 实现 GitHub App installation token 获取
  - [ ] 增加按用户隔离的 token 存储、刷新与撤销
  - [ ] 连接配置增加 auth、scopes、redirect_uri 字段
  - [ ] 将用户 token 注入 MCP 请求的 Authorization header
  - [ ] 自研 GitHub 代理 MCP Server 时避免 token passthrough
  - [ ] 为 GitHub 读/写工具建立权限分级与工具白名单
  - [ ] 对写操作复用 NEEDS_HUMAN 人工确认
  - [ ] 启用工具集收窄与只读模式
  - [ ] 增加 GitHub API 分页与上下文截断
  - [ ] 增加审计日志、管理员策略与 token 轮换
  - [ ] 适配组织策略限制与 GitHub Enterprise Server 本地部署
