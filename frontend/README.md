# 瑞雪前端

按[根目录说明](../README.md)启动后端，再从本目录执行以下命令。

```bash
npm ci
npm run dev
```

打开 [登录页](http://127.0.0.1:3000/login) 注册或登录。开发时 Next.js 把 `/api/*` 转发到 `http://127.0.0.1:8000`。使用其他后端时，在 `.env.local` 中设置 `NEXT_PUBLIC_API_BASE`，然后重启开发服务器。

## 排查对话问题

- 登录状态由 [auth.ts](src/core/auth.ts) 管理。令牌和会话历史保存在当前浏览器的 localStorage。
- 发送消息用 `POST /api/chat/stream`。[api.ts](src/core/api.ts) 按 SSE 帧读取响应，[store.ts](src/core/store.ts) 把增量文本和工具进度合并到同一条消息。
- 停止接收只会断开浏览器连接。刷新时先查询运行状态，未结束的任务从第一帧重放，已结束的任务直接显示结果。字段和事件类型见[联调接口](../docs/前端联调接口.md)。

提交前运行 `npm run check` 检查 ESLint 和 TypeScript，运行 `npm run build` 验证生产构建。
