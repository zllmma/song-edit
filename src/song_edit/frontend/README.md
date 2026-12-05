# VocalStudio 前端

Vue 3 + Vite + TypeScript + Pinia。完整启动步骤（后端 + 前端 + 模型路径）见上一级：

**[../README.md](../README.md)**

```bash
cd demo/vocal-studio
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

浏览器打开 http://127.0.0.1:5173 。`/api` 会代理到 `127.0.0.1:8000`，请同时启动后端。
