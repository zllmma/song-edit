"""本地 web 界面，用 `song-edit gui` 启动。

只依赖 FastAPI + uvicorn（可选装：`uv pip install -e ".[gui]"`）。
前端是手写的原生 JS，不从 CDN 拉任何东西，所以内网断网也能用。

这里刻意不在 `__init__` 里 import app，否则 `import song_edit.gui` 就会
强制要求装了 fastapi；CLI 只在真正启动 GUI 时才 import 具体模块。
"""
