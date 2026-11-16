"""song-edit：把一段纯人声里的指定区间改词重唱。

主流程见 pipeline.edit_vocals；信号处理在 audio；模型调用在 yingmusic。
"""

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    # 延迟导入：避免 `python -m song_edit.cli` 时包初始化先导入 cli，
    # 触发 runpy 的 "found in sys.modules ... prior to execution" 警告。
    from .cli import main as _main

    return _main(argv)
