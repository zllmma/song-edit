"""时长等硬约束常量。

数值都有出处，改动时把依据一起改掉，别留孤立的魔数。
"""

# YingMusic-Singer-Plus 的 VAE 帧率：44100 / 2048 ≈ 21.53 Hz（一帧 ≈ 46.4ms）。
# 出处：libs/YingMusic-Singer-Plus/src/YingMusicSinger/infer/YingMusicSinger.py:77
VAE_FRAME_RATE = 44100 / 2048

# 可编辑区间的时长范围（秒）。2026-11-16 定稿。
#
# 下界 2.0：工程下限。代码层的硬约束是
#     max(len(ref_text) + 1, len(gen_text)) / VAE_FRAME_RATE
# 中文一字一 token 时只有 0.4~0.7s，远低于实际可用值——太短的片段里
# MIDI teacher 提不出稳定旋律，所以取 2.0s 作为实用下限。
#
# 上界 15.0：上游示例最长 14.51s
# （libs/YingMusic-Singer-Plus/examples/hf_space/lyric_edit/SingEdit_ZH_02.wav），
# 取 15.0 留一点余量。超过不属于「已验证范围」，需要拆段生成。
MIN_INTERVAL_S = 2.0
MAX_INTERVAL_S = 15.0

# SoulX-Singer 改旋律单段上限（秒）。
# 上游 preprocess/pipeline.py 默认 max_merge_duration=60000ms，支持长乐段单次合成；
# NSF-HiFiGAN 走滑窗分块合成，不受此上限约束（支持整首歌）。
MAX_MELODY_SOULX_S = 60.0
