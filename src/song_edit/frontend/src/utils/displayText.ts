// 只处理系统生成的展示文案。保留接口参数、历史记录、用户输入、歌名与歌词的原文。
const displayRules: [RegExp, string][] = [
  [/MIDI-SAG 配伴奏\s*\+\s*音色润色/gi, '配伴奏并润色'],
  [/（(?:MIDI-SAG|SA3-(?:medium|small-music)|Beat This!)）/gi, ''],
  [/\s*·\s*(?:NSF-HiFiGAN|HiFiGAN|SoulX(?:-SVS)?|WSOLA)\b/gi, ''],
  [/运行 Stable Audio 3 \([^)]+\) 伴奏风格润色/g, '正在润色伴奏'],
  [/运行 MIDI-SAG 生成高保真伴奏/g, '正在生成伴奏'],
  [/运行 GAME \+ AccoMontage2 生成和弦（[^）]*）/g, '正在根据人声旋律编配和弦'],
  [/SongFormer 全曲分析与乐句融合/g, '正在结合音频和乐句识别歌曲结构'],
  [/运行 Beat This! \(DBN\) 提取/g, '正在提取'],
  [/Beat This!\s*(?:\(DBN\)\s*)?(?=实测|拍点|提取)/gi, ''],
  [/用 (?:MIDI-SAG|Stable Audio 3) (?=配伴奏|润色)/gi, ''],
  [/\b(?:MIDI[-_ ]SAG|MuseControlLite)\b/gi, '智能重编'],
  [/\b(?:Stable[-_ ]?Audio[-_ ]?3(?:\.0)?|SA3)(?:[-_ ](?:medium|small[-_]music))?\b/gi, '风格润色'],
  [/\bSongFormer\b/gi, '结构识别'],
  [/\bBeat[-_ ]?This\b!?(?:[-_ ]\(?DBN\)?)?/gi, '拍点检测'],
  [/(?:GAME\s*\+\s*)?AccoMontage2/gi, '自动配和弦'],
  [/(?:快速 )?\b(?:NSF[-_ ]?)?HiFiGAN\b(?: 引擎)?/gi, '快速合成'],
  [/\bSoulX(?:[-_ ]SVS)?\b(?: (?:重唱|引擎))?/gi, '重新演唱'],
  [/\bYingMusic(?:-Singer-Plus)?\b/gi, '歌词重唱'],
  [/\b(?:MelBandRoformer|BS[-_ ]?RoFormer(?:[-_]SW)?|HTDemucs(?:_6s)?|Demucs)\b/gi, '音轨分离'],
  [/\bFireRedASR(?:2S)?\b/gi, '歌词识别'],
  [/\bBasic[-_ ]?Pitch(?:_onnx)?\b/gi, '音符转录'],
  [/\bSeed[-_ ]?VC\b/gi, '音色转换'],
  [/\bRMVPE\b/gi, '音高检测'],
  [/\bDeepSeek(?:[-_][a-z0-9.]+)*\b/gi, '编辑助手'],
  [/通过 WSOLA 按/g, '按'],
  [/\s*\bWSOLA\s*/gi, ''],
]

export function displayText(text?: string | null): string {
  if (!text) return ''
  if (/DEEPSEEK_API_KEY/i.test(text)) return '编辑助手尚未配置，请检查服务设置。'
  if (/Traceback \(most recent call last\)|Worker 执行失败/i.test(text)) {
    return /out of memory/i.test(text)
      ? '显存不足，请缩短选区或稍后重试。'
      : '音频处理失败，请重试。详细原因可在服务日志中查看。'
  }
  return displayRules.reduce((value, [pattern, label]) => value.replace(pattern, label), text)
}
