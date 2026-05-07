"""
Chain-of-Thought template pool for spectrum situational awareness SFT.

Each modulation family has multiple description variants to avoid
the model learning rigid templates. Templates embed domain knowledge
about spectrogram interpretation.
"""

import random
from typing import List, Dict, Tuple

# Domain knowledge: spectrogram signatures per modulation family
# These are the domain rules the model should internalize

SPECTROGRAM_SIGNATURES = {
    "PSK": {
        "bandwidth": "较窄频谱占用",
        "pattern": "规律相位翻转模式",
        "appearance": "相位调制信号在时频图中表现为连续占用但无明显幅度变化的窄带轨迹",
        "distinguisher": "与FSK相比无明显频率跳变，与QAM相比幅度更恒定",
    },
    "QAM": {
        "bandwidth": "带宽中等至较宽",
        "pattern": "能量分布连续平滑，幅度有规律变化",
        "appearance": "同时在幅度和相位上调制，时频图中可见信号强度有细微但规律的变化",
        "distinguisher": "比PSK带宽略宽，幅度包络不如PSK恒定",
    },
    "FSK": {
        "bandwidth": "带宽取决于频偏和调制阶数",
        "pattern": "明显的频率跳变特征",
        "appearance": "频率调制信号在时频图中表现为频率在离散值之间切换",
        "distinguisher": "频率跳变是FSK族最显著特征，高阶FSK可见多级频率",
    },
    "OFDM": {
        "bandwidth": "带宽通常较宽",
        "pattern": "宽带连续频谱占用，能量分布均匀",
        "appearance": "多载波信号表现为宽频带上的均匀能量分布",
        "distinguisher": "与单载波信号相比带宽显著更大，频谱占用连续平坦",
    },
    "ASK_OOK": {
        "bandwidth": "频谱占用窄",
        "pattern": "幅度键控导致明显的幅度包络变化",
        "appearance": "信号强度在高低之间切换，时频图中可见明显的通断模式",
        "distinguisher": "幅度变化是ASK族最明显特征",
    },
    "AM_FM_CHIRP": {
        "bandwidth": "带宽变化大",
        "pattern": "模拟调制特征明显",
        "appearance": "AM可见幅度包络变化，FM可见频率连续变化，chirp呈线性/非线性扫频",
        "distinguisher": "与数字调制相比轨迹更连续平滑，无离散跳变",
    },
}

# Observation lead-in variants (diversify the opening)
OBSERVATION_LEAD_INS = [
    "观察时频图",
    "分析该时频图",
    "审视这幅时频图",
    "观察该频谱图",
    "对该时频图进行观察分析",
]

# Signal description template variants per family
# Each variant describes a signal observation from a different angle

PSK_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，可见{bandwidth}与{pattern}，符合**PSK族**特征",
    "时间{t0}-{t1}、频率{f0}-{f1}范围，信号轨迹呈现{bandwidth}和连续相位变化，为**PSK族**调制",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{appearance}，判断为**PSK族**",
    "频段{f0}-{f1}上，时间{t0}-{t1}内，{bandwidth}结合恒定幅度包络，{distinguisher}，归为**PSK族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}）信号{pattern}，{bandwidth}，典型的**PSK族**时频特征",
    "时间段{t0}-{t1}内的频率{f0}-{f1}区域，{appearance}，{distinguisher}，属于**PSK族**",
    "注意到时间{t0}-{t1}、频率{f0}-{f1}处，信号占用的频带较窄且相位有规律翻转，{distinguisher}，识别为**PSK族**",
]

QAM_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，能量分布连续平滑，带宽较宽，幅度有规律变化，符合**QAM族**特征",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{appearance}，判断为**QAM族**",
    "时间段{t0}-{t1}内、频段{f0}-{f1}，{bandwidth}，{pattern}，{distinguisher}，归为**QAM族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}），信号{pattern}，{distinguisher}，为**QAM族**调制",
    "时间{t0}-{t1}和频率{f0}-{f1}处可见{bandwidth}，{appearance}，**QAM族**特征明显",
    "频段{f0}-{f1}上、时间{t0}-{t1}内，{distinguisher}，信号强度规律性变化，**QAM族**特征",
    "观察到频率{f0}-{f1}、时间{t0}-{t1}段，{pattern}，带宽中等偏宽，{distinguisher}，**QAM族**",
]

FSK_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，{pattern}，{appearance}，符合**FSK族**特征",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{appearance}，{distinguisher}，判断为**FSK族**",
    "时间段{t0}-{t1}内的频段{f0}-{f1}，可见明显的频率离散跳变，{distinguisher}，归为**FSK族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}），{pattern}，{bandwidth}，典型的**FSK族**时频图",
    "时间{t0}-{t1}、频率{f0}-{f1}，{appearance}，频率在多个离散值间切换，**FSK族**调制",
    "注意到频段{f0}-{f1}、时间{t0}-{t1}处，{pattern}，{distinguisher}，**FSK族**信号",
    "频率{f0}-{f1}范围、时间{t0}-{t1}段，{bandwidth}，{distinguisher}，**FSK族**",
]

OFDM_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，{bandwidth}，{pattern}，符合**OFDM族**特征",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{appearance}，{distinguisher}，判断为**OFDM族**",
    "时间段{t0}-{t1}内的频段{f0}-{f1}，{pattern}，{distinguisher}，归为**OFDM族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}），{bandwidth}，{appearance}，典型的**OFDM族**信号",
    "时间{t0}-{t1}、频率{f0}-{f1}，{distinguisher}，宽带均匀频谱占用，**OFDM族**特征明显",
    "频段{f0}-{f1}、时间{t0}-{t1}，{bandwidth}且能量均匀分布，{distinguisher}，**OFDM族**",
    "注意到时间{t0}-{t1}、频率{f0}-{f1}处宽带信号，{appearance}，**OFDM族**多载波特征",
]

ASK_OOK_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，{pattern}，{appearance}，符合**ASK/OOK族**特征",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{bandwidth}，{appearance}，判断为**ASK/OOK族**",
    "时间段{t0}-{t1}内、频段{f0}-{f1}，{distinguisher}，归为**ASK/OOK族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}），{pattern}，{bandwidth}，典型的**ASK/OOK族**",
    "时间{t0}-{t1}、频率{f0}-{f1}，{appearance}，{distinguisher}，**ASK/OOK族**信号",
    "频段{f0}-{f1}上、时间{t0}-{t1}内，{bandwidth}，幅度有明显高低切换，**ASK/OOK族**",
    "观察到频率{f0}-{f1}、时间{t0}-{t1}段，{pattern}，**ASK/OOK族**特征",
]

AM_FM_CHIRP_DESCRIPTIONS = [
    "时间{t0}-{t1}、频率{f0}-{f1}归一化频段，{pattern}，{appearance}，符合**AM/FM/Chirp族**特征",
    "频率{f0}-{f1}处、时间{t0}-{t1}段，{appearance}，{distinguisher}，判断为**AM/FM/Chirp族**",
    "时间段{t0}-{t1}内的频段{f0}-{f1}，{distinguisher}，归为**AM/FM/Chirp族**",
    "该区域（时间{t0}-{t1}，频率{f0}-{f1}），{pattern}，{bandwidth}，**AM/FM/Chirp族**调制",
    "时间{t0}-{t1}、频率{f0}-{f1}，{appearance}，模拟调制信号特征，**AM/FM/Chirp族**",
    "频段{f0}-{f1}上、时间{t0}-{t1}内，{bandwidth}，{distinguisher}，**AM/FM/Chirp族**",
    "注意到频率{f0}-{f1}、时间{t0}-{t1}段，{pattern}，无数字调制离散特征，**AM/FM/Chirp族**",
]

FAMILY_DESCRIPTIONS = {
    "PSK": PSK_DESCRIPTIONS,
    "QAM": QAM_DESCRIPTIONS,
    "FSK": FSK_DESCRIPTIONS,
    "OFDM": OFDM_DESCRIPTIONS,
    "ASK_OOK": ASK_OOK_DESCRIPTIONS,
    "AM_FM_CHIRP": AM_FM_CHIRP_DESCRIPTIONS,
}

# Scene summary templates
SCENE_SUMMARIES = {
    "coexist": [
        "信号间频率分离明显、时间有重叠，属于多信号共存场景",
        "多个信号在不同频段上同时出现，频率间隔清晰",
        "时频图显示多路信号共存，频率不重叠但时间覆盖有交叉",
        "场景中可见多个独立信号分布于不同频段，时间维度存在部分重叠",
    ],
    "separate": [
        "信号在时间和频率上均分离良好，互不干扰",
        "各信号占据不同的时频区域，空间分离清晰",
        "信号间时频正交，无重叠区域",
    ],
    "overlap": [
        "部分信号存在频率重叠，存在同频干扰可能",
        "频段上有信号重叠区域，需关注干扰情况",
        "某些信号在频率维度发生重叠，构成复杂共存场景",
    ],
    "single": [
        "场景中仅检测到一个信号",
    ],
}

# Domain knowledge factoids to randomly inject into CoT
DOMAIN_FACTS = [
    "根据奈奎斯特采样定理，信号带宽与符号率成正比",
    "相位调制信号的恒包络特性使其在时频图中幅度变化不明显",
    "OFDM利用多个正交子载波并行传输，频谱效率高",
    "FSK的频率间隔决定了其在时频图中的离散频率层数",
    "QAM同时调制幅度和相位，频谱利用率高于PSK",
    "低SNR条件下信号轨迹模糊，分类置信度相应降低",
    "信号持续时间越长，时频图中的轨迹越容易辨认",
    "宽带信号的频谱占用范围显著大于窄带信号",
    "chirp信号的瞬时频率随时间线性/非线性变化，在时频图中呈斜线轨迹",
    "AM信号的包络随基带信号变化，在时频图中表现为幅度调制痕迹",
]


def generate_cot_for_signal(
    signal: Dict,
    sig_id: int,
) -> str:
    """Generate a chain-of-thought description for a single detected signal."""
    family = signal.get("family_6", "UNKNOWN")
    freq = signal.get("freq_norm", [0, 1])
    time_val = signal.get("time_norm", [0, 1])

    t0, t1 = f"{time_val[0]:.2f}s", f"{time_val[1]:.2f}s"
    f0, f1 = f"{freq[0]:.2f}", f"{freq[1]:.2f}"

    sig = SPECTROGRAM_SIGNATURES.get(family, SPECTROGRAM_SIGNATURES["PSK"])
    descriptions = FAMILY_DESCRIPTIONS.get(family, PSK_DESCRIPTIONS)

    desc = random.choice(descriptions).format(
        t0=t0, t1=t1, f0=f0, f1=f1,
        bandwidth=sig["bandwidth"],
        pattern=sig["pattern"],
        appearance=sig["appearance"],
        distinguisher=sig["distinguisher"],
    )

    # 40% chance to add a domain knowledge factoid
    fact = ""
    if random.random() < 0.4:
        fact = f"\n  （注：{random.choice(DOMAIN_FACTS)}）"

    return f"- {desc}{fact}"


def generate_scene_summary(signals: List[Dict]) -> str:
    """Generate a scene-level summary based on signal relationships."""
    n = len(signals)
    if n <= 1:
        return random.choice(SCENE_SUMMARIES["single"])

    # Check overlap
    has_freq_overlap = False
    has_time_overlap = False
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = signals[i], signals[j]
            fi = si.get("freq_norm", [0, 1])
            fj = sj.get("freq_norm", [0, 1])
            ti = si.get("time_norm", [0, 1])
            tj = sj.get("time_norm", [0, 1])
            if fi[0] < fj[1] and fj[0] < fi[1]:
                has_freq_overlap = True
            if ti[0] < tj[1] and tj[0] < ti[1]:
                has_time_overlap = True

    if has_freq_overlap:
        return random.choice(SCENE_SUMMARIES["overlap"])
    elif has_time_overlap:
        return random.choice(SCENE_SUMMARIES["coexist"])
    else:
        return random.choice(SCENE_SUMMARIES["separate"])


def build_cot_response(signals: List[Dict]) -> str:
    """Build full chain-of-thought response with thinking and answer sections.

    Returns a string formatted as:
    <thinking>
    观察时频图:
    - [signal 1 description]
    - [signal 2 description]
    ...
    [scene summary]
    </thinking>
    <answer>
    {JSON output}
    </answer>
    """
    lead_in = random.choice(OBSERVATION_LEAD_INS)

    signal_descriptions = []
    for i, sig in enumerate(signals):
        desc = generate_cot_for_signal(sig, i + 1)
        signal_descriptions.append(desc)

    summary = generate_scene_summary(signals)

    # Build JSON answer
    answer_signals = []
    for i, sig in enumerate(signals):
        freq = sig.get("freq_norm", [0, 1])
        time_val = sig.get("time_norm", [0, 1])
        answer_signals.append({
            "id": i + 1,
            "freq_norm": [round(freq[0], 4), round(freq[1], 4)],
            "time_norm": [round(time_val[0], 4), round(time_val[1], 4)],
            "modulation_family": sig.get("family_6", "UNKNOWN"),
            "modulation": sig.get("class_name", "unknown"),
            "confidence": round(random.uniform(0.7, 0.98), 2),
        })

    family_counts = {}
    for sig in signals:
        fam = sig.get("family_6", "UNKNOWN")
        family_counts[fam] = family_counts.get(fam, 0) + 1
    family_desc = "、".join(f"{fam}族" for fam in family_counts)

    answer = {
        "signals": answer_signals,
        "scene_summary": f"{len(signals)}路信号共存，{family_desc}",
    }

    import json
    answer_json = json.dumps(answer, ensure_ascii=False, indent=2)

    thinking = f"{lead_in}:\n" + "\n".join(signal_descriptions) + f"\n{summary}"

    response = f"""<thinking>
{thinking}
</thinking>
<answer>
{answer_json}
</answer>"""

    return response


def build_prompt() -> str:
    """Build the user prompt for the SFT task."""
    prompts = [
        "请分析这幅时频图，识别其中的信号，并给出每个信号的位置、调制类型和推理过程。",
        "分析给定时频图中的射频信号，检测信号位置、识别调制方式，并说明判断依据。",
        "请对这幅频谱时频图进行态势分析：检测所有信号，识别其调制类型，并提供推理链。",
        "识别图中所有射频信号的位置和调制类型，逐步说明分析过程。",
        "对时频图进行信号检测与调制识别，要求给出详细的分析推理过程。",
    ]
    return random.choice(prompts)
