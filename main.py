import numpy as np
import soundfile as sf
from scipy.signal import hilbert, find_peaks


def analyze_assr_wav(filename, expected_fs=44100):
    # 读取音频
    data, fs = sf.read(filename)
    if data.ndim > 1:
        data = data[:, 0]  # 取单声道

    print(f"采样率: {fs} Hz")
    if fs != expected_fs:
        print("⚠️ 警告: 采样率不是 44,100 Hz")

    # 计算包络
    analytic = hilbert(data)
    envelope = np.abs(analytic)

    # 找峰值（每个爆发）
    peaks, _ = find_peaks(envelope, height=np.max(envelope) * 0.3, distance=int(fs * 0.01))

    if len(peaks) < 2:
        print("未检测到足够的爆发峰，请检查音频。")
        return

    # 计算脉冲间隔
    intervals = np.diff(peaks) / fs  # 秒
    avg_interval = np.mean(intervals)
    freq = 1 / avg_interval
    print(f"平均脉冲间隔: {avg_interval * 1000:.2f} ms → 频率约 {freq:.2f} Hz")

    # 脉冲宽度估计（半高宽）
    burst_len_samples = np.mean(
        [np.sum(envelope[p - 20:p + 20] > 0.5 * np.max(envelope[p - 20:p + 20])) for p in peaks[:10]])
    burst_len_ms = burst_len_samples / fs * 1000
    print(f"估计爆发宽度: {burst_len_ms:.2f} ms (目标≈1 ms)")

    # 调制深度计算
    max_env = np.max(envelope)
    min_env = np.min(envelope)
    modulation_depth = (max_env - min_env) / (max_env + min_env)
    print(f"调制深度: {modulation_depth * 100:.1f}% (目标=100%)")

    # 静音检查
    silent_ratio = np.mean(envelope < 1e-6)
    print(f"静音比例: {silent_ratio * 100:.1f}% (间隙应接近100%)")

if __name__ == '__main__':
    analyze_assr_wav("assr_clicktrain_40Hz.wav")