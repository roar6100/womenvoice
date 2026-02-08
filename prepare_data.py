#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PaddleSpeech 数据预处理脚本
从 wawa/labels 和 wawa/downloads 准备训练数据
增强版：包含音频格式转换、降噪、静音裁剪、质量检查
"""

import os
import re
import json
from pathlib import Path
from tqdm import tqdm
import librosa
import soundfile as sf
import sys

# 导入音频预处理模块
script_dir = Path(__file__).parent
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

try:
    from audio_preprocessor import (
        preprocess_audio,
        check_audio_quality,
        TARGET_SAMPLE_RATE,
        MIN_DURATION,
        MAX_DURATION
    )
    PREPROCESSOR_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  警告: 无法导入音频预处理模块: {e}")
    print("   将使用基础音频处理")
    PREPROCESSOR_AVAILABLE = False

# 路径配置
BASE_DIR = Path("/root/autodl-tmp/zlynew")
WAWA_DIR = BASE_DIR / "wawa"
LABELS_DIR = WAWA_DIR / "labels"
DOWNLOADS_DIR = WAWA_DIR / "downloads"
# 输出目录改为 womenvoice/dataset/womenwa
OUTPUT_DIR = BASE_DIR / "womenvoice" / "dataset" / "womenwa"  # 默认输出路径

# 音频配置 - 16kHz单声道16bit WAV
SAMPLE_RATE = 16000  # 训练音频是16kHz，推理必须对齐
MIN_DURATION = 0.5  # 最小音频长度（秒）- 降低到0.5秒，保留短语音片段
MAX_DURATION = 15.0  # 最大音频长度（秒）- 更新为15秒


def find_audio_file(label_file, downloads_dir):
    """查找对应的音频文件"""
    if not label_file.stem:
        return None
    
    match = re.search(r'^\d+', label_file.stem)
    number = ""
    
    if match:
        number = match.group()
    else:
        return None
    
    # 查找匹配的音频文件
    for audio_file in downloads_dir.glob("*.mp3"):
        match = re.match(r'^(\d+)', audio_file.stem)
        if match and match.group(1) == number:
            return audio_file
    
    return None


def get_rejection_category(reason):
    """根据失败原因确定分类目录名"""
    if "未检测到语音" in reason or "no speech" in reason.lower():
        return "未检测到语音"
    elif "时长过短" in reason:
        return "音频时长过短"
    elif "时长过长" in reason:
        return "音频时长过长"
    elif "质量不佳" in reason or "质量检查失败" in reason:
        return "音频质量不佳"
    elif "预处理失败" in reason:
        return "预处理失败"
    else:
        return "其他原因"


def parse_label_file(label_file):
    """解析标注文件，提取时间戳和文本"""
    segments = []
    
    with open(label_file, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # 跳过场景标记
            if '###' in line or '%%%' in line or '$$$' in line:
                continue
            
            # 解析格式: 文件名 开始时间 结束时间 类型 文本内容
            # 例如: 84按摩女郎--小烟 0.88 1.48 1 啊，
            parts = line.split()
            if len(parts) >= 5:
                try:
                    start_time = float(parts[1])
                    end_time = float(parts[2])
                    text = ' '.join(parts[4:])  # 文本可能包含空格
                    
                    # 过滤太短或太长的片段（注意：预处理后可能会裁剪，所以这里放宽限制）
                    duration = end_time - start_time
                    # 原始片段允许0.5-20秒，预处理后会裁剪到3-15秒
                    if 0.5 <= duration <= 20.0 and text.strip():
                        segments.append({
                            'start_time': start_time,
                            'end_time': end_time,
                            'text': text.strip(),
                            'duration': duration
                        })
                except (ValueError, IndexError):
                    continue
    
    return segments


def extract_audio_segment(audio_path, start_time, end_time, output_path, use_preprocessing=True):
    """
    从音频文件中提取片段并保存为WAV格式
    如果启用预处理，会进行格式转换、降噪、静音裁剪
    
    Returns:
        tuple: (success: bool, reason: str) - 成功状态和失败原因
    """
    try:
        # 创建临时文件用于提取片段
        temp_path = output_path.parent / f"{output_path.stem}_raw.wav"
        
        # 步骤1: 提取音频片段
        audio, sr = librosa.load(
            audio_path,
            sr=SAMPLE_RATE,
            offset=start_time,
            duration=end_time - start_time
        )
        
        # 保存临时文件
        sf.write(temp_path, audio, SAMPLE_RATE, subtype='PCM_16')
        
        # 步骤2: 应用预处理（如果可用）
        if use_preprocessing and PREPROCESSOR_AVAILABLE:
            success, info = preprocess_audio(
                temp_path,
                output_path,
                convert_format=False,  # 已经是WAV格式
                denoise=True,  # 降噪
                trim_silence=True,  # 裁剪静音
                check_quality=True  # 质量检查
            )
            
            # 删除临时文件
            if temp_path.exists():
                temp_path.unlink()
            
            if not success:
                # 检查是否是"未检测到语音"
                failure_reason = info.get('trim_failure_reason', '预处理失败')
                if info.get('trim_failed') and "未检测到语音" in failure_reason:
                    # 保存原始音频以便后续移动到不合格目录
                    if not output_path.exists():
                        sf.write(output_path, audio, SAMPLE_RATE, subtype='PCM_16')
                    return False, "未检测到语音"
                # 如果预处理失败，保存原始片段
                if not output_path.exists():
                    sf.write(output_path, audio, SAMPLE_RATE, subtype='PCM_16')
                return False, failure_reason
            
            # 检查质量
            quality = info.get('quality', {})
            if not quality.get('is_good', False):
                duration = quality.get('duration', 0)
                if duration < MIN_DURATION:
                    return False, f"音频时长过短 ({duration:.2f}s < {MIN_DURATION}s)"
                elif duration > MAX_DURATION:
                    return False, f"音频时长过长 ({duration:.2f}s > {MAX_DURATION}s)"
                else:
                    # 其他质量问题
                    max_amp = quality.get('max_amplitude', 0)
                    rms = quality.get('rms_energy', 0)
                    return False, f"音频质量不佳 (max_amp={max_amp:.4f}, rms={rms:.4f})"
            
            return True, "成功"
        else:
            # 不使用预处理，直接保存
            sf.write(output_path, audio, SAMPLE_RATE, subtype='PCM_16')
            if temp_path.exists():
                temp_path.unlink()
            return True, "成功"
            
    except Exception as e:
        return False, f"提取音频失败: {e}"


def prepare_paddlespeech_data(num_files=None, output_dir=None):
    """准备PaddleSpeech训练数据
    
    Args:
        num_files: 处理的标注文件数量（None表示全部）
        output_dir: 输出目录路径（None表示使用默认路径）
    """
    print("=" * 80)
    print("准备 PaddleSpeech 训练数据")
    print("=" * 80)
    
    # 设置输出目录
    if output_dir is None:
        output_dir = OUTPUT_DIR
    else:
        output_dir = Path(output_dir)
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wavs").mkdir(exist_ok=True)
    
    # 创建不合格音频目录
    rejected_dir = output_dir / "不合格音频"
    rejected_dir.mkdir(exist_ok=True)
    
    # 查找标注文件
    label_files = list(LABELS_DIR.glob("*.txt"))
    
    if not label_files:
        print(f"❌ 错误: 在 {LABELS_DIR} 中找不到标注文件")
        return
    
    print(f"找到 {len(label_files)} 个标注文件")
    
    if num_files:
        label_files = label_files[:num_files]
        print(f"使用前 {num_files} 个文件")
    
    # 准备数据
    metadata = []
    segment_idx = 0
    skipped_count = 0
    skipped_segments = []  # 记录被跳过的片段
    quality_stats = {
        'total': 0,
        'passed': 0,
        'failed_duration': 0,
        'failed_quality': 0,
        'no_speech_detected': 0  # 未检测到语音
    }
    
    print(f"\n音频预处理配置:")
    print(f"  采样率: {SAMPLE_RATE} Hz")
    print(f"  目标时长: {MIN_DURATION}-{MAX_DURATION} 秒")
    print(f"  预处理: {'启用' if PREPROCESSOR_AVAILABLE else '禁用'}")
    if PREPROCESSOR_AVAILABLE:
        print(f"    - 格式转换: 自动（MP3->WAV）")
        print(f"    - 降噪: 启用")
        print(f"    - 静音裁剪: 启用（silero-vad）")
        print(f"    - 质量检查: 启用")
    print("=" * 80)
    
    for label_file in tqdm(label_files, desc="处理标注文件"):
        # 查找对应的音频文件
        audio_file = find_audio_file(label_file, DOWNLOADS_DIR)
        if not audio_file or not audio_file.exists():
            print(f"⚠️  未找到音频文件: {label_file.name}")
            continue
        
        # 解析标注文件
        segments = parse_label_file(label_file)
        
        for segment in segments:
            quality_stats['total'] += 1
            
            # 生成输出文件名
            wav_filename = f"segment_{segment_idx:06d}.wav"
            wav_path = output_dir / "wavs" / wav_filename
            
            # 提取音频片段（带预处理）
            success, reason = extract_audio_segment(
                audio_file,
                segment['start_time'],
                segment['end_time'],
                wav_path,
                use_preprocessing=True
            )
            
            if success:
                # 最终质量检查
                if PREPROCESSOR_AVAILABLE:
                    quality_info = check_audio_quality(wav_path)
                    if quality_info.get('is_good', False):
                        # 添加到metadata（PaddleSpeech格式：相对路径|文本）
                        relative_path = f"wavs/{wav_filename}"
                        metadata.append({
                            'path': relative_path,
                            'text': segment['text']
                        })
                        segment_idx += 1
                        quality_stats['passed'] += 1
                    else:
                        # 质量检查失败
                        skipped_count += 1
                        quality_stats['failed_quality'] += 1
                        duration = quality_info.get('duration', 0)
                        max_amp = quality_info.get('max_amplitude', 0)
                        rms = quality_info.get('rms_energy', 0)
                        skip_reason = f"质量检查失败 (时长={duration:.2f}s, max_amp={max_amp:.4f}, rms={rms:.4f})"
                        
                        # 移动到不合格目录
                        category = get_rejection_category(skip_reason)
                        category_dir = rejected_dir / category
                        category_dir.mkdir(exist_ok=True)
                        rejected_path = category_dir / wav_filename
                        
                        if wav_path.exists():
                            import shutil
                            shutil.move(str(wav_path), str(rejected_path))
                        
                        skipped_segments.append({
                            'filename': wav_filename,
                            'text': segment['text'],
                            'source_file': audio_file.name,
                            'time_range': f"{segment['start_time']:.2f}-{segment['end_time']:.2f}s",
                            'reason': skip_reason,
                            'saved_path': str(rejected_path.relative_to(output_dir))
                        })
                else:
                    # 不使用预处理时，直接添加
                    relative_path = f"wavs/{wav_filename}"
                    metadata.append({
                        'path': relative_path,
                        'text': segment['text']
                    })
                    segment_idx += 1
                    quality_stats['passed'] += 1
            else:
                # 提取失败，记录原因并保存文件
                skipped_count += 1
                
                # 检查是否是"未检测到语音"
                if "未检测到语音" in reason or "no speech" in reason.lower():
                    quality_stats['no_speech_detected'] += 1
                elif "时长" in reason:
                    quality_stats['failed_duration'] += 1
                else:
                    quality_stats['failed_quality'] += 1
                
                # 移动到不合格目录
                category = get_rejection_category(reason)
                category_dir = rejected_dir / category
                category_dir.mkdir(exist_ok=True)
                rejected_path = category_dir / wav_filename
                
                # 如果文件存在，移动到不合格目录；如果不存在但预处理过程中生成了临时文件，尝试找到并移动
                if wav_path.exists():
                    import shutil
                    shutil.move(str(wav_path), str(rejected_path))
                else:
                    # 检查是否有临时文件（降噪后的文件）
                    temp_files = [
                        output_dir / "wavs" / f"{wav_path.stem}_raw.wav",
                        output_dir / "wavs" / f"{wav_path.stem}_denoised.wav"
                    ]
                    for temp_file in temp_files:
                        if temp_file.exists():
                            import shutil
                            final_path = category_dir / temp_file.name
                            shutil.move(str(temp_file), str(final_path))
                            rejected_path = final_path
                            break
                
                skipped_segments.append({
                    'filename': wav_filename,
                    'text': segment['text'],
                    'source_file': audio_file.name,
                    'time_range': f"{segment['start_time']:.2f}-{segment['end_time']:.2f}s",
                    'reason': reason,
                    'saved_path': str(rejected_path.relative_to(output_dir)) if rejected_path.exists() else None
                })
    
    # 保存metadata文件（PaddleSpeech格式）
    metadata_file = output_dir / "metadata.txt"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        for item in metadata:
            f.write(f"{item['path']}|{item['text']}\n")
    
    print(f"\n✅ 数据准备完成!")
    print(f"  总样本数: {len(metadata)}")
    print(f"  跳过样本数: {skipped_count}")
    print(f"  音频目录: {output_dir / 'wavs'}")
    print(f"  元数据文件: {metadata_file}")
    print(f"\n质量统计:")
    print(f"  总处理数: {quality_stats['total']}")
    print(f"  通过数: {quality_stats['passed']}")
    print(f"  失败数（时长）: {quality_stats['failed_duration']}")
    print(f"  失败数（质量）: {quality_stats['failed_quality']}")
    print(f"  未检测到语音: {quality_stats['no_speech_detected']}")
    if quality_stats['total'] > 0:
        pass_rate = quality_stats['passed'] / quality_stats['total'] * 100
        print(f"  通过率: {pass_rate:.1f}%")
    
    # 保存被跳过的片段记录
    if skipped_segments:
        skipped_file = output_dir / "skipped_segments.json"
        with open(skipped_file, 'w', encoding='utf-8') as f:
            json.dump({
                'total_skipped': len(skipped_segments),
                'skipped_segments': skipped_segments,
                'statistics': quality_stats
            }, f, indent=2, ensure_ascii=False)
        print(f"\n⚠️  被跳过的片段记录: {skipped_file}")
        print(f"   共跳过 {len(skipped_segments)} 个片段")
        print(f"   不合格音频已保存到: {rejected_dir}")
        
        # 统计各分类的数量
        category_counts = {}
        for seg in skipped_segments:
            category = get_rejection_category(seg['reason'])
            category_counts[category] = category_counts.get(category, 0) + 1
        
        print(f"\n   分类统计:")
        for category, count in sorted(category_counts.items()):
            print(f"     - {category}: {count} 个")
    
    # 保存统计信息
    total_duration = 0
    for label_file in label_files:
        audio_file = find_audio_file(label_file, DOWNLOADS_DIR)
        if audio_file and audio_file.exists():
            segments = parse_label_file(label_file)
            total_duration += sum(s['duration'] for s in segments)
    
    stats = {
        'total_samples': len(metadata),
        'total_duration': total_duration,
        'sample_rate': SAMPLE_RATE
    }
    
    stats_file = output_dir / "stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"  统计信息: {stats_file}")
    
    return metadata_file  # 返回metadata文件路径


if __name__ == "__main__":
    import sys
    num_files = int(sys.argv[1]) if len(sys.argv) > 1 else None
    prepare_paddlespeech_data(num_files=3)

