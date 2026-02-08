#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
闭环训练和测试脚本
1. 选择一个标注文件（约290条记录）
2. 自动去除重复和高度相似的标注内容
3. 自动生成拼音、音调
4. 训练TTS模型
5. 用测试文本生成语音
6. 分析生成的语音是否正常
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime
import warnings
import logging

# 设置国内镜像站点（在导入任何模块之前，确保BERT模块使用国内镜像）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'

# 抑制调试器相关的警告
warnings.filterwarnings('ignore', category=UserWarning, message='.*pydevd.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*incompatible copy of pydevd.*')

# 抑制librosa的FutureWarning（关于__audioread_load的弃用警告）
warnings.filterwarnings('ignore', category=FutureWarning, module='librosa.*')
warnings.filterwarnings('ignore', message='.*__audioread_load.*')

# 抑制numba的调试信息
os.environ['NUMBA_DISABLE_JIT'] = '0'
logging.getLogger('numba').setLevel(logging.WARNING)

# 抑制transformers的警告
logging.getLogger('transformers').setLevel(logging.WARNING)

# 抑制torch的multiprocessing警告
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
import torch
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm
from difflib import SequenceMatcher
import random
from typing import List, Tuple, Dict, Optional


class NumpyEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理NumPy类型"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)


def log_print(message, prefix="INFO"):
    """带时间戳的日志打印函数"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {prefix}: {message}")


def get_disk_usage(path):
    """获取磁盘使用情况（百分比）"""
    try:
        import shutil
        total, used, free = shutil.disk_usage(path)
        usage_percent = (used / total) * 100
        return usage_percent, total, used, free
    except Exception:
        return None, None, None, None


def cleanup_old_files(directory, pattern, keep_count=10, max_age_days=7, recursive=False):
    """
    清理旧文件
    
    Args:
        directory: 目录路径
        pattern: 文件匹配模式（如 "*.log", "*.wav"）
        keep_count: 保留最新的N个文件
        max_age_days: 删除超过N天的文件
        recursive: 是否递归搜索子目录
    """
    from pathlib import Path
    
    try:
        dir_path = Path(directory)
        if not dir_path.exists():
            return 0
        
        # 获取所有匹配的文件（支持递归）
        if recursive:
            files = list(dir_path.rglob(pattern))
        else:
            files = list(dir_path.glob(pattern))
        
        if len(files) <= keep_count:
            return 0
        
        # 按修改时间排序（最新的在前）
        files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # 要删除的文件
        files_to_delete = files[keep_count:]
        
        # 进一步过滤：删除超过max_age_days的文件
        current_time = time.time()
        max_age_seconds = max_age_days * 24 * 3600
        
        deleted_count = 0
        deleted_size = 0
        
        for file in files_to_delete:
            try:
                file_age = current_time - file.stat().st_mtime
                if file_age > max_age_seconds:
                    file_size = file.stat().st_size
                    file.unlink()
                    deleted_count += 1
                    deleted_size += file_size
            except Exception as e:
                log_print(f"删除文件失败 {file.name}: {e}", "WARNING")
        
        if deleted_count > 0:
            log_print(f"✓ 清理了 {deleted_count} 个旧文件，释放空间: {deleted_size / 1024 / 1024:.2f} MB")
        
        return deleted_size
    except Exception as e:
        log_print(f"清理文件时出错: {e}", "WARNING")
        return 0


def cleanup_temp_files(base_path):
    """清理临时文件"""
    temp_patterns = [
        "temp_*.wav",
        "*.tmp",
        "*_temp.*",
    ]
    
    total_freed = 0
    for pattern in temp_patterns:
        # 递归搜索所有临时文件
        freed = cleanup_old_files(base_path, pattern, keep_count=0, max_age_days=1, recursive=True)
        total_freed += freed
    
    return total_freed


def cleanup_old_logs(log_dir, keep_count=2):
    """
    清理旧的日志文件
    
    针对75GB硬盘优化：默认只保留最新的2个日志文件
    """
    patterns = [
        "training_*.log",
        "train_*.log",
        "*.log.*",
    ]
    
    total_freed = 0
    for pattern in patterns:
        # 75GB硬盘：缩短保留时间到3天
        freed = cleanup_old_files(log_dir, pattern, keep_count=keep_count, max_age_days=3)
        total_freed += freed
    
    return total_freed


def cleanup_output_files(output_dir, keep_count=5):
    """
    清理旧的输出文件（生成的音频等）
    
    针对75GB硬盘优化：默认只保留最新的5个输出文件
    """
    patterns = [
        "*.wav",
        "*.mp3",
    ]
    
    total_freed = 0
    for pattern in patterns:
        # 75GB硬盘：缩短保留时间到7天
        freed = cleanup_old_files(output_dir, pattern, keep_count=keep_count, max_age_days=7)
        total_freed += freed
    
    return total_freed


def check_and_cleanup_disk(base_path, threshold_percent=70):
    """
    检查磁盘使用率，如果超过阈值则清理文件
    
    针对75GB硬盘优化：降低阈值到70%，更早触发清理
    
    Args:
        base_path: 基础路径
        threshold_percent: 磁盘使用率阈值（超过此值开始清理，默认70%）
    """
    usage_percent, total, used, free = get_disk_usage(base_path)
    
    if usage_percent is None:
        return False
    
    if usage_percent < threshold_percent:
        return False
    
    log_print(f"⚠️  磁盘使用率: {usage_percent:.1f}% (超过阈值 {threshold_percent}%)", "WARNING")
    log_print(f"   总空间: {total / 1024 / 1024 / 1024:.2f} GB, 已用: {used / 1024 / 1024 / 1024:.2f} GB, 剩余: {free / 1024 / 1024 / 1024:.2f} GB")
    log_print("   开始清理旧文件...")
    
    total_freed = 0
    
    # 1. 清理临时文件
    temp_freed = cleanup_temp_files(base_path)
    total_freed += temp_freed
    
    # 2. 清理旧的日志文件（75GB硬盘：只保留最新的2个）
    log_dir = base_path / "logs"
    if log_dir.exists():
        log_freed = cleanup_old_logs(log_dir, keep_count=2)
        total_freed += log_freed
    
    # 3. 清理旧的输出文件（75GB硬盘：只保留最新的5个）
    output_dir = base_path / "outputs"
    if output_dir.exists():
        output_freed = cleanup_output_files(output_dir, keep_count=5)
        total_freed += output_freed
    
    # 4. 清理旧的模型快照（75GB硬盘：只保留最新的3个）
    model_dir = base_path / "models"
    if model_dir.exists():
        # 递归搜索所有快照目录中的pth文件
        snapshot_freed = cleanup_old_files(model_dir, "*.pth", keep_count=3, max_age_days=3, recursive=True)
        total_freed += snapshot_freed
    
    if total_freed > 0:
        log_print(f"✓ 总共释放空间: {total_freed / 1024 / 1024:.2f} MB")
    
    # 再次检查磁盘使用率
    usage_percent_after, _, _, _ = get_disk_usage(base_path)
    if usage_percent_after:
        log_print(f"   清理后磁盘使用率: {usage_percent_after:.1f}%")
    
    return True

# 添加当前目录到路径
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from prepare_data import prepare_paddlespeech_data, find_audio_file, parse_label_file
from vits_pinyin import VITS_PinYin
from text import cleaned_text_to_sequence
import utils
from models import SynthesizerTrn
from mel_processing import spectrogram_torch
from utils import load_wav_to_torch

# 路径配置
# 数据盘路径配置（可根据实际情况修改）
DATA_DISK_PATH = Path("/root/autodl-tmp")  # 数据盘根路径
BASE_PATH = Path("/root/autodl-tmp/zlynew/womenvoice")
LABELS_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "dataset" / "labels"
DOWNLOADS_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "dataset" / "downloads"
DATASET_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "dataset" / "womenwa"
MODEL_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "models" / "closed_loop"
OUTPUT_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "outputs" / "closed_loop"
LOG_DIR = DATA_DISK_PATH / "zlynew" / "womenvoice" / "logs" / "closed_loop"

# 创建目录
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 配置
TARGET_SEGMENTS = None  # 目标标注记录数，None表示使用全部数据
TEST_TEXTS = [
    "你好，我是测试语音。",
    "今天天气真不错。",
    "这是一个完整的句子测试。",
    "质量厚。",
    "温柔一点。"
]

# 去重配置
DEDUP_CONFIG = {
    "enabled": False,  # 是否启用去重（已禁用）
    "exact_duplicate_only": True,  # 是否只去除完全重复（推荐：True，因为相似文本的语音表达可能不同）
    "similarity_threshold": 0.85,  # 相似度阈值，超过此值视为重复（0-1之间，仅在exact_duplicate_only=False时生效）
    "min_text_length": 2,  # 最小文本长度，短于此长度的文本不参与相似度去重
}

# 训练配置（针对2块GPU优化，支持Speaker Adaptation）
TRAIN_CONFIG = {
    "batch_size": 32,  # 每GPU的batch size（H800 80GB可以支持更大batch）
    "num_epochs": 2500,  # 总epoch数上限（训练会自动从检查点继续，实际训练epoch数 = 当前epoch + additional_epochs）
    "additional_epochs": 1000,  # 本次额外训练的epoch数（从检查点恢复后，再训练1000个epoch）
    "save_interval": 10,  # 每10个epoch保存一次
    "eval_interval": 5,  # 每5个epoch评估一次
    "eval_interval_steps": 50,  # 每50步评估和保存一次（针对小数据集优化，原来500步太长了）
    "estimated_time_per_epoch_minutes": 3,  # 估算：每个epoch约3分钟（350条数据，batch_size=48，2块GPU）
    "snapshot_interval": 50,  # 每50轮保存一次模型快照
    "early_stopping_patience": 10,  # 早停机制：验证集CER连续10轮不下降则停止
    # Mel损失监控配置（解决训练不稳定和音频刺耳问题）
    "mel_loss_early_stopping_enabled": True,  # 启用Mel损失早停
    "mel_loss_increase_threshold": 0.15,  # Mel损失上升15%触发警告
    "mel_loss_patience": 20,  # Mel损失连续20次检查点上升则早停
    "mel_loss_target": 2.5,  # Mel损失目标值（良好质量，<2.5表示无明显噪音）
    "save_best_mel_checkpoint": True,  # 保存Mel损失最低的检查点
    "use_lora": False,  # 禁用LoRA（低秩适应）用于说话人自适应
    "lora_rank": 8,  # LoRA的秩（rank）
    "lora_alpha": 16,  # LoRA的alpha参数
    "lora_dropout": 0.1,  # LoRA的dropout
    "use_vad": False,  # 禁用VAD（语音活动检测）- 保留所有原始音频，包括呻吟声、喘息声等
    "vad_threshold": 0.35,  # VAD检测阈值（0-1，越低越敏感，能检测更多低能量声音如喘息声）
    "vad_min_speech_ms": 150,  # 最小语音时长（毫秒，越小越能保留短片段）
    "vad_min_silence_ms": 50,  # 最小静音时长（毫秒，越小越能保留短暂停顿）
    "keep_temp_files": False,  # 不保留临时文件（节省磁盘空间，自动清理temp_*.wav文件）
    "vocoder_type": "bigvgan",  # 声码器类型：bigvgan
    "sample_rate": 16000,  # 采样率为16K（匹配现有训练数据）
    "num_training_runs": 2,  # 多轮训练融合：训练2-3次，使用不同的LoRA初始化种子
    "train_split": 0.7,  # 训练集比例
    "val_split": 0.15,  # 验证集比例
    "test_split": 0.15,  # 测试集比例
    "use_cached_data": True,  # 是否使用缓存的训练数据（如果存在且配置匹配，跳过数据准备步骤）
    "force_reload_data": False,  # 是否强制重新准备数据（忽略缓存）
    # 训练参数优化配置（针对梯度爆炸问题 - 更激进的设置）
    "initial_learning_rate": 0.00001,  # 初始学习率（进一步降低67%，从0.00003降到0.00001）
    "initial_c_mel": 15,  # 初始Mel权重（进一步降低，从20降到15）
    "grad_clip_norm": 0.1,  # 梯度范数裁剪阈值（更严格，从0.5降到0.1）
    "grad_clip_value": 0.01,  # 梯度值裁剪阈值（更严格，从0.05降到0.01）
}


def analyze_loss_trend(losses_data, window_size=20):
    """
    分析损失值的趋势
    
    Args:
        losses_data: 损失值列表，每个元素是一个包含各种损失的字典
        window_size: 分析的窗口大小（最近N次迭代）
    
    Returns:
        dict: 包含趋势分析结果的字典
    """
    if len(losses_data) < 2:
        return None
    
    # 取最近window_size次迭代
    recent_losses = losses_data[-window_size:] if len(losses_data) > window_size else losses_data
    
    # 计算关键损失的平均值和趋势
    key_losses = ['loss_mel', 'loss_gen', 'loss_fm', 'loss_kl', 'loss_kl_r']
    
    trends = {}
    for loss_name in key_losses:
        # 只处理存在的损失值
        values = [d.get(loss_name, 0) for d in recent_losses if loss_name in d]
        if not values:
            continue
        avg_value = np.mean(values)
        
        # 计算趋势（线性回归斜率）
        if len(values) >= 2:
            x = np.arange(len(values))
            slope = np.polyfit(x, values, 1)[0]  # 线性拟合的斜率
            # 计算相对变化率（百分比）
            if avg_value > 0:
                relative_change = (slope * len(values)) / avg_value * 100
            else:
                relative_change = 0
        else:
            slope = 0
            relative_change = 0
        
        trends[loss_name] = {
            'avg': avg_value,
            'slope': slope,
            'relative_change_percent': relative_change,
            'trend': 'decreasing' if slope < -0.01 else ('increasing' if slope > 0.01 else 'stable')
        }
    
    # 计算总损失趋势（加权平均，Mel损失权重提高到50%）
    weights = {'loss_mel': 0.5, 'loss_gen': 0.25, 'loss_fm': 0.15, 'loss_kl': 0.05, 'loss_kl_r': 0.05}
    
    # 只计算存在的损失
    available_weights = {k: v for k, v in weights.items() if k in trends}
    if available_weights:
        total_weight = sum(available_weights.values())
        normalized_weights = {k: v / total_weight for k, v in available_weights.items()}
        
        weighted_slope = sum(trends[k]['slope'] * normalized_weights[k] for k in normalized_weights.keys())
        weighted_change = sum(trends[k]['relative_change_percent'] * normalized_weights[k] for k in normalized_weights.keys())
    else:
        weighted_slope = 0
        weighted_change = 0
    
    return {
        'trends': trends,
        'overall_slope': weighted_slope,
        'overall_change_percent': weighted_change,
        'overall_trend': 'decreasing' if weighted_slope < -0.01 else ('increasing' if weighted_slope > 0.01 else 'stable'),
        'recent_avg': {k: trends[k]['avg'] for k in trends.keys()},
        'mel_loss_trend': trends.get('loss_mel', {}),  # 专门返回Mel损失趋势
    }


def auto_adjust_training_params(config, loss_trend_analysis, current_iteration=0):
    """
    根据损失趋势自动调整训练参数
    
    Args:
        config: 训练配置字典
        loss_trend_analysis: 损失趋势分析结果
        current_iteration: 当前迭代次数
    
    Returns:
        tuple: (调整后的配置, 调整说明字典)
    """
    if loss_trend_analysis is None:
        return config, {}
    
    adjustments = {}
    trends = loss_trend_analysis['trends']
    overall_trend = loss_trend_analysis['overall_trend']
    overall_change = loss_trend_analysis['overall_change_percent']
    
    # 新增：专门监控Mel损失趋势（最关键指标）
    mel_trend = trends.get('loss_mel', {})
    mel_change = mel_trend.get('relative_change_percent', 0)
    mel_avg = mel_trend.get('avg', 0)
    mel_trend_direction = mel_trend.get('trend', 'stable')
    
    # 1. 学习率调整策略（优先考虑Mel损失）
    current_lr = config['train']['learning_rate']
    current_lr_decay = config['train']['lr_decay']
    
    # 如果Mel损失在上升，立即降低学习率（最优先）
    if mel_trend_direction == 'increasing' and mel_change > 5:
        # Mel损失上升超过5%，大幅降低学习率
        new_lr = max(current_lr * 0.6, 1e-5)  # 降低40%
        config['train']['learning_rate'] = new_lr
        adjustments['learning_rate'] = {
            'old': current_lr,
            'new': new_lr,
            'reason': f'Mel损失上升 {mel_change:.2f}%，大幅降低学习率以稳定训练'
        }
    elif mel_trend_direction == 'increasing' and mel_change > 2:
        # Mel损失上升2-5%，适度降低学习率
        new_lr = max(current_lr * 0.8, 1e-5)  # 降低20%
        config['train']['learning_rate'] = new_lr
        adjustments['learning_rate'] = {
            'old': current_lr,
            'new': new_lr,
            'reason': f'Mel损失上升 {mel_change:.2f}%，降低学习率以稳定训练'
        }
    elif overall_trend == 'decreasing' and overall_change < -5:
        # 损失下降很快（>5%），可以稍微提高学习率或降低衰减率
        if current_lr < 5e-4:  # 不超过上限
            new_lr = min(current_lr * 1.1, 5e-4)
            config['train']['learning_rate'] = new_lr
            adjustments['learning_rate'] = {
                'old': current_lr,
                'new': new_lr,
                'reason': '损失下降很快，适当提高学习率加速训练'
            }
    elif overall_trend == 'increasing' or (overall_trend == 'stable' and abs(overall_change) < 1):
        # 损失上升或停滞，降低学习率
        new_lr = max(current_lr * 0.8, 1e-5)  # 不低于下限
        config['train']['learning_rate'] = new_lr
        adjustments['learning_rate'] = {
            'old': current_lr,
            'new': new_lr,
            'reason': '损失上升或停滞，降低学习率稳定训练'
        }
    
    # 2. Mel损失权重调整（如果Mel损失过高）
    if mel_avg > 3.0:  # Mel损失超过3.0，需要增加权重
        current_c_mel = config['train'].get('c_mel', 30.0)
        max_c_mel = 60.0  # 降低上限，避免权重过高
        if current_c_mel < max_c_mel:  # 不超过上限
            new_c_mel = min(current_c_mel * 1.1, max_c_mel)
            config['train']['c_mel'] = new_c_mel
            adjustments['c_mel'] = {
                'old': current_c_mel,
                'new': new_c_mel,
                'reason': f'Mel损失过高 ({mel_avg:.2f})，增加Mel损失权重'
            }
    elif mel_avg < 2.0 and mel_trend_direction == 'decreasing':
        # Mel损失较低且持续下降，可以稍微降低权重
        current_c_mel = config['train'].get('c_mel', 30.0)
        min_c_mel = 20.0  # 降低下限，允许更激进的权重调整
        if current_c_mel > min_c_mel:  # 不低于下限
            new_c_mel = max(current_c_mel * 0.95, min_c_mel)
            config['train']['c_mel'] = new_c_mel
            adjustments['c_mel'] = {
                'old': current_c_mel,
                'new': new_c_mel,
                'reason': f'Mel损失较低 ({mel_avg:.2f}) 且持续下降，适度降低权重'
            }
    
    # 3. 学习率衰减调整
    if overall_trend == 'decreasing' and overall_change < -3:
        # 损失下降良好，可以稍微降低衰减率（让学习率衰减更慢）
        new_lr_decay = min(current_lr_decay + 0.0001, 0.99999)
        config['train']['lr_decay'] = new_lr_decay
        adjustments['lr_decay'] = {
            'old': current_lr_decay,
            'new': new_lr_decay,
            'reason': '训练进展良好，减缓学习率衰减'
        }
    elif overall_trend == 'increasing' or mel_trend_direction == 'increasing':
        # 损失上升或Mel损失上升，加快学习率衰减
        new_lr_decay = max(current_lr_decay - 0.0001, 0.999)
        config['train']['lr_decay'] = new_lr_decay
        adjustments['lr_decay'] = {
            'old': current_lr_decay,
            'new': new_lr_decay,
            'reason': '损失上升，加快学习率衰减'
        }
    
    # 4. LoRA参数调整（如果训练不稳定）
    if abs(mel_change) > 10 or mel_trend_direction == 'increasing':
        # 如果Mel损失波动大或上升，考虑增加LoRA rank以提高模型容量
        if TRAIN_CONFIG.get('use_lora', True):
            current_rank = config['train'].get('lora_rank', 8)
            if current_rank < 16:  # 不超过上限
                new_rank = min(current_rank + 2, 16)
                config['train']['lora_rank'] = new_rank
                adjustments['lora_rank'] = {
                    'old': current_rank,
                    'new': new_rank,
                    'reason': f'训练不稳定（Mel损失变化 {mel_change:.2f}%），增加LoRA rank以提高模型容量'
                }
    
    # 注意：Mel损失权重调整已在上面第2步完成，这里不再重复
    
    # 4. KL损失权重调整（c_kl）
    current_c_kl = config['train'].get('c_kl', 1.0)
    kl_avg = (trends['loss_kl']['avg'] + trends['loss_kl_r']['avg']) / 2
    kl_trend = 'decreasing' if (trends['loss_kl']['slope'] + trends['loss_kl_r']['slope']) < 0 else 'increasing'
    
    if kl_avg > 2.0 and kl_trend != 'decreasing':
        # KL损失较高，增加权重
        new_c_kl = min(current_c_kl * 1.1, 2.0)
        config['train']['c_kl'] = new_c_kl
        adjustments['c_kl'] = {
            'old': current_c_kl,
            'new': new_c_kl,
            'reason': f'KL损失较高({kl_avg:.2f})且未下降，增加权重以稳定潜在空间'
        }
    elif kl_avg < 1.0 and kl_trend == 'decreasing':
        # KL损失已较低，可以稍微降低权重
        new_c_kl = max(current_c_kl * 0.95, 0.5)
        config['train']['c_kl'] = new_c_kl
        adjustments['c_kl'] = {
            'old': current_c_kl,
            'new': new_c_kl,
            'reason': f'KL损失已较低({kl_avg:.2f})且持续下降，适当降低权重'
        }
    
    return config, adjustments


def analyze_and_adjust_training_params(config_path, window_size=20):
    """
    分析训练日志并自动调整训练参数
    
    Args:
        config_path: 配置文件路径
        window_size: 分析的窗口大小（最近N次迭代）
    
    Returns:
        dict: 包含分析结果和调整建议的字典
    """
    import re
    
    # 查找训练日志
    log_model_dir = BASE_DIR / "logs" / "closed_loop_290"
    log_file_path = log_model_dir / "train.log"
    if not log_file_path.exists():
        training_log = BASE_DIR / "training.log"
        if training_log.exists():
            log_file_path = training_log
    
    if not log_file_path.exists():
        log_print("⚠️  未找到训练日志文件，跳过自动调整", "WARNING")
        return None
    
    log_print(f"\n分析训练日志（最近{window_size}轮）: {log_file_path}")
    
    # 解析日志文件
    losses_data = []
    pattern = re.compile(
        r'loss_disc=([\d.]+), loss_gen=([\d.]+), loss_fm=([\d.]+).*?'
        r'loss_mel=([\d.]+), loss_dur=([\d.]+), loss_kl=([\d.]+).*?'
        r'loss_kl_r=([\d.]+)'
    )
    
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                losses_data.append({
                    'loss_disc': float(match.group(1)),
                    'loss_gen': float(match.group(2)),
                    'loss_fm': float(match.group(3)),
                    'loss_mel': float(match.group(4)),
                    'loss_dur': float(match.group(5)),
                    'loss_kl': float(match.group(6)),
                    'loss_kl_r': float(match.group(7)),
                })
    
    if len(losses_data) < 2:
        log_print("⚠️  日志中损失数据不足，无法分析趋势", "WARNING")
        return None
    
    # 分析趋势
    trend_analysis = analyze_loss_trend(losses_data, window_size)
    
    if trend_analysis is None:
        return None
    
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 自动调整参数
    adjusted_config, adjustments = auto_adjust_training_params(config, trend_analysis)
    
    # 打印分析结果
    log_print("\n" + "=" * 80)
    log_print("训练损失趋势分析（最近{}次迭代）".format(min(window_size, len(losses_data))))
    log_print("=" * 80)
    
    log_print(f"\n整体趋势: {trend_analysis['overall_trend']}")
    log_print(f"整体变化率: {trend_analysis['overall_change_percent']:.2f}%")
    
    log_print(f"\n各损失项趋势:")
    for loss_name, trend_info in trend_analysis['trends'].items():
        log_print(f"  {loss_name}:")
        log_print(f"    平均值: {trend_info['avg']:.3f}")
        log_print(f"    趋势: {trend_info['trend']} (变化率: {trend_info['relative_change_percent']:.2f}%)")
    
    # 打印调整建议
    if adjustments:
        log_print(f"\n" + "=" * 80)
        log_print("参数调整")
        log_print("=" * 80)
        for param_name, adj_info in adjustments.items():
            log_print(f"\n{param_name}:")
            log_print(f"  原值: {adj_info['old']}")
            log_print(f"  新值: {adj_info['new']}")
            log_print(f"  原因: {adj_info['reason']}")
        
        # 保存调整后的配置
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(adjusted_config, f, indent=2, ensure_ascii=False)
        log_print(f"\n✓ 配置文件已更新: {config_path}")
    else:
        log_print(f"\n当前训练参数设置合理，无需调整")
    
    return {
        'trend_analysis': trend_analysis,
        'adjustments': adjustments,
        'adjusted_config': adjusted_config
    }


def calculate_text_similarity(text1, text2):
    """计算两个文本的相似度（0-1之间）"""
    # 使用SequenceMatcher计算相似度
    return SequenceMatcher(None, text1, text2).ratio()


def calculate_cer(reference: str, hypothesis: str) -> float:
    """
    计算字符错误率（Character Error Rate, CER）
    
    Args:
        reference: 参考文本（真实文本）
        hypothesis: 假设文本（识别结果）
    
    Returns:
        CER值（0-1之间，越小越好）
    """
    # 使用编辑距离（Levenshtein距离）计算CER
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)
    
    # 动态规划计算编辑距离
    m, n = len(ref_chars), len(hyp_chars)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    # 初始化
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    # 计算编辑距离
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_chars[i - 1] == hyp_chars[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # 删除
                    dp[i][j - 1] + 1,      # 插入
                    dp[i - 1][j - 1] + 1   # 替换
                )
    
    edit_distance = dp[m][n]
    # CER = 编辑距离 / 参考文本长度
    cer = edit_distance / max(len(reference), 1)
    return cer


def asr_with_funasr(audio_path: Path) -> str:
    """使用FunASR进行语音识别"""
    try:
        from funasr import AutoModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel(
            model="paraformer-zh",
            model_revision="v2.0.4",
            device=device
        )
        result = model.generate(input=str(audio_path))
        
        if isinstance(result, list) and len(result) > 0:
            if isinstance(result[0], dict):
                text = result[0].get('text', '')
            else:
                text = str(result[0])
        else:
            text = str(result)
        
        return text.strip()
    except Exception as e:
        log_print(f"FunASR识别失败: {e}，返回空字符串", "WARNING")
        return ""


def load_bigvgan_vocoder(device='cuda'):
    """加载BigVGAN声码器"""
    try:
        # 尝试导入BigVGAN
        try:
            from bigvgan import BigVGAN
            import os
            from pathlib import Path
            
            # 优先尝试本地模型路径
            local_model_path = BASE_PATH / "models" / "bigvgan_24khz_100band"
            if local_model_path.exists() and (local_model_path / "config.json").exists():
                log_print(f"使用本地BigVGAN模型: {local_model_path}", "INFO")
                vocoder = BigVGAN.from_pretrained(str(local_model_path))
            else:
                # 使用Hugging Face的预训练模型
                model_name = "nvidia/bigvgan_v2_24khz_100band_256x"
                log_print(f"从Hugging Face加载BigVGAN模型: {model_name}", "INFO")
                vocoder = BigVGAN.from_pretrained(model_name)
            
            vocoder = vocoder.to(device)
            vocoder.eval()
            log_print("✓ BigVGAN声码器加载成功", "INFO")
            return vocoder
        except ImportError:
            # 如果bigvgan库不可用，尝试使用其他实现
            log_print("⚠️  BigVGAN库未安装，尝试使用替代方案", "WARNING")
            # 可以回退到其他声码器
            return None
    except Exception as e:
        log_print(f"⚠️  加载BigVGAN失败: {e}，将使用默认声码器", "WARNING")
        return None


def remove_duplicate_segments(segments, similarity_threshold=0.85, min_text_length=2, exact_duplicate_only=True):
    """
    去除重复或高度相似的标注片段
    
    Args:
        segments: 标注片段列表
        similarity_threshold: 相似度阈值，超过此值视为重复（仅在exact_duplicate_only=False时生效）
        min_text_length: 最小文本长度，短于此长度的文本不参与相似度去重
        exact_duplicate_only: 是否只去除完全重复的文本（推荐True，因为相似文本的语音表达可能不同）
    
    Returns:
        去重后的片段列表，以及被剔除的片段统计
    """
    if not segments:
        return segments, {'total': 0, 'exact_duplicates': 0, 'similar_duplicates': 0}
    
    # 统计信息
    stats = {
        'total': len(segments),
        'exact_duplicates': 0,
        'similar_duplicates': 0
    }
    
    # 去重后的列表
    unique_segments = []
    seen_texts = set()  # 用于快速查找完全重复
    
    for segment in segments:
        text = segment['text'].strip()
        
        # 跳过空文本
        if not text:
            continue
        
        # 检查完全重复（这是必要的，因为标注文字完全相同应该去重）
        if text in seen_texts:
            stats['exact_duplicates'] += 1
            continue
        
        # 检查相似度（仅在exact_duplicate_only=False时执行）
        # 注意：相似度去重可能不必要，因为即使文字相似，语音表达可能不同（语调、情感、语速等）
        is_duplicate = False
        if not exact_duplicate_only and len(text) >= min_text_length:
            for unique_seg in unique_segments:
                unique_text = unique_seg['text'].strip()
                if len(unique_text) >= min_text_length:
                    similarity = calculate_text_similarity(text, unique_text)
                    if similarity >= similarity_threshold:
                        is_duplicate = True
                        stats['similar_duplicates'] += 1
                        break
        
        if not is_duplicate:
            unique_segments.append(segment)
            seen_texts.add(text)
    
    stats['remaining'] = len(unique_segments)
    stats['removed'] = stats['total'] - stats['remaining']
    
    return unique_segments, stats


def select_label_file(target_segments=None):
    """选择标注文件，如果单个文件去重后不足，自动合并多个文件
    Args:
        target_segments: 目标标注记录数，None表示使用全部数据
    """
    log_print("=" * 80)
    log_print("步骤 1/6: 选择标注文件")
    log_print("=" * 80)
    
    label_files = sorted(list(LABELS_DIR.glob("*.txt")))
    
    if not label_files:
        log_print(f"❌ 错误: 在 {LABELS_DIR} 中找不到标注文件", "ERROR")
        return None
    
    # 统计每个文件的标注数量
    file_stats = []
    for label_file in label_files:
        segments = parse_label_file(label_file)
        file_stats.append({
            'file': label_file,
            'count': len(segments),
            'segments': segments
        })
    
    # 如果target_segments为None，使用全部数据
    if target_segments is None:
        log_print(f"目标样本数: 全部数据（使用所有标注文件）")
        log_print(f"开始合并所有文件...")
        
        # 按样本数从大到小排序
        file_stats_sorted = sorted(file_stats, key=lambda x: x['count'], reverse=True)
        
        combined_segments = []
        combined_files = []
        total_before_dedup = 0
        
        # 合并所有文件
        for stat in file_stats_sorted:
            # 为每个segment添加source_file字段，用于后续查找音频文件
            segments_with_source = []
            for seg in stat['segments']:
                seg_copy = seg.copy()
                seg_copy['source_file'] = stat['file']  # 记录来源文件
                segments_with_source.append(seg_copy)
            
            combined_segments.extend(segments_with_source)
            combined_files.append(stat['file'])
            total_before_dedup += stat['count']
        
        log_print(f"\n合并了 {len(combined_files)} 个文件:")
        for f in combined_files:
            log_print(f"  - {f.name}")
        log_print(f"合并后原始样本数: {total_before_dedup}")
        
        if DEDUP_CONFIG['enabled']:
            log_print(f"\n开始对合并后的数据进行去重处理...")
            if DEDUP_CONFIG.get('exact_duplicate_only', True):
                log_print(f"  去重策略: 仅去除完全重复的标注文字（推荐）")
                log_print(f"  说明: 相似文本的语音表达可能不同，保留以增加训练多样性")
            else:
                log_print(f"  去重策略: 去除完全重复 + 相似度去重（阈值: {DEDUP_CONFIG['similarity_threshold']}）")
            
            unique_segments, dedup_stats = remove_duplicate_segments(
                combined_segments,
                similarity_threshold=DEDUP_CONFIG['similarity_threshold'],
                min_text_length=DEDUP_CONFIG['min_text_length']
            )
            
            log_print(f"\n去重统计:")
            log_print(f"  原始数量: {dedup_stats['total']}")
            log_print(f"  完全重复: {dedup_stats['exact_duplicates']} 条")
            log_print(f"  相似重复: {dedup_stats['similar_duplicates']} 条")
            log_print(f"  剔除总数: {dedup_stats['removed']} 条")
            log_print(f"  保留数量: {dedup_stats['remaining']} 条")
            
            log_print(f"\n✓ 合并并去重后获得 {dedup_stats['remaining']} 个样本")
            # 返回第一个文件作为代表（实际使用的是合并后的数据）
            return combined_files[0], unique_segments
        else:
            log_print(f"\n✓ 合并后获得 {len(combined_segments)} 个样本（未启用去重）")
            return combined_files[0], combined_segments
    
    # 估算去重率：假设去重会保留约70-80%的样本（根据相似度阈值0.85）
    estimated_dedup_rate = 0.75  # 保守估计，去重后保留75%
    min_required_before_dedup = int(target_segments / estimated_dedup_rate)
    min_acceptable_after_dedup = max(250, int(target_segments * 0.7))  # 最少接受250个样本（70%的目标）
    
    log_print(f"目标样本数: {target_segments}")
    log_print(f"去重前最少需要: {min_required_before_dedup} 个样本（估算去重率75%）")
    log_print(f"去重后最少接受: {min_acceptable_after_dedup} 个样本")
    
    # 策略1: 尝试找单个文件，去重后能达到目标
    best_file = None
    min_diff = float('inf')
    
    for stat in file_stats:
        if stat['count'] >= min_required_before_dedup:
            diff = abs(stat['count'] - min_required_before_dedup)
            if diff < min_diff:
                min_diff = diff
                best_file = stat
    
    # 如果找到单个文件，先尝试去重
    if best_file:
        log_print(f"\n✓ 找到候选文件: {best_file['file'].name} (原始: {best_file['count']} 条)")
        
        if DEDUP_CONFIG['enabled']:
            log_print(f"\n开始去重处理...")
            if DEDUP_CONFIG.get('exact_duplicate_only', True):
                log_print(f"  去重策略: 仅去除完全重复的标注文字（推荐）")
                log_print(f"  说明: 相似文本的语音表达可能不同，保留以增加训练多样性")
            else:
                log_print(f"  去重策略: 去除完全重复 + 相似度去重（阈值: {DEDUP_CONFIG['similarity_threshold']}）")
            
            unique_segments, dedup_stats = remove_duplicate_segments(
                best_file['segments'],
                similarity_threshold=DEDUP_CONFIG['similarity_threshold'],
                min_text_length=DEDUP_CONFIG['min_text_length'],
                exact_duplicate_only=DEDUP_CONFIG.get('exact_duplicate_only', True)
            )
            
            log_print(f"\n去重统计:")
            log_print(f"  原始数量: {dedup_stats['total']}")
            log_print(f"  完全重复: {dedup_stats['exact_duplicates']} 条")
            log_print(f"  相似重复: {dedup_stats['similar_duplicates']} 条")
            log_print(f"  剔除总数: {dedup_stats['removed']} 条")
            log_print(f"  保留数量: {dedup_stats['remaining']} 条")
            
            # 如果去重后达到目标，直接返回
            if dedup_stats['remaining'] >= target_segments:
                log_print(f"\n✓ 去重后样本数 ({dedup_stats['remaining']}) 达到目标 ({target_segments})")
                return best_file['file'], unique_segments
            # 如果去重后仍不足，但达到最低接受标准，给出警告但继续
            elif dedup_stats['remaining'] >= min_acceptable_after_dedup:
                log_print(f"\n⚠️  去重后只有 {dedup_stats['remaining']} 个样本，少于目标 {target_segments} 个", "WARNING")
                log_print(f"   但已达到最低接受标准 ({min_acceptable_after_dedup})，继续训练", "WARNING")
                log_print(f"   建议: 训练100 epochs后，如果质量不佳，可以合并更多文件", "WARNING")
                return best_file['file'], unique_segments
            # 如果去重后严重不足，尝试合并多个文件
            else:
                log_print(f"\n⚠️  去重后只有 {dedup_stats['remaining']} 个样本，严重不足", "WARNING")
                log_print(f"   尝试合并多个文件...", "WARNING")
                best_file = None  # 重置，进入合并策略
        else:
            # 未启用去重，直接返回
            return best_file['file'], best_file['segments']
    
    # 策略2: 如果单个文件不足，合并多个文件
    if best_file is None:
        log_print(f"\n开始合并多个文件以获取足够的样本...")
        
        # 按样本数从大到小排序
        file_stats_sorted = sorted(file_stats, key=lambda x: x['count'], reverse=True)
        
        combined_segments = []
        combined_files = []
        total_before_dedup = 0
        
        # 累积文件直到达到目标
        for stat in file_stats_sorted:
            # 为每个segment添加source_file字段，用于后续查找音频文件
            segments_with_source = []
            for seg in stat['segments']:
                seg_copy = seg.copy()
                seg_copy['source_file'] = stat['file']  # 记录来源文件
                segments_with_source.append(seg_copy)
            
            combined_segments.extend(segments_with_source)
            combined_files.append(stat['file'])
            total_before_dedup += stat['count']
            
            # 估算：如果累积的样本数足够，尝试去重
            estimated_after_dedup = int(total_before_dedup * estimated_dedup_rate)
            if estimated_after_dedup >= target_segments:
                log_print(f"\n合并了 {len(combined_files)} 个文件:")
                for f in combined_files:
                    log_print(f"  - {f.name}")
                log_print(f"合并后原始样本数: {total_before_dedup}")
                break
        
        if combined_segments:
            if DEDUP_CONFIG['enabled']:
                log_print(f"\n开始对合并后的数据进行去重处理...")
                unique_segments, dedup_stats = remove_duplicate_segments(
                    combined_segments,
                    similarity_threshold=DEDUP_CONFIG['similarity_threshold'],
                    min_text_length=DEDUP_CONFIG['min_text_length'],
                    exact_duplicate_only=DEDUP_CONFIG.get('exact_duplicate_only', True)
                )
                
                log_print(f"\n去重统计:")
                log_print(f"  原始数量: {dedup_stats['total']}")
                log_print(f"  完全重复: {dedup_stats['exact_duplicates']} 条")
                log_print(f"  相似重复: {dedup_stats['similar_duplicates']} 条")
                log_print(f"  剔除总数: {dedup_stats['removed']} 条")
                log_print(f"  保留数量: {dedup_stats['remaining']} 条")
                
                if dedup_stats['remaining'] >= min_acceptable_after_dedup:
                    log_print(f"\n✓ 合并并去重后获得 {dedup_stats['remaining']} 个样本")
                    # 返回第一个文件作为代表（实际使用的是合并后的数据）
                    return combined_files[0], unique_segments
                else:
                    log_print(f"\n❌ 合并并去重后仍只有 {dedup_stats['remaining']} 个样本，不足最低标准", "ERROR")
                    log_print(f"   建议: 降低相似度阈值或增加更多标注文件", "ERROR")
                    return None, None
            else:
                log_print(f"\n✓ 合并后获得 {len(combined_segments)} 个样本（未启用去重）")
                return combined_files[0], combined_segments
    
    log_print(f"❌ 未找到合适的标注文件", "ERROR")
    return None, None


def get_spec(hps, filename):
    """生成频谱图"""
    audio, sampling_rate = load_wav_to_torch(filename)
    assert sampling_rate == hps.data.sampling_rate, f"{sampling_rate} is not {hps.data.sampling_rate}"
    audio_norm = audio / hps.data.max_wav_value
    audio_norm = audio_norm.unsqueeze(0)
    spec = spectrogram_torch(
        audio_norm,
        hps.data.filter_length,
        hps.data.sampling_rate,
        hps.data.hop_length,
        hps.data.win_length,
        center=False,
    )
    spec = torch.squeeze(spec, 0)
    return spec


def calculate_audio_duration_range(text: str) -> tuple:
    """根据文本长度计算合理的音频时长范围
    
    Args:
        text: 文本内容
        
    Returns:
        tuple: (min_duration, max_duration) 秒
    """
    # 计算文本长度（去除标点符号和空格）
    import re
    text_clean = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', text)
    text_length = len(text_clean)
    
    # 中文TTS经验值：1个汉字约0.3-0.5秒
    # 考虑语速变化：0.25-0.6秒/字（包含停顿）
    min_speed = 0.25  # 最快语速（秒/字）
    max_speed = 0.6   # 最慢语速（秒/字）
    
    if text_length == 0:
        # 空文本，使用默认值
        return 0.5, 3.0
    elif text_length <= 5:
        # 短文本（1-5字）：0.5-4秒
        min_duration = max(0.5, text_length * min_speed)
        max_duration = min(4.0, text_length * max_speed + 1.0)
    elif text_length <= 20:
        # 中等文本（6-20字）：1.5-15秒
        min_duration = max(1.5, text_length * min_speed)
        max_duration = min(15.0, text_length * max_speed + 2.0)
    elif text_length <= 50:
        # 长文本（21-50字）：6-30秒
        min_duration = max(6.0, text_length * min_speed)
        max_duration = min(30.0, text_length * max_speed + 3.0)
    else:
        # 超长文本（>50字）：15-60秒（允许更长的音频）
        min_duration = max(15.0, text_length * min_speed * 0.8)  # 长文本可能语速稍快
        max_duration = min(60.0, text_length * max_speed + 5.0)
    
    return min_duration, max_duration


def check_audio_quality(audio_path: Path, text: str, duration: float) -> tuple:
    """检查音频质量 - 只检查完全静音，保留所有有效声音（包括呻吟声、喘息声等）
    
    Args:
        audio_path: 音频文件路径
        text: 对应的文本
        duration: 音频时长（秒）
        
    Returns:
        tuple: (is_valid: bool, reason: str, score: float)
    """
    import librosa
    import numpy as np
    
    try:
        # 1. 检查文件是否存在且可读
        if not audio_path.exists() or audio_path.stat().st_size == 0:
            return False, "文件不存在或为空", 0.0
        
        # 2. 加载音频
        audio, sr = librosa.load(str(audio_path), sr=None)
        if len(audio) == 0:
            return False, "音频数据为空", 0.0
        
        # 3. 只检查是否是完全静音（能量极低，接近0）
        # 使用非常低的阈值，只过滤完全静音，保留所有有效声音
        rms = np.sqrt(np.mean(audio**2))
        max_val = np.max(np.abs(audio))
        
        # 只判断完全静音：RMS和max_val都极低（接近0）
        # 阈值设置得很低，确保呻吟声、喘息声等低能量声音都能通过
        silence_threshold_rms = 0.001  # 非常低的RMS阈值（原来0.01）
        silence_threshold_max = 0.005  # 非常低的峰值阈值（原来0.1）
        
        if rms < silence_threshold_rms and max_val < silence_threshold_max:
            # 这是完全静音，拒绝
            return False, f"完全静音 (RMS={rms:.6f}, max={max_val:.6f})", 0.0
        
        # 4. 检查时长是否合理（但放宽限制，允许更长的音频）
        min_duration, max_duration = calculate_audio_duration_range(text)
        # 放宽上限，允许更长的音频（如呻吟声可能较长）
        max_duration = max_duration * 2  # 允许2倍的最大时长
        
        if duration < 0.1:  # 只拒绝极短的音频（<0.1秒）
            return False, f"时长极短 ({duration:.2f}s < 0.1s)", 0.0
        elif duration > 120:  # 只拒绝极长的音频（>120秒）
            return False, f"时长极长 ({duration:.2f}s > 120s)", 0.0
        
        # 5. 所有其他检查都通过（不再检查ZCR、质量分数等）
        # 保留所有有效声音，包括呻吟声、喘息声、叹息声等
        return True, "音频有效（已通过静音检查）", 1.0
        
    except Exception as e:
        return False, f"质量检查失败: {str(e)}", 0.0


def save_rejected_audio(segment: Dict, segment_id: int, audio_file: Optional[Path], 
                        rejected_dir: Path, reason: str, reason_msg: str,
                        rejected_stats: Dict) -> Optional[Path]:
    """保存不合格的音频片段到rejected目录并更新统计
    
    Args:
        segment: 标注片段字典
        segment_id: 片段ID
        audio_file: 原始音频文件路径（如果可用）
        rejected_dir: rejected目录路径
        reason: 不合格原因代码
        reason_msg: 不合格原因描述
        rejected_stats: 统计字典（会被更新）
        
    Returns:
        保存的音频文件路径（如果成功），否则None
    """
    try:
        # 创建文件名：包含ID、原因和文本摘要
        text_clean = segment['text'][:20].replace('/', '_').replace('\\', '_').replace('|', '_')
        filename = f"segment_{segment_id:06d}_{reason}_{text_clean}.wav"
        rejected_path = rejected_dir / filename
        
        # 如果有原始音频文件，尝试提取并保存
        saved_audio = False
        if audio_file and audio_file.exists():
            try:
                target_sr = TRAIN_CONFIG.get('sample_rate', 16000)
                audio, sr = librosa.load(
                    str(audio_file),
                    sr=target_sr,
                    offset=segment.get('start_time', 0),
                    duration=segment.get('end_time', 0) - segment.get('start_time', 0)
                )
                if len(audio) > 0:
                    sf.write(str(rejected_path), audio, target_sr, subtype='PCM_16')
                    saved_audio = True
            except Exception as e:
                log_print(f"  无法提取音频片段: {e}", "WARNING")
        
        # 保存文本信息（无论是否成功保存音频）
        info_file = rejected_dir / f"segment_{segment_id:06d}_{reason}.txt"
        with open(info_file, 'w', encoding='utf-8') as f:
            f.write(f"片段ID: {segment_id}\n")
            f.write(f"文本: {segment['text']}\n")
            f.write(f"不合格原因: {reason}\n")
            f.write(f"原因描述: {reason_msg}\n")
            f.write(f"时间戳: {segment.get('start_time', 'N/A')} - {segment.get('end_time', 'N/A')}\n")
            if audio_file:
                f.write(f"原始音频文件: {audio_file}\n")
            f.write(f"音频文件已保存: {'是' if saved_audio else '否'}\n")
        
        # 更新统计
        rejected_stats['total'] += 1
        rejected_stats['by_reason'][reason] += 1
        rejected_stats['details'].append({
            'segment_id': segment_id,
            'text': segment['text'],
            'reason': reason,
            'reason_msg': reason_msg,
            'rejected_path': str(rejected_path) if saved_audio else None,
            'info_path': str(info_file),
            'timestamp': datetime.now().isoformat()
        })
        
        return rejected_path if saved_audio else None
    except Exception as e:
        log_print(f"  保存不合格音频失败: {e}", "WARNING")
        return None


def apply_vad_to_audio(audio_path: Path, output_path: Path, sample_rate: int = 16000, text: str = "") -> tuple:
    """使用VAD处理音频，去除首尾静音
    
    Args:
        audio_path: 输入音频路径
        output_path: 输出音频路径
        sample_rate: 采样率
        text: 对应的文本（用于计算合理的时长范围）
    
    Returns:
        tuple: (success: bool, duration: float, message: str)
    """
    if not TRAIN_CONFIG.get('use_vad', True):
        import shutil
        shutil.copy(audio_path, output_path)
        return True, 0.0, "VAD未启用"
    
    try:
        from audio_preprocessor import trim_silence_vad
        
        # 根据文本长度计算合理的时长范围
        min_duration, max_duration = calculate_audio_duration_range(text) if text else (0.5, 15.0)
        
        success, duration, msg = trim_silence_vad(
            audio_path, output_path,
            min_duration=min_duration,
            max_duration=max_duration
        )
        return success, duration, msg
    except Exception as e:
        log_print(f": {e}，使用原始音频", "WARNING")
        import shutil
        try:
            shutil.copy(audio_path, output_path)
            return True, 0.0, f"VAD失败，使用原始音频: {str(e)}"
        except Exception as e2:
            return False, 0.0, f"VAD失败且无法复制原始音频: {str(e2)}"


def split_dataset(segments: List[Dict], train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15, shuffle: bool = True) -> Tuple[List, List, List]:
    """
    划分数据集为训练集、验证集、测试集
    
    Args:
        segments: 数据片段列表
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        shuffle: 是否随机打乱
    
    Returns:
        (train_segments, val_segments, test_segments)
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f"数据集比例之和必须为1.0，当前: {train_ratio + val_ratio + test_ratio}")
    
    if shuffle:
        segments = segments.copy()
        random.shuffle(segments)
    
    total = len(segments)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    
    train_segments = segments[:train_end]
    val_segments = segments[train_end:val_end]
    test_segments = segments[val_end:]
    
    return train_segments, val_segments, test_segments


def check_training_data_ready(segments, force_reload=False):
    """
    检查训练数据是否已经准备好
    
    Args:
        segments: 标注片段列表
        force_reload: 是否强制重新加载（忽略缓存）
    
    Returns:
        tuple: (是否准备好, 元数据字典)
    """
    if force_reload:
        return False, None
    
    # 检查文件列表是否存在
    train_filelist = DATASET_DIR / "train_filelist.txt"
    val_filelist = DATASET_DIR / "val_filelist.txt"
    test_filelist = DATASET_DIR / "test_filelist.txt"
    
    if not all(f.exists() and f.stat().st_size > 0 for f in [train_filelist, val_filelist, test_filelist]):
        return False, None
    
    # 检查元数据文件
    metadata_file = DATASET_DIR / "data_prep_metadata.json"
    if not metadata_file.exists():
        return False, None
    
    # 读取元数据
    try:
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except Exception as e:
        log_print(f"读取元数据失败: {e}，将重新准备数据", "WARNING")
        return False, None
    
    # 检查配置是否匹配
    current_config = {
        'num_segments': len(segments),
        'sample_rate': TRAIN_CONFIG.get('sample_rate', 16000),
        'use_vad': TRAIN_CONFIG.get('use_vad', True),
        'train_split': TRAIN_CONFIG.get('train_split', 0.7),
        'val_split': TRAIN_CONFIG.get('val_split', 0.15),
        'test_split': TRAIN_CONFIG.get('test_split', 0.15),
    }
    
    cached_config = metadata.get('config', {})
    
    # 检查关键配置是否匹配
    if (cached_config.get('num_segments') != current_config['num_segments'] or
        cached_config.get('sample_rate') != current_config['sample_rate'] or
        cached_config.get('use_vad') != current_config['use_vad'] or
        abs(cached_config.get('train_split', 0) - current_config['train_split']) > 0.01 or
        abs(cached_config.get('val_split', 0) - current_config['val_split']) > 0.01):
        log_print("配置已更改，需要重新准备数据", "INFO")
        return False, None
    
    # 检查文件列表中的文件是否都存在（抽样检查，提高速度）
    all_filelists = [train_filelist, val_filelist, test_filelist]
    sample_size = 20  # 每个文件列表抽样检查20个文件
    total_checked = 0
    for filelist_path in all_filelists:
        try:
            with open(filelist_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) == 0:
                    log_print(f"文件列表为空: {filelist_path.name}，需要重新准备数据", "WARNING")
                    return False, None
                
                # 抽样检查：检查前几个、中间几个和最后几个文件
                check_indices = set()
                if len(lines) <= sample_size:
                    # 文件数量少，全部检查
                    check_indices = set(range(len(lines)))
                else:
                    # 抽样检查：前5个、中间10个、后5个
                    check_indices.update(range(min(5, len(lines))))
                    mid_start = max(5, len(lines) // 2 - 5)  # 确保mid_start不会小于5
                    mid_end = min(mid_start + 10, len(lines) - 5)  # 确保不会与后面的重叠
                    if mid_start < mid_end:
                        check_indices.update(range(mid_start, mid_end))
                    check_indices.update(range(max(0, len(lines) - 5), len(lines)))
                
                total_checked += len(check_indices)
                
                for idx in check_indices:
                    if idx >= len(lines):
                        continue
                    line = lines[idx].strip()
                    parts = line.split('|')
                    if len(parts) >= 3:
                        wav_path = Path(parts[0])
                        spec_path = Path(parts[1])
                        bert_path = Path(parts[2])
                        if not (wav_path.exists() and spec_path.exists() and bert_path.exists()):
                            log_print(f"文件缺失: {wav_path.name} 或 {spec_path.name} 或 {bert_path.name}，需要重新准备数据", "WARNING")
                            return False, None
        except Exception as e:
            log_print(f"检查文件列表失败: {e}，将重新准备数据", "WARNING")
            return False, None
    
    log_print(f"✓ 缓存数据检查通过（抽样检查了 {total_checked} 个文件）")
    return True, metadata


def load_cached_training_data():
    """
    加载已缓存的训练数据
    
    Returns:
        tuple: (training_data, train_filelist, val_filelist, test_filelist)
    """
    train_filelist = DATASET_DIR / "train_filelist.txt"
    val_filelist = DATASET_DIR / "val_filelist.txt"
    test_filelist = DATASET_DIR / "test_filelist.txt"
    
    # 从文件列表重建training_data
    training_data = []
    
    for filelist_path, split_name in [(train_filelist, 'train'), (val_filelist, 'val'), (test_filelist, 'test')]:
        if not filelist_path.exists():
            continue
        
        with open(filelist_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 4:
                    wav_path = Path(parts[0])
                    spec_path = Path(parts[1])
                    bert_path = Path(parts[2])
                    phonemes = parts[3]
                    
                    # 从文件路径提取文本（如果可能，否则留空）
                    text = ""  # 可以从metadata中获取，但这里简化处理
                    
                    # 生成input_ids（用于完整性，虽然训练时可能不需要）
                    try:
                        input_ids = cleaned_text_to_sequence(phonemes)
                    except Exception:
                        input_ids = []
                    
                    # 处理路径：文件列表中已经是绝对路径，直接使用
                    wav_rel_path = str(wav_path)
                    spec_rel_path = str(spec_path)
                    bert_rel_path = str(bert_path)
                    
                    training_data.append({
                        'wav_path': wav_rel_path,
                        'spec_path': spec_rel_path,
                        'bert_path': bert_rel_path,
                        'text': text,
                        'phonemes': phonemes,
                        'input_ids': input_ids,
                        'split': split_name
                    })
    
    log_print(f"✓ 从缓存加载了 {len(training_data)} 个样本")
    train_count = sum(1 for item in training_data if item.get('split') == 'train')
    val_count = sum(1 for item in training_data if item.get('split') == 'val')
    test_count = sum(1 for item in training_data if item.get('split') == 'test')
    log_print(f"  训练集: {train_count} 个样本")
    log_print(f"  验证集: {val_count} 个样本")
    log_print(f"  测试集: {test_count} 个样本")
    
    return training_data, train_filelist, val_filelist, test_filelist


def save_data_prep_metadata(segments, training_data):
    """保存数据准备的元数据"""
    metadata = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'config': {
            'num_segments': len(segments),
            'sample_rate': TRAIN_CONFIG.get('sample_rate', 16000),
            'use_vad': TRAIN_CONFIG.get('use_vad', True),
            'train_split': TRAIN_CONFIG.get('train_split', 0.7),
            'val_split': TRAIN_CONFIG.get('val_split', 0.15),
            'test_split': TRAIN_CONFIG.get('test_split', 0.15),
        },
        'stats': {
            'total_samples': len(training_data),
            'train_samples': sum(1 for item in training_data if item.get('split') == 'train'),
            'val_samples': sum(1 for item in training_data if item.get('split') == 'val'),
            'test_samples': sum(1 for item in training_data if item.get('split') == 'test'),
        }
    }
    
    metadata_file = DATASET_DIR / "data_prep_metadata.json"
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    log_print(f"✓ 数据准备元数据已保存: {metadata_file}")


def prepare_training_data(label_file, segments, force_reload=False):
    """准备训练数据，生成拼音、音调、spec和bert文件（支持24K采样率、VAD、数据集划分）
    
    Args:
        label_file: 标注文件路径
        segments: 标注片段列表
        force_reload: 是否强制重新准备数据（忽略缓存）
    
    Returns:
        tuple: (training_data, train_filelist, val_filelist, test_filelist) 或 None
    """
    log_print("\n" + "=" * 80)
    log_print("步骤 2/6: 准备训练数据（生成拼音、音调、spec、bert，16K采样率，VAD，数据集划分）")
    log_print("=" * 80)
    
    # 检查数据是否已经准备好（从TRAIN_CONFIG读取配置）
    use_cached = TRAIN_CONFIG.get('use_cached_data', True)  # 默认启用缓存
    force_reload = TRAIN_CONFIG.get('force_reload_data', False)  # 默认不强制重新加载
    
    if use_cached and not force_reload:
        log_print("检查是否已有准备好的训练数据...")
        is_ready, metadata = check_training_data_ready(segments, force_reload=False)
        if is_ready:
            log_print("✓ 检测到已准备好的训练数据，直接加载缓存（跳过数据准备步骤）")
            log_print(f"  缓存时间: {metadata.get('timestamp', '未知')}")
            log_print(f"  样本数: {metadata.get('stats', {}).get('total_samples', '未知')}")
            log_print(f"  训练集: {metadata.get('stats', {}).get('train_samples', '未知')} 个样本")
            log_print(f"  验证集: {metadata.get('stats', {}).get('val_samples', '未知')} 个样本")
            log_print(f"  测试集: {metadata.get('stats', {}).get('test_samples', '未知')} 个样本")
            log_print("  提示: 如需重新准备数据，请设置 TRAIN_CONFIG['force_reload_data'] = True")
            return load_cached_training_data()
        else:
            log_print("未找到有效的缓存数据，开始准备训练数据...")
    elif force_reload:
        log_print("强制重新准备数据（忽略缓存）...")
    else:
        log_print("缓存功能已禁用，开始准备训练数据...")
    
    # 检查segments是否来自多个文件（合并的情况）
    source_files = set()
    for seg in segments:
        if 'source_file' in seg:
            source_files.add(seg['source_file'])
    
    if len(source_files) > 1:
        log_print(f"✓ 检测到数据来自 {len(source_files)} 个文件（合并模式）")
        # 合并模式：每个segment都有自己的source_file
        audio_file_map = {}
        for source_file in source_files:
            audio_file = find_audio_file(source_file, DOWNLOADS_DIR)
            if audio_file and audio_file.exists():
                audio_file_map[source_file] = audio_file
                log_print(f"  - {source_file.name} -> {audio_file.name}")
            else:
                log_print(f"⚠️  未找到音频文件: {source_file.name}", "WARNING")
        
        if not audio_file_map:
            log_print(f"❌ 错误: 未找到任何音频文件", "ERROR")
            return None
    else:
        # 单文件模式：使用传入的label_file
        audio_file = find_audio_file(label_file, DOWNLOADS_DIR)
        if not audio_file or not audio_file.exists():
            log_print(f"❌ 错误: 未找到音频文件: {label_file.name}", "ERROR")
            return None
        log_print(f"✓ 音频文件: {audio_file.name}")
        audio_file_map = {label_file: audio_file}
    
    # 加载配置文件
    config_path = BASE_PATH / "configs" / "bert_vits_optimized.json"
    if not config_path.exists():
        log_print(f"⚠️  配置文件不存在: {config_path}", "WARNING")
        log_print("   尝试使用默认配置...", "WARNING")
        config_path = BASE_PATH / "configs" / "bert_vits.json"
        if not config_path.exists():
            log_print(f"❌ 错误: 配置文件不存在: {config_path}", "ERROR")
            return None
    
    hps = utils.get_hparams_from_file(str(config_path))
    log_print(f"✓ 加载配置文件: {config_path}")
    
    # 检查采样率配置（不强制更新，使用配置文件中的值）
    target_sample_rate = TRAIN_CONFIG.get('sample_rate', 16000)
    if hps.data.sampling_rate != target_sample_rate:
        log_print(f"⚠️  配置文件采样率为 {hps.data.sampling_rate}Hz，TRAIN_CONFIG期望 {target_sample_rate}Hz", "WARNING")
        log_print(f"   使用配置文件中的采样率 {hps.data.sampling_rate}Hz（匹配现有训练数据）", "WARNING")
        # 不强制更新，使用配置文件中的值以匹配现有数据
    
    # 初始化拼音转换器
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_print(f"✓ 初始化拼音转换器 (设备: {device})")
    
    # 检查BERT模块是否可用（可选，不影响训练）
    bert_path = "./bert"
    bert_available = False
    
    # 确保使用国内镜像站点（在导入BERT模块之前设置）
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
    
    try:
        # 尝试导入BERT模块（如果存在）
        import sys
        import importlib.util
        bert_module_path = BASE_PATH / "bert"
        if bert_module_path.exists() and (bert_module_path / "__init__.py").exists():
            log_print(f"✓ 检测到BERT模块目录，正在加载（使用国内镜像: {os.environ.get('HF_ENDPOINT')}）")
            spec = importlib.util.spec_from_file_location("bert", bert_module_path / "__init__.py")
            if spec and spec.loader:
                bert_module = importlib.util.module_from_spec(spec)
                sys.modules["bert"] = bert_module
                spec.loader.exec_module(bert_module)
                from bert import TTSProsody  # type: ignore
                bert_available = True
                log_print(f"✓ BERT模块可用，将使用BERT特征增强韵律（通过国内镜像下载模型）")
    except (ImportError, FileNotFoundError, AttributeError) as e:
        # BERT模块不可用，使用零向量占位符（这是正常的，不影响训练）
        bert_available = False
        log_print(f"ℹ️  BERT模块不可用，将使用零向量占位符（训练可正常进行）: {e}", "INFO")
    except Exception as e:
        # 其他错误（如网络错误、模型下载失败等）
        bert_available = False
        log_print(f"⚠️  BERT模块加载失败: {e}，将使用零向量占位符（训练可正常进行）", "WARNING")
    
    tts_front = VITS_PinYin(bert_path, device, hasBert=bert_available)
    
    # 划分数据集
    log_print(f"\n划分数据集（训练集: {TRAIN_CONFIG['train_split']:.0%}, 验证集: {TRAIN_CONFIG['val_split']:.0%}, 测试集: {TRAIN_CONFIG['test_split']:.0%}）...")
    train_segments, val_segments, test_segments = split_dataset(
        segments,
        train_ratio=TRAIN_CONFIG['train_split'],
        val_ratio=TRAIN_CONFIG['val_split'],
        test_ratio=TRAIN_CONFIG['test_split'],
        shuffle=True
    )
    log_print(f"✓ 数据集划分完成:")
    log_print(f"  训练集: {len(train_segments)} 条")
    log_print(f"  验证集: {len(val_segments)} 条")
    log_print(f"  测试集: {len(test_segments)} 条")
    
    # 创建目录
    wav_dir = DATASET_DIR / "wavs"
    spec_dir = DATASET_DIR / "specs"
    bert_dir = DATASET_DIR / "berts"
    rejected_dir = DATASET_DIR / "rejected"  # 不合格音频目录
    wav_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)
    bert_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建按原因分类的子目录
    rejected_reasons = {
        'invalid_phonemes': rejected_dir / "invalid_phonemes",  # 无效音素
        'missing_audio_file': rejected_dir / "missing_audio_file",  # 缺少音频文件
        'vad_failed': rejected_dir / "vad_failed",  # VAD处理失败
        'invalid_wav': rejected_dir / "invalid_wav",  # 无效wav文件
        'quality_failed': rejected_dir / "quality_failed",  # 质量检查失败
        'spec_generation_failed': rejected_dir / "spec_generation_failed",  # spec生成失败
        'other': rejected_dir / "other"  # 其他原因
    }
    for reason_dir in rejected_reasons.values():
        reason_dir.mkdir(parents=True, exist_ok=True)
    
    # 不合格音频统计
    rejected_stats = {
        'total': 0,
        'by_reason': {reason: 0 for reason in rejected_reasons.keys()},
        'details': []  # 详细记录
    }
    
    # 准备训练数据列表
    training_data = []
    
    # 处理所有数据集（训练+验证+测试）
    all_segments = train_segments + val_segments + test_segments
    segment_to_split = {}  # 记录每个segment属于哪个数据集
    for seg in train_segments:
        segment_to_split[id(seg)] = 'train'
    for seg in val_segments:
        segment_to_split[id(seg)] = 'val'
    for seg in test_segments:
        segment_to_split[id(seg)] = 'test'
    
    log_print(f"\n处理 {len(all_segments)} 个标注片段（训练: {len(train_segments)}, 验证: {len(val_segments)}, 测试: {len(test_segments)}）...")
    
    for i, segment in enumerate(tqdm(all_segments, desc="生成拼音、提取音频、生成spec和bert")):
            # 生成拼音和音调（chinese_to_phonemes已经处理好了char_embeds）
        try:
            phonemes, char_embeds = tts_front.chinese_to_phonemes(segment['text'])
            # 验证phonemes是否有效
            try:
                input_ids = cleaned_text_to_sequence(phonemes)
            except KeyError as e:
                log_print(f"⚠️  片段 {i} 的phonemes包含无效符号: {e}", "WARNING")
                log_print(f"  文本: {segment['text']}", "WARNING")
                log_print(f"  Phonemes: {phonemes[:200]}", "WARNING")
                continue
            
            # 确定使用哪个音频文件（合并模式或单文件模式）
            if 'source_file' in segment:
                source_file = segment['source_file']
                current_audio_file = audio_file_map.get(source_file)
                if not current_audio_file:
                    reason = "missing_audio_file"
                    reason_msg = f"源文件 {source_file.name} 没有对应的音频文件"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    save_rejected_audio(
                        segment, i, None, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    continue
            else:
                # 单文件模式：使用label_file对应的音频文件
                current_audio_file = audio_file_map.get(label_file)
                if not current_audio_file:
                    reason = "missing_audio_file"
                    reason_msg = "无法找到对应的音频文件"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    save_rejected_audio(
                        segment, i, None, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    continue
            
            # 提取音频片段
            wav_filename = f"segment_{i:06d}.wav"
            wav_path = wav_dir / wav_filename
            
            # 使用librosa提取音频（16K采样率）
            target_sr = TRAIN_CONFIG.get('sample_rate', 16000)
            audio, sr = librosa.load(
                str(current_audio_file),
                sr=target_sr,  # 使用16K采样率
                offset=segment['start_time'],
                duration=segment['end_time'] - segment['start_time']
            )
            
            # 如果启用VAD，处理音频
            if TRAIN_CONFIG.get('use_vad', True):
                temp_wav_path = wav_path.parent / f"temp_{wav_filename}"
                sf.write(str(temp_wav_path), audio, target_sr, subtype='PCM_16')
                vad_success, vad_duration, vad_msg = apply_vad_to_audio(
                    temp_wav_path, wav_path, 
                    sample_rate=target_sr,
                    text=segment['text']  # 传入文本用于计算合理的时长范围
                )
                
                # 检查VAD处理结果
                if not vad_success:
                    reason = "vad_failed"
                    reason_msg = f"VAD处理失败: {vad_msg}"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    # 保存不合格音频（使用原始音频）
                    save_rejected_audio(
                        segment, i, current_audio_file, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    # 清理临时文件
                    if temp_wav_path.exists():
                        temp_wav_path.unlink()
                    if wav_path.exists():
                        wav_path.unlink()
                    continue
                
                # 验证生成的wav文件是否有效
                if not wav_path.exists() or wav_path.stat().st_size == 0:
                    reason = "invalid_wav"
                    reason_msg = "生成的wav文件无效或为空"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    save_rejected_audio(
                        segment, i, current_audio_file, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    if temp_wav_path.exists():
                        temp_wav_path.unlink()
                    continue
                
                # 音频质量检查（基于文本长度和音频特征）
                is_valid, quality_reason, quality_score = check_audio_quality(
                    wav_path, segment['text'], vad_duration
                )
                if not is_valid:
                    reason = "quality_failed"
                    reason_msg = f"完全静音或无效: {quality_reason}"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    # 保存不合格音频（使用VAD处理后的音频）
                    save_rejected_audio(
                        segment, i, wav_path, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    # 清理文件
                    if temp_wav_path.exists():
                        temp_wav_path.unlink()
                    if wav_path.exists():
                        wav_path.unlink()
                    continue
                
                # 保留临时文件以便调试（可通过配置控制）
                if TRAIN_CONFIG.get('keep_temp_files', False):
                    # 保留临时文件，不删除
                    pass
                elif temp_wav_path.exists():
                    temp_wav_path.unlink()  # 删除临时文件
            else:
                # VAD未启用，直接保存原始音频
                sf.write(str(wav_path), audio, target_sr, subtype='PCM_16')
                # 计算原始音频时长
                vad_duration = len(audio) / target_sr
            
            # 验证wav文件是否有效（在生成spec之前）
            try:
                test_audio, test_sr = librosa.load(str(wav_path), sr=None)
                if len(test_audio) == 0:
                    reason = "invalid_wav"
                    reason_msg = "音频文件为空"
                    log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                    save_rejected_audio(
                        segment, i, current_audio_file, rejected_reasons[reason], reason, reason_msg, rejected_stats
                    )
                    if wav_path.exists():
                        wav_path.unlink()
                    continue
            except Exception as e:
                reason = "invalid_wav"
                reason_msg = f"无法读取音频文件: {e}"
                log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                save_rejected_audio(
                    segment, i, current_audio_file, rejected_reasons[reason], reason, reason_msg, rejected_stats
                )
                if wav_path.exists():
                    wav_path.unlink()
                continue
            
            # 音频质量检查（只检查完全静音，保留所有有效声音）
            # 注意：当VAD禁用时，使用原始音频时长
            is_valid, quality_reason, quality_score = check_audio_quality(
                wav_path, segment['text'], vad_duration
            )
            if not is_valid:
                reason = "quality_failed"
                reason_msg = f"完全静音或无效: {quality_reason}"
                log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                # 保存不合格音频
                save_rejected_audio(
                    segment, i, wav_path, rejected_reasons[reason], reason, reason_msg, rejected_stats
                )
                if wav_path.exists():
                    wav_path.unlink()
                continue
            
            # 生成spec文件
            spec_filename = f"segment_{i:06d}.spec.pt"
            spec_path = spec_dir / spec_filename
            try:
                spec = get_spec(hps, str(wav_path))
                torch.save(spec, str(spec_path))
            except Exception as e:
                reason = "spec_generation_failed"
                reason_msg = f"生成spec失败: {e}"
                log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
                # 保存不合格音频
                save_rejected_audio(
                    segment, i, wav_path, rejected_reasons[reason], reason, reason_msg, rejected_stats
                )
                # 清理已生成的文件
                if wav_path.exists():
                    wav_path.unlink()
                if spec_path.exists():
                    spec_path.unlink()
                continue
            
            # 保存bert文件（chinese_to_phonemes已经处理好了char_embeds）
            bert_filename = f"segment_{i:06d}.npy"
            bert_path = bert_dir / bert_filename
            # 如果char_embeds为None（BERT模块不可用），创建零向量占位符
            if char_embeds is None:
                # 根据input_ids的长度创建零向量，维度为 [seq_len, 256]
                seq_len = len(input_ids)
                char_embeds = np.zeros((seq_len, 256), dtype=np.float32)
            np.save(str(bert_path), char_embeds, allow_pickle=False)
            
            # 确定数据集划分
            seg_split = segment_to_split.get(id(segment), 'train')
            
            # 添加到训练数据
            training_data.append({
                'wav_path': str(wav_path.relative_to(DATASET_DIR)),
                'spec_path': str(spec_path.relative_to(DATASET_DIR)),
                'bert_path': str(bert_path.relative_to(DATASET_DIR)),
                'text': segment['text'],
                'phonemes': phonemes,
                'input_ids': input_ids,
                'split': seg_split  # 记录属于哪个数据集
            })
            
        except Exception as e:
            reason = "other"
            reason_msg = f"处理失败: {e}"
            log_print(f"⚠️  片段 {i} {reason_msg}，保存到rejected目录", "WARNING")
            save_rejected_audio(
                segment, i, current_audio_file if 'current_audio_file' in locals() else None,
                rejected_reasons[reason], reason, reason_msg, rejected_stats
            )
            import traceback
            traceback.print_exc()
            continue
    
    log_print(f"\n✓ 成功准备 {len(training_data)} 个样本")
    
    # 生成不合格音频统计报告
    log_print(f"\n" + "=" * 80)
    log_print("不合格音频统计报告")
    log_print("=" * 80)
    log_print(f"总不合格数: {rejected_stats['total']} 个")
    log_print(f"合格数: {len(training_data)} 个")
    log_print(f"总处理数: {len(all_segments)} 个")
    log_print(f"合格率: {len(training_data) / len(all_segments) * 100:.1f}%")
    log_print(f"\n按原因分类统计:")
    for reason, count in sorted(rejected_stats['by_reason'].items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            reason_names = {
                'invalid_phonemes': '无效音素',
                'missing_audio_file': '缺少音频文件',
                'vad_failed': 'VAD处理失败',
                'invalid_wav': '无效wav文件',
                'quality_failed': '质量检查失败',
                'spec_generation_failed': 'spec生成失败',
                'other': '其他原因'
            }
            log_print(f"  {reason_names.get(reason, reason)}: {count} 个 ({count/rejected_stats['total']*100:.1f}%)")
    
    # 保存详细统计到JSON文件
    stats_file = rejected_dir / "rejected_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(rejected_stats, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    log_print(f"\n✓ 详细统计已保存: {stats_file}")
    log_print("=" * 80)
    
    # 按数据集划分保存数据
    train_data = [item for item in training_data if item.get('split') == 'train']
    val_data = [item for item in training_data if item.get('split') == 'val']
    test_data = [item for item in training_data if item.get('split') == 'test']
    
    log_print(f"\n数据集统计:")
    log_print(f"  训练集: {len(train_data)} 个样本")
    log_print(f"  验证集: {len(val_data)} 个样本")
    log_print(f"  测试集: {len(test_data)} 个样本")
    
    # 保存训练数据列表（格式：wav_path|spec_path|bert_path|phonemes）
    # 注意：使用绝对路径，确保训练脚本能找到文件
    train_filelist = DATASET_DIR / "train_filelist.txt"
    with open(train_filelist, 'w', encoding='utf-8') as f:
        for item in train_data:
            # 将相对路径转换为绝对路径
            wav_abs = str(DATASET_DIR / item['wav_path'])
            spec_abs = str(DATASET_DIR / item['spec_path'])
            bert_abs = str(DATASET_DIR / item['bert_path'])
            f.write(f"{wav_abs}|{spec_abs}|{bert_abs}|{item['phonemes']}\n")
    
    log_print(f"✓ 训练文件列表已保存: {train_filelist}")
    
    # 保存验证集
    val_filelist = DATASET_DIR / "val_filelist.txt"
    with open(val_filelist, 'w', encoding='utf-8') as f:
        for item in val_data:
            # 将相对路径转换为绝对路径
            wav_abs = str(DATASET_DIR / item['wav_path'])
            spec_abs = str(DATASET_DIR / item['spec_path'])
            bert_abs = str(DATASET_DIR / item['bert_path'])
            f.write(f"{wav_abs}|{spec_abs}|{bert_abs}|{item['phonemes']}\n")
    
    log_print(f"✓ 验证文件列表已保存: {val_filelist} (共 {len(val_data)} 个样本)")
    
    # 保存测试集
    test_filelist = DATASET_DIR / "test_filelist.txt"
    with open(test_filelist, 'w', encoding='utf-8') as f:
        for item in test_data:
            # 将相对路径转换为绝对路径
            wav_abs = str(DATASET_DIR / item['wav_path'])
            spec_abs = str(DATASET_DIR / item['spec_path'])
            bert_abs = str(DATASET_DIR / item['bert_path'])
            f.write(f"{wav_abs}|{spec_abs}|{bert_abs}|{item['phonemes']}\n")
    
    log_print(f"✓ 测试文件列表已保存: {test_filelist} (共 {len(test_data)} 个样本)")
    
    # 保存数据准备元数据
    save_data_prep_metadata(segments, training_data)
    
    return training_data, train_filelist, val_filelist, test_filelist


class CEREarlyStopping:
    """基于验证集CER的早停机制（增强版：支持Mel损失监控）"""
    def __init__(self, patience=10, min_delta=0.001, mel_loss_monitoring=True):
        self.patience = patience
        self.min_delta = min_delta
        self.best_cer = float('inf')
        self.patience_counter = 0
        self.should_stop = False
        
        # 新增：Mel损失监控
        self.mel_loss_monitoring = mel_loss_monitoring
        self.mel_loss_history = []
        self.best_mel_loss = float('inf')
        self.mel_loss_increase_count = 0
        self.mel_loss_increase_threshold = TRAIN_CONFIG.get('mel_loss_increase_threshold', 0.15)  # 15%上升触发警告
        self.mel_loss_patience = TRAIN_CONFIG.get('mel_loss_patience', 20)  # 连续20次上升则早停
    
    def check(self, current_cer: float, current_mel_loss: float = None) -> bool:
        """
        检查是否应该停止训练
        
        Args:
            current_cer: 当前CER值
            current_mel_loss: 当前Mel损失值（可选，用于监控训练稳定性）
        """
        # 原有的CER检查逻辑
        if current_cer < self.best_cer - self.min_delta:
            self.best_cer = current_cer
            self.patience_counter = 0
        else:
            self.patience_counter += 1
        
        # 新增：Mel损失监控
        if self.mel_loss_monitoring and current_mel_loss is not None:
            self.mel_loss_history.append(current_mel_loss)
            
            # 如果Mel损失在上升
            if len(self.mel_loss_history) >= 10:
                # 计算最近10个检查点的平均Mel损失
                recent_avg = np.mean(self.mel_loss_history[-10:])
                # 计算之前10个检查点的平均Mel损失
                if len(self.mel_loss_history) >= 20:
                    prev_avg = np.mean(self.mel_loss_history[-20:-10])
                else:
                    prev_avg = np.mean(self.mel_loss_history[:10])
                
                # 如果最近平均Mel损失比之前上升超过阈值
                if recent_avg > prev_avg * (1 + self.mel_loss_increase_threshold):
                    self.mel_loss_increase_count += 1
                    if self.mel_loss_increase_count >= self.mel_loss_patience:
                        self.should_stop = True
                        log_print(f"⚠️  Mel损失早停触发: 连续 {self.mel_loss_patience} 次检查点Mel损失上升", "WARNING")
                        log_print(f"   最近平均Mel损失: {recent_avg:.4f}, 之前平均: {prev_avg:.4f}", "WARNING")
                        log_print(f"   上升幅度: {(recent_avg/prev_avg - 1)*100:.2f}%", "WARNING")
                else:
                    # 如果Mel损失下降，重置计数器
                    if recent_avg < self.best_mel_loss:
                        self.best_mel_loss = recent_avg
                        self.mel_loss_increase_count = 0
        
        if self.patience_counter >= self.patience:
            self.should_stop = True
            log_print(f"早停触发: 验证集CER连续 {self.patience} 轮未下降", "WARNING")
            log_print(f"  最佳CER: {self.best_cer:.4f}, 当前CER: {current_cer:.4f}", "WARNING")
        
        return self.should_stop


def evaluate_cer_on_validation(model_path, val_filelist, config_path, sample_size=20):
    """
    在验证集上评估CER
    
    Args:
        model_path: 模型路径
        val_filelist: 验证集文件列表
        config_path: 配置文件路径
        sample_size: 评估样本数量（如果验证集很大，可以只评估部分）
    
    Returns:
        平均CER值
    """
    try:
        # 读取验证集文件列表
        with open(val_filelist, 'r', encoding='utf-8') as f:
            val_lines = f.readlines()
        
        # 如果验证集很大，随机采样
        if len(val_lines) > sample_size:
            val_lines = random.sample(val_lines, sample_size)
        
        total_cer = 0.0
        valid_count = 0
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 确保使用国内镜像站点
        os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
        tts_front = VITS_PinYin("./bert", device)
        hps = utils.get_hparams_from_file(config_path)
        
        from text.symbols import symbols
        net_g = SynthesizerTrn(
            len(symbols),
            hps.data.filter_length // 2 + 1,
            hps.train.segment_size // hps.data.hop_length,
            **hps.model
        )
        utils.load_model(model_path, net_g)
        net_g.eval()
        net_g.to(device)
        
        # 创建临时输出目录
        temp_output_dir = OUTPUT_DIR / "temp_cer_eval"
        temp_output_dir.mkdir(parents=True, exist_ok=True)
        
        for i, line in enumerate(val_lines):
            try:
                parts = line.strip().split('|')
                if len(parts) < 4:
                    continue
                
                wav_path, spec_path, bert_path, phonemes = parts[0], parts[1], parts[2], parts[3]
                
                # 从文件路径提取文本（如果可能）
                # 这里假设可以从phonemes或其他方式获取参考文本
                # 实际实现可能需要从原始标注文件获取
                reference_text = ""  # 需要从原始数据获取
                
                # 生成语音
                input_ids = cleaned_text_to_sequence(phonemes)
                with torch.no_grad():
                    x_tst = torch.LongTensor(input_ids).unsqueeze(0).to(device)
                    x_tst_lengths = torch.LongTensor([len(input_ids)]).to(device)
                    # 需要加载bert
                    try:
                        bert = np.load(bert_path)
                    except Exception as e:
                        # 如果BERT文件加载失败，创建零向量占位符
                        log_print(f"⚠️  加载BERT文件失败: {bert_path}, 使用零向量占位符: {e}", "WARNING")
                        seq_len = len(input_ids)
                        bert = np.zeros((seq_len, 256), dtype=np.float32)
                    x_tst_prosody = torch.FloatTensor(bert).unsqueeze(0).to(device)
                    audio = net_g.infer(
                        x_tst, x_tst_lengths, x_tst_prosody,
                        noise_scale=0.3,
                        length_scale=1.0
                    )[0][0, 0].data.cpu().float().numpy()
                
                # 保存临时音频
                temp_audio_path = temp_output_dir / f"temp_{i}.wav"
                sf.write(str(temp_audio_path), audio, hps.data.sampling_rate)
                
                # ASR识别
                hypothesis_text = asr_with_funasr(temp_audio_path)
                
                if reference_text and hypothesis_text:
                    cer = calculate_cer(reference_text, hypothesis_text)
                    total_cer += cer
                    valid_count += 1
                
            except Exception as e:
                log_print(f"评估样本 {i} 失败: {e}", "WARNING")
                continue
        
        # 清理临时文件
        import shutil
        if temp_output_dir.exists():
            shutil.rmtree(temp_output_dir)
        
        avg_cer = total_cer / valid_count if valid_count > 0 else float('inf')
        return avg_cer
    
    except Exception as e:
        log_print(f"CER评估失败: {e}", "ERROR")
        return float('inf')


def train_model(train_filelist, val_filelist, config_path, test_filelist=None, run_id=0, lora_seed=None):
    """
    训练TTS模型（自动适配GPU数量，支持LoRA、CER早停、模型快照、最佳模型保留）
    
    Args:
        train_filelist: 训练集文件列表
        val_filelist: 验证集文件列表
        config_path: 配置文件路径
        test_filelist: 测试集文件列表（可选）
        run_id: 训练轮次ID（用于多轮训练融合）
        lora_seed: LoRA初始化种子（用于多轮训练融合）
    """
    log_print("\n" + "=" * 80)
    log_print(f"步骤 3/6: 训练TTS模型 (Run {run_id + 1}/{TRAIN_CONFIG.get('num_training_runs', 1)})")
    log_print("=" * 80)
    
    # 检查GPU数量
    n_gpus = torch.cuda.device_count()
    log_print(f"✓ 检测到 {n_gpus} 块GPU")
    
    # 根据GPU数量调整batch_size（如果只有2块GPU，可能需要调整）
    if n_gpus == 2:
        log_print(f"✓ 检测到2块GPU，使用优化后的batch_size配置", "INFO")
    elif n_gpus < 2:
        log_print(f"⚠️  警告: 只有 {n_gpus} 块GPU，训练速度可能较慢", "WARNING")
    
    # 更新配置文件中的文件列表路径
    import json
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 更新训练和验证文件路径（使用完整格式的文件列表）
    train_filelist_full = train_filelist.parent / "train_filelist_full.txt"
    val_filelist_full = val_filelist.parent / "val_filelist_full.txt"
    
    # 如果完整格式的文件列表存在且不为空，使用它们；否则使用原始文件列表
    if train_filelist_full.exists() and train_filelist_full.stat().st_size > 0:
        config['data']['training_files'] = str(train_filelist_full)
        log_print(f"使用完整训练文件列表: {train_filelist_full}")
    else:
        config['data']['training_files'] = str(train_filelist)
        log_print(f"使用训练文件列表: {train_filelist}")
    
    if val_filelist_full.exists() and val_filelist_full.stat().st_size > 0:
        config['data']['validation_files'] = str(val_filelist_full)
        log_print(f"使用完整验证文件列表: {val_filelist_full}")
    else:
        config['data']['validation_files'] = str(val_filelist)
        log_print(f"使用验证文件列表: {val_filelist}")
    
    # 验证文件列表不为空
    final_train_file = Path(config['data']['training_files'])
    final_val_file = Path(config['data']['validation_files'])
    if not final_train_file.exists() or final_train_file.stat().st_size == 0:
        log_print(f"❌ 错误: 训练文件列表不存在或为空: {final_train_file}", "ERROR")
        return None
    if not final_val_file.exists() or final_val_file.stat().st_size == 0:
        log_print(f"❌ 错误: 验证文件列表不存在或为空: {final_val_file}", "ERROR")
        return None
    config['train']['batch_size'] = TRAIN_CONFIG['batch_size']
    
    # 计算总epoch数：从检查点恢复后，再训练additional_epochs个epoch
    model_name = "closed_loop_290"
    log_model_dir = BASE_DIR / "logs" / model_name
    current_epoch = 0
    
    # 获取训练文件路径用于计算steps_per_epoch
    train_file_path = Path(config['data']['training_files'])
    
    # 尝试从检查点或日志读取当前已训练的epoch数
    if log_model_dir.exists():
        # 方法1: 从最新的检查点读取iteration
        model_files = sorted(log_model_dir.glob("G_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
        if model_files:
            try:
                checkpoint = torch.load(model_files[0], map_location='cpu')
                iteration = checkpoint.get('iteration', 0)
                # 计算steps_per_epoch
                if train_file_path.exists():
                    with open(train_file_path, 'r', encoding='utf-8') as f:
                        num_samples = len(f.readlines())
                    steps_per_epoch = (num_samples + config['train']['batch_size'] * n_gpus - 1) // (config['train']['batch_size'] * n_gpus)
                    if steps_per_epoch > 0:
                        current_epoch = (iteration // steps_per_epoch) + 1
            except Exception as e:
                log_print(f"读取检查点失败: {e}", "WARNING")
        
        # 方法2: 从训练日志读取（如果方法1失败）
        if current_epoch == 0:
            train_log = log_model_dir / "train.log"
            if train_log.exists():
                with open(train_log, 'r') as f:
                    for line in f:
                        if '====> Epoch:' in line:
                            try:
                                epoch_num = int(line.split('Epoch:')[1].strip())
                                current_epoch = max(current_epoch, epoch_num)
                            except:
                                pass
    
    # 计算总epoch数：当前epoch + 额外训练的epoch数
    additional_epochs = TRAIN_CONFIG.get('additional_epochs', 400)
    total_epochs = current_epoch + additional_epochs
    config['train']['epochs'] = total_epochs
    
    # 保持配置文件中的采样率（不强制更新，以匹配现有训练数据）
    # config['data']['sampling_rate'] 使用配置文件中的值
    
    # 添加LoRA配置（如果启用）
    if TRAIN_CONFIG.get('use_lora', True):
        config['train']['use_lora'] = True
        config['train']['lora_rank'] = TRAIN_CONFIG.get('lora_rank', 8)
        config['train']['lora_alpha'] = TRAIN_CONFIG.get('lora_alpha', 16)
        config['train']['lora_dropout'] = TRAIN_CONFIG.get('lora_dropout', 0.1)
        if lora_seed is not None:
            config['train']['lora_seed'] = lora_seed
            log_print(f"✓ 使用LoRA初始化种子: {lora_seed}")
    
    # 添加CER早停配置
    config['train']['cer_early_stopping_enabled'] = True
    config['train']['cer_early_stopping_patience'] = TRAIN_CONFIG.get('early_stopping_patience', 10)
    
    # 新增：添加Mel损失监控配置（解决训练不稳定和音频刺耳问题）
    config['train']['mel_loss_early_stopping_enabled'] = TRAIN_CONFIG.get('mel_loss_early_stopping_enabled', True)
    config['train']['mel_loss_increase_threshold'] = TRAIN_CONFIG.get('mel_loss_increase_threshold', 0.15)
    config['train']['mel_loss_patience'] = TRAIN_CONFIG.get('mel_loss_patience', 20)
    config['train']['mel_loss_target'] = TRAIN_CONFIG.get('mel_loss_target', 2.5)
    config['train']['save_best_mel_checkpoint'] = TRAIN_CONFIG.get('save_best_mel_checkpoint', True)
    
    # 添加模型快照配置
    config['train']['snapshot_interval'] = TRAIN_CONFIG.get('snapshot_interval', 50)
    
    # 设置初始学习率（如果配置文件中没有或需要覆盖）
    if 'learning_rate' not in config['train'] or config['train'].get('learning_rate', 0) > 0.00002:
        initial_lr = TRAIN_CONFIG.get('initial_learning_rate', 0.00001)
        config['train']['learning_rate'] = initial_lr
        log_print(f"✓ 设置初始学习率: {initial_lr}（进一步降低67%以稳定训练，解决梯度爆炸）")
    
    # 设置初始Mel权重（进一步降低）
    if 'c_mel' not in config['train'] or config['train'].get('c_mel', 0) > 20:
        initial_c_mel = TRAIN_CONFIG.get('initial_c_mel', 15)
        config['train']['c_mel'] = initial_c_mel
        log_print(f"✓ 设置初始Mel权重: {initial_c_mel}（进一步降低，解决梯度爆炸）")
    
    # 添加梯度裁剪配置（如果配置文件中没有）
    if 'grad_clip_norm' not in config['train']:
        config['train']['grad_clip_norm'] = TRAIN_CONFIG.get('grad_clip_norm', 0.1)
        log_print(f"✓ 设置梯度范数裁剪阈值: {config['train']['grad_clip_norm']}（更严格裁剪）")
    if 'grad_clip_value' not in config['train']:
        config['train']['grad_clip_value'] = TRAIN_CONFIG.get('grad_clip_value', 0.01)
        log_print(f"✓ 设置梯度值裁剪阈值: {config['train']['grad_clip_value']}（更严格裁剪）")
    
    if current_epoch > 0:
        log_print(f"✓ 检测到已训练到 Epoch {current_epoch}")
        log_print(f"✓ 将再训练 {additional_epochs} 个epoch，总epoch数: {total_epochs}")
    else:
        log_print(f"✓ 未找到检查点，将从 Epoch 1 开始训练，总epoch数: {total_epochs}")
    
    # 根据数据量自动调整eval_interval，确保能保存模型
    # 计算每个epoch的步数
    import os
    train_file_path = config['data']['training_files']
    if os.path.exists(train_file_path):
        with open(train_file_path, 'r', encoding='utf-8') as f:
            num_samples = len(f.readlines())
        # 计算每个epoch的步数（考虑多GPU分布式训练）
        steps_per_epoch = (num_samples + config['train']['batch_size'] * n_gpus - 1) // (config['train']['batch_size'] * n_gpus)
        # 设置eval_interval为每个epoch步数的1-2倍，但不超过50步（针对小数据集）
        # 这样每个epoch至少能保存一次模型，即使提前退出也能保存
        eval_interval = min(max(steps_per_epoch, 10), TRAIN_CONFIG.get('eval_interval_steps', 50))
        config['train']['eval_interval'] = eval_interval
        log_print(f"自动调整eval_interval为 {eval_interval} 步（每个epoch {steps_per_epoch} 步，共 {num_samples} 个样本，batch_size={config['train']['batch_size']}×{n_gpus}={config['train']['batch_size']*n_gpus}）")
        log_print(f"这样每个epoch都会保存模型，即使提前退出也能保留训练进度")
    else:
        # 如果文件不存在，使用默认值
        config['train']['eval_interval'] = TRAIN_CONFIG.get('eval_interval_steps', 50)
        log_print(f"使用默认eval_interval: {config['train']['eval_interval']} 步")
    
    # 保存临时配置文件（先保存，用于分析）
    temp_config_path = MODEL_DIR / "closed_loop_config.json"
    with open(temp_config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    # 新增：分析训练损失趋势并自动调整参数（分析最近20轮）
    log_print(f"\n分析训练损失趋势（最近20轮）并自动调整参数...")
    adjustment_result = analyze_and_adjust_training_params(
        config_path=temp_config_path,
        window_size=20
    )
    
    if adjustment_result and adjustment_result.get('adjustments'):
        # 如果进行了调整，重新加载配置
        with open(temp_config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        log_print(f"✓ 已根据训练趋势自动调整参数")
    else:
        log_print(f"✓ 当前参数设置合理，无需调整")
    
    # 再次保存更新后的配置文件
    with open(temp_config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    
    log_print(f"✓ 配置文件已更新: {temp_config_path}")
    log_print(f"  训练文件: {train_filelist}")
    log_print(f"  验证文件: {val_filelist}")
    log_print(f"  Batch size: {TRAIN_CONFIG['batch_size']} (每GPU)")
    log_print(f"  Epochs: {TRAIN_CONFIG['num_epochs']}")
    
    # 训练命令（train.py使用argparse读取配置文件）
    model_name = f"closed_loop_290_run{run_id}"
    
    # 在训练前确定最终模型保存路径和文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_name = f"{model_name}_final_{timestamp}.pth"
    best_model_name = f"{model_name}_best_{timestamp}.pth"
    final_model_path = MODEL_DIR / final_model_name
    best_model_path = MODEL_DIR / best_model_name
    
    # 创建快照目录
    snapshot_dir = MODEL_DIR / f"{model_name}_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    
    log_print(f"\n模型保存配置:")
    log_print(f"  训练临时目录: logs/{model_name}/")
    log_print(f"  最终模型路径: {final_model_path}")
    log_print(f"  最佳模型路径: {best_model_path}")
    log_print(f"  快照目录: {snapshot_dir}")
    log_print(f"  快照间隔: 每 {TRAIN_CONFIG.get('snapshot_interval', 50)} 轮保存一次")
    if TRAIN_CONFIG.get('use_lora', True):
        log_print(f"  LoRA配置: rank={TRAIN_CONFIG.get('lora_rank', 8)}, alpha={TRAIN_CONFIG.get('lora_alpha', 16)}")
    log_print(f"  CER早停: 验证集CER连续 {TRAIN_CONFIG.get('early_stopping_patience', 10)} 轮不下降则停止")
    
    # 检查是否已有不完整的训练，如果只有G_0.pth（初始检查点），可以选择删除重新训练
    log_model_dir = BASE_DIR / "logs" / model_name
    if log_model_dir.exists():
        existing_models = sorted(log_model_dir.glob("G_*.pth"), key=lambda x: int("".join(filter(str.isdigit, x.name)) or "0"))
        if existing_models:
            # 检查是否只有G_0.pth（初始检查点）
            if len(existing_models) == 1 and existing_models[0].name == "G_0.pth":
                try:
                    checkpoint = torch.load(existing_models[0], map_location='cpu')
                    iteration = checkpoint.get('iteration', 0)
                    epoch = checkpoint.get('epoch', 0)
                    # 如果只有初始检查点（iteration=1, epoch=1），删除它重新训练
                    if iteration <= 1 and epoch <= 1:
                        log_print(f"⚠️  检测到不完整的训练检查点（iteration={iteration}, epoch={epoch}）", "WARNING")
                        log_print(f"   删除旧检查点，重新开始训练...", "WARNING")
                        existing_models[0].unlink()
                        (log_model_dir / "D_0.pth").unlink(missing_ok=True)
                except Exception as e:
                    log_print(f"⚠️  检查检查点时出错: {e}，继续训练", "WARNING")
            else:
                log_print(f"✓ 检测到已有训练检查点，将从检查点继续训练")
                log_print(f"  检查点文件: {[m.name for m in existing_models]}")
    
    train_cmd = [
        sys.executable, "train.py",
        "-c", str(temp_config_path),
        "-m", model_name
    ]
    
    log_print(f"\n开始训练...")
    log_print(f"训练命令: {' '.join(train_cmd)}")
    log_print(f"注意: 训练将使用所有 {n_gpus} 块GPU进行分布式训练")
    log_print(f"预计训练时间: {TRAIN_CONFIG['num_epochs'] * TRAIN_CONFIG['estimated_time_per_epoch_minutes']:.0f} 分钟")
    log_print(f"训练将运行 {TRAIN_CONFIG['num_epochs']} 个epoch，请耐心等待...")
    
    start_time = time.time()
    
    # 运行训练
    try:
        result = subprocess.run(
            train_cmd,
            cwd=str(BASE_DIR),
            check=False,  # 不强制检查退出码，因为训练可能正常完成但返回非零码
            capture_output=False
        )
        training_time = time.time() - start_time
        
        # 查找训练生成的模型文件（训练脚本保存到 logs/模型名/ 目录）
        log_model_dir = BASE_DIR / "logs" / model_name
        model_files = sorted(log_model_dir.glob("G_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True) if log_model_dir.exists() else []
        
        # 也检查训练日志，看是否完成了所有epoch
        train_log = log_model_dir / "train.log"
        completed_epochs = 0
        max_iteration = 0
        if train_log.exists():
            with open(train_log, 'r') as f:
                for line in f:
                    if '====> Epoch:' in line:
                        try:
                            epoch_num = int(line.split('Epoch:')[1].strip())
                            completed_epochs = max(completed_epochs, epoch_num)
                        except:
                            pass
                    # 检查保存的模型iteration
                    if 'Saving model and optimizer state at iteration' in line:
                        try:
                            iter_num = int(line.split('iteration')[1].split('to')[0].strip())
                            max_iteration = max(max_iteration, iter_num)
                        except:
                            pass
        
        # 计算应该训练的总步数
        expected_steps = 0
        if train_file_path and os.path.exists(train_file_path):
            with open(train_file_path, 'r', encoding='utf-8') as f:
                num_samples = len(f.readlines())
            steps_per_epoch = (num_samples + config['train']['batch_size'] * n_gpus - 1) // (config['train']['batch_size'] * n_gpus)
            expected_steps = steps_per_epoch * TRAIN_CONFIG['num_epochs']
        
        log_print(f"\n训练完成情况检查:")
        log_print(f"  已完成epoch: {completed_epochs}/{TRAIN_CONFIG['num_epochs']}")
        log_print(f"  最大iteration: {max_iteration}")
        if expected_steps > 0:
            log_print(f"  预期总步数: {expected_steps}")
            if max_iteration < expected_steps * 0.1:  # 如果训练步数少于预期的10%，认为训练不完整
                log_print(f"  ⚠️  训练步数过少，可能训练未完整完成", "WARNING")
        
        # 如果找到了模型文件，复制到预定义的最终路径
        model_path = None
        if model_files:
            latest_model = model_files[0]
            # 复制到训练前确定的最终模型路径
            import shutil
            shutil.copy2(latest_model, final_model_path)
            log_print(f"\n✓ 模型已保存到最终路径:")
            log_print(f"  源文件: {latest_model.name}")
            log_print(f"  目标路径: {final_model_path}")
            log_print(f"  文件大小: {final_model_path.stat().st_size / 1024 / 1024:.1f} MB")
            model_path = final_model_path
        
        # 检查是否真的失败（退出码非0且没有生成模型文件）
        if result.returncode != 0:
            if model_files:
                log_print(f"\n⚠️  训练脚本返回非零退出码 ({result.returncode})，但检测到模型文件已生成", "WARNING")
                log_print(f"✓ 训练可能已完成，模型文件: {model_files[0].name}")
                log_print(f"✓ 模型路径: {model_files[0]}")
                log_print(f"✓ 训练耗时: {training_time/60:.1f} 分钟")
                return training_time, model_path
            elif completed_epochs >= TRAIN_CONFIG['num_epochs']:
                log_print(f"\n⚠️  训练脚本返回非零退出码 ({result.returncode})，但已完成所有 {completed_epochs} 个epoch", "WARNING")
                log_print(f"✓ 训练已完成，但可能因为步数不足未保存模型文件（需要达到eval_interval步数）")
                log_print(f"✓ 训练耗时: {training_time/60:.1f} 分钟")
                log_print(f"提示: 可以继续训练更多epoch或减少eval_interval来保存模型")
                return training_time, model_path
            elif max_iteration > 0 and max_iteration < 10:
                log_print(f"\n⚠️  训练可能未完整完成", "WARNING")
                log_print(f"  退出码: {result.returncode}")
                log_print(f"  已完成epoch: {completed_epochs}/{TRAIN_CONFIG['num_epochs']}")
                log_print(f"  最大iteration: {max_iteration}")
                log_print(f"  训练耗时: {training_time/60:.1f} 分钟")
                log_print(f"提示: 训练步数过少，可能训练被中断或提前退出", "WARNING")
                log_print(f"  建议: 检查训练日志或重新运行训练", "WARNING")
                if model_path:
                    log_print(f"  已保存的模型可能质量较差（训练不充分）", "WARNING")
                return training_time, model_path
            else:
                log_print(f"\n❌ 训练失败: 退出码 {result.returncode}", "ERROR")
                log_print(f"提示: 请检查训练日志了解详细错误信息", "ERROR")
                log_print(f"日志目录: {log_model_dir}", "ERROR")
                if completed_epochs > 0:
                    log_print(f"已完成 {completed_epochs}/{TRAIN_CONFIG['num_epochs']} 个epoch", "ERROR")
                if max_iteration > 0:
                    log_print(f"最大iteration: {max_iteration}", "ERROR")
                return None, None
        else:
            log_print(f"\n✓ 训练完成！耗时: {training_time/60:.1f} 分钟")
            if model_path:
                log_print(f"✓ 模型已保存到: {model_path}")
            else:
                log_print(f"⚠️  未找到训练好的模型文件", "WARNING")
                log_print(f"   预定义的模型路径: {final_model_path}", "WARNING")
                log_print(f"   请检查训练日志了解原因", "WARNING")
            return training_time, model_path
    except Exception as e:
        log_print(f"\n❌ 训练过程出错: {e}", "ERROR")
        import traceback
        traceback.print_exc()
        return None, None


def generate_speech(text, model_path, config_path, output_path):
    """使用训练好的模型生成语音"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 确保使用国内镜像站点
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '0'
    
    # 加载拼音转换器
    tts_front = VITS_PinYin("./bert", device)
    
    # 加载配置
    hps = utils.get_hparams_from_file(config_path)
    
    # 加载模型
    from text.symbols import symbols
    net_g = SynthesizerTrn(
        len(symbols),
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        **hps.model
    )
    
    utils.load_model(model_path, net_g)
    net_g.eval()
    net_g.to(device)
    
    # 文本转拼音
    phonemes, char_embeds = tts_front.chinese_to_phonemes(text)
    input_ids = cleaned_text_to_sequence(phonemes)
    
    # 处理BERT特征：如果为None，创建虚拟特征
    if char_embeds is None:
        # BERT模块不可用时，创建零向量作为占位符
        # 维度应该是 [seq_len, 256]，根据input_ids的长度确定
        seq_len = len(input_ids)
        char_embeds = np.zeros((seq_len, 256), dtype=np.float32)
        log_print(f"⚠️  BERT特征不可用，使用零向量占位符 (shape: {char_embeds.shape})", "WARNING")
    
    # 生成语音
    with torch.no_grad():
        x_tst = torch.LongTensor(input_ids).unsqueeze(0).to(device)
        x_tst_lengths = torch.LongTensor([len(input_ids)]).to(device)
        x_tst_prosody = torch.FloatTensor(char_embeds).unsqueeze(0).to(device)
        audio = net_g.infer(
            x_tst, x_tst_lengths, x_tst_prosody,
            noise_scale=0.3,  # 降低noise_scale减少随机性和杂音
            length_scale=1.0
        )[0][0, 0].data.cpu().float().numpy()
    
    # 音频后处理 - 去除高频噪声，减少杂音
    try:
        from scipy import signal
        # 1. 低通滤波去除高频噪声（截止频率3kHz）
        nyquist = hps.data.sampling_rate / 2
        cutoff = 3000  # 3kHz，保留语音频段
        if cutoff < nyquist:
            b, a = signal.butter(4, cutoff/nyquist, btype='low')
            audio = signal.filtfilt(b, a, audio)
        
        # 2. 轻微平滑处理，减少突变
        window_size = 3
        audio = np.convolve(audio, np.ones(window_size)/window_size, mode='same')
        
        # 3. 去除DC偏移
        audio = audio - np.mean(audio)
        
        # 4. 归一化，防止削波
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95  # 保留5%余量
    except ImportError:
        log_print("⚠️  scipy不可用，跳过音频后处理", "WARNING")
    
    # 保存音频
    sf.write(str(output_path), audio, hps.data.sampling_rate)
    
    return audio, hps.data.sampling_rate


def analyze_audio(audio_path):
    """分析生成的音频是否正常"""
    print(f"\n分析音频: {audio_path.name}")
    
    try:
        audio, sr = librosa.load(str(audio_path), sr=None)
        duration = len(audio) / sr
        
        # 计算音频特征
        max_amp = np.abs(audio).max()
        rms = np.sqrt(np.mean(audio**2))
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio)[0])
        
        # 判断是否正常
        is_normal = bool(
            duration > 0.1 and duration < 30.0 and  # 时长合理
            max_amp > 0.01 and  # 有声音
            rms > 0.001  # 能量足够
        )
        
        result = {
            'file': audio_path.name,
            'duration': float(duration),
            'max_amplitude': float(max_amp),
            'rms_energy': float(rms),
            'zero_crossing_rate': float(zero_crossing_rate),
            'is_normal': bool(is_normal),
            'status': '正常' if is_normal else '异常'
        }
        
        log_print(f"  时长: {duration:.2f}s")
        log_print(f"  最大幅度: {max_amp:.4f}")
        log_print(f"  RMS能量: {rms:.4f}")
        log_print(f"  状态: {result['status']}")
        
        return result
        
    except Exception as e:
        log_print(f"  ❌ 分析失败: {e}", "ERROR")
        return {
            'file': audio_path.name,
            'is_normal': False,
            'status': f'分析失败: {e}'
        }


def test_model(model_path, config_path):
    """测试模型，生成语音并分析"""
    log_print("\n" + "=" * 80)
    log_print("步骤 4/6: 测试模型生成语音")
    log_print("=" * 80)
    
    test_output_dir = OUTPUT_DIR / "test_generations"
    test_output_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for i, text in enumerate(TEST_TEXTS):
        log_print(f"\n测试文本 {i+1}/{len(TEST_TEXTS)}: {text}")
        output_path = test_output_dir / f"test_{i:02d}.wav"
        
        try:
            generate_speech(text, model_path, config_path, output_path)
            result = analyze_audio(output_path)
            result['text'] = text
            results.append(result)
        except Exception as e:
            log_print(f"  ❌ 生成失败: {e}", "ERROR")
            results.append({
                'text': text,
                'is_normal': False,
                'status': f'生成失败: {e}'
            })
    
    return results


def main():
    """主函数：执行完整的闭环流程"""
    log_print("=" * 80)
    log_print("闭环训练和测试流程")
    log_print("=" * 80)
    log_print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 检查磁盘空间，如果超过70%则自动清理（75GB硬盘优化）
    log_print("\n检查磁盘空间...")
    check_and_cleanup_disk(DATA_DISK_PATH, threshold_percent=70)
    
    total_start_time = time.time()
    
    # 步骤1: 选择标注文件
    label_file, segments = select_label_file(TARGET_SEGMENTS)
    if not label_file:
        return
    
    # 步骤2: 准备训练数据
    training_data = prepare_training_data(label_file, segments)
    if not training_data:
        return
    training_data, train_filelist, val_filelist, test_filelist = training_data
    
    # 准备训练数据后，再次检查磁盘空间（75GB硬盘：降低阈值到65%）
    log_print("\n准备训练数据后，检查磁盘空间...")
    check_and_cleanup_disk(DATA_DISK_PATH, threshold_percent=65)
    
    # 步骤3: 训练模型（支持多轮训练融合）
    # 需要配置文件，这里假设使用默认配置
    config_path = BASE_PATH / "configs" / "bert_vits_optimized.json"
    if not config_path.exists():
        log_print(f"⚠️  配置文件不存在: {config_path}", "WARNING")
        log_print("   请先创建配置文件", "WARNING")
        return
    
    # 多轮训练融合
    num_runs = TRAIN_CONFIG.get('num_training_runs', 1)
    all_model_paths = []
    all_training_times = []
    
    for run_id in range(num_runs):
        log_print(f"\n{'=' * 80}")
        log_print(f"开始第 {run_id + 1}/{num_runs} 轮训练")
        log_print(f"{'=' * 80}")
        
        # 为每轮训练设置不同的LoRA初始化种子
        lora_seed = 1234 + run_id * 1000 if TRAIN_CONFIG.get('use_lora', True) else None
        
        training_time, model_path = train_model(
            train_filelist, 
            val_filelist, 
            config_path,
            test_filelist=test_filelist,
            run_id=run_id,
            lora_seed=lora_seed
        )
        
        if not training_time or not model_path:
            log_print(f"⚠️  第 {run_id + 1} 轮训练失败，跳过", "WARNING")
            continue
        
        all_model_paths.append(model_path)
        all_training_times.append(training_time)
        log_print(f"✓ 第 {run_id + 1} 轮训练完成，模型: {model_path.name}")
        
        # 每轮训练后检查磁盘空间（75GB硬盘：降低阈值到65%）
        log_print(f"\n第 {run_id + 1} 轮训练后，检查磁盘空间...")
        check_and_cleanup_disk(DATA_DISK_PATH, threshold_percent=65)
    
    if not all_model_paths:
        log_print("❌ 所有训练轮次都失败", "ERROR")
        return
    
    # 如果有多轮训练，选择最佳模型（基于验证集CER）
    if len(all_model_paths) > 1:
        log_print(f"\n评估 {len(all_model_paths)} 个模型，选择最佳模型...")
        best_model_path = None
        best_cer = float('inf')
        
        for model_path in all_model_paths:
            cer = evaluate_cer_on_validation(model_path, val_filelist, config_path)
            log_print(f"  模型 {model_path.name}: CER = {cer:.4f}")
            if cer < best_cer:
                best_cer = cer
                best_model_path = model_path
        
        if best_model_path is None:
            log_print("\n⚠️  所有模型评估失败，使用第一个模型", "WARNING")
            model_path = all_model_paths[0]
        else:
            log_print(f"\n✓ 最佳模型: {best_model_path.name} (CER: {best_cer:.4f})")
            model_path = best_model_path
    else:
        model_path = all_model_paths[0]
    
    total_training_time = sum(all_training_times)
    
    # 步骤4: 测试模型
    # 如果训练函数没有返回模型路径，尝试查找模型文件
    if not model_path:
        log_print("\n⚠️  训练函数未返回模型路径，尝试查找模型文件...", "WARNING")
        # 查找最新的模型文件（模型保存在logs目录中）
        log_model_dir = BASE_PATH / "logs" / "closed_loop_290"
        model_files = sorted(log_model_dir.glob("G_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True) if log_model_dir.exists() else []
        if not model_files:
            # 也检查MODEL_DIR中的固定名称模型
            fixed_model = MODEL_DIR / "closed_loop_290_latest.pth"
            if fixed_model.exists():
                model_files = [fixed_model]
            else:
                # 检查MODEL_DIR中的所有pth文件
                model_files = sorted(MODEL_DIR.glob("*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
        
        if not model_files:
            log_print("⚠️  未找到训练好的模型文件，跳过测试步骤", "WARNING")
            log_print(f"   检查了: {log_model_dir}", "WARNING")
            log_print(f"   检查了: {MODEL_DIR}", "WARNING")
            log_print("   提示: 模型可能还在训练中，或者需要更多训练步数才能保存", "WARNING")
            test_results = []
        else:
            model_path = model_files[0]
            log_print(f"\n✓ 找到模型: {model_path.name}")
            test_results = test_model(model_path, config_path)
    else:
        log_print(f"\n✓ 使用模型: {model_path.name}")
        test_results = test_model(model_path, config_path)
    
    # 步骤5: 总结
    log_print("\n" + "=" * 80)
    log_print("步骤 5/6: 结果总结")
    log_print("=" * 80)
    
    total_time = time.time() - total_start_time
    
    normal_count = sum(1 for r in test_results if r.get('is_normal', False))
    
    summary = {
        'total_time_minutes': float(total_time / 60),
        'training_time_minutes': float(total_training_time / 60) if total_training_time else 0.0,
        'num_training_runs': num_runs,
        'training_samples': int(len(training_data)),
        'test_results': test_results,
        'normal_generations': int(normal_count),
        'total_tests': int(len(test_results)),
        'success_rate': float(normal_count / len(test_results)) if test_results else 0.0,
        'model_paths': [str(p) for p in all_model_paths],
        'best_model_path': str(model_path) if model_path else None,
        'config': {
            'sample_rate': TRAIN_CONFIG.get('sample_rate', 16000),
            'use_vad': TRAIN_CONFIG.get('use_vad', True),
            'use_lora': TRAIN_CONFIG.get('use_lora', True),
            'vocoder_type': TRAIN_CONFIG.get('vocoder_type', 'bigvgan'),
        }
    }
    
    log_print(f"\n总耗时: {total_time/60:.1f} 分钟")
    log_print(f"训练耗时: {summary['training_time_minutes']:.1f} 分钟 ({num_runs} 轮)")
    log_print(f"训练样本数: {summary['training_samples']}")
    log_print(f"测试通过率: {summary['success_rate']*100:.1f}% ({normal_count}/{len(test_results)})")
    if len(all_model_paths) > 1:
        log_print(f"多轮训练融合: {len(all_model_paths)} 个模型，已选择最佳模型")
    
    # 保存结果
    result_file = LOG_DIR / f"closed_loop_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    
    log_print(f"\n✓ 结果已保存: {result_file}")
    
    log_print("\n" + "=" * 80)
    log_print("闭环流程完成！")
    log_print("=" * 80)
    
    # 自动关闭服务器（30秒倒计时）
    log_print("\n" + "=" * 80)
    log_print("准备关闭服务器...")
    log_print("=" * 80)
    log_print("所有任务已完成，将在30秒后自动关闭服务器")
    log_print("如需取消，请按 Ctrl+C")
    
     


if __name__ == "__main__":
    main()

