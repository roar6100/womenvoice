import os
import glob
import sys
import argparse
import logging
import json
import subprocess
import numpy as np
from scipy.io.wavfile import read
import torch

# 尝试导入 soundfile（比 scipy.io.wavfile.read 快2-3倍）
try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

MATPLOTLIB_FLAG = False

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logger = logging


def load_class(full_class_name):
    cls = None
    if full_class_name in globals():
        cls = globals()[full_class_name]
    else:
        if "." in full_class_name:
            import importlib
            module_name, cls_name = full_class_name.rsplit('.', 1)
            mod = importlib.import_module(module_name)
            cls = (getattr(mod, cls_name))
    return cls


def load_teacher(checkpoint_path, model):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location='cpu')
    saved_state_dict = checkpoint_dict['model']
    if hasattr(model, 'module'):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('enc_q') or k.startswith('flow'):
            new_state_dict[k] = saved_state_dict[k]
        else:
            new_state_dict[k] = v
    if hasattr(model, 'module'):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
    return model


def load_checkpoint(checkpoint_path, model, optimizer=None):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")
    iteration = checkpoint_dict["iteration"]
    learning_rate = checkpoint_dict["learning_rate"]
    
    # 尝试加载优化器状态，如果失败则跳过（模型结构可能已改变）
    if optimizer is not None:
        try:
            optimizer.load_state_dict(checkpoint_dict["optimizer"])
            logger.info("Optimizer state loaded successfully")
        except (ValueError, KeyError) as e:
            logger.warning(
                f"Failed to load optimizer state (model structure may have changed): {e}"
            )
            logger.warning("Optimizer will be reinitialized with current model parameters")
            # 优化器状态不匹配，继续使用新初始化的优化器
    
    saved_state_dict = checkpoint_dict["model"]
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        try:
            new_state_dict[k] = saved_state_dict[k]
        except:
            logger.info("%s is not in the checkpoint" % k)
            new_state_dict[k] = v
    if hasattr(model, "module"):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
    logger.info(
        "Loaded checkpoint '{}' (iteration {})".format(checkpoint_path, iteration)
    )
    return model, optimizer, learning_rate, iteration


def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path, max_retries=3):
    """
    保存检查点，使用原子写入避免文件损坏
    
    先保存到临时文件，成功后再重命名为目标文件。
    如果保存过程中发生错误，临时文件会被删除，不会留下损坏的文件。
    
    Args:
        model: 要保存的模型
        optimizer: 优化器
        learning_rate: 学习率
        iteration: 迭代次数
        checkpoint_path: 检查点保存路径
        max_retries: 最大重试次数（默认3次）
    """
    import os
    import tempfile
    import shutil
    import time
    import stat
    
    logger.info(
        "Saving model and optimizer state at iteration {} to {}".format(
            iteration, checkpoint_path
        )
    )
    
    # 确保目录存在
    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir and not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info(f"Created checkpoint directory: {checkpoint_dir}")
    
    # 检查目录写权限
    if not os.access(checkpoint_dir, os.W_OK):
        raise PermissionError(f"No write permission for directory: {checkpoint_dir}")
    
    # 检查磁盘空间（针对75GB硬盘优化：降低阈值到1GB，如果不足则清理旧检查点）
    try:
        statvfs = os.statvfs(checkpoint_dir)
        free_space_gb = (statvfs.f_bavail * statvfs.f_frsize) / (1024 ** 3)
        total_space_gb = (statvfs.f_blocks * statvfs.f_frsize) / (1024 ** 3)
        usage_percent = ((total_space_gb - free_space_gb) / total_space_gb) * 100 if total_space_gb > 0 else 0
        
        # 75GB硬盘优化：如果使用率超过75%或可用空间少于1GB，先清理旧检查点
        if usage_percent > 75 or free_space_gb < 1.0:
            logger.warning(
                f"磁盘空间紧张: 使用率 {usage_percent:.1f}%, 可用空间 {free_space_gb:.2f} GB. "
                f"尝试清理旧检查点..."
            )
            # 尝试清理旧检查点（只保留最新的3个，更激进）
            try:
                import glob
                import re
                g_files = glob.glob(os.path.join(checkpoint_dir, "G_*.pth"))
                g_files = [f for f in g_files if "_interrupt" not in f]
                
                if len(g_files) > 3:
                    def extract_step(filename):
                        match = re.search(r'G_(\d+)\.pth$', filename)
                        return int(match.group(1)) if match else 0
                    
                    g_files.sort(key=extract_step)
                    files_to_delete = g_files[:-3]  # 只保留最新的3个
                    
                    freed_size = 0
                    for g_file in files_to_delete:
                        if os.path.exists(g_file):
                            try:
                                freed_size += os.path.getsize(g_file)
                                os.remove(g_file)
                                d_file = g_file.replace("G_", "D_")
                                if os.path.exists(d_file):
                                    freed_size += os.path.getsize(d_file)
                                    os.remove(d_file)
                            except Exception as e:
                                logger.warning(f"清理检查点失败 {g_file}: {e}")
                    
                    if freed_size > 0:
                        logger.info(f"✓ 已清理旧检查点，释放空间: {freed_size / 1024 / 1024:.2f} MB")
                        # 重新检查磁盘空间
                        statvfs = os.statvfs(checkpoint_dir)
                        free_space_gb = (statvfs.f_bavail * statvfs.f_frsize) / (1024 ** 3)
            except Exception as e:
                logger.warning(f"清理旧检查点时出错: {e}")
        
        # 最终检查：至少需要500MB可用空间
        if free_space_gb < 0.5:
            raise RuntimeError(
                f"Insufficient disk space: only {free_space_gb:.2f} GB available. "
                f"Need at least 0.5 GB for checkpoint saving."
            )
        logger.info(f"Available disk space: {free_space_gb:.2f} GB (usage: {usage_percent:.1f}%)")
    except (OSError, AttributeError) as e:
        logger.warning(f"Could not check disk space: {e}")
    
    # 创建临时文件路径（在同一目录下，确保原子性）
    checkpoint_name = os.path.basename(checkpoint_path)
    temp_path = os.path.join(checkpoint_dir, f".{checkpoint_name}.tmp")
    
    # 准备要保存的数据
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    
    checkpoint_data = {
        "model": state_dict,
        "iteration": iteration,
        "optimizer": optimizer.state_dict(),
        "learning_rate": learning_rate,
    }
    
    # 重试机制
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            # 清理之前的临时文件（如果存在）
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            
            # 先保存到临时文件，使用更安全的保存方式
            # 使用 protocol=4 以确保兼容性，并禁用新zipfile序列化以避免某些I/O问题
            try:
                # 尝试使用标准方式保存
                torch.save(checkpoint_data, temp_path, _use_new_zipfile_serialization=False)
            except Exception as e1:
                # 如果失败，尝试使用pickle协议4
                logger.warning(f"Standard save failed, trying alternative method: {e1}")
                try:
                    import pickle
                    with open(temp_path, 'wb') as f:
                        pickle.dump(checkpoint_data, f, protocol=4)
                except Exception as e2:
                    # 如果还是失败，尝试直接使用torch.save但不指定参数
                    logger.warning(f"Pickle save failed, trying basic torch.save: {e2}")
                    torch.save(checkpoint_data, temp_path)
            
            # 强制同步到磁盘
            try:
                if os.path.exists(temp_path):
                    with open(temp_path, 'rb+') as f:
                        f.flush()
                        os.fsync(f.fileno())
            except Exception as e:
                logger.warning(f"Could not sync file to disk: {e}")
            
            # 验证临时文件是否有效
            try:
                test_checkpoint = torch.load(temp_path, map_location="cpu")
                if "iteration" not in test_checkpoint or "model" not in test_checkpoint:
                    raise ValueError("Checkpoint validation failed: missing required keys")
                logger.info(f"Checkpoint validation passed (attempt {attempt}/{max_retries})")
            except Exception as e:
                logger.error(f"Checkpoint validation failed (attempt {attempt}/{max_retries}): {e}")
                if os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass
                if attempt < max_retries:
                    time.sleep(1)  # 等待1秒后重试
                    continue
                raise
            
            # 原子性重命名：临时文件 -> 目标文件
            # 如果目标文件已存在，先备份（可选）
            if os.path.exists(checkpoint_path):
                backup_path = checkpoint_path + ".bak"
                try:
                    if os.path.exists(backup_path):
                        os.remove(backup_path)
                    shutil.move(checkpoint_path, backup_path)
                except Exception as e:
                    logger.warning(f"Failed to backup old checkpoint: {e}")
            
            # 重命名临时文件为目标文件（原子操作）
            shutil.move(temp_path, checkpoint_path)
            
            # 再次同步到磁盘
            try:
                with open(checkpoint_path, 'rb+') as f:
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                pass
            
            # 删除备份文件（如果存在）
            backup_path = checkpoint_path + ".bak"
            if os.path.exists(backup_path):
                try:
                    os.remove(backup_path)
                except Exception:
                    pass
            
            # 检查文件大小
            if os.path.exists(checkpoint_path):
                file_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
                logger.info(f"Successfully saved checkpoint to {checkpoint_path} (size: {file_size_mb:.2f} MB)")
            else:
                raise RuntimeError("Checkpoint file was not created after save")
            
            return  # 成功保存，退出函数
            
        except Exception as e:
            last_error = e
            logger.error(
                f"Failed to save checkpoint (attempt {attempt}/{max_retries}): {e}"
            )
            # 清理临时文件
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
            
            if attempt < max_retries:
                wait_time = min(2 ** attempt, 10)  # 指数退避，最多等待10秒
                logger.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                logger.error(f"All {max_retries} attempts failed. Last error: {e}")
                import traceback
                logger.error(traceback.format_exc())
    
    # 所有重试都失败了
    raise RuntimeError(
        f"Failed to save checkpoint after {max_retries} attempts. Last error: {last_error}"
    ) from last_error


def load_model(checkpoint_path, model):
    assert os.path.isfile(checkpoint_path)
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")
    saved_state_dict = checkpoint_dict["model"]
    if hasattr(model, "module"):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        try:
            new_state_dict[k] = saved_state_dict[k]
        except:
            logger.info("%s is not in the checkpoint" % k)
            new_state_dict[k] = v
    if hasattr(model, "module"):
        model.module.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(new_state_dict)
    return model


def save_model(model, checkpoint_path):
    if hasattr(model, 'module'):
        state_dict = model.module.state_dict()
    else:
        state_dict = model.state_dict()
    torch.save({'model': state_dict}, checkpoint_path)


def summarize(
    writer,
    global_step,
    scalars={},
    histograms={},
    images={},
    audios={},
    audio_sampling_rate=22050,
):
    for k, v in scalars.items():
        writer.add_scalar(k, v, global_step)
    for k, v in histograms.items():
        writer.add_histogram(k, v, global_step)
    for k, v in images.items():
        writer.add_image(k, v, global_step, dataformats="HWC")
    for k, v in audios.items():
        writer.add_audio(k, v, global_step, audio_sampling_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth", skip_corrupted=True):
    """
    获取最新的检查点路径
    
    Args:
        dir_path: 检查点目录
        regex: 文件名模式
        skip_corrupted: 是否跳过损坏的文件，尝试更早的检查点
    """
    f_list = glob.glob(os.path.join(dir_path, regex))
    if not f_list:
        raise FileNotFoundError(f"No checkpoint found matching {regex} in {dir_path}")
    
    # 按数字排序（从小到大）
    f_list.sort(key=lambda f: int("".join(filter(str.isdigit, f)) or "0"))
    
    # 从最新的开始尝试，跳过损坏的文件
    if skip_corrupted:
        for checkpoint_path in reversed(f_list):
            try:
                # 尝试加载检查点验证是否损坏
                checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")
                # 验证必要的键是否存在
                if "iteration" in checkpoint_dict and "model" in checkpoint_dict:
                    print(f"找到有效检查点: {checkpoint_path}")
                    return checkpoint_path
            except Exception as e:
                logger.warning(f"检查点 {checkpoint_path} 损坏，跳过: {e}")
                continue
        
        # 所有检查点都损坏
        raise FileNotFoundError(f"所有检查点文件都损坏，无法找到有效的 {regex}")
    else:
        # 不跳过损坏文件，直接返回最新的
        x = f_list[-1]
        print(x)
        return x


def plot_spectrogram_to_numpy(spectrogram):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(10, 2))
    im = ax.imshow(spectrogram, aspect="auto", origin="lower", interpolation="none")
    plt.colorbar(im, ax=ax)
    plt.xlabel("Frames")
    plt.ylabel("Channels")
    plt.tight_layout()

    fig.canvas.draw()
    # 兼容不同版本matplotlib - 使用更可靠的方法
    try:
        # matplotlib 3.5+ 使用 buffer_rgba()
        buf = fig.canvas.buffer_rgba()
        data = np.asarray(buf)
        width, height = fig.canvas.get_width_height()
        data = data.reshape((height, width, 4))[:, :, :3]  # 取RGB，去掉Alpha
    except (AttributeError, ValueError):
        try:
            # matplotlib 3.5+ 使用 tobytes() 方法
            data = np.frombuffer(fig.canvas.tobytes(), dtype=np.uint8)
            width, height = fig.canvas.get_width_height()
            data = data.reshape((height, width, 4))[:, :, :3]  # 取RGB，去掉Alpha
        except (AttributeError, ValueError):
            # 如果buffer_rgba和tobytes都不可用，使用io.BytesIO保存为PNG再读取（最可靠的方法）
            try:
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                buf.seek(0)
                from PIL import Image
                img = Image.open(buf)
                data = np.array(img)[:, :, :3]  # 取RGB
            except Exception as e:
                # 如果所有方法都失败，返回空数组
                logger.warning(f"无法提取matplotlib图像数据: {e}")
                data = np.zeros((100, 100, 3), dtype=np.uint8)
    plt.close()
    return data


def plot_alignment_to_numpy(alignment, info=None):
    global MATPLOTLIB_FLAG
    if not MATPLOTLIB_FLAG:
        import matplotlib

        matplotlib.use("Agg")
        MATPLOTLIB_FLAG = True
        mpl_logger = logging.getLogger("matplotlib")
        mpl_logger.setLevel(logging.WARNING)
    import matplotlib.pylab as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(
        alignment.transpose(), aspect="auto", origin="lower", interpolation="none"
    )
    fig.colorbar(im, ax=ax)
    xlabel = "Decoder timestep"
    if info is not None:
        xlabel += "\n\n" + info
    plt.xlabel(xlabel)
    plt.ylabel("Encoder timestep")
    plt.tight_layout()

    fig.canvas.draw()
    # 兼容不同版本matplotlib - 使用更可靠的方法
    try:
        # matplotlib 3.5+ 使用 buffer_rgba()
        buf = fig.canvas.buffer_rgba()
        data = np.asarray(buf)
        width, height = fig.canvas.get_width_height()
        data = data.reshape((height, width, 4))[:, :, :3]  # 取RGB，去掉Alpha
    except (AttributeError, ValueError):
        try:
            # matplotlib 3.5+ 使用 tobytes() 方法
            data = np.frombuffer(fig.canvas.tobytes(), dtype=np.uint8)
            width, height = fig.canvas.get_width_height()
            data = data.reshape((height, width, 4))[:, :, :3]  # 取RGB，去掉Alpha
        except (AttributeError, ValueError):
            # 如果buffer_rgba和tobytes都不可用，使用io.BytesIO保存为PNG再读取（最可靠的方法）
            try:
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
                buf.seek(0)
                from PIL import Image
                img = Image.open(buf)
                data = np.array(img)[:, :, :3]  # 取RGB
            except Exception as e:
                # 如果所有方法都失败，返回空数组
                logger.warning(f"无法提取matplotlib图像数据: {e}")
                data = np.zeros((100, 100, 3), dtype=np.uint8)
    plt.close()
    return data


def load_wav_to_torch(full_path):
    """
    快速加载WAV文件（优化版）
    优先使用 soundfile（比 scipy.io.wavfile.read 快2-3倍）
    如果 soundfile 不可用，回退到 scipy
    """
    if SOUNDFILE_AVAILABLE:
        # 使用 soundfile（更快，推荐）
        data, sampling_rate = sf.read(full_path, dtype='float32')
        return torch.FloatTensor(data), sampling_rate
    else:
        # 回退到 scipy（兼容性）
        sampling_rate, data = read(full_path)
        return torch.FloatTensor(data.astype(np.float32)), sampling_rate


def load_filepaths_and_text(filename, split="|"):
    with open(filename, encoding="utf-8") as f:
        filepaths_and_text = []
        for line in f:
            path_text = line.strip().split(split)
            filepaths_and_text.append(path_text)
    return filepaths_and_text


def get_hparams(init=True):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="./configs/bert_vits.json",
        help="JSON file for configuration",
    )
    parser.add_argument("-m", "--model", type=str, required=True, help="Model name")

    args = parser.parse_args()
    model_dir = os.path.join("./logs", args.model)

    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    config_path = args.config
    config_save_path = os.path.join(model_dir, "config.json")
    if init:
        with open(config_path, "r") as f:
            data = f.read()
        with open(config_save_path, "w") as f:
            f.write(data)
    else:
        with open(config_save_path, "r") as f:
            data = f.read()
    config = json.loads(data)

    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams


def get_hparams_from_dir(model_dir):
    config_save_path = os.path.join(model_dir, "config.json")
    with open(config_save_path, "r") as f:
        data = f.read()
    config = json.loads(data)

    hparams = HParams(**config)
    hparams.model_dir = model_dir
    return hparams


def get_hparams_from_file(config_path):
    with open(config_path, "r") as f:
        data = f.read()
    config = json.loads(data)

    hparams = HParams(**config)
    return hparams


def check_git_hash(model_dir):
    source_dir = os.path.dirname(os.path.realpath(__file__))
    if not os.path.exists(os.path.join(source_dir, ".git")):
        logger.warn(
            "{} is not a git repository, therefore hash value comparison will be ignored.".format(
                source_dir
            )
        )
        return

    cur_hash = subprocess.getoutput("git rev-parse HEAD")

    path = os.path.join(model_dir, "githash")
    if os.path.exists(path):
        saved_hash = open(path).read()
        if saved_hash != cur_hash:
            logger.warn(
                "git hash values are different. {}(saved) != {}(current)".format(
                    saved_hash[:8], cur_hash[:8]
                )
            )
    else:
        open(path, "w").write(cur_hash)


def get_logger(model_dir, filename="train.log"):
    global logger
    logger = logging.getLogger(os.path.basename(model_dir))
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    h = logging.FileHandler(os.path.join(model_dir, filename))
    h.setLevel(logging.DEBUG)
    h.setFormatter(formatter)
    logger.addHandler(h)
    return logger


class HParams:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if type(v) == dict:
                v = HParams(**v)
            self[k] = v

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        return setattr(self, key, value)

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()
