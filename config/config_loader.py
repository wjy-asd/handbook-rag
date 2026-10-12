# config/config_loader.py
import os
import yaml
from typing import Dict, Any

# 全局缓存，单例保存配置
_GLOBAL_CONFIG: Dict[str, Any] = {}

def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    加载yaml配置文件，全局只加载一次
    :param config_path: 配置文件路径，默认读取当前目录下 config.yaml
    :return: 配置字典
    """
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG:
        return _GLOBAL_CONFIG

    # 默认配置文件路径：当前文件所在目录下 config.yaml
    if config_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    _GLOBAL_CONFIG = cfg
    return cfg

def get_config() -> Dict[str, Any]:
    """直接获取全局加载后的配置（必须先调用load_config）"""
    if not _GLOBAL_CONFIG:
        raise RuntimeError("请先执行 load_config() 加载配置文件！")
    return _GLOBAL_CONFIG

# 模块导入时自动加载配置（可选，方便后续直接get_config）
load_config()
