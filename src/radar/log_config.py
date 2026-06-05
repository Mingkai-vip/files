"""
RADAR 日志配置模块。

提供统一的日志初始化接口。在入口脚本顶部调用 setup_logging() 即可
为整个项目配置一致的日志格式和级别。

日志策略：
  - 核心模块（src/radar/）使用 logging 记录运行状态、警告和错误。
  - 入口脚本（scripts/）使用 print() 输出用户可见的步骤进度。
  - 所有诊断细节（异常堆栈、API 调试、重试信息）通过 logging 输出。

用法：
    from log_config import setup_logging
    setup_logging()                       # 默认 INFO 级别
    setup_logging(level=logging.DEBUG)    # 调试模式
"""

import logging
import sys


def setup_logging(level: int = logging.INFO, log_file: str = None) -> None:
    """配置 RADAR 项目的全局日志。

    参数:
        level: 日志级别（默认 INFO）。DEBUG 会输出所有 API 调用细节。
        log_file: 可选的日志文件路径。若指定，日志同时写入文件和终端。
    """
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 清除已有的 handler（防止重复调用时叠加）
    root_logger.handlers.clear()

    # 日志格式：[级别] 模块名 - 消息
    formatter = logging.Formatter(
        "[%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 终端输出（stderr），INFO 及以上
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 文件输出（可选），DEBUG 及以上
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
