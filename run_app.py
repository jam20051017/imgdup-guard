"""打包入口：双击 exe 时从这里启动。

只在 PyInstaller 场景下使用；开发时直接 `python app.py`。
"""
from app import _serve

if __name__ == "__main__":
    _serve()
