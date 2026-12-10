"""更新检查（已禁用）

本项目为自维护魔改版，不再检查上游版本，
本模块不导入 requests，也不发起任何网络请求。
"""


def check_for_updates_async(callback=None, timeout=10):
    """已禁用：不发任何网络请求。"""

    return None


def check_for_updates_sync(timeout=10):
    """已禁用：不发任何网络请求。"""

    return None
