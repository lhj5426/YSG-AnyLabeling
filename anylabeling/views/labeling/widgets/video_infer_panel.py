# -*- coding: utf-8 -*-
"""视频工作台 —— 实时推理 / 硬字幕提取（右侧两块面板 + 后台跑）

一块设置管两件事：
    勾了 OCR   = 硬字幕提取（按字幕段存图 + SRT/ASS + 时间轴字幕块）
    没勾 OCR   = 实时推理（只检测、画框，存图 + 同名 JSON）

两种跑法，共用同一套单帧处理逻辑（ZhenChuli），所以结果完全一致：
    跟随播放   主线程取到帧就丢进推理线程；线程只处理"最新一帧"，
               跑不过来自然丢帧，画面不卡
    全片扫描   扫描线程自己开 cap 全速读帧，逐帧处理，不播放

界面位置（都在 video_work_dialog.py 的视频工作台里）：
    上块  设置                    -> ShezhiMianban
    下块  OCR 时间轴 + 字幕列表    -> ZimuMianban
    底部  大时间轴的波形上叠字幕块  -> 画在 video_work_dialog.py 的 ShijianZhou 里

检测模型、OCR 模型的手选对话框、SRT/ASS 格式，
全部复用 utils/video.py 里现成的那套，本文件不重复实现。
检测区域直接在 video_work_dialog.py 的视频画面上鼠标拖拽框选。
"""

import bisect
import json
import math
import os
import os.path as osp
import re
import shutil
import time
from collections import Counter

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.widgets.color_dialog import YsgColorDialog
from anylabeling.views.labeling.widgets.font_dialog import YsgFontDialog
from anylabeling.views.labeling.widgets.video_work_styles import (
    du_ku,
    ku_zai,
    lie_ku,
    shan_ku,
    xie_ku,
    xin_ku,
)


# =====================================================================
# 用户可调参数（只改这一段）
# =====================================================================
MULU_HOUZHUI = "_字幕提取"      # 输出文件夹：建在视频旁边，名字 = 视频名 + 这个后缀
YANSE_KUANG = "#00E5FF"         # 检测框颜色
YANSE_KUANG_ZI = "#FF453A"      # 检测框上的类别文字颜色
YANSE_ZIMU = "#2F7FE0"          # 字幕块颜色（时间轴上的那种蓝，所有块都一样）
YANSE_ZIMU_ZI = "#FFFFFF"       # 字幕块上的文字颜色（块底色偏暗时用这个）
YANSE_ZIMU_ZI_AN = "#111111"    # 字幕块底色偏亮（比如套了白样式）时，块上的文字改用这个
YANSE_ZIMU_LIANG = 140          # 块底色亮过这个数就用黑字（0-255，越大越容易用白字）
YANSE_ZIMU_XUAN = "#22C55E"     # 选中的字幕块：只沿块内部描一圈绿框，底色文字都不动
YANSE_ZIMU_ZAI = "#FF5252"      # 播放头正压着的那块：描边换这个红（只是"正播到这块"的提示，不算选中）
YANSE_ZHUSHI_HANG = "#F05F27"   # 注释行在列表里的整行底色（橘红：一眼看出这条被藏起来了）
YANSE_ZIMU_BIAN_A = "#123E6E"   # 字幕块描边色（奇数块用的一号深蓝）
YANSE_ZIMU_BIAN_B = "#8A4B00"   # 字幕块描边色（偶数块用的二号深棕），两块交替描边
YANSE_ZIMU_QIU = "#FFB300"      # 字幕块左上角的小圆球（有文字的那种块才点一个）
ZIMU_TOUMING_DU = 200           # 字幕块底色不透明度（0-255，越小越透，255 = 实心）
ZIMU_GAO_MOREN = 32             # 时间轴上单行字幕块的默认高度
ZIMU_GAO_ZUI_XIAO = 12          # 单行字幕块最矮
ZIMU_GAO_ZUIDA = 200            # 单行字幕块最高（块是压在波形上的上层，拉多高都不压波形）
ZIMU_ZUI_DUAN_MIAO = 300        # 字幕段最短时长；比这短的丢掉（基本都是误检）
ZHEN_CHA_YUZHI = 0.02           # 跳相似帧的阈值：低于它认为和上一张一样，不存（设 0 = 全存）
JINGZHI_CHA_YUZHI = 0.002       # 静止画面阈值：和上一帧的差异低于它就当画面没动，
                                # 这一帧不重复跑检测和 OCR（画面没动 = 字幕没动，结果必然一样）
OCR_KUAI_CHA_YUZHI = 0.002      # 「框内那块图变没变」的阈值：差得低于它就算没变，
                                # 直接把上次 OCR 的文字接上，这一步不再调 OCR
OCR_KUAI_BIAN_CHANG = 64        # 框内小样缩成多宽（只看「换没换字」，不用看清笔画）
OCR_KUAI_BIAN_GAO = 32          # 框内小样缩成多高
CHUSHAI_JIAN_GE_ZHEN = 5        # 面板「兜底帧数」的默认值（面板上能改、会存 ini）：
                                # 筛帧时字幕没变最多连跳几帧，就强制放行一帧跑 YOLO 兜底
YOLO_JIANCE_JIANGE_MOREN = 10   # 面板「检测间隔」的默认值（面板上能改、会存 ini）：
                                # 快速模式下 YOLO 每 N 帧至少跑一次（不看字幕在不在），
                                # 全画面时新字幕冒头就靠它探到；调大更快、更容易漏
HEBING_JIAN_GE_MS = 300         # 相邻两段字幕之间断开不超过这么多毫秒、文字又像，
                                # 就当是同一句被拆成了两段，并回上一条（见 _jie_duan）
TUPIAN_ZHILIANG = 95            # 存图 JPG 质量
JIAO_BEN_HAO = "1.0.0"          # 写进 JSON 的 version
RENGONG_BIANJI = False          # 写进 JSON 的 manually_edited
KONGXIAN_HAO_MIAO = 3           # 推理线程没帧可取时的等待毫秒
JINDU_JIAN_GE_HAO_MIAO = 80     # 扫描时进度最快每多少毫秒报一次
YUJI_ZUI_SHAO_ZHEN = 30         # 至少处理这么多帧才开始估"预计完成"，免得开头几帧乱跳
QUYU_LISHI_TIAO = 10            # 框选区域的历史记多少条
MOXING_LISHI_TIAO = 10          # 检测模型历史记多少条
MOXING_LISHI_JIAN = "tiqu/moxing_lishi"   # 检测模型路径历史记在 ini 里的项名
QUYU_LISHI_JIAN = "tiqu/quyu_lishi"       # 框选区域历史记在 ini 里的项名
QUYU_ZUIHOU_JIAN = "tiqu/quyu_zuihou"     # 上次用的那块区域（下次开视频直接套回来）
ZIMU_ZHUI_SHU = 5               # OCR 去重时记住最近多少条已存文字
ZISHU_MIAO_BANJIAO = 0.5        # 字幕列表「字/秒」：半角字符算几个字（0.5 = 算半个字）
ZIMU_BIANJI_ZIHAO_MOREN = 13    # 「字幕编辑」编辑框的字号（px），没存过就用这个
ZIMU_BIANJI_ZIHAO_ZUI_XIAO = 10  # Ctrl+滚轮 能缩到多小
ZIMU_BIANJI_ZIHAO_ZUIDA = 100    # Ctrl+滚轮 能放到多大
ZIMU_BIANJI_ZIHAO_PEIZHI = "jiemian/bianji_zihao"   # 记住编辑框字号用的配置项名
# 编辑框「锁定代码」：锁上之后框里照原样显示整行，全选删除重写时代码不会真丢
ZIMU_SUODING_PEIZHI = "jiemian/bianji_suoding"
ZIMU_BUCHONG_PEIZHI = "jiemian/bianji_buchong"   # 字幕编辑框「输入补全」开没开
ZIMU_SUODING_SE = (232, 176, 75)    # 锁定时编辑框那圈边框的颜色（淡琥珀）
ZIMU_SUODING_TOUMING = 170          # 那圈边框的透明度（0~255，越小越淡）
ZIMU_HUANHANG_SE = "#33C33C"    # 编辑框里换行标签 \N 的字色（绿，一眼看出断在哪儿）
BIANJI_ZITI = "新兰圆-B"        # 编辑框用的字体（照 ASS 里那个名字写）；系统没装就退回默认字体
_BIANJI_ZITI_JI = None          # 查过的结果（None = 还没查）
ZIMU_LIEBIAO_ZIHAO_MOREN = 13    # 「字幕列表」那张表的字号（px），没存过就用这个
ZIMU_LIEBIAO_ZIHAO_ZUI_XIAO = 10  # Ctrl+滚轮 在字幕列表上能缩到多小
ZIMU_LIEBIAO_ZIHAO_ZUIDA = 100    # Ctrl+滚轮 在字幕列表上能放到多大
ZIMU_LIEBIAO_ZIHAO_PEIZHI = "jiemian/liebiao_zihao"   # 记住字幕列表字号用的配置项名
# 「隐藏项目」：字幕列表里哪几列不显示（存列号，逗号隔开）
ZIMU_YINCANG_PEIZHI = "jiemian/liebiao_yincang"
ZIMU_LIEBIAO_ZITI = "新兰圆-B"   # 字幕列表字体（跟编辑框一个脸）；没装就按链子退回
ZIMU_LIEBIAO_DISE = "#595151"    # 字幕列表底色（照 AEG）
ZIMU_LIEBIAO_BIAN = "#ffffff"    # 字幕列表的框线和格线（照 AEG，白的）
ZIMU_LIEBIAO_ZI = "#ffffff"      # 字幕列表的字色（底色是固定的深色，字就纯白）
ZIMU_LIEBIAO_XU_DISE = "#000000"  # 序号列底色（照 AEG，黑的）
ZIMU_LIEBIAO_XU_ZI = "#ffffff"   # 序号列字色（照 AEG，白的）
ZIMU_LIEBIAO_XUAN = "#219B17"    # 列表里选中那几行的底色（绿）
ZIMU_LIEBIAO_BOFANG = "#1234EE"  # 列表里正播到的那一行的底色（蓝）
_LIEBIAO_ZITI_JI = None         # 查到的字体名（空 = 还没查到，每次都会重查一次）
_LIEBIAO_ZITI_MEI_BAO = False   # "没找到"这句话报过没有（免得反复刷屏）
ZIDONGHUA_PEIZHI_MING = "zimu_zidonghua.json"   # 老版本的自动化脚本配置（现已并进 gongzuotai.ini，这个名字只用于搬家）
BUJU_PEIZHI_MING = "gongzuotai.ini"    # 视频工作台的全部记忆 / 配置都存这一个文件，放软件根目录
TISHIYIN_MOREN = r"J:\A01\硬字幕压制完成.wav"   # 提取跑完播的提示音；想换默认就【只改这一行】
TISHIYIN_PEIZHI = "tiqu/tishiyin_lu"    # 提示音路径记在 ini 里的项名
TISHIYIN_KAI_PEIZHI = "tiqu/tishiyin_kai"   # 提示音开关记在 ini 里的项名
OCR_KAI_PEIZHI = "ocr/kai"              # OCR 启用勾记在 ini 里的项名
OCR_LU_PEIZHI = "ocr/lu"                # OCR YAML 路径记在 ini 里的项名
OCR_XIANGSI_PEIZHI = "ocr/xiangsi"      # OCR 相似度（整数百分数）记在 ini 里的项名
OCR_YOUXIAN_PEIZHI = "ocr/youxian_chang"   # OCR 优先长文本记在 ini 里的项名
OCR_GUOLV_PEIZHI = "ocr/guolv"          # OCR 去重过滤规则记在 ini 里的项名
# ---- ①③⑤⑦ 那些选项，也一并记住 ----
TIQU_YOLO_KAI = "tiqu/yolo_kai"           # ① 启用检测
TIQU_ZHIXIN = "tiqu/zhixin_du"            # ① 置信度（整数百分数）
TIQU_LEIBIE = "tiqu/leibie"               # ① 只检测类别
TIQU_CHANGJING_KAI = "tiqu/changjing_kai"  # ③ 场景检测启用
TIQU_CHANGJING_MIN = "tiqu/changjing_min"  # ③ 灵敏度
TIQU_JIANCE_JIANGE = "tiqu/jiance_jiange"  # ③ 每 N 帧
TIQU_KUAISU = "tiqu/kuaisu"               # ⑤ 快速模式
TIQU_TIAOXIANGSI = "tiqu/tiaoxiangsi"     # ⑤ 跳过相似帧
TIQU_TIAOSHI = "tiqu/tiaoshi"             # ⑤ 调试模式
TIQU_SHAIZHEN = "tiqu/shaizhen"           # ⑤ 筛帧加速（字幕没变就跳掉 YOLO/OCR）
TIQU_DOUDI_ZHEN = "tiqu/doudi_zhen"       # ⑤ 筛帧的兜底帧数（最多连跳几帧）
TIQU_YOLO_JIANCE_JIANGE = "tiqu/yolo_jiance_jiange"   # ⑤ 检测间隔（YOLO 每 N 帧至少跑一次）
TIQU_PAOFA = "tiqu/paofa"                 # ⑦ 怎么跑：gensui 跟随播放 / saomiao 全片扫描
TIQU_HUAMIAN_BUDONG = "tiqu/huamian_budong"   # ⑦ 扫描时画面静止
TIQU_YANSE_MOXING = "tiqu/yanse_moxing"   # ⑨ 文字颜色提取用的模型 YAML
TIQU_YANSE_BIAN_SE = "tiqu/yanse_bian_se"     # ⑨ 取色回写时的描边颜色（#RRGGBB）
TIQU_YANSE_BIAN_TOU = "tiqu/yanse_bian_tou"   # ⑨ 描边的透明度（0=不透 255=全透）
TIQU_YANSE_BIAN_KUAN = "tiqu/yanse_bian_kuan"  # ⑨ 取色回写时的描边宽度
TIQU_YANSE_MUBIAO = "tiqu/yanse_mubiao"       # ⑨ 取的是哪种颜色：wen 文字 / bian 描边
TIQU_QUYU_BU_ZHEMO = "tiqu/quyu_bu_zhemo"     # ② 「不使用遮罩」：框外不压黑，整幅看得见
YANSE_BIAN_SE_MOREN = "#FFFFFF"               # 出厂默认描边色：白
YANSE_BIAN_TOU_MOREN = 0                      # 出厂默认描边透明 = 0（不透明）
YANSE_BIAN_KUAN_MOREN = 5                     # 出厂默认描边宽度
YANSE_BIAN_KUAN_ZUI_DA = 20                   # 描边宽度最多给到多少
YANSE_BIAN_TOU_ZUI_DA = 255                   # 描边透明度最多给到多少
# ⑨ 文字颜色提取的出厂默认模型：软件自带那个 Manga-OCR (DBNet+48px)
_ZHAN_MULU = osp.dirname(osp.dirname(osp.dirname(osp.dirname(
    osp.abspath(__file__)))))
YANSE_MOXING_MOREN = osp.join(
    _ZHAN_MULU, "anylabeling", "configs", "auto_labeling", "manga_ocr.yaml"
)
CAOWEI_SHU = 12                 # 「说话人 + 样式」槽位个数（对 F1 ~ F12）
KUOHAO_PAI_CHU_ZI = "旁白"      # 批量加「」：说话人 / 样式里含这几个词的，不套「」
KUOHAO_PAI_CHU_FU = "「」『』（）()"   # 批量加「」：文本里已经有这些符号的，不再套「」
# =====================================================================


# ---------------------------------------------------------------- 界面记忆配置文件
def buju_peizhi_lu():
    """界面记忆的 ini（软件根目录下，跟自动化脚本配置放一块）

    本文件在 <软件根>/anylabeling/views/labeling/widgets/ 下面，
    往上走五层就是软件根目录。
    """
    gen = osp.dirname(
        osp.dirname(
            osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
        )
    )
    return osp.join(gen, BUJU_PEIZHI_MING)


_JIU_GAO_JI_LU = osp.join(osp.expanduser("~"), ".ysg_video_zimu_gao.json")   # 老版本存"字幕块行高 / 波形倍数"的地方

# 老版本写在注册表里的项名 -> 现在 ini 里的项名
_JIU_JIAN_MAP = {
    "video_work_chuangkou_weizhi": "jiemian/chuangkou_weizhi",
    "video_work_fenlan_bili": "jiemian/fenlan_bili",
    "video_work_tab_ye": "jiemian/tab_ye",
    "video_work_shijianzhou_suofang": "jiemian/shijianzhou_suofang",
    "video_work_liebiao_zai_xia": "jiemian/liebiao_zai_xia",
    "video_work_shangxia_tuoguo": "jiemian/shangxia_tuoguo",
    "video_work_bianji_zihao": "jiemian/bianji_zihao",
}


def _qian_yi_jiu_peizhi():
    """把老版本散落在各处的东西搬进 gongzuotai.ini（只在 ini 还不存在时搬一次）

    老版本有三个地方：注册表（窗口位置 / 分栏 / 标签页 / 缩放 / 字号）、
    C 盘用户目录的 .ysg_video_zimu_gao.json（字幕块行高 / 波形倍数）、
    软件根目录的 zimu_zidonghua.json（自动化脚本配置）。搬完就统一了，
    之后这些老地方不再读写。
    """
    ini = buju_peizhi_lu()
    if osp.exists(ini):
        return
    try:
        xin = QtCore.QSettings(ini, QtCore.QSettings.IniFormat)
        xin.setIniCodec("UTF-8")
        # 1) 注册表：除了认识的那几个，其它 video_work_ 开头的也一并搬过去
        try:
            jiu = QtCore.QSettings("anylabeling", "anylabeling")
            for jian_ming in jiu.allKeys():
                if not jian_ming.startswith("video_work_"):
                    continue
                xin.setValue(
                    _JIU_JIAN_MAP.get(jian_ming, jian_ming), jiu.value(jian_ming)
                )
        except Exception:  # noqa
            pass
        # 2) C 盘用户目录那份 json：字幕块每行高、波形振幅倍数
        try:
            with open(_JIU_GAO_JI_LU, "r", encoding="utf-8") as wj:
                ji = json.load(wj)
            if isinstance(ji, dict):
                if ji.get("meihang_gao"):
                    xin.setValue("jiemian/meihang_gao", ji["meihang_gao"])
                if ji.get("bo_fangda"):
                    xin.setValue("jiemian/bo_fangda", ji["bo_fangda"])
        except Exception:  # noqa
            pass
        # 3) 根目录那份 json：自动化脚本配置（拆成一行一项搬过去）
        try:
            jiu_lu = osp.join(osp.dirname(ini), ZIDONGHUA_PEIZHI_MING)
            with open(jiu_lu, "r", encoding="utf-8") as wj:
                jiu_pei = json.load(wj)
            for i, x in enumerate((jiu_pei.get("caowei") or [])[:CAOWEI_SHU]):
                xin.setValue(
                    f"zidonghua/{i + 1}_shuohua", str((x or {}).get("shuohua") or "")
                )
                xin.setValue(
                    f"zidonghua/{i + 1}_yangshi",
                    str((x or {}).get("yangshi") or "Default"),
                )
            for xiang in ("paichu_ci", "paichu_fuhao"):
                if jiu_pei.get(xiang):
                    xin.setValue(
                        f"zidonghua/{xiang}",
                        "|".join(str(x) for x in jiu_pei[xiang]),
                    )
        except Exception:  # noqa
            pass
        xin.sync()
    except Exception:  # noqa
        pass


def _kai_buju_ini():
    """开一个读写 gongzuotai.ini 的 QSettings"""
    pei = QtCore.QSettings(buju_peizhi_lu(), QtCore.QSettings.IniFormat)
    pei.setIniCodec("UTF-8")   # 中文原样写进文件，别转义成 \x5f20 那样
    return pei


def buju_qsettings():
    """视频工作台的界面记忆：软件根目录下的 gongzuotai.ini"""
    _qian_yi_jiu_peizhi()
    return _kai_buju_ini()


def _ini_shi_bushi(zhi):
    """ini 里取的开关值：几种写法都认（true/1/yes/是 都算勾上）"""
    return str(zhi).strip().lower() in ("true", "1", "yes", "是")


def _ini_mingdan(pei, jian):
    """ini 里取一串字符串

    存的时候是一条用换行拼起来的普通字符串（QSettings 存列表会写成
    @Variant(...) 那种怪格式，读不回来）。这里按换行拆开。
    QSettings 存字符串时换行会被转义，读回来是真正的换行，直接 split 就行。
    """
    try:
        zhi = pei.value(jian, None)
    except Exception:       # noqa
        return None
    if zhi is None:
        return None
    if isinstance(zhi, (list, tuple)):
        ming = [str(x) for x in zhi]
    else:
        zhi = str(zhi)
        if not zhi:
            return []
        # 历史遗留的坏值（@Variant(...) / @Invalid() 之类）当没存过
        if zhi.startswith("@"):
            return None
        ming = [x for x in zhi.split("\n") if x.strip()]
    ming = [x for x in ming if x and not x.startswith("@")]
    return ming


# ---------------------------------------------------------------- 编辑框字号
def du_bianji_zihao():
    """上次 Ctrl+滚轮 调出来的编辑框字号；没存过 / 存坏了就用默认

    跟「谁在下面」存在同一个 ini 里，下次开软件还是上次那个大小。
    """
    try:
        zhi = buju_qsettings().value(
            ZIMU_BIANJI_ZIHAO_PEIZHI, None
        )
        if zhi is None:
            return ZIMU_BIANJI_ZIHAO_MOREN
        return max(
            ZIMU_BIANJI_ZIHAO_ZUI_XIAO,
            min(ZIMU_BIANJI_ZIHAO_ZUIDA, int(zhi)),
        )
    except (TypeError, ValueError):
        return ZIMU_BIANJI_ZIHAO_MOREN


def xie_bianji_zihao(zihao):
    """把编辑框字号记下来"""
    try:
        q = buju_qsettings()
        q.setValue(ZIMU_BIANJI_ZIHAO_PEIZHI, int(zihao))
        q.sync()
    except Exception:  # noqa
        pass


def du_bianji_suoding():
    """编辑框「锁定代码」开没开；没存过就是不锁"""
    try:
        zhi = buju_qsettings().value(ZIMU_SUODING_PEIZHI, None)
    except Exception:  # noqa
        return False
    if zhi is None:
        return False
    if isinstance(zhi, str):
        return str(zhi).strip().lower() in ("1", "true", "yes", "on")
    return bool(zhi)


def xie_bianji_suoding(kai):
    """把「锁定代码」的状态记下来"""
    try:
        q = buju_qsettings()
        q.setValue(ZIMU_SUODING_PEIZHI, bool(kai))
        q.sync()
    except Exception:  # noqa
        pass


def du_bianji_buchong():
    """编辑框「输入补全」开没开；没存过就是开（头一回就给用）"""
    try:
        zhi = buju_qsettings().value(ZIMU_BUCHONG_PEIZHI, None)
    except Exception:  # noqa
        return True
    if zhi is None:
        return True
    if isinstance(zhi, str):
        return str(zhi).strip().lower() in ("1", "true", "yes", "on")
    return bool(zhi)


def xie_bianji_buchong(kai):
    """把「输入补全」的状态记下来"""
    try:
        q = buju_qsettings()
        q.setValue(ZIMU_BUCHONG_PEIZHI, bool(kai))
        q.sync()
    except Exception:  # noqa
        pass


# ---------------------------------------------------------------- 字幕列表字号
def du_liebiao_zihao():
    """上次 Ctrl+滚轮 调出来的字幕列表字号；没存过 / 存坏了就用默认"""
    try:
        zhi = buju_qsettings().value(ZIMU_LIEBIAO_ZIHAO_PEIZHI, None)
        if zhi is None:
            return ZIMU_LIEBIAO_ZIHAO_MOREN
        return max(
            ZIMU_LIEBIAO_ZIHAO_ZUI_XIAO,
            min(ZIMU_LIEBIAO_ZIHAO_ZUIDA, int(zhi)),
        )
    except (TypeError, ValueError):
        return ZIMU_LIEBIAO_ZIHAO_MOREN


def xie_liebiao_zihao(zihao):
    """把字幕列表字号记下来"""
    try:
        q = buju_qsettings()
        q.setValue(ZIMU_LIEBIAO_ZIHAO_PEIZHI, int(zihao))
        q.sync()
    except Exception:  # noqa
        pass


# ---------------------------------------------------------------- 字幕列表隐藏项目
def du_liebiao_yincang():
    """上次「隐藏项目」勾掉了哪几列 -> 列号集合；没存过 = 一列都不隐藏

    存的是列号（0~6），不是列名：列名以后要是改字，存下来的勾选也不会失效。
    """
    try:
        zhi = buju_qsettings().value(ZIMU_YINCANG_PEIZHI, "")
    except Exception:       # noqa
        return set()
    if zhi is None:
        return set()
    ming = set()
    for kuai in str(zhi).replace("，", ",").split(","):
        kuai = kuai.strip()
        if kuai.isdigit():
            ming.add(int(kuai))
    return ming


def xie_liebiao_yincang(lie_set):
    """把「隐藏项目」的勾选记下来（列号集合）"""
    try:
        q = buju_qsettings()
        q.setValue(
            ZIMU_YINCANG_PEIZHI,
            ",".join(str(int(x)) for x in sorted(lie_set or ())),
        )
        q.sync()
    except Exception:       # noqa
        pass


# ---------------------------------------------------------------- 自动化脚本配置
def _zidonghua_mo_ren():
    """没配过的时候的默认值"""
    return {
        "caowei": [
            {"shuohua": "", "yangshi": "Default"} for _ in range(CAOWEI_SHU)
        ],
        "paichu_ci": ["旁白", "narration", "Narration"],
        "paichu_fuhao": ["「", "」", "『", "』", "（", "）", "(", ")"],
        # 套在正文外面的东西（默认就是「」）。可以写代码，比如左边写
        # {\fnGen Jyuu Gothic Monospace Bold}、右边写 {\r}
        "kuohao_zuo": "「",
        "kuohao_you": "」",
        # 套在哪儿：zhengwen = 正文开头（开头的标签块原样留在前面）
        #           hangtou  = 行最开头（套的东西排在标签块**前面**）
        # 行首有渐变/发光那串代码时，套的 {\fn..}「{\r} 里的 \r 会把它重置掉，
        # 这时候就得用 hangtou，让 \r 先重置、标签块后生效
        "kuohao_weizhi": "zhengwen",
        # 打字机（逐字淡入）的参数：跟 AEG 那个 Lua 脚本问的一样
        "daziji": {
            "fanwei": "zixuan",     # zixuan = 只作用于选中的行 / quanbu = 全部行
            "kongge": True,         # 空格算不算一个字符（占时间）
            "moshi": 1,             # 1 固定每字间隔 / 2 按行时长百分比 / 3 固定总时长
            "m1": 78,               # 模式1：每个字间隔多少毫秒
            "m2": 50,               # 模式2：总时间占该行时长的百分比
            "m3": 1000,             # 模式3：全部字加起来多少毫秒
        },
    }


def _du_daziji(q, mo):
    """打字机那几项从 ini 里读出来；缺哪个用默认"""
    zi = dict(mo)
    zi["fanwei"] = str(q.value("zidonghua/daziji_fanwei", zi["fanwei"])
                      or zi["fanwei"])
    zi["kongge"] = str(q.value("zidonghua/daziji_kongge", "1")) not in (
        "0", "false", "False"
    )
    for jian in ("moshi", "m1", "m2", "m3"):
        try:
            zi[jian] = int(q.value("zidonghua/daziji_" + jian, zi[jian]))
        except (TypeError, ValueError):
            pass
    return zi


def _caowei_jian(hao, xiang):
    """槽位项名：zidonghua/1_shuohua 这种（hao 从 1 数起）"""
    return f"zidonghua/{hao}_{xiang}"


def _chai_yi_hang(zhi, mo):
    """ini 里「排除词 / 符号」是一行用 | 串起来的；拆回成列表"""
    if zhi is None:
        return list(mo)
    return [x for x in str(zhi).split("|") if x != ""]


def du_zidonghua_peizhi():
    """读配置（跟界面记忆一起存在 gongzuotai.ini 里）；没配过 / 读坏了都退回默认值"""
    mo = _zidonghua_mo_ren()
    try:
        pei = buju_qsettings()
        if (
            not pei.contains("zidonghua/1_shuohua")
            and not pei.contains("zidonghua/1_yangshi")
            and not pei.contains("zidonghua/daziji_m1")
        ):
            return mo
        cao = [
            {
                "shuohua": str(pei.value(_caowei_jian(i + 1, "shuohua"), "") or ""),
                "yangshi": str(pei.value(_caowei_jian(i + 1, "yangshi"), "") or "Default"),
            }
            for i in range(CAOWEI_SHU)
        ]
        return {
            "caowei": cao,
            "paichu_ci": _chai_yi_hang(pei.value("zidonghua/paichu_ci", None), mo["paichu_ci"]),
            "paichu_fuhao": _chai_yi_hang(pei.value("zidonghua/paichu_fuhao", None), mo["paichu_fuhao"]),
            "kuohao_zuo": str(pei.value("zidonghua/kuohao_zuo", mo["kuohao_zuo"]) or ""),
            "kuohao_you": str(pei.value("zidonghua/kuohao_you", mo["kuohao_you"]) or ""),
            "kuohao_weizhi": (
                "hangtou"
                if str(pei.value(
                    "zidonghua/kuohao_weizhi", mo["kuohao_weizhi"]
                )) == "hangtou"
                else "zhengwen"
            ),
            "daziji": _du_daziji(pei, mo["daziji"]),
        }
    except Exception:  # noqa
        return mo


def xie_zidonghua_peizhi(pei):
    """写配置；写不进去返回 False（外面提示一声就行，不崩）"""
    try:
        q = buju_qsettings()
        for i, x in enumerate((pei.get("caowei") or [])[:CAOWEI_SHU]):
            q.setValue(_caowei_jian(i + 1, "shuohua"), str((x or {}).get("shuohua") or ""))
            q.setValue(
                _caowei_jian(i + 1, "yangshi"),
                str((x or {}).get("yangshi") or "Default"),
            )
        q.setValue(
            "zidonghua/paichu_ci",
            "|".join(str(x) for x in (pei.get("paichu_ci") or [])),
        )
        q.setValue(
            "zidonghua/paichu_fuhao",
            "|".join(str(x) for x in (pei.get("paichu_fuhao") or [])),
        )
        q.setValue("zidonghua/kuohao_zuo", str(pei.get("kuohao_zuo") or ""))
        q.setValue("zidonghua/kuohao_you", str(pei.get("kuohao_you") or ""))
        q.setValue(
            "zidonghua/kuohao_weizhi",
            "hangtou" if pei.get("kuohao_weizhi") == "hangtou" else "zhengwen",
        )
        zi = dict((pei.get("daziji") or _zidonghua_mo_ren()["daziji"]))
        q.setValue("zidonghua/daziji_fanwei", str(zi.get("fanwei") or "zixuan"))
        q.setValue("zidonghua/daziji_kongge", "1" if zi.get("kongge", True) else "0")
        for jian in ("moshi", "m1", "m2", "m3"):
            try:
                q.setValue("zidonghua/daziji_" + jian, int(zi.get(jian) or 0))
            except (TypeError, ValueError):
                pass
        q.sync()
    except Exception as cuowu:  # noqa
        logger.error(f"自动化脚本配置写不进去：{cuowu}")
        return False
    return True


# 类别配色（问不到主界面配色时的备用）
_YANSE_BIAO = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#46f0f0", "#f032e6", "#bcf60c", "#008080", "#9a6324",
    "#800000", "#aaffc3", "#808000", "#000075", "#fabebe",
]


# ---------------------------------------------------------------------
# 配色 / 样式（和 video_work_dialog.py 同一套，改主题时两处一起改）
# ---------------------------------------------------------------------
_YANSE_AN = {
    "zhuse": "#0A84FF", "zhuse_hover": "#409CFF",
    "beijing": "#1c1c1e", "beijing2": "#2c2c2e",
    "mian": "#2c2c2e", "mian_hover": "#3a3a3c",
    "biankuang": "#3a3a3c", "biankuang_liang": "#48484a",
    "wenzi": "#f5f5f7", "wenzi_ci": "#aeaeb2",
    "hong": "#FF453A", "qing": "#30D158", "juzi": "#FF9F0A",
}

_YANSE_LIANG = {
    "zhuse": "#0071e3", "zhuse_hover": "#0077ED",
    "beijing": "#ffffff", "beijing2": "#F9F9F9",
    "mian": "#f5f5f7", "mian_hover": "#e5e5e5",
    "biankuang": "#E5E5E5", "biankuang_liang": "#d2d2d7",
    "wenzi": "#1d1d1f", "wenzi_ci": "#86868b",
    "hong": "#FF453A", "qing": "#30D158", "juzi": "#FF9F0A",
}


def _ys():
    return _YANSE_AN if _ZHUTI == "dark" else _YANSE_LIANG


_ZHUTI = "light"


def _ys_zhu_anniu():
    c = _ys()
    return f"""
    QPushButton {{
        background-color: {c['zhuse']};
        color: #ffffff;
        border: 1px solid {c['zhuse']};
        border-radius: 6px;
        font-size: 13px;
        font-weight: 600;
        padding: 0 12px;
        min-height: 28px;
    }}
    QPushButton:hover {{ background-color: {c['zhuse_hover']}; }}
    QPushButton:disabled {{
        background-color: {c['mian']};
        color: {c['wenzi_ci']};
        border-color: {c['biankuang']};
    }}
    """


def _ys_ci_anniu():
    c = _ys()
    return f"""
    QPushButton {{
        background-color: {c['mian']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        font-size: 12px;
        padding: 0 10px;
        min-height: 26px;
    }}
    QPushButton:hover {{ background-color: {c['mian_hover']}; }}
    QPushButton:disabled {{
        color: {c['wenzi_ci']};
        border-color: {c['biankuang']};
    }}
    """


def _ys_shuru():
    c = _ys()
    return f"""
    QLineEdit {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        min-height: 22px;
    }}
    QLineEdit:disabled {{ color: {c['wenzi_ci']}; }}
    """


def _ys_biao_ti():
    """配置弹窗里那种小字：列标题 / 说明 / 提示"""
    c = _ys()
    return f"QLabel {{ color: {c['wenzi_ci']}; font-size: 12px; }}"


def _bianji_ziti_ming():
    """编辑框想用的那个字体在系统里叫什么；没装就返回 \"\"

    系统里新兰圆是拆成 -B / -M / -R 三个家族的（这三个内部又是
    XinLanYuan 一族），所以先按全名找，找不到再按「新兰圆」/ xinlanyuan
    松一点找。都没找到就当没装，样式里不写 font-family，Qt 用默认字体。
    """
    global _BIANJI_ZITI_JI
    if _BIANJI_ZITI_JI is not None:
        return _BIANJI_ZITI_JI
    zhao = ""
    try:
        men = QtGui.QFontDatabase().families()
        for m in men:
            if m == BIANJI_ZITI:
                zhao = m
                break
        if not zhao:
            for m in men:
                if "新兰圆" in m or "xinlanyuan" in m.lower():
                    zhao = m
                    break
    except Exception:  # noqa
        zhao = ""
    _BIANJI_ZITI_JI = zhao
    return zhao


def _liebiao_ziti_ming():
    """字幕列表想用的那个字体在系统里叫什么；没装就返回 ""

    先按全名「思源黑体 CN Medium」找，找不到就按别的写法挨个试（思源黑体在
    系统里可能叫 Source Han Sans CN Medium）；再找不到就松一点按「思源黑体」/
    source han sans 找。都没有就试一下 Noto Sans SC —— 那是思源黑体的免费
    发布版，同一个字，装上哪个都一样。全没有就当没装，样式里不写
    font-family，Qt 用默认字体（不会出方块）。
    """
    global _LIEBIAO_ZITI_JI, _LIEBIAO_ZITI_MEI_BAO
    if _LIEBIAO_ZITI_JI:
        return _LIEBIAO_ZITI_JI
    zhao = ""
    try:
        men = list(QtGui.QFontDatabase().families())
        huan = (
            ZIMU_LIEBIAO_ZITI,
            "新兰圆-M",
            "新兰圆-R",
            "Source Han Sans CN Medium",
            "思源黑体 CN",
            "Source Han Sans CN",
            "Noto Sans SC Medium",
            "Noto Sans SC",
        )
        for xiang in huan:
            for m in men:
                if m == xiang:
                    zhao = m
                    break
            if zhao:
                break
        if not zhao:
            for m in men:
                di = m.lower()
                if (
                    "新兰圆" in m
                    or "思源黑体" in m
                    or "source han sans" in di
                ):
                    zhao = m
                    break
    except Exception:  # noqa
        zhao = ""
    if zhao:
        _LIEBIAO_ZITI_JI = zhao
    elif not _LIEBIAO_ZITI_MEI_BAO:
        # 没找到就别记住（记住空的会导致以后永远认不出来）；报一次给日志
        _LIEBIAO_ZITI_MEI_BAO = True
        logger.info("字幕列表字体：没找到思源黑体，用系统默认字体")
    return zhao


def _ys_zihao_ti():
    """Ctrl+滚轮 报字号的那个小浮标：深底浅字，跟主题反过来更显眼"""
    c = _ys()
    return f"""
    QLabel {{
        background-color: {c['wenzi']};
        color: {c['beijing2']};
        border-radius: 4px;
        padding: 2px 8px;
        font-size: 13px;
        font-family: "Microsoft YaHei";
    }}
    """


def _ys_bianji_kuang(zihao=None, suoding=False):
    """编辑框样式；zihao 是字号（px），不给就用默认的

    suoding=True（「锁定代码」开着）时边框换成 2 像素的淡琥珀色 —— 一眼看出
    这个框锁着（锁着的时候全选删除重写，代码也丢不了）。
    """
    if zihao is None:
        zihao = ZIMU_BIANJI_ZIHAO_MOREN
    c = _ys()
    ziti = _bianji_ziti_ming()
    zi = f'font-family: "{ziti}";\n        ' if ziti else ""
    bian = (
        f"2px solid rgba({ZIMU_SUODING_SE[0]}, {ZIMU_SUODING_SE[1]}, "
        f"{ZIMU_SUODING_SE[2]}, {ZIMU_SUODING_TOUMING})"
        if suoding
        else f"1px solid {c['biankuang_liang']}"
    )
    return f"""
    QPlainTextEdit {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: {bian};
        border-radius: 6px;
        padding: 4px 8px;
        font-size: {int(zihao)}px;
        {zi}font-weight: bold;
    }}
    QPlainTextEdit:disabled {{ color: {c['wenzi_ci']}; }}
    """


def _ys_xuanxiang():
    c = _ys()
    return f"""
    QCheckBox {{
        color: {c['wenzi']};
        font-size: 12px;
        spacing: 6px;
    }}
    QCheckBox:disabled {{ color: {c['wenzi_ci']}; }}
    QRadioButton {{
        color: {c['wenzi']};
        font-size: 12px;
        spacing: 6px;
    }}
    QRadioButton:disabled {{ color: {c['wenzi_ci']}; }}
    """


def _ys_shuzi():
    c = _ys()
    return f"""
    QSpinBox {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 4px;
        font-size: 12px;
        min-height: 22px;
    }}
    QSpinBox:disabled {{ color: {c['wenzi_ci']}; }}
    """


def _ys_liebiao():
    c = _ys()
    return f"""
    QListWidget {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang']};
        border-radius: 6px;
        font-size: 12px;
        outline: none;
    }}
    QListWidget::item {{ padding: 3px 6px; }}
    QListWidget::item:selected {{
        background-color: {c['zhuse']};
        color: #ffffff;
    }}
    """


def _ys_zimu_biao(zihao=None):
    """字幕列表（ASS 字段表）：带网格、整行选中

    底色 / 格线照 AEG 来：深底 #595151 + 白线；字号由 Ctrl+滚轮 调
    （不调就按记住的那个），字体优先「思源黑体 CN Medium」。
    """
    if zihao is None:
        zihao = ZIMU_LIEBIAO_ZIHAO_MOREN
    ziti = _liebiao_ziti_ming()
    zi = f'font-family: "{ziti}";\n        ' if ziti else ""
    return f"""
    QTableWidget {{
        background-color: {ZIMU_LIEBIAO_DISE};
        color: {ZIMU_LIEBIAO_ZI};
        border: 1px solid {ZIMU_LIEBIAO_BIAN};
        border-radius: 6px;
        font-size: {int(zihao)}px;
        font-weight: bold;
        {zi}gridline-color: {ZIMU_LIEBIAO_BIAN};
        outline: none;
    }}
    /* 单元格不写 padding：Qt 只给「走样式表绘制」的选中行应用它，未选中行不吃，
       于是选中那一行的字会整体往右下偏几个像素（看着像多个空格、字往下沉）。
       行高由 setDefaultSectionSize 给足，不需要这个 padding 撑。 */
    QTableWidget::item {{ padding: 0px; }}
    QTableWidget::item:selected {{
        background-color: {ZIMU_LIEBIAO_XUAN};
        color: #ffffff;
    }}
    QHeaderView::section {{
        background-color: {ZIMU_LIEBIAO_DISE};
        color: {ZIMU_LIEBIAO_ZI};
        border: none;
        border-right: 1px solid {ZIMU_LIEBIAO_BIAN};
        border-bottom: 1px solid {ZIMU_LIEBIAO_BIAN};
        padding: 3px 4px;
        font-size: {int(zihao)}px;
        font-weight: bold;
        {zi}}}
    QTableCornerButton::section {{
        background-color: {ZIMU_LIEBIAO_DISE};
        border: none;
    }}
    """


def _ys_jindu():
    c = _ys()
    return f"""
    QProgressBar {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        font-size: 11px;
        text-align: center;
        min-height: 18px;
        max-height: 18px;
    }}
    QProgressBar::chunk {{
        background-color: {c['zhuse']};
        border-radius: 5px;
    }}
    """


def _ys_huadongqu():
    c = _ys()
    return f"""
    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background-color: {c['biankuang_liang']};
        min-height: 24px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{ background-color: {c['wenzi_ci']}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0; border: none; background: transparent;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
    }}
    """


def wen_shi_fou(parent, biao_ti, wen, bei_zhu="", shi="是", fou="否",
                qu_xiao=None, moren_shi=True):
    """「是 / 否」两个中文按钮的询问框

    Qt 自带的 Yes / No 在中文界面上就是两个英文单词，太难看了，这儿自己
    挂两个中文按钮。给了 qu_xiao 就多一个「取消」，那会儿返回 None。
    """
    kuang = QtWidgets.QMessageBox(parent)
    kuang.setWindowTitle(str(biao_ti))
    kuang.setIcon(QtWidgets.QMessageBox.Question)
    kuang.setText(str(wen))
    if bei_zhu:
        kuang.setInformativeText(str(bei_zhu))
    an_shi = kuang.addButton(str(shi), QtWidgets.QMessageBox.YesRole)
    an_fou = kuang.addButton(str(fou), QtWidgets.QMessageBox.NoRole)
    an_qu = None
    if qu_xiao is not None:
        an_qu = kuang.addButton(str(qu_xiao), QtWidgets.QMessageBox.RejectRole)
    kuang.setDefaultButton(an_shi if moren_shi else an_fou)
    kuang.exec_()
    dian = kuang.clickedButton()
    if an_qu is not None and dian is an_qu:
        return None
    return dian is an_shi


def _biaoti_wenben(wenben):
    """小节标题"""
    t = QtWidgets.QLabel(wenben)
    f = t.font()
    f.setBold(True)
    t.setFont(f)
    return t


def _zici_wenben(wenben):
    """次要说明文字"""
    t = QtWidgets.QLabel(wenben)
    t.setObjectName("YsgHint")
    t.setWordWrap(True)
    return t


# ---------------------------------------------------------------------
# 输出目录
# ---------------------------------------------------------------------
def shuchu_mulu(video_lujing):
    """输出目录：视频旁边，名字 = 视频名 + 后缀"""
    juedui = osp.abspath(video_lujing)
    jiceng = osp.dirname(juedui)
    mingzi = osp.splitext(osp.basename(juedui))[0]
    return osp.join(jiceng, f"{mingzi}{MULU_HOUZHUI}")


def qing_kong_shuchu(mulu):
    """开跑前把上一次提取出来的东西清掉，让这一轮重新生成

    只认「XX + _字幕提取」这种输出目录（名字对不上一个字都不动）——
    输出目录是能自己挑的，万一挑到桌面之类的地方，不能把人家的东西删了。
    外面同级那份 XX字幕提取.srt / .ass 不在这儿，不受影响。
    返回删掉了几项。
    """
    if not mulu:
        return 0
    juedui = osp.abspath(mulu)
    mingzi = osp.basename(juedui.rstrip("/\\"))
    if not mingzi.endswith(MULU_HOUZHUI):
        logger.warning(f"字幕提取：输出目录名不对，不清理 {juedui}")
        return 0
    shan = 0
    try:
        xiangs = list(os.scandir(juedui))
    except OSError as cuowu:
        logger.warning(f"字幕提取：读不了输出目录 {juedui} {cuowu}")
        return 0
    for xiang in xiangs:
        try:
            if xiang.is_dir() and not xiang.is_symlink():
                shutil.rmtree(xiang.path, ignore_errors=True)
            else:
                os.remove(xiang.path)
            shan += 1
        except OSError as cuowu:
            logger.warning(f"字幕提取：清不掉 {xiang.path} {cuowu}")
    if shan:
        logger.info(f"字幕提取：已清空输出目录里 {shan} 项 {juedui}")
    return shan


# ---------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------
def _zhengshu_biao(ms):
    """毫秒 -> VideoSubFinder 用的那串 时_分_秒_毫秒"""
    ms = max(0, int(ms or 0))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    x = ms % 1000
    return f"{h}_{m:02d}_{s:02d}_{x:03d}"


def _zimu_wenjian_ming(qi_ms, zhi_ms, kuan, gao):
    """字幕段图名（VideoSubFinder 格式，带起止时间，后面的工具还认得）"""
    chizi = f"000000{0:04d}{0:04d}{int(kuan):04d}{int(gao):04d}"
    return f"{_zhengshu_biao(qi_ms)}__{_zhengshu_biao(zhi_ms)}_{chizi}"


def _shi_jian_wenben(ms):
    """毫秒 -> 00:00:00.000（字幕列表里显示用）"""
    ms = max(0, int(ms or 0))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    x = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d}.{x:03d}"


def zhen_tou_ms(zhen, fps, wei=False):
    """第 zhen 帧当块头 / 块尾写进字幕的毫秒（照抄 AEG 的 TimeAtFrame）

    源码：Aegisub-main/libaegisub/common/vfr.cpp，Framerate::TimeAtFrame
    （第 225 行起）。帧率固定时 AEG 的 timecodes[n] 是

        timecodes[n] = n * 1000 / fps      （整数乘除，向下截断，第 144 行）

    写进字幕的时间不是"这一帧的起点"，而是这一帧与邻帧的中点：

        START(n) = timecodes[n-1] + (timecodes[n]   - timecodes[n-1] + 1) / 2
        END(n)   = timecodes[n]   + (timecodes[n+1] - timecodes[n]   + 1) / 2

    好处：① 块尾跟下一块的块头是同一个值，接连的块严丝合缝；② 画面字幕是
    按 [开始, 结束) 半开区间判的（libass 就是），压在帧起点上的话这一帧正好
    落在区间外、不显示 —— 看着就是"少一帧"；③ ASS 只存厘秒，值贴在中点上
    存一次读回来也还是同一帧。

    wei=False 块头（START）/ wei=True 块尾（END）。帧率不对给 None。
    """
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return None
    zhen = max(0, int(zhen))
    ben = int(zhen * 1000.0 / fps)                  # timecodes[zhen]
    if wei:
        xia = int((zhen + 1) * 1000.0 / fps)        # timecodes[zhen + 1]
        # 那句 +1 是 AEG 的原话："两帧只差 1 毫秒时要往上进位"
        return max(0, ben + (xia - ben + 1) // 2)
    shang = int((zhen - 1) * 1000.0 / fps)          # timecodes[zhen - 1]
    return max(0, shang + (ben - shang + 1) // 2)


def ms_tou_zhen(ms, fps, wei=False):
    """毫秒 -> 帧号（照抄 AEG 的 FrameAtTime）

    源码：Aegisub-main/libaegisub/common/vfr.cpp，Framerate::FrameAtTime
    （第 197 行起）。AEG 认帧号是**查表**，不是四舍五入：

        EXACT(t) = 最大的 n 使 timecodes[n] <= t       （第 222 行）
        END(t)   = EXACT(t - 1)                        （第 214 行）
        START(t) = END(t) + 1                          （第 212 行）

    把 timecodes[n] = n * 1000 / fps（向下截断）代进去，EXACT 就等价于

        EXACT(t) = ceil(t * fps / 1000) - 1

    （因为 floor(n * 1000 / fps) <= t 等价于 n * 1000 / fps < t + 1）

    于是：
        wei=False 开始帧（START）：ceil(ms * fps / 1000)
        wei=True  结束帧（END）  ：ceil(ms * fps / 1000) - 1

    同一个毫秒值当块尾认到的帧号，比当块头时小 1 —— AEG 就是这样：块尾和
    下一块的块头本来就是同一个值，两头各认各的才对得上。帧率不对给 0。
    """
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return 0
    k = int(math.ceil(max(0, int(ms or 0)) * fps / 1000.0))
    return max(0, k - 1 if wei else k)


def _zhen_wenben(ms, fps, wei=None):
    """毫秒 -> 帧号（按帧看时间的时候显示用）；不知道帧率就给 0

    wei 不给 = 时长那种"差多少帧"，直接四舍五入；wei=False 开始帧、
    wei=True 结束帧，照 AEG 认（见 ms_tou_zhen）。
    """
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return "0"
    ms = max(0, int(ms or 0))
    if wei is None:
        return str(int(round(ms / 1000.0 * fps)))
    return str(ms_tou_zhen(ms, fps, bool(wei)))


def _zhen_to_ms(zhen, fps, wei=None):
    """帧号 -> 毫秒；帧率不对或者帧号不是数字给 None

    wei 不给 = 时长那种"几帧"，直接乘帧长；wei=False 开始帧、wei=True
    结束帧，照 AEG 算（见 zhen_tou_ms）—— 写回去的值还得能认回同一个帧号。
    """
    try:
        zhen = int(str(zhen).strip())
    except (TypeError, ValueError):
        return None
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return None
    if wei is None:
        return int(round(max(0, zhen) / fps * 1000.0))
    return zhen_tou_ms(zhen, fps, bool(wei))


def _ass_shi_jian_wenben(ms):
    """毫秒 -> 0:00:00.00（ASS 里那种时间写法，表格里显示用）"""
    ms = max(0, int(ms or 0))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    x = (ms % 1000) // 10
    return f"{h}:{m:02d}:{s:02d}.{x:02d}"


def zimu_charu_weizhi(liebiao, qi_ms, zhi_ms):
    """新字幕该插在第几行：按开始时间找，开始时间一样就按结束时间

    字幕块是在播放头那儿建的，可能建在片子开头、也可能建在中间，所以不能一律
    堆到列表最后一行 —— 按它的时间插到该在的位置（时间轴、字幕列表都照这个来）。
    """
    wo = (int(qi_ms), int(zhi_ms))
    for i, tiao in enumerate(liebiao or []):
        if wo < (int(tiao[0]), int(tiao[1])):
            return i
    return len(liebiao or [])


def _wenben_to_ms(wenben):
    """把 0:00:05.65 / 00:00:05.650 / 1:05 这种写法读成毫秒；读不出来给 None"""
    tiao = re.sub(r"\s", "", str(wenben or "")).replace("：", ":")
    if not tiao:
        return None
    bu = tiao.split(":")
    if len(bu) not in (2, 3):
        return None
    try:
        if len(bu) == 2:
            shi, fen, miao = 0, int(bu[0]), bu[1].replace("．", ".")
        else:
            shi, fen, miao = int(bu[0]), int(bu[1]), bu[2].replace("．", ".")
        if "." in miao:
            miao, hao = miao.split(".", 1)
        else:
            miao, hao = miao, "0"
        hao = (hao + "000")[:3]
        return ((shi * 60 + fen) * 60 + int(miao)) * 1000 + int(hao)
    except (TypeError, ValueError):
        return None


_ZISHU_BU_SUAN = "「」『』（）〈〉《》【】〔〕｛｝"
# 上面的都是成对的括号，摆字幕里只是包一层，算字数的时候不数它


def _chun_wen(wenben):
    """去掉 {...} 行内标签的干净文字（列表 / 时间轴块上只显示这个）"""
    return re.sub(r"\{[^}]*\}", "", str(wenben or "")).strip()


def _zishu_miao(qi_ms, zhi_ms, wenben):
    """字/秒：去掉 {...} 样式标签和空白之后的字数 ÷ 时长秒数

    字数怎么数：全角字（汉字、假名、全角标点）算 1 个，半角字母 / 数字算
    ZISHU_MIAO_BANJIAO 个，成对括号和半角标点不算。时长不到 1 毫秒的按 0 算，
    免得除零。
    """
    miao = (int(zhi_ms) - int(qi_ms)) / 1000.0
    if miao <= 0:
        return 0
    wen = _chun_wen(wenben)
    zi = 0.0
    for ch in wen:
        if ch.isspace() or ch in _ZISHU_BU_SUAN:
            continue
        if ord(ch) > 0x2E7F:
            zi += 1.0
        elif ch.isalnum():
            zi += ZISHU_MIAO_BANJIAO
    return int(zi / miao)


def _haoshi_wenben(miao):
    """秒 -> 12:34（不足一小时）/ 1:02:34"""
    miao = max(0, int(miao or 0))
    h = miao // 3600
    m = (miao % 3600) // 60
    s = miao % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _dui_bi_wenben(s1, s2):
    """两段文字相似度（忽略空格，日文小写假名折成大写，按字符集合比对）"""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    xiao_zhuan_da = str.maketrans(
        "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ",
        "あいうえおつやゆよわアイウエオツヤユヨワ",
    )
    a = s1.replace(" ", "").replace("　", "").translate(xiao_zhuan_da)
    b = s2.replace(" ", "").replace("　", "").translate(xiao_zhuan_da)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a in b or b in a:
        # 「包含」只在一短一长差不太多的时候才算同一句。
        # 画面里常驻的字（招牌、水印、器械上的商标）就那么几个字，
        # 会被每一句字幕裹着带走 —— 要是照旧直接判 100%，所有句子都会
        # 互相认成同一句，整片并成一条、文字还冻在那个短串上。
        # 被包住的那截得占到长句的一半以上，才当真。
        if min(len(a), len(b)) >= 0.5 * max(len(a), len(b)):
            return 1.0
    gong = sum((Counter(a) & Counter(b)).values())
    return gong / max(len(a), len(b))


def _gan_jing_wenben(s):
    """去掉空格，方便比较长度"""
    if not s:
        return 0
    return len(s.replace(" ", "").replace("　", ""))


def _liang_kuai_xiangtong(a, b):
    """两张「框内小样」是不是看着一样

    有一张是 None、或者两张形状不同 —— 一律算不一样（宁可多跑一次，不蒙）。
    差得低于 OCR_KUAI_CHA_YUZHI 才算一样：字幕换字必然差得远超它，
    而静止字幕被视频压缩带出来的那点噪声远低于它，中间有很宽的缝。
    """
    if a is None or b is None or a.shape != b.shape:
        return False
    try:
        return float(np.mean(cv2.absdiff(a, b))) / 255.0 < OCR_KUAI_CHA_YUZHI
    except Exception:  # noqa
        return False


# =====================================================================
# 简版时间轴（右侧下块用）：整条铺满，画字幕块 + 播放头，点一下跳过去
# =====================================================================
class ZimuZhou(QtWidgets.QWidget):
    """OCR 时间轴：整片铺满，不缩放，只用来概览字幕分布和点击跳转"""

    tiaozheng = pyqtSignal(int)     # 点了某处 -> 请求跳到这个 ms（任意位置）
    # 点了某个字幕块 -> 请求跳到这一段的开头：这是"块头"，认帧得按 AEG 的
    # START 认（见 ms_tou_zhen），跟上面"任意位置"不是一回事，别混着走
    zimu_qi_tiao = pyqtSignal(int)
    xuan_zhong = pyqtSignal(int)    # 点了某个字幕块 -> 第几条（-1 = 取消）

    CHIDU_GAO = 14
    ZUO_PAD = 6
    ZUI_XIAO_GAO = 46

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(self.ZUI_XIAO_GAO)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred
        )
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setToolTip("点字幕块 = 选中它并跳到段首；点空白 = 跳到这个位置")
        self._shichang = 0
        self._bofangtou = 0
        self._zimu = []             # [(start_ms, end_ms, wenben), ...]
        self._xuanfu = None
        self._xuan_zhong = -1       # 选中的是第几条

    # ---- 外部接口 ----
    def shezhi_shichang(self, ms):
        self._shichang = max(0, int(ms or 0))
        self.update()

    def shezhi_bofangtou(self, ms):
        self._bofangtou = max(0, int(ms or 0))
        self.update()

    def shezhi_zimu(self, zimu):
        self._zimu = list(zimu or [])
        if self._xuan_zhong >= len(self._zimu):
            self._xuan_zhong = -1
        self.update()

    def shezhi_xuan_zhong(self, xu):
        """外部（字幕列表 / 底部时间轴）选了第几条，这边跟着高亮"""
        xu = int(xu)
        if xu < 0 or xu >= len(self._zimu):
            xu = -1
        if xu != self._xuan_zhong:
            self._xuan_zhong = xu
            self.update()

    def qingkong(self):
        self._shichang = 0
        self._bofangtou = 0
        self._zimu = []
        self._xuan_zhong = -1
        self.update()

    def zimu_shu(self):
        return len(self._zimu)

    # ---- 坐标 ----
    def _guidao_qu(self):
        return QtCore.QRect(
            self.ZUO_PAD,
            self.CHIDU_GAO,
            max(0, self.width() - self.ZUO_PAD * 2),
            max(0, self.height() - self.CHIDU_GAO),
        )

    def _ms_to_x(self, ms):
        qu = self._guidao_qu()
        if self._shichang <= 0 or qu.width() <= 0:
            return qu.left()
        bi = float(ms) / float(self._shichang)
        return int(round(qu.left() + bi * qu.width()))

    def _x_to_ms(self, x):
        qu = self._guidao_qu()
        if self._shichang <= 0 or qu.width() <= 0:
            return 0
        bi = (x - qu.left()) / float(qu.width())
        return int(round(max(0.0, min(1.0, bi)) * self._shichang))

    # ---- 绘制 ----
    def paintEvent(self, event):
        c = _ys()
        huabi = QtGui.QPainter(self)
        huabi.fillRect(self.rect(), QtGui.QColor(c["beijing2"]))

        qu = self._guidao_qu()
        jing = QtGui.QColor(c["biankuang_liang"])
        huabi.fillRect(qu, jing)

        if self._shichang <= 0:
            huabi.setPen(QtGui.QColor(c["wenzi_ci"]))
            huabi.drawText(qu, Qt.AlignCenter, "（还没开始提取）")
            huabi.end()
            return

        # 字幕块：底色一律半透明蓝，选中的那块只多描一圈绿框（跟底部大时间轴一致）
        yanse = QtGui.QColor(YANSE_ZIMU)
        yanse.setAlpha(ZIMU_TOUMING_DU)
        for xu, (qi, zhi, _w) in enumerate(self._zimu):
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 <= x1:
                x2 = x1 + 2
            kuai = QtCore.QRect(x1, qu.top() + 2, x2 - x1, qu.height() - 4)
            if xu == self._xuan_zhong:
                huabi.setPen(QtGui.QPen(QtGui.QColor(YANSE_ZIMU_XUAN), 2))
            else:
                huabi.setPen(Qt.NoPen)
            huabi.setBrush(QtGui.QBrush(yanse))
            huabi.drawRect(kuai)
        huabi.setBrush(Qt.NoBrush)

        # 播放头
        x = self._ms_to_x(self._bofangtou)
        huabi.setPen(QtGui.QPen(QtGui.QColor(c["zhuse"]), 2))
        huabi.drawLine(x, qu.top(), x, qu.bottom())

        huabi.end()

    # ---- 鼠标 ----
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and self._shichang > 0:
            ms = self._x_to_ms(event.pos().x())
            xu = self._zimu_xu_zai_ms(ms)
            if xu >= 0:
                # 点在字幕块上：选中它（列表那边跟着选），并跳到这一段开头
                self.shezhi_xuan_zhong(xu)
                self.xuan_zhong.emit(xu)
                self.zimu_qi_tiao.emit(int(self._zimu[xu][0]))
                event.accept()
                return
            self.tiaozheng.emit(ms)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        self._xuanfu = event.pos().x()
        if self._shichang > 0:
            zai = self._zai_zimu(self._x_to_ms(event.pos().x()))
            self.setToolTip(
                f"{_shi_jian_wenben(zai[0])}  {zai[2][:40]}"
                if zai
                else "点一下跳到这个位置"
            )
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self._xuanfu = None
        self.setToolTip("单击 = 跳到这个位置；点字幕块 = 选中它")
        return super().leaveEvent(event)

    def _zai_zimu(self, ms):
        for qi, zhi, wenben in self._zimu:
            if qi <= ms <= zhi:
                return (qi, zhi, wenben)
        return None

    def _zimu_xu_zai_ms(self, ms):
        """这个时刻落在第几条字幕上（找不到返回 -1）"""
        for xu, (qi, zhi, _w) in enumerate(self._zimu):
            if qi <= ms <= zhi:
                return xu
        return -1


# =====================================================================
# 单帧处理：检测 -> （可选）OCR 去重 -> 落盘
#   这一段完全照搬 utils/video.py 里 extract_frames_from_video 的循环体，
#   只是把"弹窗+进度对话框"换成了返回值，其余判断一字未改。
# =====================================================================
class ZhenChuli(object):
    """处理一帧；两种跑法共用同一个类，保证结果一致"""

    def __init__(self, canyu):
        c = canyu or {}
        # 区域
        self.quyu = c.get("quyu")                    # (x,y,w,h) 或 None
        # 场景检测
        self.yong_changjing = bool(c.get("changjing"))
        self.changjing_yuzhi = float(c.get("changjing_yuzhi") or 70)
        self.jiance_jiange = max(1, int(c.get("jiance_jiange") or 1))
        # 检测
        self.yong_yolo = bool(c.get("yong_yolo"))
        self.moxing = c.get("moxing")                # _OnnxYoloWrapper 或 None
        self.zhixin_du = float(c.get("zhixin_du") or 0.5)
        self.leibie_id = list(c.get("leibie_id") or [])
        self.leibie_ming = dict(c.get("leibie_ming") or {})
        self.kuaisu = bool(c.get("kuaisu"))
        self.shaizhen = bool(c.get("shaizhen", True))    # 筛帧加速（面板 ⑤）
        self.doudi_zhen = max(
            1, int(c.get("doudi_zhen") or CHUSHAI_JIAN_GE_ZHEN)
        )
        self.yolo_jiance_jiange = max(
            1, int(c.get("yolo_jiance_jiange") or YOLO_JIANCE_JIANGE_MOREN)
        )
        # OCR
        self.yong_ocr = bool(c.get("ocr"))
        self.ocr_moxing = c.get("ocr_moxing")
        self.ocr_xiangsi = float(c.get("ocr_xiangsi") or 0.7)
        self.ocr_guolv = list(c.get("ocr_guolv") or [])
        self.ocr_youxian_chang = bool(c.get("ocr_youxian_chang"))
        # 输出
        self.shuchu_mulu = c.get("shuchu") or ""
        self.cun_tu = bool(c.get("cun_tu", True))
        self.tiao_xiangsi = bool(c.get("tiao_xiangsi", True))
        self.tiaoshi = bool(c.get("tiaoshi"))
        # 视频信息
        self.fps = float(c.get("fps") or 30.0)
        if self.fps <= 0:
            self.fps = 30.0
        self.kuan = int(c.get("kuan") or 0)
        self.gao = int(c.get("gao") or 0)
        self.zong_zhen = int(c.get("zong_zhen") or 0)

        # ---- 运行中的状态 ----
        self.shang_hui = None            # 上一帧灰度（场景检测）
        self.shang_ocr = None            # 上一次识别的文字
        self.jinqi_wenben = []           # 最近存过的文字（最多 ZIMU_ZHUI_SHU 条）
        self.dai_cun = None              # 待保存的字幕段 {qi_zhen, zhen, kuang, wenben}
        self.zimu_liebiao = []           # 已完成的字幕段 [(qi_ms, zhi_ms, wenben)]
        self.zimu_ke_jiandu = False      # 当前画面里有没有字幕
        self.shang_ci_xiao_shi_zhen = 0  # 上一次字幕消失的帧号
        self.zhen_hao = 0
        self.yi_cun = 0                  # 已存张数
        self.zimao_qi_zhen = 0           # 当前段起点帧号
        self.zimu_you_shuchu = False     # 有没有出过 SRT 条目
        self.shang_cun_zhen = None       # 上一次存下来的帧（逐帧模式跳相似帧用）
        self.jingzhi_jizhun_hui = None   # 静止判定的基准帧（64x64 灰度小图）
        self.shang_zhen_kuang = []       # 上一帧的框（画面没动时直接沿用）
        self.shang_kuang_kuai = None     # 上次字幕框那一块的小样（粗筛拿它比）
        self.chushai_lian_tiao = 0       # 粗筛连着跳了几帧
        self.shang_ocr_kuai = None       # 上次真跑过 OCR 的那块「框内小样」
        self.shang_ocr_jieguo = None     # 那块小样对应的结果 (文字, 是否跳过, 是否被过滤)

    # ------------------------------------------------------------------
    # 一帧
    # ------------------------------------------------------------------
    def chuli(self, zhen_bgr, zhen_hao):
        """处理一帧

        返回 (框列表, 刚完成的字幕段, 正在讲的这一段)
            框列表     [(类别名, 分数, (x1,y1,x2,y2)), ...]  绝对像素
            刚完成的   (起ms, 止ms, 文字) 或 None
            正在讲的   (起ms, 当前ms, 文字) 或 None —— 还没收尾的那一段，
                       界面拿它把块先画在入点上、出点跟着往后长
        """
        self.zhen_hao = int(zhen_hao)

        quyu_zhen = zhen_bgr
        rx = ry = 0
        if self.quyu:
            rx, ry, rw, rh = (int(v) for v in self.quyu)
            h, w = zhen_bgr.shape[:2]
            rx = max(0, min(rx, max(0, w - 1)))
            ry = max(0, min(ry, max(0, h - 1)))
            rw = max(1, min(rw, w - rx))
            rh = max(1, min(rh, h - ry))
            quyu_zhen = zhen_bgr[ry:ry + rh, rx:rx + rw]

        # ---------- 0. 画面根本没动：直接沿用上一帧，检测和 OCR 都不跑 ----------
        if self._hua_mian_mei_dong(quyu_zhen, rx, ry):
            # 三个值一个都不能少：第二个是「刚收尾的字幕段」（这里没有）；
            # 第三个是「正在讲的这一段」——画面没动也得接着发，时间轴上那块
            # 才会一直往后长。少给一个，跟随播放那个线程按 3 个解包就炸了。
            jinxing = None
            if self.dai_cun is not None:
                jinxing = (
                    int(self.dai_cun["qi_zhen"] * 1000 / self.fps),
                    int(self.zhen_hao * 1000 / self.fps),
                    self.dai_cun.get("wenben"),
                )
            return list(self.shang_zhen_kuang), None, jinxing

        # ---------- 1. 场景检测 ----------
        changjing_bian = self._changjing(quyu_zhen)

        # ---------- 2. 检测 ----------
        kuang = []
        yolo_you = False
        yolo_pao_guo = False        # 这一帧 YOLO 实际跑了吗
        if self.yong_yolo and self.moxing is not None:
            pao = True
            # 快速模式的闸门：平时只在场景变化时跑 YOLO，另加一道「定期探头」。
            # 这一道是省算力的大头 —— 没有它，筛帧放行的每一帧都会跑一遍
            # YOLO+OCR，速度直接翻倍。
            if self.kuaisu and self.yong_changjing:
                pao = changjing_bian
                if self.yong_ocr:
                    # 硬字幕提取：每「检测间隔」帧必探一次，**不看**「上一帧有没有
                    # 字幕」。全画面时新字幕刚冒头那一刻还没有框，旧条件（要求字幕
                    # 还在）探不到 → 整段永远起不来。有框以后筛帧那一档就接管了，
                    # 只盯「上次框住的那一块」变没变，比每帧跑省得多。
                    if self.zhen_hao % self.yolo_jiance_jiange == 0:
                        pao = True
                elif self.zimu_ke_jiandu and self.zhen_hao % 10 == 0:
                    pao = True
            if pao:
                yolo_pao_guo = True
                kuang = self._jiance(quyu_zhen, rx, ry)
                yolo_you = len(kuang) > 0

        # ---------- 3. 字幕消失？ ----------
        zi_mu_xiao_shi = False
        if (
            self.yong_yolo
            and yolo_pao_guo
            and self.zimu_ke_jiandu
            and not yolo_you
        ):
            zi_mu_xiao_shi = True
            self.shang_ci_xiao_shi_zhen = self.zhen_hao - 1
            self.zimu_ke_jiandu = False
        if yolo_you:
            self.zimu_ke_jiandu = True

        # ---------- 4. 该不该存 ----------
        if self.yong_ocr and self.yong_yolo:
            # 硬字幕提取：有框就进段（全画面也照样建段）。重复靠上面两道闸挡着 ——
            # 筛帧（字幕那块没变，整帧在跑 YOLO 之前就扔了）和相似度判据
            # （跟当前这一段像就判同一句、接着往下延）。
            ying_cun = yolo_you
        elif self.yong_yolo and self.yong_changjing:
            ying_cun = changjing_bian and yolo_you
        elif self.yong_yolo:
            ying_cun = yolo_you
        elif self.yong_changjing:
            ying_cun = changjing_bian
        else:
            ying_cun = False

        # ---------- 5. 分两条路走 ----------
        # 存盘一律用裁剪后的区域图；框坐标要跟着减掉区域偏移
        pian_yi = (rx, ry)
        if self.yong_ocr:
            xin_zimu = self._zou_duan_moshi(
                quyu_zhen, kuang, ying_cun, zi_mu_xiao_shi, pian_yi
            )
        else:
            self._zou_zhu_zhen(quyu_zhen, kuang, ying_cun, pian_yi)
            xin_zimu = None

        # ---------- 6. 调试图 ----------
        if self.tiaoshi:
            self._cun_tiaoshi(
                zhen_bgr, quyu_zhen, kuang, self.shang_ocr,
                changjing_bian, zi_mu_xiao_shi,
            )

        # 这一帧 YOLO 没真跑（快速模式跳过、画面又动了一点）：画面上的框别清空，
        # 接着显示上一帧那几个，一直显示到下一次真检测出结果为止。
        # （跟随播放帧号是跳着涨的，「每 10 帧确认一次」几乎撞不上，不然框就只闪一下）
        xian_shi_kuang = kuang if yolo_pao_guo else list(self.shang_zhen_kuang)

        self.shang_zhen_kuang = list(kuang)
        # 把「字幕框那一块」存成小样，下一帧先拿它比，字没动就整帧白扔
        self.shang_kuang_kuai = (
            self._kuang_xiao_yang(quyu_zhen, kuang, (rx, ry)) if kuang else None
        )
        self.chushai_lian_tiao = 0

        # 正在讲的这一段（还没收尾）：起点 + 现在处理到哪一刻 + 现文字。
        # 界面拿它在入点先把块画上、出点跟着往后长；收尾那条一到就不发了。
        jinxing = None
        if self.dai_cun is not None:
            jinxing = (
                int(self.dai_cun["qi_zhen"] * 1000 / self.fps),
                int(self.zhen_hao * 1000 / self.fps),
                self.dai_cun.get("wenben"),
            )
        return xian_shi_kuang, xin_zimu, jinxing

    # ------------------------------------------------------------------
    # 框内小样：把「框住的那一块」缩成小图，专门用来判「这块变没变」
    # ------------------------------------------------------------------
    def _kuang_xiao_yang(self, quyu_zhen, kuang, pian_yi):
        """几个框的并集那一块，缩成 OCR_KUAI_BIAN_CHANG 宽的小灰度图

        返回 None = 没框 / 框太小，这一帧不给拦（照旧老老实实跑）。
        kuang 里的坐标是绝对像素（含区域偏移），这里减掉 pian_yi 换回区域图坐标。
        """
        if not kuang:
            return None
        h, w = quyu_zhen.shape[:2]
        rx, ry = pian_yi
        try:
            x1 = max(0, int(min(k[2][0] for k in kuang) - rx))
            y1 = max(0, int(min(k[2][1] for k in kuang) - ry))
            x2 = min(w, int(max(k[2][2] for k in kuang) - rx))
            y2 = min(h, int(max(k[2][3] for k in kuang) - ry))
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：框内小样取框失败 {cuowu}")
            return None
        if x2 - x1 < 4 or y2 - y1 < 4:
            return None
        try:
            kuai = quyu_zhen[y1:y2, x1:x2]
            xiao = cv2.resize(
                kuai,
                (OCR_KUAI_BIAN_CHANG, OCR_KUAI_BIAN_GAO),
                interpolation=cv2.INTER_AREA,
            )
            return cv2.cvtColor(xiao, cv2.COLOR_BGR2GRAY)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：框内小样缩放失败 {cuowu}")
            return None

    # ------------------------------------------------------------------
    # 画面没动？没动就把这一帧白扔掉
    # ------------------------------------------------------------------
    def _hua_mian_mei_dong(self, quyu_zhen, rx=0, ry=0):
        """这一帧是不是「白扔的」：字幕没变（大体上画面也没动）

        两档判，先用省得多的那档：

        1. 上一帧有字幕框（且面板上开着「筛帧加速」）—— 只盯「上次框住的那一块」：
           字幕没动、背景在动（人物走、镜头摇）也能拦住，这是硬字幕最常见的情形。
           为了不「一直闭着眼」，连跳「兜底帧数」那么多帧就强制放行一帧兜底。
        2. 上一帧没框（或框太小）—— 退回看整块检测区域，跟老规矩一样：
           整块纹丝没动才拦得住。

        基准取的是「上次真正处理过的那一帧」，不是紧挨着的上一帧：
        画面慢慢淡入 / 淡出（每帧只变一点点）时差异会一帧帧累加，
        累到超过阈值就重跑一次，绝不会因为"每帧都变得太少"而整句漏掉。
        """
        # ---- 第 1 档：只盯上次字幕框那一块（「筛帧加速」关了就不走这档）----
        if self.shaizhen and self.shang_zhen_kuang:
            kuai = self._kuang_xiao_yang(
                quyu_zhen, self.shang_zhen_kuang, (rx, ry)
            )
            if kuai is not None and _liang_kuai_xiangtong(
                kuai, self.shang_kuang_kuai
            ):
                self.chushai_lian_tiao += 1
                if self.chushai_lian_tiao < self.doudi_zhen:
                    return True             # 字没动：这一帧白扔
                self.chushai_lian_tiao = 0  # 连跳够了：放行一帧强制跑一次兜底
                return False
            self.chushai_lian_tiao = 0
            if kuai is not None:
                self.shang_kuang_kuai = kuai
            return False

        # ---- 第 2 档：没框，退回看整块检测区域 ----
        try:
            xiao = cv2.resize(
                quyu_zhen, (64, 64), interpolation=cv2.INTER_AREA
            )
            hui = cv2.cvtColor(xiao, cv2.COLOR_BGR2GRAY)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：静止判定失败 {cuowu}")
            return False

        jizhun = self.jingzhi_jizhun_hui
        if jizhun is None or jizhun.shape != hui.shape:
            self.jingzhi_jizhun_hui = hui
            return False
        try:
            cha = float(np.mean(cv2.absdiff(jizhun, hui))) / 255.0
        except Exception:  # noqa
            return False
        if cha < JINGZHI_CHA_YUZHI:
            return True                 # 没动：基准不动，接着跟后面比
        self.jingzhi_jizhun_hui = hui   # 动了：拿这一帧当新基准
        return False

    # ------------------------------------------------------------------
    # 路一：勾了 OCR = 硬字幕提取（按字幕段存图）
    # ------------------------------------------------------------------
    def _zou_duan_moshi(self, quyu_zhen, kuang, ying_cun,
                        zi_mu_xiao_shi, pian_yi):
        xin = None

        # OCR 去重
        wenben = None
        if self.ocr_moxing is not None and ying_cun:
            kuai = None
            tiao_ocr = False
            if self.shaizhen:
                kuai = self._kuang_xiao_yang(quyu_zhen, kuang, pian_yi)
                tiao_ocr = (
                    self.shang_ocr_jieguo is not None
                    and _liang_kuai_xiangtong(kuai, self.shang_ocr_kuai)
                )
            if tiao_ocr:
                # 框内那块跟上次真跑过 OCR 的一模一样 —— 文字必然一样，
                # 直接把上次的结果接上，这一步整个不调 OCR
                wenben, tiaoguo, bei_guolv = self.shang_ocr_jieguo
            else:
                wenben, tiaoguo, bei_guolv = self._ocr(quyu_zhen)
                if self.shaizhen:
                    # 记住这次真跑的那块图 + 它的真实结果（tiaoguo 记真实值，
                    # 别写死 True —— 写死会让「这一句后来被认全」永远进不来）
                    self.shang_ocr_kuai = kuai
                    self.shang_ocr_jieguo = (wenben, tiaoguo, bei_guolv)

            # 「跟上文重复」不再否决这一段的存在。长句整条漏就是被这一票害的：
            # 只要历史里（含最近记着的几条）有一句像它，这一段就永远起不来，
            # 十几秒从头到尾一次都不建段。现在只在「跟当前这一段比」时才作数，
            # 而且只用来判「是不是同一句」——同一句就把段接着往下延，不重开
            # （重开会被最短时长切碎丢掉）；真换了句就老老实实起新段。
            if bei_guolv:
                ying_cun = False        # 没认出字（空的 / 纯省略号）：不建段
            elif self.dai_cun is not None:
                jiu_wen = self.dai_cun.get("wenben") or ""
                xin_wen = wenben or ""
                if jiu_wen and xin_wen and _dui_bi_wenben(
                    xin_wen, jiu_wen
                ) >= self.ocr_xiangsi:
                    ying_cun = False    # 同一句：段继续往下延
                    if self.ocr_youxian_chang and _gan_jing_wenben(
                        xin_wen
                    ) > _gan_jing_wenben(jiu_wen):
                        self.dai_cun["wenben"] = wenben    # 认得更全就换上

        # 字幕消失：立刻收尾（用消失那一刻当结束时间）
        if zi_mu_xiao_shi and self.dai_cun is not None:
            duan = self._jie_duan(self.shang_ci_xiao_shi_zhen)
            if duan is not None:
                xin = duan
            self.zimao_qi_zhen = self.zhen_hao

        # 有新字幕了：先把上一句收尾，再把这一帧记成新段的起点
        if ying_cun:
            if self.dai_cun is not None:
                if self.shang_ci_xiao_shi_zhen > self.dai_cun["qi_zhen"]:
                    jie_zhen = self.shang_ci_xiao_shi_zhen
                else:
                    jie_zhen = max(self.dai_cun["qi_zhen"], self.zhen_hao - 1)
                duan = self._jie_duan(jie_zhen)
                if duan is not None:
                    xin = duan
            if self.cun_tu:
                self.dai_cun = {
                    # 新段的起点就是「看到它的这一帧」。原先用的是 zimao_qi_zhen，
                    # 那个值在「筛帧加速」走缓存那条路上不刷新，会停在上一段的起点
                    # 上 —— 时间轴于是冒出两条起止一模一样的字幕
                    "qi_zhen": int(self.zhen_hao),
                    "zhen": quyu_zhen.copy(),
                    "kuang": list(kuang),
                    "wenben": wenben,
                    "pian_yi": pian_yi,
                }
            self.shang_ci_xiao_shi_zhen = 0
            self.zimao_qi_zhen = self.zhen_hao
        return xin

    # ------------------------------------------------------------------
    # 路二：没勾 OCR = 实时推理（检测到就存一张，可跳相似帧）
    # ------------------------------------------------------------------
    def _zou_zhu_zhen(self, quyu_zhen, kuang, ying_cun, pian_yi):
        if not ying_cun or not self.cun_tu or not self.shuchu_mulu:
            return
        if self.tiao_xiangsi and not self._zhen_bu_tong(quyu_zhen):
            return
        ms = int(self.zhen_hao * 1000 / self.fps)
        self._cun_yi_zhang(quyu_zhen, kuang, None, ms, ms, pian_yi)
        self.shang_cun_zhen = quyu_zhen.copy()

    def _zhen_bu_tong(self, zhen):
        """和上一张存下来的帧比，差得够多才返回 True（照搬实时推理的 0.02 阈值）"""
        if self.shang_cun_zhen is None:
            return True
        try:
            xin = cv2.resize(zhen, (64, 64))
            jiu = cv2.resize(self.shang_cun_zhen, (64, 64))
            cha = cv2.absdiff(
                cv2.cvtColor(xin, cv2.COLOR_BGR2GRAY),
                cv2.cvtColor(jiu, cv2.COLOR_BGR2GRAY),
            )
            return float(np.sum(cha)) / (64 * 64 * 255) > ZHEN_CHA_YUZHI
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：帧差计算失败 {cuowu}")
            return True

    def jie_shu(self):
        """视频跑完了：把最后一段收尾"""
        if self.dai_cun is None:
            return None
        return self._jie_duan(self.zhen_hao)

    # ------------------------------------------------------------------
    # 场景检测
    # ------------------------------------------------------------------
    def _changjing(self, quyu_zhen):
        if not self.yong_changjing:
            return True
        if self.zhen_hao % self.jiance_jiange != 0:
            return False
        gray = cv2.cvtColor(quyu_zhen, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (128, 64))
        if self.shang_hui is None:
            self.shang_hui = small
            self.zimao_qi_zhen = self.zhen_hao
            return True
        cha = cv2.absdiff(self.shang_hui, small)
        bilv = float(np.mean(cha)) / 255.0
        # 阈值越大越敏感：1 -> 差 10% 才算变；100 -> 差 0.1% 就算变
        xuqiu = 0.10 - (self.changjing_yuzhi / 100.0) * 0.099
        if bilv > xuqiu:
            self.shang_hui = small
            return True
        return False

    # ------------------------------------------------------------------
    # 检测
    # ------------------------------------------------------------------
    def _jiance(self, quyu_zhen, rx, ry):
        """跑一次检测，返回 [(类别名, 分数, 绝对像素框), ...]

        走的是和 _OnnxYoloWrapper 完全一样的三步（preprocess / inference /
        postprocess），只是不借它的壳 —— 它的 boxes 只留了框的个数，
        类别和分数拿不到，画框和写 JSON 都不够用。

        postprocess 返回 (bbox, class_ids, scores, masks, keypoints)，
        其中 bbox 已经被 scale_boxes 换算回「传进去那张图」的坐标。
        """
        kuang = []
        m = self.moxing
        if m is None:
            return kuang
        try:
            m.conf_thres = self.zhixin_du
            m.filter_classes = self.leibie_id or None
            blob = m.preprocess(quyu_zhen, upsample_mode="letterbox")
            shuchu = m.inference(blob)
            jieguo = m.postprocess(shuchu)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：检测失败 {cuowu}")
            return kuang

        if not jieguo or len(jieguo) < 3:
            return kuang
        quan, lei, fen = jieguo[0], jieguo[1], jieguo[2]
        if quan is None or len(quan) == 0:
            return kuang
        try:
            quan = np.asarray(quan, dtype=np.float64)
            lei = np.asarray(lei).reshape(-1)
            fen = np.asarray(fen, dtype=np.float64).reshape(-1)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：检测结果解不开 {cuowu}")
            return kuang

        for i in range(len(quan)):
            x1, y1, x2, y2 = (float(v) for v in quan[i][:4])
            lei_id = int(lei[i]) if i < len(lei) else -1
            mingzi = self.leibie_ming.get(lei_id, str(lei_id))
            fenshu = float(fen[i]) if i < len(fen) else 0.0
            kuang.append(
                (mingzi, fenshu, (x1 + rx, y1 + ry, x2 + rx, y2 + ry))
            )
        return kuang

    # ------------------------------------------------------------------
    # OCR
    # ------------------------------------------------------------------
    def _ocr(self, quyu_zhen):
        """返回 (文字, 是否跳过, 是否被规则过滤)"""
        try:
            jieguo = self.ocr_moxing.ocr(quyu_zhen)
        except Exception as cuowu:  # noqa
            logger.warning(f"字幕提取：OCR 失败 {cuowu}")
            return None, False, False

        wenben = ""
        if jieguo and jieguo[0]:
            juzi = [
                x[1][0] if isinstance(x[1], tuple) else x[1]
                for x in jieguo[0]
            ]
            wenben = " ".join(juzi)

        ganjing = wenben.replace(" ", "").replace("　", "").strip()
        if not ganjing:
            self.shang_ocr = ""
            return wenben, True, True

        # 纯省略号（「......」「…」「。。。」）不算字幕
        kuohao = r"[「」『』【】〖〗《》〈〉（）\(\)\[\]{}\s]"
        qu_kuohao = re.sub(kuohao, "", ganjing)
        if qu_kuohao and re.match(r"^[\.。…·\・\･]+$", qu_kuohao):
            self.shang_ocr = wenben
            return wenben, True, True

        # 用户自定义过滤规则
        for guize in self.ocr_guolv:
            try:
                if re.match(guize, ganjing):
                    self.shang_ocr = wenben
                    return wenben, True, True
            except re.error:
                continue

        # 相似度去重
        xiangsi = (
            _dui_bi_wenben(wenben, self.shang_ocr) if self.shang_ocr else 0.0
        )
        zui_gao = xiangsi
        mingzhong = -1
        pi_pei = self.shang_ocr
        for xu, jiu in enumerate(self.jinqi_wenben):
            xd = _dui_bi_wenben(wenben, jiu)
            if xd > zui_gao:
                zui_gao = xd
                mingzhong = xu
                pi_pei = jiu

        if zui_gao >= self.ocr_xiangsi:
            if self.ocr_youxian_chang:
                chang = _gan_jing_wenben(wenben)
                jiu_chang = _gan_jing_wenben(pi_pei)
                if chang > jiu_chang:
                    # 这句更长，替换掉之前那条
                    if mingzhong >= 0:
                        jiu_wen = self.jinqi_wenben[mingzhong]
                        self.jinqi_wenben[mingzhong] = wenben
                        for i, (_q, _z, t) in enumerate(self.zimu_liebiao):
                            if t == jiu_wen:
                                self.zimu_liebiao[i] = (_q, _z, wenben)
                                break
                    elif self.zimu_liebiao:
                        q, z, jiu_wen = self.zimu_liebiao[-1]
                        if _dui_bi_wenben(jiu_wen, self.shang_ocr) >= self.ocr_xiangsi:
                            self.zimu_liebiao[-1] = (q, z, wenben)
                    self.shang_ocr = wenben
                    return wenben, True, False
            return wenben, True, False

        self.shang_ocr = wenben
        self.zimao_qi_zhen = self.zhen_hao
        return wenben, False, False

    # ------------------------------------------------------------------
    # 收尾一段：存图 + 存 JSON + 出 SRT 条目
    # ------------------------------------------------------------------
    def _jie_duan(self, jie_zhen):
        """把 dai_cun 这一段封口

        返回 None                  = 这一段不要（太短 / 没文字）
        返回 (起, 止, 文字)         = 新增一条字幕
        返回 (起, 止, 文字, True)   = 并进上一条（上一条的时间 / 文字要一起改）
        """
        if self.dai_cun is None:
            return None
        qi_zhen = int(self.dai_cun["qi_zhen"])
        jie_zhen = max(qi_zhen, int(jie_zhen))
        qi_ms = int(qi_zhen * 1000 / self.fps)
        zhi_ms = int(jie_zhen * 1000 / self.fps)
        chang = zhi_ms - qi_ms
        zhen = self.dai_cun["zhen"]
        kuang = self.dai_cun["kuang"]
        wenben = self.dai_cun["wenben"]
        pian_yi = self.dai_cun.get("pian_yi", (0, 0))
        self.dai_cun = None

        if chang < ZIMU_ZUI_DUAN_MIAO:
            # 太短，基本是误检或字幕淡出
            return None

        # 跟刚记下的上一条挨着、文字又像 —— 那就是同一句被拆成了两段
        # （中途有一帧没接上），并回上一条，别在时间轴上出两条。
        # 「断开」按这一段的起点减上一条的终点算；断太久就说明真是两句台词，不并。
        if self.yong_ocr and wenben and self.zimu_liebiao:
            shang_qi, shang_zhi, shang_wen = self.zimu_liebiao[-1]
            if (
                shang_wen
                and qi_ms - shang_zhi <= HEBING_JIAN_GE_MS
                and _dui_bi_wenben(wenben, shang_wen) >= self.ocr_xiangsi
            ):
                he_zhi = max(shang_zhi, zhi_ms)
                # 文字取更全的那条（长的），跟「优先长」那个开关一个取向
                he_wen = (
                    wenben
                    if _gan_jing_wenben(wenben) >= _gan_jing_wenben(shang_wen)
                    else shang_wen
                )
                self.zimu_liebiao[-1] = (shang_qi, he_zhi, he_wen)
                # 最近文字也跟着换，不然下一条还会拿旧的去比
                if self.jinqi_wenben and self.jinqi_wenben[-1] == shang_wen:
                    self.jinqi_wenben[-1] = he_wen
                return (shang_qi, he_zhi, he_wen, True)

        if self.cun_tu and self.shuchu_mulu and zhen is not None:
            self._cun_yi_zhang(zhen, kuang, wenben, qi_ms, zhi_ms, pian_yi)

        if self.yong_ocr and wenben:
            self.zimu_liebiao.append((qi_ms, zhi_ms, wenben))
            self.jinqi_wenben.append(wenben)
            if len(self.jinqi_wenben) > ZIMU_ZHUI_SHU:
                self.jinqi_wenben.pop(0)
            self.zimu_you_shuchu = True
            return (qi_ms, zhi_ms, wenben)
        elif self.yong_ocr:
            # 没识别出文字，也把位置记下来（字幕块照样显示）
            return None
        return None

    def _cun_yi_zhang(self, zhen, kuang, wenben, qi_ms, zhi_ms,
                      pian_yi=(0, 0)):
        """存一张图 + 同名 JSON（图是裁剪后的区域图，框坐标相对这张图）"""
        gao, kuan = zhen.shape[:2]
        if kuan <= 0 or gao <= 0:
            return
        mingzi = _zimu_wenjian_ming(qi_ms, zhi_ms, kuan, gao)
        tu_lu = osp.join(self.shuchu_mulu, f"{mingzi}.jpeg")
        json_lu = osp.join(self.shuchu_mulu, f"{mingzi}.json")

        # --- 图 ---
        try:
            cheng, huanchong = cv2.imencode(
                ".jpg", zhen,
                [int(cv2.IMWRITE_JPEG_QUALITY), TUPIAN_ZHILIANG],
            )
            if not cheng:
                logger.error("字幕提取：图片编码失败，这一段不存")
                return
            # 用 tofile 写：cv2.imwrite 遇到中文目录会静默失败
            huanchong.tofile(tu_lu)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：存图失败 {cuowu}")
            return

        # --- JSON ---
        # OCR 文字写在每个框自己的 description 里（软件的规矩：一个框一句）
        zi = str(wenben) if wenben else None
        px, py = int(pian_yi[0]), int(pian_yi[1])
        xingzhuang = []
        for ming, fen, (x1, y1, x2, y2) in kuang or []:
            x1 = max(0.0, min(float(x1) - px, float(kuan)))
            x2 = max(0.0, min(float(x2) - px, float(kuan)))
            y1 = max(0.0, min(float(y1) - py, float(gao)))
            y2 = max(0.0, min(float(y2) - py, float(gao)))
            xingzhuang.append(
                {
                    "kie_linking": [],
                    "label": str(ming),
                    "score": float(fen),
                    "points": [
                        [x1, y1], [x2, y1], [x2, y2], [x1, y2],
                    ],
                    "group_id": None,
                    "description": zi,
                    "translation": "",
                    "difficult": False,
                    "shape_type": "rectangle",
                    "flags": {},
                    "attributes": {},
                    "is_edited": False,
                    "is_manually_locked": False,
                }
            )

        neirong = {
            "version": JIAO_BEN_HAO,
            "flags": {},
            "shapes": xingzhuang,
            "imagePath": osp.basename(tu_lu),
            "imageData": None,
            "imageHeight": int(gao),
            "imageWidth": int(kuan),
            "manually_edited": RENGONG_BIANJI,
            "description": "",
        }
        try:
            import json

            with open(json_lu, "w", encoding="utf-8") as f:
                json.dump(neirong, f, ensure_ascii=False, indent=2)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：存 JSON 失败 {cuowu}")

        self.yi_cun += 1

    # ------------------------------------------------------------------
    # 调试图
    # ------------------------------------------------------------------
    def _cun_tiaoshi(self, zhen, quyu_zhen, kuang, wenben,
                     changjing_bian, zi_mu_xiao_shi):
        try:
            ms = int(self.zhen_hao * 1000 / self.fps)
            jichu = _zhengshu_biao(ms)

            if kuang:
                mulu = self.shuchu_mulu + "_调试_检测"
                os.makedirs(mulu, exist_ok=True)
                tu = zhen.copy()
                for ming, fen, (x1, y1, x2, y2) in kuang:
                    cv2.rectangle(
                        tu, (int(x1), int(y1)), (int(x2), int(y2)),
                        (0, 255, 0), 2,
                    )
                    cv2.putText(
                        tu, f"{ming} {fen:.2f}", (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                    )
                cv2.imwrite(osp.join(mulu, f"{jichu}.jpg"), tu)

            if changjing_bian and self.yong_changjing:
                mulu = self.shuchu_mulu + "_调试_场景"
                os.makedirs(mulu, exist_ok=True)
                cv2.imwrite(osp.join(mulu, f"{jichu}.jpg"), zhen)

            if wenben:
                mulu = self.shuchu_mulu + "_调试_OCR"
                os.makedirs(mulu, exist_ok=True)
                with open(
                    osp.join(mulu, f"{jichu}.txt"), "w", encoding="utf-8"
                ) as f:
                    f.write(f"OCR: {wenben}\n")
        except Exception as cuowu:  # noqa
            logger.warning(f"字幕提取：写调试文件失败 {cuowu}")

    # ------------------------------------------------------------------
    # 收尾：写 SRT / ASS
    # ------------------------------------------------------------------
    def xie_zimu_wenjian(self, shuchu_mulu):
        """写 SRT 和 ASS（放在输出文件夹外面，与它同级，沿用旧规则）"""
        if not self.zimu_liebiao:
            return []
        from anylabeling.views.labeling.utils.video import (
            ASS_TEMPLATE,
            format_ass_time,
            format_srt_time,
        )

        ming = osp.basename(shuchu_mulu)
        xie_le = []

        srt_lu = osp.join(osp.dirname(shuchu_mulu), f"{ming}.srt")
        try:
            with open(srt_lu, "w", encoding="utf-8") as f:
                for xu, (qi, zhi, wenben) in enumerate(self.zimu_liebiao, 1):
                    f.write(f"{xu}\n")
                    f.write(
                        f"{format_srt_time(qi)} --> {format_srt_time(zhi)}\n"
                    )
                    f.write(f"{wenben}\n\n")
            xie_le.append(srt_lu)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：写 SRT 失败 {cuowu}")

        ass_lu = osp.join(osp.dirname(shuchu_mulu), f"{ming}.ass")
        try:
            with open(ass_lu, "w", encoding="utf-8-sig") as f:
                f.write(ASS_TEMPLATE)
                for _xu, (qi, zhi, wenben) in enumerate(self.zimu_liebiao, 1):
                    f.write(
                        f"Dialogue: 0,{format_ass_time(qi)},"
                        f"{format_ass_time(zhi)},Default,,0,0,0,,{wenben}\n"
                    )
            xie_le.append(ass_lu)
        except Exception as cuowu:  # noqa
            logger.error(f"字幕提取：写 ASS 失败 {cuowu}")

        return xie_le


# =====================================================================
# 跑法一：跟随播放（主线程取到帧就丢进来，只处理最新一帧）
# =====================================================================
class TuiliXiancheng(QtCore.QThread):
    """跟着播放跑推理。槽位只留最新一帧，跑不过来自然丢帧，画面不卡。"""

    # 帧号, 框列表, 刚完成的字幕段或 None, 正在讲的这一段或 None
    jieguo = pyqtSignal(int, object, object, object)

    def __init__(self, chuliqi, parent=None):
        super().__init__(parent)
        self.chuli = chuliqi
        self._suo = QtCore.QMutex()
        self._zui_xin = None
        self._yunxing = True

    def fang_zhen(self, zhen, zhen_hao):
        """主线程调用：把最新一帧放进槽位（旧的直接扔掉）"""
        with QtCore.QMutexLocker(self._suo):
            self._zui_xin = (zhen, int(zhen_hao))

    def run(self):
        logger.info("视频工作台：实时推理线程启动")
        while self._yunxing:
            with QtCore.QMutexLocker(self._suo):
                zui = self._zui_xin
                self._zui_xin = None
            if zui is None:
                self.msleep(KONGXIAN_HAO_MIAO)
                continue
            try:
                kuang, xin, jinxing = self.chuli.chuli(zui[0], zui[1])
            except Exception as cuowu:  # noqa
                logger.error(f"视频工作台：单帧处理失败 {cuowu}")
                continue
            self.jieguo.emit(zui[1], kuang, xin, jinxing)
        logger.info("视频工作台：实时推理线程结束")

    def tingzhi(self):
        self._yunxing = False
        self.wait(3000)


# =====================================================================
# 跑法二：全片扫描（自己开 cap 全速读帧，不播放）
# =====================================================================
class SaomiaoXiancheng(QtCore.QThread):
    """整条视频扫一遍。走的是和跟随播放同一份处理逻辑。"""

    jindu = pyqtSignal(int, int, int)          # 当前帧, 总帧, 已存张数
    huamian = pyqtSignal(object, int, object)  # RGB帧, 帧号, 框列表（让画面跟着走）
    # 帧号, 框列表, 刚完成的字幕段或 None, 正在讲的这一段或 None
    jieguo = pyqtSignal(int, object, object, object)
    jieshu = pyqtSignal(bool, str, object)     # 成功?, 说明, 写出的文件列表

    def __init__(self, lujing, chuliqi, xie_srt, hua_mian_bu_dong=False,
                 parent=None):
        super().__init__(parent)
        self.lujing = lujing
        self.chuli = chuliqi
        self.xie_srt = bool(xie_srt)
        self.hua_mian_bu_dong = bool(hua_mian_bu_dong)   # True = 扫描时画面静止
        self._yunxing = True

    def tingzhi(self):
        self._yunxing = False
        self.wait(5000)

    def run(self):
        logger.info(f"视频工作台：开始全片扫描 {self.lujing}")
        cap = cv2.VideoCapture(self.lujing)
        if not cap.isOpened():
            cap.release()
            self.jieshu.emit(False, "打不开这个视频", [])
            return

        zhen_hao = 0
        shang_bao = 0.0
        cuo_wu = ""
        zui_hou = None          # 最后一帧，跑完钉在画面上
        try:
            while self._yunxing:
                cheng, zhen = cap.read()
                if not cheng or zhen is None:
                    break
                try:
                    kuang, xin, jinxing = self.chuli.chuli(zhen, zhen_hao)
                except Exception as cuowu:  # noqa
                    logger.error(f"视频工作台：第 {zhen_hao} 帧处理失败 {cuowu}")
                    kuang, xin, jinxing = [], None, None
                zui_hou = (zhen, zhen_hao, kuang)
                if xin is not None:
                    self.jieguo.emit(zhen_hao, kuang, xin, jinxing)

                xian = time.perf_counter()
                if xian - shang_bao >= JINDU_JIAN_GE_HAO_MIAO / 1000.0:
                    shang_bao = xian
                    self.jindu.emit(zhen_hao, self.chuli.zong_zhen,
                                    self.chuli.yi_cun)
                    # 正在讲的这一段也顺手发一次（跟进度一个节拍）：界面把块先
                    # 画上、跟着往后长。只发「正在讲的」，收尾那条走上面那行
                    if jinxing is not None:
                        self.jieguo.emit(zhen_hao, kuang, None, jinxing)
                    # 顺手把这一帧丢给界面显示（转成 RGB，界面直接贴）
                    # 勾了"画面静止"就不发：省掉整图转 RGB + 跨线程递给界面重画
                    if not self.hua_mian_bu_dong:
                        try:
                            self.huamian.emit(
                                cv2.cvtColor(zhen, cv2.COLOR_BGR2RGB),
                                zhen_hao, kuang,
                            )
                        except Exception:  # noqa
                            pass
                zhen_hao += 1
        except Exception as cuowu:  # noqa
            cuo_wu = str(cuowu)
            logger.exception(f"视频工作台：扫描出错 {cuowu}")
        finally:
            cap.release()

        # 跑完了把最后一帧钉在画面上（节流可能刚好错过它）
        if zui_hou is not None:
            try:
                self.huamian.emit(
                    cv2.cvtColor(zui_hou[0], cv2.COLOR_BGR2RGB),
                    zui_hou[1], zui_hou[2],
                )
            except Exception:  # noqa
                pass

        # 最后一段收尾
        try:
            xin = self.chuli.jie_shu()
            if xin is not None:
                self.jieguo.emit(max(0, zhen_hao - 1), [], xin, None)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：收尾失败 {cuowu}")

        # 写 SRT / ASS
        wenjian = []
        if self.xie_srt and self.chuli.shuchu_mulu:
            try:
                wenjian = self.chuli.xie_zimu_wenjian(self.chuli.shuchu_mulu)
            except Exception as cuowu:  # noqa
                logger.error(f"视频工作台：写字幕文件失败 {cuowu}")

        if cuo_wu:
            self.jieshu.emit(False, f"扫描中断：{cuo_wu}", wenjian)
        elif not self._yunxing:
            self.jieshu.emit(True, "已停止", wenjian)
        else:
            self.jieshu.emit(True, "扫描完成", wenjian)
        logger.info(
            f"视频工作台：扫描结束，共 {zhen_hao} 帧，存了 {self.chuli.yi_cun} 张"
        )


# =====================================================================
# 改一条字幕的文字（双击硬字幕列表弹的就是它）
# =====================================================================
class ZimuBianjiDialog(QtWidgets.QDialog):
    def __init__(self, qi_ms, zhi_ms, wenben, parent=None):
        super().__init__(parent)
        self.setWindowTitle("编辑字幕")
        self.setMinimumWidth(480)

        bu = QtWidgets.QVBoxLayout(self)
        bu.setContentsMargins(14, 12, 14, 12)
        bu.setSpacing(8)

        shi = QtWidgets.QLabel(
            f"{_shi_jian_wenben(qi_ms)}  →  {_shi_jian_wenben(zhi_ms)}"
        )
        shi.setObjectName("YsgHint")
        bu.addWidget(shi)

        self.bianji_kuang = QtWidgets.QPlainTextEdit()
        self.bianji_kuang.setPlainText(str(wenben or ""))
        self.bianji_kuang.setMinimumHeight(150)
        bu.addWidget(self.bianji_kuang, 1)

        an = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        an.button(QtWidgets.QDialogButtonBox.Ok).setText("确定")
        an.button(QtWidgets.QDialogButtonBox.Cancel).setText("取消")
        an.accepted.connect(self.accept)
        an.rejected.connect(self.reject)
        bu.addWidget(an)

        self.bianji_kuang.selectAll()
        self.bianji_kuang.setFocus()

    def wenben(self):
        return self.bianji_kuang.toPlainText()


def bianji_zimu(parent, qi_ms, zhi_ms, wenben):
    """弹框改一条字幕；改了返回新文字（空串 = 清空），没改返回 None"""
    dlg = ZimuBianjiDialog(qi_ms, zhi_ms, wenben, parent)
    if dlg.exec_() != QtWidgets.QDialog.Accepted:
        return None
    xin = dlg.wenben()
    if xin == str(wenben or ""):
        return None
    return xin


# =====================================================================
# 下块：OCR 的时间轴 + 字幕列表
# =====================================================================
class ZimuMianban(QtWidgets.QWidget):
    """OCR 结果：上面一条整片时间轴（字幕块），下面字幕文字列表"""

    tiaozheng = pyqtSignal(int)     # 请求跳到某个 ms（任意位置）
    # 请求跳到某条字幕的开头（块头，认帧按 AEG 的 START 认）
    zimu_qi_tiao = pyqtSignal(int)
    xuan_zhong = pyqtSignal(int)    # 选中了第几条字幕（-1 = 取消）
    zimu_xiugai = pyqtSignal(int, str)  # 第几条的文字被改了 -> 外面同步

    def __init__(self, parent=None):
        super().__init__(parent)
        bu = QtWidgets.QVBoxLayout(self)
        bu.setContentsMargins(12, 10, 12, 10)
        bu.setSpacing(6)

        ding = QtWidgets.QHBoxLayout()
        ding.setSpacing(6)
        ding.addWidget(_biaoti_wenben("硬字幕提取"))
        ding.addStretch(1)
        self.shu_wenben = QtWidgets.QLabel("0 条")
        self.shu_wenben.setObjectName("YsgHint")
        ding.addWidget(self.shu_wenben)
        bu.addLayout(ding)

        self.zhou = ZimuZhou()
        self.zhou.tiaozheng.connect(self.tiaozheng.emit)
        self.zhou.zimu_qi_tiao.connect(self.zimu_qi_tiao.emit)
        bu.addWidget(self.zhou, 0)

        self.liebiao = QtWidgets.QListWidget()
        self.liebiao.setStyleSheet(_ys_liebiao())
        self.liebiao.setAlternatingRowColors(False)
        self.liebiao.setToolTip("单击 = 选中这一段；双击 = 改这段的文字")
        self.liebiao.itemDoubleClicked.connect(self._shuang_ji)
        self.liebiao.currentRowChanged.connect(self._xuan_zhong_bian)
        bu.addWidget(self.liebiao, 1)

        self._zimu = []
        # 数据版本号：字幕动过一次就 +1。播放时外面每帧都要整份字幕，
        # 靠它判断要不要重新拷（版本没变就直接用上一份，几百条时每帧全表
        # 拷贝白等）
        self._ban = 0
        # 每条的字段（样式 / 说话人 / 层 / 边距 / 特效 / 注释）：键是那条文字时间
        # 三元组。整份列表换来换去（排序 / 删除 / 合并）时按内容跟着搬，见 _fu_ban。
        self._fu = {}
        self.zidong_tiao = True  # 列表里点一条 -> 画面跟不跟着跳（外面那个开关定）

    # ---- 外部接口 ----
    def shezhi_zidong_tiao(self, kai):
        """「选中字幕时画面跟着跳」开关（照 AEG）：关了 = 点列表只选中，画面不动"""
        self.zidong_tiao = bool(kai)

    def shezhi_shichang(self, ms):
        self.zhou.shezhi_shichang(ms)

    def shezhi_bofangtou(self, ms):
        self.zhou.shezhi_bofangtou(ms)

    def qingkong(self):
        self._zimu = []
        self._ban += 1
        self._fu = {}
        self.liebiao.clear()
        self.zhou.qingkong()
        self.shu_wenben.setText("0 条")

    def tianjia_zimu(self, qi_ms, zhi_ms, wenben):
        """新建一条：按时间插到该在的位置（不是一律堆在最后一行）

        返回插在第几行，外面好把时间轴、字幕编辑列表那几处对齐。
        原来选中的那条按"内容"重新认一遍，插在前面也不会串行。
        """
        hang = self.liebiao.currentRow()
        jiu = self._zimu[hang] if 0 <= hang < len(self._zimu) else None
        tiao = (int(qi_ms), int(zhi_ms), str(wenben or ""))
        wei = zimu_charu_weizhi(self._zimu, tiao[0], tiao[1])
        self._zimu.insert(wei, tiao)
        self._ban += 1
        self._shuaxin()
        if jiu is not None:
            try:
                self.shezhi_xuan_zhong(self._zimu.index(jiu))
            except ValueError:      # 原来那条已经不在表里了
                pass
        return wei

    def charu_zimu(self, wei, qi_ms, zhi_ms, wenben, shuaxin=True):
        """按指定行号插一条（遮盖矢量图要插在它盖的那条前面 —— 同层靠先后压住）

        跟 tianjia_zimu 一个做法，只是位置不由时间算，是外面指定的。
        shuaxin=False：只动数据、不重建左侧列表。批量插（几百条一起设发光）
        时每条都重建一次整表，窗口会直接卡死；批量收尾时外面统一刷一次。
        """
        wei = max(0, min(int(wei), len(self._zimu)))
        if not shuaxin:
            self._zimu.insert(wei, (int(qi_ms), int(zhi_ms), str(wenben or "")))
            self._ban += 1
            return wei
        hang = self.liebiao.currentRow()
        jiu = self._zimu[hang] if 0 <= hang < len(self._zimu) else None
        self._zimu.insert(wei, (int(qi_ms), int(zhi_ms), str(wenben or "")))
        self._ban += 1
        self._shuaxin()
        if jiu is not None:
            try:
                self.shezhi_xuan_zhong(self._zimu.index(jiu))
            except ValueError:      # 原来那条已经不在表里了
                pass
        return wei

    def shezhi_zimu(self, zimu):
        xin = [tuple(x) for x in (zimu or [])]
        self._fu_ban(xin)
        self._zimu = xin
        self._ban += 1
        self._shuaxin()

    def zimu_shu(self):
        return len(self._zimu)

    def zimu_ban(self):
        """字幕数据版本号（动过一次 +1）：外面缓存整份字幕时靠它判断要不要重拷"""
        return self._ban

    def zimu_liebiao(self):
        """整份字幕（外面拿去做同步用）"""
        return list(self._zimu)

    def zimu_zai_ms(self, ms):
        """这个时刻落在哪一条上 -> (起, 止, 文字)；没有就 None"""
        try:
            ms = int(ms)
        except (TypeError, ValueError):
            return None
        for qi, zhi, wenben in self._zimu:
            if qi <= ms <= zhi:
                return (qi, zhi, wenben)
        return None

    def zimu_xu_zai_ms(self, ms):
        """这个时刻落在第几条上（带序号的 zimu_zai_ms）；没落在任何一条上给 -1

        「播放头选中」用：播放头压着的到底是哪一条。
        """
        try:
            ms = int(ms)
        except (TypeError, ValueError):
            return -1
        for i, (qi, zhi, _wenben) in enumerate(self._zimu):
            if int(qi) <= ms <= int(zhi):
                return i
        return -1

    def gai_zimu(self, xu, wenben):
        """就地改第 xu 条的文字（列表 + OCR 小时间轴一起刷）"""
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        qi, zhi, _jiu = self._zimu[xu]
        jiu = self._zimu[xu]
        self._zimu[xu] = (qi, zhi, str(wenben or ""))
        self._fu_ban_dan(jiu, self._zimu[xu])
        self._shuaxin()

    def gai_zimu_wenben(self, xu, wenben, hua=True):
        """只改文字，不重建列表

        字幕编辑区每敲一个字都走这儿，重建整个列表太费（几十上百条会卡）。
        hua=False：只改数据（文字 + 字段跟着键走），不碰列表项和小时间轴 ——
        批量改（几百条一起设发光）时每条都去 setText / setToolTip 一遍，收尾
        反正要整表重建，纯白等；而且批量时中间插过条，列表项跟下标已经错位，
        逐条刷反而刷错行。最后外面统一刷一次（shezhi_zimu）就好。
        """
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        qi, zhi, jiu = self._zimu[xu]
        wenben = str(wenben or "")
        if wenben == jiu:
            return
        lao = self._zimu[xu]
        self._zimu[xu] = (qi, zhi, wenben)
        self._ban += 1
        self._fu_ban_dan(lao, self._zimu[xu])
        if not hua:
            return
        xiang = self.liebiao.item(xu)
        if xiang is not None:
            xiang.setText(f"[{_shi_jian_wenben(qi)}]  {wenben}")
            xiang.setToolTip(
                f"{_shi_jian_wenben(qi)} → {_shi_jian_wenben(zhi)}\n{wenben}"
            )
        self.zhou.update()

    def gai_zimu_shijian(self, xu, qi_ms, zhi_ms, shuaxin=True):
        """就地改第 xu 条的起止时间（列表里的时间、小时间轴的块一起刷）

        shuaxin=False：只改数据，不重建左侧列表。批量改几十块时每条都重建一次
        整表（几百行）会卡很久，调用方循环完自己刷一次就行。
        """
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        _qi, _zhi, wenben = self._zimu[xu]
        qi_ms = max(0, int(qi_ms))
        zhi_ms = max(0, int(zhi_ms))
        if zhi_ms < qi_ms:
            qi_ms, zhi_ms = zhi_ms, qi_ms
        lao = self._zimu[xu]
        self._zimu[xu] = (qi_ms, zhi_ms, wenben)
        # 版本号必须跟着涨：画面那层按 zimu_ban() 判断要不要重取列表，漏了这一行
        # 就还在用改之前那份时间算"这一帧该不该显示"，表现是拖完时间轴的头几帧
        # 字幕不出现（走到旧起点的位置才冒出来）
        self._ban += 1
        self._fu_ban_dan(lao, self._zimu[xu])
        if shuaxin:
            self._shuaxin()

    # ---- 每条的字段（样式 / 说话人 / 层 / 边距 / 特效 / 注释）----
    def hang_fu(self, xu):
        """第 xu 条的字段；没设过给空表（外面拿它当"照原样"用）"""
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return {}
        return dict(self._fu.get(tuple(self._zimu[xu])) or {})

    def shezhi_hang_fu(self, xu, fu):
        """给第 xu 条设字段（外面工具栏改的）"""
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        self._fu[tuple(self._zimu[xu])] = dict(fu or {})

    def hang_fu_liebiao(self):
        """整份字段表，跟 zimu_liebiao 一一对应（写 ASS 时要用）"""
        return [dict(self._fu.get(tuple(z)) or {}) for z in self._zimu]

    def fujia_biao(self):
        """整份字段表（键是那一行的内容）：撤销 / 重做存档用，拷一份走"""
        return {tuple(k): dict(v) for k, v in self._fu.items()}

    def shezhi_fujia_biao(self, biao):
        """把整份字段表换回去（撤销 / 重做用）"""
        self._fu = {tuple(k): dict(v) for k, v in (biao or {}).items()}

    def _fu_ban_dan(self, lao, xin):
        """一条的键变了（改文字 / 改时间）：字段跟着挪过去"""
        if tuple(lao) == tuple(xin):
            return
        fu = self._fu.pop(tuple(lao), None)
        if fu:
            self._fu[tuple(xin)] = fu

    def _fu_ban(self, xin):
        """整份列表换掉：按内容把字段搬到新表上（排序 / 删除 / 合并都走这儿）

        起点是**现在全部**字段，不是"现在列表里还剩的那几条"：撤销把删掉的几条
        摆回来时，那几条这会儿还不在列表里，只按现存列表去捞就把它们的字段丢了
        —— 撤销回来全成 Default。反正最后只留 xin 里有的内容，多出来的自然丢掉。
        """
        jiu = {tuple(k): dict(v) for k, v in self._fu.items() if v}
        self._fu = {}
        for z in xin:
            if tuple(z) in jiu:
                self._fu[tuple(z)] = dict(jiu[tuple(z)])

    def shezhi_xuan_zhong(self, xu):
        """外部（时间轴点了块）选中第几条：列表跟着选中并滚到可见"""
        xu = int(xu)
        if xu < 0 or xu >= len(self._zimu):
            self.liebiao.blockSignals(True)
            self.liebiao.setCurrentRow(-1)
            self.liebiao.blockSignals(False)
            self.zhou.shezhi_xuan_zhong(-1)
            return
        if self.liebiao.currentRow() != xu:
            self.liebiao.blockSignals(True)
            self.liebiao.setCurrentRow(xu)
            self.liebiao.blockSignals(False)
            xiang = self.liebiao.item(xu)
            if xiang is not None:
                self.liebiao.scrollToItem(
                    xiang, QtWidgets.QAbstractItemView.EnsureVisible
                )
        self.zhou.shezhi_xuan_zhong(xu)

    # ---- 内部 ----
    def _xuan_zhong_bian(self, hang):
        """列表里点了某一条 -> 通知外面（底部时间轴跟着定位）+ 播放头跳过去"""
        if hang < 0 or hang >= len(self._zimu):
            return
        self.zhou.shezhi_xuan_zhong(hang)
        self.xuan_zhong.emit(hang)
        if self.zidong_tiao:
            # 「选中字幕时画面跟着跳」关掉时：只选中，播放头和画面都不动
            self.zimu_qi_tiao.emit(int(self._zimu[hang][0]))

    def _shuaxin(self):
        self.zhou.shezhi_zimu(self._zimu)
        jiu = self.liebiao.currentRow()
        self.liebiao.blockSignals(True)
        self.liebiao.clear()
        for qi, zhi, wenben in self._zimu:
            chun = _chun_wen(wenben)
            xiang = QtWidgets.QListWidgetItem(
                f"[{_shi_jian_wenben(qi)}]  {chun}"
            )
            xiang.setData(Qt.UserRole, qi)
            xiang.setToolTip(
                f"{_shi_jian_wenben(qi)} → {_shi_jian_wenben(zhi)}\n{chun}"
            )
            self.liebiao.addItem(xiang)
        if 0 <= jiu < len(self._zimu):
            self.liebiao.setCurrentRow(jiu)
        self.liebiao.blockSignals(False)
        self.shu_wenben.setText(f"{len(self._zimu)} 条")

    def _shuang_ji(self, xiang):
        if xiang is None:
            return
        self.bianji(self.liebiao.row(xiang))

    def bianji(self, xu):
        """双击某一条 -> 弹框改文字；改完更新自己并往外发信号"""
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        qi, zhi, wenben = self._zimu[xu]
        xin = bianji_zimu(self, qi, zhi, wenben)
        if xin is None:
            return
        self.gai_zimu(xu, xin)
        self.zimu_xiugai.emit(xu, xin)


# =====================================================================
# 字幕编辑：上=字幕列表，下=编辑区
# =====================================================================
class _AssGaoliang(QtGui.QSyntaxHighlighter):
    """编辑区里的代码分色（照 AEG 的 SubsTextEditCtrl 那套）

    AEG 把花括号、反斜杠、标签名、参数各画一种颜色，一眼就能看出哪段是标签、
    标签叫什么名字。这里照抄那份分法：

        {   }       括号       灰
        (   )   ,   小括号逗号  灰
        \\           反斜杠     蓝
        pos c fn …  标签名     品红
        75,705 …    参数       蓝
        \\N          换行标签   绿（这个单独一色，一眼看出这行断在哪儿）

    正文不设色，用编辑框自己的字色。颜色是按我们的深色底调过的，AEG 那套是
    浅色底的配色，直接抄过来会看不清。

    字体也跟着 \\fn 走：{\\fnDFHSMincho-W9}ー 这种写法，后面那几个字就用明朝体
    显示；\\r 之后回到编辑框自己的字体。只管字体名，字号还是编辑框统一那个
    （跟 AEG 一样，编辑区不做逐段字号）。
    """

    HUI = QtGui.QColor("#9AA0A6")       # 括号 / 小括号 / 逗号
    LAN = QtGui.QColor("#6BB6FF")       # 反斜杠 / 参数
    HONG = QtGui.QColor("#FF7AD9")      # 标签名
    ZI_TI = QtGui.QColor("#9457EB")     # \fn 后面的字体名（整段一色）
    LU = QtGui.QColor(ZIMU_HUANHANG_SE)  # 换行标签 \N

    @staticmethod
    def _qie_biao(biao):
        """{\\fnA\\c&H..&} 里那一串 -> 一个个标签

        括号里还有反斜杠的（\\t(0,500,\\fs30)）不切开，整块留一个 —— 跟字幕
        解析那份一个规矩。
        """
        jieguo = []
        dang = ""
        shen = 0
        for ch in str(biao or ""):
            if ch == "(":
                shen += 1
            elif ch == ")":
                shen = max(0, shen - 1)
            if ch == "\\" and shen == 0:
                if dang.strip():
                    jieguo.append(dang)
                dang = ""
                continue
            dang += ch
        if dang.strip():
            jieguo.append(dang)
        return jieguo

    def _sao_ziti(self, wen, ziti):
        """扫这一块里的 \\fn / \\r，算出往后该用哪款字体（空 = 编辑框自己的）"""
        for kuo in re.finditer(r"\{([^}]*)\}", str(wen or "")):
            for pian in self._qie_biao(kuo.group(1)):
                p = str(pian or "").strip()
                if not p:
                    continue
                if p[:1] in ("r", "R"):
                    # \r（带不带样式名都一样）：回到样式字体，编辑框里就是它自己那个
                    ziti = ""
                    continue
                zhao = re.match(r"^(\d?[a-zA-Z]+)(.*)$", p)
                if not zhao:
                    continue
                m = zhao.group(1)               # 原始大小写：字体名大小写敏感
                xiao = m.lower()
                wei = zhao.group(2) or ""
                # \fn 后面既没空格也没括号，名字直接黏在标签名上（fnGen Jyuu…）。
                # 正则会把名字开头那串字母一起吞进标签名，得按原始写法拆回来。
                if xiao.startswith("fontname") and len(m) > 8:
                    xiao, zhi = "fontname", (m[8:] + wei).strip()
                elif xiao.startswith("fn") and len(m) > 2:
                    xiao, zhi = "fn", (m[2:] + wei).strip()
                else:
                    continue
                if xiao in ("fn", "fontname"):
                    ziti = zhi                 # 不带名字就是回样式字体（空）
        return ziti

    def _ziti_qian(self):
        """从文档开头扫到这一行之前：\\fn 管到这一行结束，下一行得接着用"""
        ziti = ""
        b = self.document().firstBlock()
        dang = self.currentBlock()
        while b.isValid() and b != dang:
            ziti = self._sao_ziti(b.text(), ziti)
            b = b.next()
        return ziti

    def _she_ziti(self, qi, chang, ziti):
        """给一段正文设字体；ziti 空就什么都不设（用编辑框自己的字体）"""
        if chang <= 0 or not ziti:
            return
        ge = QtGui.QTextCharFormat()
        try:
            ge.setFontFamilies([ziti])
        except AttributeError:      # 老一点儿的 Qt 没这个
            ge.setFontFamily(ziti)
        self.setFormat(qi, chang, ge)

    def highlightBlock(self, wen):
        wen = str(wen or "")
        chang = len(wen)
        ziti = self._ziti_qian()        # 进这一行时该用的字体
        i = 0
        zheng = 0                       # 眼下这段正文从第几个字开始
        while i < chang:
            if wen[i] != "{":
                i += 1
                continue
            self._she_ziti(zheng, i - zheng, ziti)
            jie = wen.find("}", i + 1)          # 这一对花括号到哪儿结束
            if jie < 0:
                jie = chang
            self.setFormat(i, 1, self.HUI)
            k = i + 1
            while k < jie:
                ch = wen[k]
                if ch == "\\":
                    self.setFormat(k, 1, self.LAN)
                    k += 1
                elif ch in "(),":
                    self.setFormat(k, 1, self.HUI)
                    k += 1
                else:
                    ming = re.match(r"\d?[A-Za-z]+", wen[k:jie])
                    if ming:
                        # 标签名：\1c \fn \fscx 这些（前面最多带一个数字）
                        qi_ming = k
                        biao = ming.group(0)
                        xiao = biao.lower()
                        self.setFormat(k, ming.end(), self.HONG)
                        k += ming.end()
                        # \fn / \fontname 后面那一段是字体名，名字里能有空格
                        # （Bahnschrift Condensed）、数字、连字符 —— 整段一个色，
                        # 别再按词切开，不然 Condensed 会被当成参数染成蓝色
                        dai = 0
                        for qian in ("fontname", "fn"):
                            if xiao.startswith(qian) and len(biao) > len(qian):
                                dai = len(qian)
                                break
                        if dai:
                            # 名字从标签名里那截开始，一直写到下一个 \ 或 } 为止
                            qi_zi = qi_ming + dai
                            can = re.match(r"[^\\]+", wen[qi_zi:jie])
                            chang_zi = can.end() if can else 0
                            while chang_zi and wen[qi_zi + chang_zi - 1] == " ":
                                chang_zi -= 1     # 名字后面顺手多敲的空格不算
                            if chang_zi > 0:
                                self.setFormat(qi_zi, chang_zi, self.ZI_TI)
                                k = qi_zi + chang_zi
                    else:
                        # 剩下的就是参数：75,705 / &H05F0A1& / 30 …
                        can = re.match(r"[^\\,)]+", wen[k:jie])
                        bu = can.end() if can else 1
                        self.setFormat(k, bu, self.LAN)
                        k += bu
            if jie < chang:
                self.setFormat(jie, 1, self.HUI)
            # 这一块里的 \fn / \r 改的是"后面该用哪款字体"
            ziti = self._sao_ziti(wen[i:jie + 1], ziti)
            i = jie + 1
            zheng = i
        self._she_ziti(zheng, chang - zheng, ziti)
        # 换行标签 \N 单独画绿（摆最后，盖掉上面花括号里那层配色）
        for zhao in re.finditer(r"\\N", wen):
            self.setFormat(zhao.start(), 2, self.LU)


def _kuang_jin(wen):
    """字幕文本 -> 编辑框里显示的样子

    字幕文本里换行写的是标签 \\N，框里每个 \\N 后头再跟一个真换行 —— 看着就是
    "这行断在这儿"，同时 \\N 本身还在，能用退格删掉。老数据里万一夹了真换行，
    先归成 \\N 再展开。
    """
    return str(wen or "").replace("\n", "\\N").replace("\\N", "\\N\n")


def _kuang_chu(wen):
    """编辑框里显示的样子 -> 字幕文本

    框里的真换行一律丢掉：换行只认 \\N 这个标签。所以把某个 \\N 删掉就等于取消了
    那一处换行 —— 剩下的换行符跟着没了，两行并回一行。
    """
    return str(wen or "").replace("\n", "")


def _suoding_chun_wen(wenben):
    """「锁定代码」开着时该显示的写法：行里的 {…} 标签块全部不摆，只留台词

    以前是"第一个 { 到最后一个 }"整段不摆。遇上
    {\\fnX}「{\\r}正文{\\fnX}」{\\r} 这种两头都有标签的写法，第一个 { 在最前、
    最后一个 } 在最后，整行就被当成代码了，台词一个字都不剩。
    现在改成逐块摘：每个花括号包起来的块都不摆，块与块之间夹的字（引号、
    破折号这些）照常显示 —— 上面那行显示出来就是「正文」。
    跟字幕编辑框、时间轴块一个规矩。
    """
    return re.sub(r"\{[^{}]*\}", "", str(wenben or ""))


def _qu_wen_liu_kuai(s):
    """只留花括号块，块外面的文字全丢掉

    「锁定代码」回写用：前缀 / 后缀都"只带标签不带字"，用户新打的台词才不会
    跟旧文字缠在一起。
    """
    chu = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "{":
            j = s.find("}", i)
            if j < 0:
                break
            chu.append(s[i:j + 1])
            i = j + 1
        else:
            i += 1
    return "".join(chu)


def _xuanzhong_shuzi_ma(shi):
    """圈中的这一段是不是一个纯数字（整数 / 小数，可带正负号；前后空格不算）"""
    return bool(re.fullmatch(r"\s*[-+]?\d+(\.\d+)?\s*", shi or ""))


_ZITI_MINGDAN = None        # 系统里装着的字体名（排好序），第一次要用才去问系统


def _ziti_mingdan():
    """系统里所有字体名，按名字排好（滚轮换字体用）。

    几百支字体的单子只问系统一次，之后都走这份缓存 —— 滚轮一下去问一遍
    系统会卡。名字中间的空格原样留着（Bookman Old Style 就是一支）。

    带 @ 的竖排族名一律不要：Windows 上 Qt 有时会把「@微软雅黑」这种竖排
    变体也列进来，跟横排那支是同一支字体。名单里只留横排纯名，竖排要用的
    时候自己往前面加 @（见 _gun_gai_ziti），这样测试竖排时滚到哪支都是竖排，
    也不会出现 @@ 这种。
    """
    global _ZITI_MINGDAN
    if _ZITI_MINGDAN is None:
        try:
            _ZITI_MINGDAN = sorted(
                {
                    str(x)
                    for x in QtGui.QFontDatabase().families()
                    if str(x) and not str(x).startswith("@")
                }
            )
        except Exception:       # noqa
            _ZITI_MINGDAN = []
    return _ZITI_MINGDAN


def _shuzi_jia(shi, liang):
    """把这段数字加（减）一个量：前后空格、小数位数、负号都照旧

    小数按原来的位数补零（0.5 加 1 还是 1.5、不是 1.500000001），整数就还是整数。
    """
    tou = shi[: len(shi) - len(shi.lstrip())]
    wei = shi[len(shi.rstrip()):]
    gan = shi.strip()
    if "." in gan:
        wei_shu = len(gan.split(".")[1])
        xin = ("%." + str(wei_shu) + "f") % round(float(gan) + liang, wei_shu)
    else:
        xin = str(int(gan) + liang)
    return tou + xin + wei


def _ys_ziti_mianban():
    """字体面板的底：跟列表同一套深底浅字，外加一条描边当浮窗"""
    c = _ys()
    return _ys_shuru() + _ys_liebiao() + f"""
    QFrame#YsgZitiMianban {{
        background-color: {c['beijing2']};
        border: 1px solid {c['biankuang']};
        border-radius: 8px;
    }}
    QLabel#YsgZitiShuo {{
        color: {c['wenzi_ci']};
        font-size: 12px;
    }}
    """


class _ZitiMianban(QtWidgets.QFrame):
    """圈住 \\fn 后面的字体名后，右键叫出来的字体面板

    上面一个搜索框，中间一页字体，底下一排「上一页 / 第几页 / 下一页」。

    一页固定摆几个，翻页就是一整页一整页地换 —— 不会出现「滚了半行、
    下一批字体对不齐」这种事，鼠标从最上面往下扫一遍就是这一页全部。

    每一项都用它自己的字体把名字画出来 —— 不用点开就知道长什么样（PS 的
    字体列表就是这么干的）。鼠标扫过一项 = 画面上临时预览那支字体（字幕文字
    一个字不动，也不进撤销栈）；点一下 = 真把 \\fn 后面那段名字换掉。

    不记「试过哪些」：列表就按名字排着，扫到哪儿、还有多少没看，自己心里有数。
    """

    yulan = pyqtSignal(str)         # 鼠标扫到哪支字体
    yulan_qing = pyqtSignal()       # 鼠标挪开 / 面板收起来
    xuan_hao = pyqtSignal(str)      # 点了一支字体

    KUAN = 396
    GAO = 470
    MEI_YE = 12        # 一页摆几支字体（钉死的：翻页才是整页对齐）
    # 底下那行提示（{zong} 换成总页数）
    TI_WEN = "鼠标悬浮预览  左键单击确定  右键复制字体名  ESC关闭  共 {zong} 页"
    # 这次开软件期间面板拖到哪儿了（只活在内存里，软件一退就没了）
    ZUO_HOU = None

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("YsgZitiMianban")
        self.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint)
        self.setStyleSheet(_ys_ziti_mianban())
        self.setFixedWidth(self.KUAN)
        self._liu = []          # 搜索筛完还剩下的项（按列表里的序号）
        self._ye = 0            # 现在第几页（0 起）
        self._pai = ""          # 竖排前缀：\fn 写的是 @xxx 时这里是 "@"
        # 翻页条做了两组（搜索框下、列表下各一组），这里存着好一起同步
        self._fan_zu = []
        self._tuo_qi = None     # 按住把手拖动时，鼠标相对窗口左上角的偏移

        bu = QtWidgets.QVBoxLayout(self)
        bu.setContentsMargins(8, 8, 8, 8)
        bu.setSpacing(6)

        self.sou = QtWidgets.QLineEdit()
        self.sou.setPlaceholderText("输入字体名搜索")
        self.sou.setStyleSheet(_ys_shuru())
        self.sou.textChanged.connect(self._shai)
        bu.addWidget(self.sou)
        # 上面也摆一组翻页条：鼠标在上半截就不用跑到底下翻
        bu.addLayout(self._zuo_fan_ye_tiao())

        self.lie = QtWidgets.QListWidget()
        self.lie.setStyleSheet(_ys_liebiao())
        # 行高不统一：字大的一行就高些，列表高度要照着这一页真摆出来的算，
        # 钉成"固定行数 × 某个行高"就会空出一大块（见 _tiao_gao）
        self.lie.setUniformItemSizes(False)
        # 不设鼠标跟踪收不到 itemEntered（悬浮预览靠它）
        self.lie.setMouseTracking(True)
        # 翻页了就不滚动：滚动条藏着，一页就是整整齐齐一屏
        self.lie.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.lie.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.lie.itemEntered.connect(self._miao_dao)
        self.lie.itemClicked.connect(self._dian_le)
        # 右键一项 = 把它的字体名拷进剪贴板（左键才是替换进代码）
        self.lie.setContextMenuPolicy(Qt.CustomContextMenu)
        self.lie.customContextMenuRequested.connect(self._you_jian)
        # 鼠标真离开列表（不是挪到面板的搜索框上）才撤预览 —— 靠列表视口的
        # Leave 事件判，比面板自己的 leaveEvent 准：鼠标从列表挪到搜索框时
        # 面板也收 leaveEvent，会误把预览撤掉
        self.lie.viewport().installEventFilter(self)
        # 搜索框里按 PageUp / PageDown 也能翻页（等列表建好再挂，见 eventFilter）
        self.sou.installEventFilter(self)
        bu.addWidget(self.lie)

        # 翻页条：上一页 / 第 x 页 / 下一页（按钮不抢焦点，能手不离键接着搜）
        # 下面这组左右对调：下一页在左，扫完一页顺手就点
        bu.addLayout(self._zuo_fan_ye_tiao(True))

        self.shuo = QtWidgets.QLabel(self.TI_WEN.format(zong=0))
        self.shuo.setObjectName("YsgZitiShuo")
        bu.addWidget(self.shuo)

        self._tian_mingdan()
        self._shai("")          # 铺上第一页（高度也是这时候照着内容量的）
        # 面板里的标签（第 / 页 / 底部提示）都没活儿干：按住它们也能拖窗口
        for dong in self.findChildren(QtWidgets.QLabel):
            dong.installEventFilter(self)

    def _tian_mingdan(self):
        """把系统字体名铺进列表：每一项用自己那支字体画名字

        五百来支一起塞进来不卡 —— Qt 只画看得见的那几十行，没露头的项
        光存着一支字体名，等翻到才真去取字体。
        """
        for ming in _ziti_mingdan():
            xiang = QtWidgets.QListWidgetItem(self._pai + ming)
            zi = QtGui.QFont()
            zi.setFamily(self._pai + ming)
            zi.setPointSize(11)
            xiang.setFont(zi)
            xiang.setData(Qt.UserRole, ming)
            self.lie.addItem(xiang)

    def shezhi_pai(self, pai):
        """竖排 @ 字体：列表里也全按 @ 摆（名字带 @、字也按竖排那支画）

        \\fn 里写的是 @DFGir…（竖排）的时候，列表要是还摆横排，扫过去预览
        出来的就成了横排字，跟真换上去的不是一个样子。
        """
        pai = str(pai or "")
        if pai == self._pai:
            return
        self._pai = pai
        for i in range(self.lie.count()):
            xiang = self.lie.item(i)
            ming = str(xiang.data(Qt.UserRole) or "")
            xiang.setText(pai + ming)
            zi = QtGui.QFont()
            zi.setFamily(pai + ming)
            zi.setPointSize(11)
            xiang.setFont(zi)
        self._shai(self.sou.text())

    def _shai(self, ci):
        """搜索框里打几个字就只剩含这几个字的（不分大小写），回到第一页"""
        ci = str(ci or "").strip().lower()
        self._liu = [
            i for i in range(self.lie.count())
            if not ci or ci in self.lie.item(i).text().lower()
        ]
        self._ye = 0
        self._hua_ye()
        if ci:
            self.yulan_qing.emit()

    def _zong_ye(self):
        return max(1, (len(self._liu) + self.MEI_YE - 1) // self.MEI_YE)

    def _hua_ye(self):
        """只摆这一页的字体：翻页 = 换一批露头的项，行永远对齐在最上面"""
        zong = self._zong_ye()
        self._ye = max(0, min(int(self._ye), zong - 1))
        qi = self._ye * self.MEI_YE
        zai = set(self._liu[qi: qi + self.MEI_YE])
        for i in range(self.lie.count()):
            self.lie.item(i).setHidden(i not in zai)
        self.lie.scrollToTop()
        # 两组翻页条一起同步（上面一组、下面一组）
        for shang, shu, xia in self._fan_zu:
            shu.blockSignals(True)
            shu.setRange(1, zong)
            shu.setValue(self._ye + 1)
            shu.blockSignals(False)
            shang.setEnabled(self._ye > 0)
            xia.setEnabled(self._ye < zong - 1)
        # 底下那行提示顺手把总页数写上（翻页 / 换搜索词都跟着变）
        self.shuo.setText(self.TI_WEN.format(zong=zong))
        self._tiao_gao()

    def _tiao_gao(self):
        """列表高度照着这一页真摆出来的几行算 —— 不留一大块空的

        每支字体用的字号一样、字形不一样，行高就参差；按「行数 × 一个行高」
        钉死会空出半屏。这里把这一页每一行的高度加起来。
        """
        qi = self._ye * self.MEI_YE
        gao = 6
        for i in self._liu[qi: qi + self.MEI_YE]:
            gao += int(self.lie.sizeHintForRow(i))
        self.lie.setFixedHeight(max(60, gao))
        # 面板是高是矮跟着走：翻到行数少的一页，窗口也别留空
        if self.isVisible():
            self.resize(self.KUAN, self.gao())

    def _zuo_fan_ye_tiao(self, fan=False):
        """造一组「上一页 / 第 x 页 / 下一页」

        上下各摆一组（搜索框下、列表下），鼠标靠近哪头就在哪头翻。两组共用
        同一个页码 state，同步在 _hua_ye 里做。

        fan = 左右对调：下面那组把「下一页」摆在左边 —— 鼠标扫到最后一个
        字体就停在左下角，顺手点的是往下翻，不用跨到右边去。
        """
        tiao = QtWidgets.QHBoxLayout()
        tiao.setSpacing(6)
        shang = QtWidgets.QPushButton("上一页")
        xia = QtWidgets.QPushButton("下一页")
        for an in (shang, xia):
            an.setStyleSheet(_ys_ci_anniu())
            an.setFocusPolicy(Qt.NoFocus)
            an.setCursor(Qt.PointingHandCursor)
        shang.clicked.connect(lambda _=False: self._fan(-1))
        xia.clicked.connect(lambda _=False: self._fan(1))
        # 页数是个能打字的小窗：显示第几页，点进去直接敲页码就跳过去
        zi_shang = QtWidgets.QLabel("第")
        zi_shang.setObjectName("YsgZitiShuo")
        shu = QtWidgets.QSpinBox()
        shu.setStyleSheet(_ys_shuzi())
        shu.setAlignment(Qt.AlignCenter)
        shu.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        shu.setKeyboardTracking(False)   # 打完回车 / 走人才跳，别敲一位就乱跳
        shu.setFixedWidth(52)
        shu.valueChanged.connect(self._tiao_ye)
        zi_xia = QtWidgets.QLabel("页")
        zi_xia.setObjectName("YsgZitiShuo")
        tiao.addWidget(xia if fan else shang)
        tiao.addStretch(1)
        tiao.addWidget(zi_shang)
        tiao.addWidget(shu)
        tiao.addWidget(zi_xia)
        tiao.addStretch(1)
        tiao.addWidget(shang if fan else xia)
        self._fan_zu.append((shang, shu, xia))
        return tiao

    def _tiao_ye(self, ye):
        """页数窗里敲了页码：跳到那一页"""
        xin = max(0, min(int(ye) - 1, self._zong_ye() - 1))
        if xin == self._ye:
            return
        self.yulan_qing.emit()
        self._ye = xin
        self._hua_ye()

    def _fan(self, bu):
        """翻一页（+1 下一页 / -1 上一页）；翻之前先把画面上的预览撤掉"""
        bu = int(bu)
        if not bu:
            return
        xin = max(0, min(self._ye + bu, self._zong_ye() - 1))
        if xin == self._ye:
            return
        self.yulan_qing.emit()
        self._ye = xin
        self._hua_ye()

    def _miao_dao(self, xiang):
        if xiang is None:
            return
        self.yulan.emit(str(xiang.data(Qt.UserRole) or xiang.text()))

    def _dian_le(self, xiang):
        if xiang is None:
            return
        self.xuan_hao.emit(str(xiang.data(Qt.UserRole) or xiang.text()))
        self.close()

    def _you_jian(self, dian):
        """右键某一项：把它的字体名拷进剪贴板（不替换、不关面板）

        竖排（@xxx）时显示的名字本来就带 @，拷出来直接能贴进 \\fn。
        """
        xiang = self.lie.itemAt(dian)
        if xiang is None:
            return
        ming = str(xiang.text() or "").strip()
        if not ming:
            return
        QtWidgets.QApplication.clipboard().setText(ming)
        self.yulan_qing.emit()      # 复制完把画面上的预览撤掉
        self.shuo.setText(f"已复制：{ming}")
        QtCore.QTimer.singleShot(1200, self._ti_hui)

    def _ti_hui(self):
        """临时提示（已复制…）过一会儿回到原来那行"""
        self.shuo.setText(self.TI_WEN.format(zong=self._zong_ye()))

    def gao(self):
        """面板实际该多高：按布局算（列表是整页钉死的，其余都是定高）"""
        lay = self.layout()
        try:
            if lay is not None:
                lay.activate()      # 先把刚改过的列表高度过进布局，量出来才准
                return max(120, int(lay.sizeHint().height()) + 2)
        except Exception:      # noqa
            pass
        return self.GAO

    def tan_chu(self, dian):
        """在 dian（屏幕坐标）处弹出来：右边放不下就往左挪，底下放不下就往上收"""
        gao = self.gao()
        try:
            ping = QtGui.QGuiApplication.screenAt(dian)
            if ping is None:
                ping = QtGui.QGuiApplication.primaryScreen()
            qu = ping.availableGeometry()
        except Exception:      # noqa
            qu = None
        x, y = int(dian.x()), int(dian.y())
        if qu is not None:
            x = max(qu.left() + 4, min(x, qu.right() - self.KUAN - 4))
            y = max(qu.top() + 4, min(y, qu.bottom() - gao - 4))
        # 这次开软件期间拖过面板，就还弹在拖到的地方（只记在内存里，退了就忘）
        if self.ZUO_HOU is not None:
            x, y = int(self.ZUO_HOU[0]), int(self.ZUO_HOU[1])
            if qu is not None:
                # 换过分辨率也别整块跑到屏幕外：至少留一截能看见
                x = max(qu.left() - self.KUAN + 80, min(x, qu.right() - 80))
                y = max(qu.top(), min(y, qu.bottom() - 60))
        self.setGeometry(x, y, self.KUAN, gao)
        self.show()
        self.raise_()
        self.sou.setFocus()
        self.sou.selectAll()

    def mousePressEvent(self, shi):
        """点面板本体的空白处也能拖着走（控件之间的缝、四周边距）"""
        if shi.button() == Qt.LeftButton:
            self._tuo_qi = shi.globalPos() - self.frameGeometry().topLeft()
            return
        super().mousePressEvent(shi)

    def mouseMoveEvent(self, shi):
        if self._tuo_qi is not None and (shi.buttons() & Qt.LeftButton):
            self.move(shi.globalPos() - self._tuo_qi)
            return
        super().mouseMoveEvent(shi)

    def mouseReleaseEvent(self, shi):
        if self._tuo_qi is not None:
            self._ji_zhu_wei()
        self._tuo_qi = None
        super().mouseReleaseEvent(shi)

    def _ji_zhu_wei(self):
        """拖完了把位置记下来：本次运行里再打开面板还摆在这儿"""
        _ZitiMianban.ZUO_HOU = (int(self.x()), int(self.y()))

    def eventFilter(self, dong, shi):
        lei = shi.type()
        # 面板上那些"不干活"的地方（标签、空隙）按住就能拖：面板上没有标题栏，
        # 想让哪儿空着都能抓着挪，不用专门留一条把手
        if isinstance(dong, QtWidgets.QLabel):
            if lei == QtCore.QEvent.MouseButtonPress and \
                    shi.button() == Qt.LeftButton:
                self._tuo_qi = shi.globalPos() - self.frameGeometry().topLeft()
                return True
            if lei == QtCore.QEvent.MouseMove and self._tuo_qi is not None:
                self.move(shi.globalPos() - self._tuo_qi)
                return True
            if lei == QtCore.QEvent.MouseButtonRelease:
                if self._tuo_qi is not None:
                    self._ji_zhu_wei()
                self._tuo_qi = None
                return True
            return False
        lie = getattr(self, "lie", None)
        if lie is not None and dong is lie.viewport():
            if lei == QtCore.QEvent.Leave:
                self.yulan_qing.emit()
            elif lei == QtCore.QEvent.Wheel:
                # 滚轮 = 翻一整页（不再半行半行滚，滚完永远对不齐）
                self._fan(1 if shi.angleDelta().y() < 0 else -1)
                return True
        elif dong is self.sou and lei == QtCore.QEvent.KeyPress:
            if shi.key() == Qt.Key_PageDown:
                self._fan(1)
                return True
            if shi.key() == Qt.Key_PageUp:
                self._fan(-1)
                return True
        return super().eventFilter(dong, shi)

    def hideEvent(self, shi):
        super().hideEvent(shi)
        self.yulan_qing.emit()

    def keyPressEvent(self, shi):
        if shi.key() == Qt.Key_Escape:
            self.close()
            return
        if shi.key() == Qt.Key_PageDown:
            self._fan(1)
            return
        if shi.key() == Qt.Key_PageUp:
            self._fan(-1)
            return
        super().keyPressEvent(shi)


class _ZimuWenbenKuang(QtWidgets.QPlainTextEdit):
    """字幕编辑框：一离开焦点就说一声「这一条改完了」（好去重写字幕文件）

    Ctrl + 滚轮 = 改框里的字号（跟 Aegisub 那排字号一个意思），不带 Ctrl 的
    滚轮还是正常上下滚。字号写在样式里，不然压不住外面套的那套样式。

    圈着一段数字时（比如 {\\pos(76,472)} 里的 472），滚轮上下就是加减这个数：
    上滚 +1、下滚 -1，按着 Shift 一次走 10 —— 改完还圈着它，能连着滚。

    圈着 {\\fnBookman Old Style} 里的字体名时，滚轮上下就是换字体：上滚下一支、
    下滚上一支，按着 Shift 一次跨 10 支，画面实时跟着变（字体名中间的空格算
    名字的一部分，整段换，不会把 Bookman Old Style 切成两半）。

    回车 = 换到下一条字幕（列表往下走一行）；Shift + 回车 = 在这条字幕里换行
    （落一个 \\N 标签 + 真换行）。

    框里存的不是字幕原文，是「带 \\N 标记的写法」：每个换行标签后头跟一个真换行，
    \\N 是真字符，能圈能删 —— 删掉就是取消那一处换行。进出用 shezhi_wenben /
    wenben 换算（见 _kuang_jin / _kuang_chu），别直接拿 toPlainText 当字幕文本。

    框里的行内标签（{...}）和 \\N 是分色画的，见 _AssGaoliang。
    """

    likai = pyqtSignal()
    xiayitiao = pyqtSignal()        # 回车：换到下一条字幕
    suoding_gaile = pyqtSignal(bool)   # 「锁定代码」开关变了一下（列表 / 时间轴跟着换显示）
    # 字体面板里鼠标扫过某支字体：说一声「字体名 + 只改了那处名字的整行字幕文本」，
    # 画面拿这份文本重画一遍（框里 / 文件里的字一个都不动）
    ziti_yulan = pyqtSignal(str, str)
    ziti_yulan_qing = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._zihao = du_bianji_zihao()
        # 「锁定代码」：锁上之后框里只摆台词 —— 从行里第一个 { 到最后一个 }
        # 那一整段（含夹在中间的字）都不摆进框，改字 / 全选重写都不会把它删掉
        # （右键菜单里开关，状态记在 ini 里）
        self._suoding = du_bianji_suoding()
        self._suoding_qian = ""     # 藏起来那段前头的字（一般没有）
        self._suoding_hide = ""     # 从第一个 { 到最后一个 } 那一整段
        self._suoding_yuan = ""     # 锁定时整行原文（一个字没动过就整行还回去）
        self._suoding_chun = ""     # 藏完之后该显示的样子（拿它比用户动没动过字）
        self.setStyleSheet(_ys_bianji_kuang(self._zihao, self._suoding))
        # 失焦（比如弹出字体 / 调色板）以后，框里的选中高亮也得照样看得见 ——
        # Qt 默认用的是系统「不活动」那套高亮色，在深底上跟背景糊成一片
        _se = self.palette()
        for zu in (QtGui.QPalette.Active, QtGui.QPalette.Inactive):
            _se.setColor(zu, QtGui.QPalette.Highlight, QtGui.QColor("#2E6FC4"))
            _se.setColor(
                zu, QtGui.QPalette.HighlightedText, QtGui.QColor("#FFFFFF")
            )
        self.setPalette(_se)
        self._gaoliang = _AssGaoliang(self.document())

        # ---- 输入补全：照当前字幕文件里已有的句子 / 短句补 ----
        self._bc_ci = []            # 候选词（整行正文 + 按标点切开的短句）
        self._bc_kai = du_bianji_buchong()   # 这个开关开没开（记在 ini 里）
        self._bc_lb = None          # 候选列表（浮在光标下面那个小窗）
        self._bc_qian = ""          # 这一次是拿哪个前缀筛出来的
        self._bc_da = ""            # 最近连着敲的那几个字（输入法上屏的也算）
        self._bc_biren = False      # 正在把候选填进框里（这时的 textChanged 不算用户打字）
        self._bc_ji = QtCore.QTimer(self)
        self._bc_ji.setSingleShot(True)
        self._bc_ji.setInterval(120)        # 停手 120ms 才去筛，打字中途不闪
        self._bc_ji.timeout.connect(self._bc_tishi)
        self.textChanged.connect(self._bc_dong_le)

        # Ctrl+滚轮 调字号时，框右上角闪一个小浮标报当前数值，免得瞎调
        self._zihao_ti = QtWidgets.QLabel(self)
        self._zihao_ti.setStyleSheet(_ys_zihao_ti())
        self._zihao_ti.hide()
        self._zihao_ti_ji = QtCore.QTimer(self)
        self._zihao_ti_ji.setSingleShot(True)
        self._zihao_ti_ji.timeout.connect(self._zihao_ti.hide)

        # 字体面板（右键叫出来）：点了才建，不用就不占东西
        self._ziti_pan = None
        self._ziti_pan_duan = None   # 面板打开那会儿锁住的名字段（起, 止）
        self._ziti_pan_pai = ""      # 竖排前缀：\fn 里原来是 @xxx 时这里是 "@"

    def _tan_ti(self, shuo):
        """在框左上角闪一句小字（字号 / 字体名都走这儿）"""
        # 上次可能被 setFixedWidth 锁过宽，先松开再按内容量
        self._zihao_ti.setMinimumWidth(0)
        self._zihao_ti.setMaximumWidth(16777215)
        self._zihao_ti.setText(shuo)
        self._zihao_ti.adjustSize()
        # 字体名带空格、动不动十几个字：太宽就往框里收，别顶出边框
        kuan = max(80, self.width() - 28)
        if self._zihao_ti.width() > kuan:
            self._zihao_ti.setFixedWidth(kuan)
        self._zihao_ti.move(14, 10)
        self._zihao_ti.show()
        self._zihao_ti.raise_()
        self._zihao_ti_ji.start(1200)

    def _tan_zihao_ti(self):
        """滚完字号在框左上角闪一下：「字号 20」「字号 100（最大）」"""
        shuo = f"字号 {self._zihao}"
        if self._zihao >= ZIMU_BIANJI_ZIHAO_ZUIDA:
            shuo += "（最大）"
        elif self._zihao <= ZIMU_BIANJI_ZIHAO_ZUI_XIAO:
            shuo += "（最小）"
        self._tan_ti(shuo)

    def zihao(self):
        return self._zihao

    def shezhi_zihao(self, zihao):
        """改字号（超范围就夹到上下限）；返回改完之后的字号"""
        zihao = int(zihao)
        zihao = max(
            ZIMU_BIANJI_ZIHAO_ZUI_XIAO,
            min(ZIMU_BIANJI_ZIHAO_ZUIDA, zihao),
        )
        if zihao != self._zihao:
            self._zihao = zihao
            self.setStyleSheet(_ys_bianji_kuang(zihao, self._suoding))
            xie_bianji_zihao(zihao)      # 记住，下次开软件还是这个大小
        return self._zihao

    def wheelEvent(self, event):
        jian = event.modifiers()
        gun = event.angleDelta().y()
        # 圈着数字：滚轮就是加减这个数（不按 Ctrl 的那一路）
        if not (jian & Qt.ControlModifier) and gun != 0:
            if self._gun_gai_shuzi(
                1 if gun > 0 else -1, bool(jian & Qt.ShiftModifier)
            ):
                event.accept()
                return
            # 圈着 \fn 后面的字体名：滚轮换字体，画面马上跟着变
            if self._gun_gai_ziti(
                1 if gun > 0 else -1, bool(jian & Qt.ShiftModifier)
            ):
                event.accept()
                return
        if not (jian & Qt.ControlModifier):
            super().wheelEvent(event)
            return
        if gun == 0:
            super().wheelEvent(event)
            return
        self.shezhi_zihao(self._zihao + (1 if gun > 0 else -1))
        self._tan_zihao_ti()
        event.accept()

    def _gun_gai_shuzi(self, bu, da_bu):
        """滚轮改圈中的那个数字；改到了返回 True

        没圈东西、或者圈的是一段字（标签、台词）就返回 False —— 滚轮该滚动还
        滚动。数字原样替换，改完重新圈住新数字，所以能连着往上 / 往下滚。
        """
        kuang = self.textCursor()
        if not kuang.hasSelection():
            return False
        jiu = kuang.selectedText()
        if not _xuanzhong_shuzi_ma(jiu):
            return False
        xin = _shuzi_jia(jiu, (10 if da_bu else 1) * bu)
        if xin == jiu:
            return True                 # 数值没变（比如 0 加减 0 位）也算处理过了
        qi = kuang.selectionStart()
        kuang.insertText(xin)
        kuang.setPosition(qi)
        kuang.setPosition(qi + len(xin), QtGui.QTextCursor.KeepAnchor)
        self.setTextCursor(kuang)
        self.ensureCursorVisible()
        return True

    def _ziti_duan(self):
        """圈中的这段落在哪个 \\fn 的字体名里：返回 (名字起, 名字止, 名字)

        \\fn 后面没有括号，字体名一直写到下一个反斜杠或 } 为止 —— 中间的空格
        是名字的一部分（\\fnBookman Old Style 就是一整支字体），不能拿空格切。
        圈住名字里任意一截都算：整段换掉再整段圈回去，不会换完剩下半截
        「Old Style」。没圈、或者圈到标签 / 台词上，一律给 None。
        """
        kuang = self.textCursor()
        if not kuang.hasSelection():
            return None
        qi = kuang.selectionStart()
        zhi = kuang.selectionEnd()
        wen = self.document().toPlainText()
        if not (0 <= qi <= zhi <= len(wen)):
            return None
        # 往前找这一条里最近的那个反斜杠，路上碰到 { } 换行就说明不在标签里
        # （圈的时候顺手把反斜杠也圈进去的，那就从它本身算起）
        k = qi if (qi < len(wen) and wen[qi] == "\\") else qi - 1
        while k >= 0 and wen[k] not in "\\{}\n\u2029":
            k -= 1
        if k < 0 or wen[k] != "\\":
            return None
        tou = wen[k : k + 10].lower()
        if tou.startswith("\\fontname"):
            qi_ming = k + 10
        elif tou.startswith("\\fn"):
            qi_ming = k + 3
        else:
            return None
        # 字体名到下一个反斜杠 / } / 换行为止（空格、-、@ 全都算名字里的）
        zhi_ming = qi_ming
        while zhi_ming < len(wen) and wen[zhi_ming] not in "\\{}\n\u2029":
            zhi_ming += 1
        ming = wen[qi_ming:zhi_ming]
        if not ming.strip():
            return None
        if qi < k or zhi > zhi_ming:
            return None             # 圈到标签外头去了，这不是挑字体
        return qi_ming, zhi_ming, ming

    def _gun_gai_ziti(self, bu, da_bu):
        """滚轮换圈中的字体名；换到了返回 True

        圈着 \\fn 后面那段名字时，上滚换下一支、下滚换上一支，按 Shift 一次
        跨 10 支。名字整段替换、整段圈回去，所以能连着滚；画面是实时跟着
        文字刷的，滚一下当场就能看到那支字体长什么样。
        """
        duan = self._ziti_duan()
        if not duan:
            return False
        qi, zhi, jiu = duan
        men = _ziti_mingdan()
        if not men:
            return False
        # 竖排写的 @字体：@ 不算名字，挑字体时脱掉，换完再戴回去
        pai = ""
        chun = jiu.strip()
        if chun.startswith("@"):
            pai, chun = "@", chun[1:]
        k = None
        for i, m in enumerate(men):
            if m == chun:
                k = i
                break
        if k is None:
            # 现在写的不是系统里的名字（别名 / 旧写法）：按名字序插进去，
            # 从插入点旁边接着滚，别一下子跳到名单头上
            k = bisect.bisect_left(men, chun)
            if bu < 0 and k > 0:
                k -= 1
        k = max(0, min(len(men) - 1, k + bu * (10 if da_bu else 1)))
        xin = pai + men[k]
        if xin == jiu.strip():
            return True             # 滚到头了，也算处理过（别再滚框）
        kuang = self.textCursor()
        kuang.setPosition(qi)
        kuang.setPosition(zhi, QtGui.QTextCursor.KeepAnchor)
        kuang.insertText(xin)
        kuang.setPosition(qi)
        kuang.setPosition(qi + len(xin), QtGui.QTextCursor.KeepAnchor)
        self.setTextCursor(kuang)
        self.ensureCursorVisible()
        self._tan_ti(f"字体 {men[k]}")
        return True

    # ---- 字体面板 ----
    def _huan_ming_duan(self, qi, zhi, ming):
        """把框里 [qi, zhi) 这段（\\fn 后面那截字体名）整段换成 ming"""
        ming = str(ming or "").strip()
        if not ming:
            return
        kuang = self.textCursor()
        kuang.setPosition(int(qi))
        kuang.setPosition(int(zhi), QtGui.QTextCursor.KeepAnchor)
        kuang.insertText(ming)
        kuang.setPosition(int(qi))
        kuang.setPosition(int(qi) + len(ming), QtGui.QTextCursor.KeepAnchor)
        self.setTextCursor(kuang)
        self.ensureCursorVisible()

    def _yulan_xin_wen(self, ming):
        """预览用：只把 \\fn 后面那段名字换成 ming，拼出整行字幕文本

        换的是「代码里那截名字」，不是整条字幕的字体 —— 标签管到哪儿、画面
        就只变到哪儿。框里一个字都不动，这份文本只拿去画一遍。
        """
        duan = self._ziti_pan_duan
        if not duan:
            return ""
        ming = str(ming or "").strip()
        if not ming:
            return ""
        qi, zhi = int(duan[0]), int(duan[1])
        xian = self.toPlainText()
        if not (0 <= qi <= zhi <= len(xian)):
            return ""
        # 框里比字幕文本多着真换行（\N 后头跟的那个）：位置换算回去
        wen = self.wenben()
        qi_w = len(_kuang_chu(xian[:qi]))
        zhi_w = len(_kuang_chu(xian[:zhi]))
        if not (0 <= qi_w <= zhi_w <= len(wen)):
            return ""
        # 原来是竖排（@xxx）就预览竖排：名字带不带 @ 决定字躺不躺
        if zhi_w - qi_w > 0 and wen[qi_w:qi_w + 1] == "@" and not ming.startswith("@"):
            ming = "@" + ming
        return wen[:qi_w] + ming + wen[zhi_w:]

    def _yulan_fa(self, ming):
        """面板里鼠标扫到一支字体：把「换好这一处名字的整行文本」说出去"""
        xin = self._yulan_xin_wen(ming)
        if xin:
            self.ziti_yulan.emit(str(ming), xin)

    def _ziti_pan_kai(self):
        """右键「字体面板」：只在圈住了 \\fn 字体名时才开（不然没东西可换）"""
        duan = self._ziti_duan()
        if not duan:
            self._tan_ti("先圈住 \\fn 后面的字体名")
            return
        # 面板一弹出来框就失焦了，选区会飘：把这一段的起止先锁死
        self._ziti_pan_duan = (int(duan[0]), int(duan[1]))
        if self._ziti_pan is None:
            self._ziti_pan = _ZitiMianban(self.window())
            self._ziti_pan.yulan.connect(self._yulan_fa)
            self._ziti_pan.yulan_qing.connect(self.ziti_yulan_qing.emit)
            self._ziti_pan.xuan_hao.connect(self._ziti_pan_xuan)
        # 圈的那个名字原来是 @xxx（竖排）就把整个面板也摆成竖排：列表里名字
        # 带 @、每支字体也按竖排那支画，扫过去预览的才是竖排字
        jiu = str(duan[2] or "").strip()
        self._ziti_pan_pai = "@" if jiu.startswith("@") else ""
        self._ziti_pan.shezhi_pai(self._ziti_pan_pai)
        # 贴着圈住的那段名字弹：就在这处代码旁边（下面放不开就翻到上面），
        # 不再固定挂在框的右下角
        dian = self._ziti_pan_dian(int(duan[0]))
        self._ziti_pan.tan_chu(dian)

    def _ziti_pan_dian(self, qi):
        """圈住那处代码的屏幕坐标：面板贴在这儿弹"""
        zan = QtGui.QTextCursor(self.textCursor())
        kuang = QtGui.QTextCursor(zan)
        kuang.setPosition(int(qi))
        self.setTextCursor(kuang)
        zi_qu = self.cursorRect()          # 这一段开头在视口里的位置
        self.setTextCursor(zan)            # 光标 / 选区原样还回去
        kuan = _ZitiMianban.KUAN
        gao = _ZitiMianban.GAO
        if self._ziti_pan is not None:
            gao = self._ziti_pan.gao()
        xia = self.viewport().mapToGlobal(
            QtCore.QPoint(zi_qu.left(), zi_qu.bottom() + 4)
        )
        shang = self.viewport().mapToGlobal(
            QtCore.QPoint(zi_qu.left(), zi_qu.top() - gao - 4)
        )
        try:
            ping = QtGui.QGuiApplication.screenAt(xia)
            if ping is None:
                ping = QtGui.QGuiApplication.primaryScreen()
            qu = ping.availableGeometry()
        except Exception:      # noqa
            qu = None
        if qu is not None and xia.y() + gao > qu.bottom():
            return shang               # 下头放不开：翻到代码上面
        return xia

    def _ziti_pan_xuan(self, ming):
        """面板里点了一支字体：真换掉框里的名字（这一步才进撤销栈）"""
        duan = self._ziti_pan_duan or self._ziti_duan()
        pai = str(getattr(self, "_ziti_pan_pai", "") or "")
        self._ziti_pan_duan = None
        if not duan:
            return
        ming = str(ming or "").strip()
        if pai and not ming.startswith(pai):
            ming = pai + ming        # 原来是竖排的：换完还是竖排
        self._huan_ming_duan(duan[0], duan[1], ming)
        self.ziti_yulan_qing.emit()

    def focusInEvent(self, shi):
        super().focusInEvent(shi)
        self._ziti_pan_guan()

    def _ziti_pan_guan(self):
        """字体面板收起来（预览跟着撤，字幕文字一个字都没动）"""
        if self._ziti_pan is not None and self._ziti_pan.isVisible():
            self._ziti_pan.close()

    def keyPressEvent(self, event):
        """回车 = 换到下一条字幕；Shift + 回车 = 在字幕里换行

        跟 Aegisub 一个手感：改完这一条敲回车就往下走；本条里要换行（ASS 的
        \\N）就按 Shift + 回车 —— 落下来的是「\\N + 真换行」，那个 \\N 就摆在
        框里，能圈能删。
        """
        # 记「刚敲的字」：补全拿它去配候选。输入法上屏走 inputMethodEvent，
        # 这里只收直接敲进来的字符
        _wen = event.text()
        if event.key() in (
            Qt.Key_Left, Qt.Key_Right, Qt.Key_Up, Qt.Key_Home, Qt.Key_End
        ):
            self._bc_qing_da()          # 光标自己挪了：不再是"连着敲"
        elif event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            self._bc_da = self._bc_da[:-1]
            self._bc_guan()
        elif _wen and (len(_wen) > 1 or _wen.isspace() or _wen in self._BC_DUAN):
            self._bc_qing_da()          # 打了标点 / 空格：上一句算完
        elif len(_wen) == 1:
            self._bc_ji_ti(_wen)
        # 候选列表正开着：这几个键先归它使（否则回车会直接换下一条）
        if self._bc_zhankai():
            jian = event.key()
            if jian in (Qt.Key_Down, Qt.Key_Up):
                self._bc_yidong(1 if jian == Qt.Key_Down else -1)
                event.accept()
                return
            # 空格 / 回车上屏。Tab 不接（它绑着播放/停止，接了反而不听使唤）；
            # 中文输入法打空格是它自己的提交键，那种情况下按键压根不会传到这儿
            if jian in (
                Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter
            ):
                self._bc_shangping()
                event.accept()
                return
            if jian == Qt.Key_Escape:
                self._bc_guan()
                event.accept()
                return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._bc_qing_da()      # 换行 / 换条：重新开始算
            if event.modifiers() & Qt.ShiftModifier:
                self.textCursor().insertText("\\N\n")
            else:
                self.xiayitiao.emit()
            event.accept()
            return
        super().keyPressEvent(event)
        if event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            # 刚删过东西：哪一行行尾的 \N 没了，那一处的换行也一并去掉
            self._zhengli_huanhang()

    def _zhengli_huanhang(self):
        """行尾的 \\N 被删掉：那一处的换行跟着没了，两行当场并回一行

        规矩：每行行尾挂着 \\N，最后一行没有。所以某行行尾缺 \\N（后面还有行）
        就说明那处的标签被删了 —— 把那个换行符也删掉，删 \\N 就等于取消换行。
        只删换行符本身，撤销栈还是按你操作的那一下算。
        """
        blk = self.document().firstBlock()
        sha = []
        while blk.isValid() and blk.next().isValid():
            if not blk.text().endswith("\\N"):
                sha.append(blk.position() + blk.length() - 1)
            blk = blk.next()
        if not sha:
            return
        ze = QtGui.QTextCursor(self.document())
        ze.beginEditBlock()
        for wei in reversed(sha):
            ze.setPosition(wei)
            ze.deleteChar()
        ze.endEditBlock()

    # ---- 输入补全（照这条字幕文件里已有的句子补，像代码补全那样）----
    # 打到一半停手就在光标下面列几条候选：↑↓ 挑、空格 / 回车上屏、Esc 关掉、
    # 也能直接点。候选只来自「当前这份字幕里已有的文字」，不是模型瞎编。
    _BC_DUAN = (
        " \t\n\u3000，。！？、,.!?;；:：…—～「」『』（）()【】[]{}<>《》"
        "\"'“”‘’/\\"
    )

    def shezhi_buchong_ci(self, ci):
        """换一批补全候选（字幕列表整表变了就换一次）"""
        men = []
        you = set()
        for w in ci or []:
            w = str(w or "").strip()
            if len(w) < 2 or len(w) > 60 or w in you:
                continue
            you.add(w)
            men.append(w)
        self._bc_ci = men
        if not men:
            self._bc_guan()

    def shezhi_buchong_kai(self, kai):
        """「输入补全」开 / 关"""
        self._bc_kai = bool(kai)
        if not self._bc_kai:
            self._bc_guan()

    def buchong_kai(self):
        return bool(self._bc_kai)

    def _bc_dong_le(self):
        """框里字变了：等手停下来再筛（IM 打字中途会一直变，不能每次都弹）"""
        if self._bc_biren:
            self._bc_biren = False
            return
        if not self._bc_kai or not self._bc_ci:
            self._bc_guan()
            return
        self._bc_ji.start()

    def _bc_qianzhui(self):
        """刚敲的那几个字（最多 12 个）；没在打字就给空串

        光标前那一段不能直接当查询词：接着上一句往下打的时候，前面还有
        一大串旧字，整段拿去配根本配不上。所以这里记的是「这一路连敲的
        字」——用户按一下键记一个字、输入法上屏记一串，遇到标点 / 空格 /
        换行、点鼠标、换条字幕都清零。
        """
        return self._bc_da[-12:]

    def _bc_ji_ti(self, wen):
        """往「刚敲的字」里接一段（超过 12 个掐头）"""
        wen = str(wen or "")
        if not wen:
            return
        self._bc_da = (self._bc_da + wen)[-12:]

    def _bc_qing_da(self):
        self._bc_da = ""

    def _bc_tishi(self):
        """按光标前那段去候选里筛：最多列 8 条"""
        if not self._bc_kai or not self._bc_ci or not self.hasFocus():
            self._bc_guan()
            return
        qian = self._bc_qianzhui()
        if not qian:
            self._bc_guan()
            return
        zhi = []
        # 先挑「以这几个字开头」的，按原字幕顺序（跟原文对得上，好认）
        # 上限给到 40 条：弹窗只露 8 行，多的用滚轮翻 —— 名字开头往往一大堆
        # 句子，只挑 8 条的话想找的那句经常排不进去
        for w in self._bc_ci:
            if len(zhi) >= 40:
                break
            if len(w) > len(qian) and w.startswith(qian):
                zhi.append(w)
        # 还有空位：再补「中间含这几个字」的 —— 名字经常串在句子中间，
        # 例如打「瑠依碳」，想找的却是「其实我喜欢瑠依碳」这种
        if len(zhi) < 40:
            for w in self._bc_ci:
                if len(zhi) >= 40:
                    break
                if len(w) <= len(qian) or w in zhi:
                    continue
                if qian in w:
                    zhi.append(w)
        if not zhi:
            self._bc_guan()
            return
        self._bc_kai_lie(qian, zhi)

    def inputMethodEvent(self, event):
        """输入法上屏的那一串也记进「刚敲的字」（拼音打出来的中文走这条路）"""
        try:
            if event.commitString():
                wen = str(event.commitString())
                if any(ch in self._BC_DUAN for ch in wen):
                    self._bc_qing_da()      # 上屏的是标点 / 空格：上一句算完
                else:
                    self._bc_ji_ti(wen)
                    self._bc_ji.start()     # 上屏以后重新筛一次
        except Exception:      # noqa
            pass
        super().inputMethodEvent(event)

    def mousePressEvent(self, event):
        """鼠标点到别处：不再是"连着敲"，候选先收起来；字体面板也收掉"""
        self._ziti_pan_guan()
        self._bc_qing_da()
        self._bc_guan()
        super().mousePressEvent(event)

    def _bc_kai_lie(self, qian, zhi):
        """把候选列表摆到光标下面（不抢焦点：光标还在框里）"""
        lb = self._bc_lb
        if lb is None:
            lb = QtWidgets.QListWidget(self)
            lb.setWindowFlags(Qt.ToolTip)
            lb.setFocusPolicy(Qt.NoFocus)
            lb.setAttribute(Qt.WA_ShowWithoutActivating, True)
            lb.setStyleSheet(
                "QListWidget { background: #232323; color: #E8E8E8;"
                " border: 1px solid #4A4A4A; font-size: 13px; }"
                "QListWidget::item { padding: 3px 8px; }"
                "QListWidget::item:selected { background: #2E6FC4; color: #FFFFFF; }"
            )
            lb.itemClicked.connect(lambda _it: self._bc_shangping())
            self._bc_lb = lb
        self._bc_qian = qian
        lb.clear()
        # 每行前面带序号，方便数着看；原文另存在 UserRole 里，
        # 上屏时取原文（不然序号也跟着进框）
        for i, w in enumerate(zhi, 1):
            xiang = QtWidgets.QListWidgetItem(f"{i}. {w}")
            xiang.setData(Qt.UserRole, w)
            lb.addItem(xiang)
        lb.setCurrentRow(0)
        lb.setFixedWidth(max(200, min(420, self.viewport().width())))
        lb.setFixedHeight(min(8, len(zhi)) * 24 + 4)
        ju = self.cursorRect()
        dian = self.viewport().mapToGlobal(ju.bottomLeft())
        lb.move(dian.x(), dian.y() + 4)
        lb.show()

    def _bc_zhankai(self):
        return self._bc_lb is not None and self._bc_lb.isVisible()

    def _bc_yidong(self, bu):
        lb = self._bc_lb
        if lb is None or lb.count() <= 0:
            return
        lb.setCurrentRow((lb.currentRow() + bu) % lb.count())

    def _bc_shangping(self):
        """把选中的那条填进框（替掉刚打的那段前缀）"""
        lb = self._bc_lb
        if lb is None:
            return
        it = lb.currentItem()
        if it is None:
            return
        # 列表上那行是「3. 某某话」，真正要填进去的是存在 UserRole 里的原文
        wen = it.data(Qt.UserRole)
        if not wen:
            wen = it.text()
        qian = self._bc_qian
        cur = self.textCursor()
        if qian:
            cur.movePosition(
                QtGui.QTextCursor.Left, QtGui.QTextCursor.KeepAnchor, len(qian)
            )
        self._bc_biren = True       # 这一下不是用户打字，别再弹回来
        cur.insertText(wen)
        self.setTextCursor(cur)
        self._bc_qing_da()          # 上屏的字不算"刚敲"，接着打从空白算起
        self._bc_guan()

    def _bc_guan(self):
        self._bc_ji.stop()
        self._bc_qian = ""
        if self._bc_lb is not None and self._bc_lb.isVisible():
            self._bc_lb.hide()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._bc_guan()
        self.likai.emit()

    # ---- 锁定代码 ----
    def suoding(self):
        """「锁定代码」开着没开"""
        return bool(self._suoding)

    def shezhi_suoding(self, kai):
        """开 / 关「锁定代码」：框里当场重摆一遍

        重摆前用 wenben() 取一次 —— 锁定态下它会把该接的代码接回来，
        所以不管从哪边切，字都不会丢。
        """
        kai = bool(kai)
        if kai == self._suoding:
            return
        wen = self.wenben()
        self._suoding = kai
        # 锁定时边框套一圈淡琥珀色（一眼看出这个框只摆台词）
        self.setStyleSheet(_ys_bianji_kuang(self._zihao, kai))
        # 重摆这一下是"换显示"，不是用户改字 —— 挡住 textChanged 别往外发
        self.blockSignals(True)
        self.shezhi_wenben(wen)
        self.blockSignals(False)
        self.moveCursor(QtGui.QTextCursor.End)
        xie_bianji_suoding(kai)
        self.suoding_gaile.emit(kai)

    def _qiehuan_suoding(self):
        """右键菜单里点了那一下"""
        self.shezhi_suoding(not self._suoding)

    def contextMenuEvent(self, event):
        """右键：框本来那几项照旧；只有圈住 \\fn 字体名时才多一项「字体面板」"""
        cai = self.createStandardContextMenu()
        # 圈住了 \fn 后面的字体名才出这一项 —— 平时右键里根本没有它
        if self._ziti_duan() is not None:
            cai.addSeparator()
            zi_ti = cai.addAction("字体面板")
            # 菜单这会儿还在 exec_ 的嵌套循环里，等它关掉再弹面板
            zi_ti.triggered.connect(
                lambda _=False: QtCore.QTimer.singleShot(0, self._ziti_pan_kai)
            )
        cai.addSeparator()
        xiang = cai.addAction("锁定代码")
        xiang.setCheckable(True)
        xiang.setChecked(bool(self._suoding))
        xiang.triggered.connect(lambda _=False: self._qiehuan_suoding())
        cai.exec_(event.globalPos())

    # ---- 框里的显示写法 <-> 字幕文本 ----
    def shezhi_wenben(self, wen):
        """把一条字幕的文字填进框（框里是带 \\N 标记的显示写法）

        「锁定代码」开着时：从行里第一个 { 到最后一个 } 那一整段（含夹在中间的
        字）都不摆进框，只摆台词；顺手把这段和整行原文记下来 —— 全选删除重写
        的时候靠它们把代码接回去。
        """
        self._bc_guan()          # 换了一条字幕：旧的候选列表作废
        self._bc_qing_da()       # "刚敲的字"也从空白算起
        wen = str(wen or "")
        if self._suoding:
            self._suoding_yuan = wen
            chun = _suoding_chun_wen(wen)
            if chun != wen:
                # 新台词以后整段放在**最后一个文字**那个位置：它前面的标签块
                # 收进 _suoding_qian、后面的收进 _suoding_hide，中间那些文字段
                # 丢掉（用户改字时看到的就是 chun，自己会重打）。
                # 这样 {\r} 之后那块正文标签照样罩得住，不会因为把字挪到前面
                # 就不发光了。
                wei_hou = -1
                i = 0
                while i < len(wen):
                    if wen[i] == "{":
                        j = wen.find("}", i)
                        if j < 0:
                            break
                        i = j + 1
                        continue
                    if not wen[i].isspace():
                        wei_hou = i
                    i += 1
                if wei_hou >= 0:
                    self._suoding_qian = _qu_wen_liu_kuai(wen[:wei_hou])
                    self._suoding_hide = wen[wei_hou + 1:]
                else:
                    self._suoding_qian = ""
                    self._suoding_hide = ""
                wen_xian = chun
            else:
                self._suoding_qian = ""
                self._suoding_hide = ""
                wen_xian = wen
            self._suoding_chun = wen_xian    # 没动过字就整行还回去
        else:
            self._suoding_yuan = ""
            self._suoding_qian = ""
            self._suoding_hide = ""
            self._suoding_chun = ""
            wen_xian = wen
        self.setPlainText(_kuang_jin(wen_xian))

    def wenben(self):
        """取框里的文字，按字幕文本给出去（换行认 \\N，没有真换行）

        「锁定代码」开着时：框里只看得见台词，但全选删掉重写也不会真丢 ——
        藏起来那一段自动接回去；整行一个字没动过就照原文整行还回去。
        """
        xian = _kuang_chu(self.toPlainText())
        if not self._suoding:
            return xian
        if xian == self._suoding_chun:      # 一个字没动过：整行照搬，标签一个不丢
            return self._suoding_yuan
        return self._suoding_qian + xian + self._suoding_hide

    def gengxin_wenben(self, wen):
        """边调边看用：换掉框里的文字，但不往外发 textChanged（这不算用户改字）

        调色板里拖颜色的时候，框里那串 {\\c…\\1a…} 要跟着一段段变出来（AEG
        就是这样），所以每调一下都得重填一次。重填会把选中冲掉，填完按原来
        圈住的那几个字再圈回去 —— 那几个字本身没变，只是前后多了标签。
        """
        wen = str(wen or "")
        if not self._suoding and self.wenben() == wen:
            return
        jiu = self.textCursor()
        xuan_zi = ""
        wei = int(jiu.position())
        if jiu.hasSelection():
            xuan_zi = self.toPlainText()[jiu.selectionStart():jiu.selectionEnd()]
            wei = int(jiu.selectionStart())
        self.blockSignals(True)
        self.shezhi_wenben(wen)
        self.blockSignals(False)
        if not xuan_zi:
            return
        # 圈住的那段字在新文本里还在（前后多了标签而已）：找离原位置最近的那一处
        quan = self.toPlainText()
        qi, zhi = -1, -1
        kai = 0
        while True:
            zhao = quan.find(xuan_zi, kai)
            if zhao < 0:
                break
            if qi < 0 or abs(zhao - wei) < abs(qi - wei):
                qi, zhi = zhao, zhao + len(xuan_zi)
            kai = zhao + 1
        if qi >= 0 and zhi > qi:
            ze = self.textCursor()
            ze.setPosition(qi)
            ze.setPosition(zhi, QtGui.QTextCursor.KeepAnchor)
            self.setTextCursor(ze)

    def _kuang_wei(self, wei):
        """字幕文本里的位置 -> 框里的位置

        「锁定代码」开着时行内每个 {…} 块都不在框里，位置得把它们刨掉。
        """
        wen = self.wenben()
        wei = max(0, min(int(wei), len(wen)))
        jian = wen[:wei]
        if self._suoding:
            # 位置之前有几个字符属于标签块就减掉几个（落在块中间就贴到块前）
            jian = re.sub(r"\{[^{}]*\}", "", jian)
        return len(jian) + jian.count("\\N")    # 每个 \N 在框里多带一个真换行

    def shuju_wei(self, wei):
        """框里的位置 -> 字幕文本里的位置（工具栏往选中那段加标签要用）"""
        kuang = self.toPlainText()
        wei = max(0, min(int(wei), len(kuang)))
        jian = wei - kuang[:wei].count("\n")
        if self._suoding:
            # 往回找：数到第 jian 个「不在块里」的字符，就是它在字幕文本里的位置
            wen = self.wenben()
            kan = 0
            for m in re.finditer(r"\{[^{}]*\}|.", wen):
                if m.group(0).startswith("{"):
                    continue
                if kan >= jian:
                    return m.start()
                kan += 1
            return len(wen)
        return jian

    def dingwei_shuju(self, qi, zhi):
        """按字幕文本的位置在框里圈出这一段（搜索定位用）"""
        ze = self.textCursor()
        ze.setPosition(self._kuang_wei(qi))
        ze.setPosition(self._kuang_wei(zhi), QtGui.QTextCursor.KeepAnchor)
        self.setTextCursor(ze)

    def insertFromMimeData(self, yuan):
        """粘进来的多行文字：真换行按「\\N + 换行」落进来，不会粘成一坨"""
        wen = str(yuan.text() or "")
        if "\n" in wen:
            self.textCursor().insertText(wen.replace("\n", "\\N\n"))
            return
        super().insertFromMimeData(yuan)


def _yanse_to_ass(yan):
    """QColor -> ASS 写的 &HBBGGRR&（ASS 是蓝绿红倒着写的）"""
    return f"&H{yan.blue():02X}{yan.green():02X}{yan.red():02X}&"


def _zuiduo_zishu(wenben):
    """一条字幕最长那一行有几个字（行内标签不算，AEG 的字符数框就是这个）"""
    chun = _chun_wen(wenben)
    hang = chun.replace("\\N", "\n").replace("\\n", "\n").split("\n")
    return max([len(x.strip()) for x in hang] or [0])


class _ZimuGongjulan(QtWidgets.QWidget):
    """字幕编辑区上方那排（照 AEG 的 SubsEditBox 抄）

    第 1 排：注释 / 样式 + 编辑 / 说话人 / 最长一行字数
    第 2 排：层 / 开始 / 结束 / 时长
    第 3 排：B I U S fn / 四色 / 改完跳下一条
    窗口够宽时第 3 排自动并到第 2 排后面（AEG 的 OnSize 就是这么干的）。

    这排只管"把当前这条的值显示出来"和"把用户改的往外发"，至于怎么落库、怎么
    重画、怎么写回 ASS，全是外面的事。往外发的统一是 gongju_gaile(哪个字段, 值)：
    yang 样式 / shuo 说话人 / ceng 层 / zhushi 注释 / qi zhi 时间 /
    tag 行内标签 / yanse 颜色 / bianji 打开样式编辑器 / xiayihang 新建下一条。
    """

    gongju_gaile = pyqtSignal(str, object)
    # 调色板里拖动时的临时颜色（还没点确定）：(哪个色, ASS 色值, 选区) / None
    # None = 这一轮调色结束，把预览撤掉、原文还回去
    shishi_yanse = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tian = False      # 正往里填值：这会儿控件自己发的信号不算用户改
        self._shuo_yifa = ""    # 说话人上次发出去的值（同一次改动别发两遍，见 _shuo_gaile）
        self._zi_anniu = {}
        self._yanse_anniu = {}
        self._qi_ms = 0
        self._zhi_ms = 0
        self._fps = 0.0         # 视频帧率：按帧看时间用（外面 shezhi_fps 给）
        self._zhen = False      # 现在显示的是帧号还是时间
        self._bingpai = False   # 第 3 排现在是不是并到第 2 排后面了
        self._yao_kuan = 0      # 并排需要多宽（量一次记着，见 _pai_yang）
        self._mid = []          # 第 2 排的控件
        self._bot = []          # 第 3 排的控件
        self._ziti = QtGui.QFont()
        self._ziti_daxiao = 0   # 这条字幕现在用的字号（给字体框先摆上）
        self._ziti_cu = False   # 现在是不是粗体（同上，字体框「字形」先摆上）
        self._ziti_xie = False  # 现在是不是斜体
        self._ziti_xia = False  # 现在有没有下划线（字体框「效果」）
        self._ziti_shan = False  # 现在有没有删除线
        self._ziti_se = "#FFFFFF"   # 现在的主色（字体框「颜色」）
        self._yanse = {"c1": "#FFFFFF", "c2": "#FF0000",
                       "c3": "#000000", "c4": "#000000"}
        # 四个色现在的透明度（ASS 口径 0 = 不透明）：调色板打开时摆上它，
        # 调完跟它一样就不写 \1a（AEG 不动透明度只写 \c）
        self._yanse_tou = {"c1": 0, "c2": 0, "c3": 0, "c4": 0}
        self._wenben_kuang = None   # 编辑框（外面给）：有选中的字就只对那段动手

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(0, 0, 0, 0)
        wai.setSpacing(4)

        # ---- 第一行：注释 / 样式 / 说话人 / 最长一行字数 ----
        y1 = QtWidgets.QHBoxLayout()
        y1.setSpacing(6)

        self.gou_zhushi = QtWidgets.QCheckBox("注释")
        self.gou_zhushi.setToolTip(
            "勾上 = 这条是注释：不画在画面上，存进 ASS 是 Comment 行"
        )
        self.gou_zhushi.setStyleSheet(_ys_xuanxiang())
        y1.addWidget(self.gou_zhushi)

        self.xia_yang = QtWidgets.QComboBox()
        # 宽度不写死：照 AEG 的 top_sizer，样式和说话人各占 2 份富余宽度，
        # 窗口拉宽它俩跟着长、拉窄跟着缩（份数在下面 addWidget 的第二个参数）。
        # 底下这个最小值只保证再窄也不挤成一条线。
        self.xia_yang.setMinimumWidth(110)
        self.xia_yang.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.xia_yang.setMinimumContentsLength(4)
        self.xia_yang.setToolTip("该行的样式")
        # 弹出列表往"大而长"上做：行更高、比输入框宽、一次列 20 条。
        # Qt 默认那条又窄又挤，样式名长一点就看不全，翻起来也累。
        bang = self.xia_yang.view()
        bang.setMinimumWidth(240)
        bang.setStyleSheet(
            "QAbstractItemView::item { min-height: 26px; padding-left: 4px; }"
        )
        self.xia_yang.setMaxVisibleItems(20)
        # 滚轮落在它上面 = 上一条 / 下一条换样式（照 AEG），见 eventFilter
        self.xia_yang.installEventFilter(self)
        y1.addWidget(self.xia_yang, 2)

        self.an_yang = QtWidgets.QPushButton("编辑")
        self.an_yang.setToolTip("打开样式编辑器")
        self.an_yang.setStyleSheet(_ys_ci_anniu())
        y1.addWidget(self.an_yang)

        self.xia_shuo = QtWidgets.QComboBox()
        # 照 AEG 的 actor 框：能下拉选，也能直接打字（Ctrl+C 复制、右键菜单）
        self.xia_shuo.setEditable(True)
        # 跟样式下拉一样按份数伸缩（照 AEG 的 actor_box，那份也是 2）
        self.xia_shuo.setMinimumWidth(100)
        self.xia_shuo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.xia_shuo.setMinimumContentsLength(4)
        self.xia_shuo.setToolTip("这一行的说话人：下拉挑已有的，也能直接打一个新名字")
        # 弹出列表往"大而长"上做：跟样式下拉一个待遇
        bang = self.xia_shuo.view()
        bang.setMinimumWidth(240)
        bang.setStyleSheet(
            "QAbstractItemView::item { min-height: 26px; padding-left: 4px; }"
        )
        self.xia_shuo.setMaxVisibleItems(20)
        # 焦点离开时兜一次"打完了"（editingFinished 在只按上下键换项、没动字
        # 的时候不一定发）；放行不拦，见 eventFilter
        self.xia_shuo.lineEdit().installEventFilter(self)
        y1.addWidget(self.xia_shuo, 2)

        # 最长一行字数：我们没有特效框，它就直接跟在说话人后面，也拿框装起来
        self.lian_zishu = QtWidgets.QLineEdit("0")
        self.lian_zishu.setReadOnly(True)
        self.lian_zishu.setAlignment(Qt.AlignCenter)
        self.lian_zishu.setFixedWidth(46)
        self.lian_zishu.setToolTip("在当前字幕行的最长行的字符数。")
        self.lian_zishu.setStyleSheet(_ys_shuru())
        y1.addWidget(self.lian_zishu)

        # 两个界面开关（照 AEG / ARC）：只作开关，不挂快捷键
        self.gou_gen_tiao = QtWidgets.QCheckBox("画面跟随")
        self.gou_gen_tiao.setToolTip(
            "选中字幕时画面跟着跳\n"
            "照 AEG：勾上 = 在字幕列表里点一条，画面跟着跳到它的开头；\n"
            "不勾 = 只选中那一条，播放头和画面都不跟过去"
        )
        self.gou_gen_tiao.setStyleSheet(_ys_xuanxiang())
        y1.addWidget(self.gou_gen_tiao)

        self.gou_shishi_gun = QtWidgets.QCheckBox("时间轴跟随")
        self.gou_shishi_gun.setToolTip(
            "时间轴实时滚动\n"
            "照 ARC：勾上 = 播放时播放头定在视口中间，时间轴往左滚；\n"
            "不勾 = 播放头在时间轴上往前走，走出视野才挪一屏"
        )
        self.gou_shishi_gun.setStyleSheet(_ys_xuanxiang())
        y1.addWidget(self.gou_shishi_gun)

        self.gou_bofangtou_xuanzhong = QtWidgets.QCheckBox("播放头选中")
        self.gou_bofangtou_xuanzhong.setToolTip(
            "播放头压到哪条字幕就自动选中它\n"
            "勾上 = 播放头落在某条字幕的区间里，那条自动被选中（时间轴绿框、\n"
            "字幕列表跟着选、编辑区也切过去）；\n"
            "播放头走到没字幕的地方就保持上一次的选中，不清空"
        )
        self.gou_bofangtou_xuanzhong.setStyleSheet(_ys_xuanxiang())
        y1.addWidget(self.gou_bofangtou_xuanzhong)

        y1.addStretch(1)

        wai.addLayout(y1)

        # ---- 第 2 排：层 / 开始 / 结束 / 时长 ----
        self.pai2 = QtWidgets.QWidget()
        self.h2 = QtWidgets.QHBoxLayout(self.pai2)
        self.h2.setContentsMargins(0, 0, 0, 0)
        self.h2.setSpacing(6)
        self.h2.addStretch(1)   # 末尾留个撑开的空档：控件都挤在左边

        # ---- 第 3 排：B I U S fn / 四色 / 改完跳下一条 ----
        self.pai3 = QtWidgets.QWidget()
        self.h3 = QtWidgets.QHBoxLayout(self.pai3)
        self.h3.setContentsMargins(0, 0, 0, 0)
        self.h3.setSpacing(6)
        self.h3.addStretch(1)

        def _mid(kuang):
            self._mid.append(kuang)
            self.h2.insertWidget(self.h2.count() - 1, kuang)   # 排在空档前
            return kuang

        def _bot(kuang):
            self._bot.append(kuang)
            self.h3.insertWidget(self.h3.count() - 1, kuang)
            return kuang

        _mid(_zici_wenben("层"))
        self.shuzi_ceng = _mid(self._shuzi(0, 99999, 54, "层次编号"))

        _mid(_zici_wenben("开始"))
        self.shuru_kaishi = _mid(self._shijian_shuru("开始时间"))

        _mid(_zici_wenben("结束"))
        self.shuru_jieshu = _mid(self._shijian_shuru("结束时间"))

        # 时长：能改 —— 改它就等于改结束时间（开始时间不动），照 AEG
        self.lian_shichang = _mid(
            self._shijian_shuru("该行持续时间")
        )

        for jian, zi, tip in (
            ("b", "B", "加粗"),
            ("i", "I", "斜体"),
            ("u", "U", "下划线"),
            ("s", "S", "删除线"),
        ):
            an = QtWidgets.QPushButton(zi)
            an.setCheckable(True)
            an.setFixedSize(26, 24)
            an.setToolTip(f"在光标位置添加{tip}标签(\\{jian})")
            an.setStyleSheet(self._an_yangshi())
            _bot(an)
            self._zi_anniu[jian] = an

        self.an_fn = QtWidgets.QPushButton("fn")
        self.an_fn.setFixedSize(34, 24)
        self.an_fn.setToolTip("设置字体和大小")
        self.an_fn.setStyleSheet(_ys_ci_anniu())
        _bot(self.an_fn)

        for wei, tip in (
            ("c1", "设置主要填充色标签(\\c)，应用于光标的位置之后"),
            ("c2", "设置次要填充色（用于卡拉OK效果）标签(\\2c)，应用于鼠标的位置之后"),
            ("c3", "设置边框填充色标签(\\3c)，应用于光标的位置之后"),
            ("c4", "设置阴影填充色标签(\\4c)，应用于光标的位置之后"),
        ):
            an = QtWidgets.QPushButton()
            an.setFixedSize(28, 24)
            an.setToolTip(tip)
            an.setStyleSheet(_ys_ci_anniu())
            _bot(an)
            self._yanse_anniu[wei] = an

        self.an_xiayihang = QtWidgets.QPushButton("✓")
        self.an_xiayihang.setFixedSize(26, 24)
        self.an_xiayihang.setToolTip("提交并换行")
        self.an_xiayihang.setStyleSheet(_ys_ci_anniu())
        _bot(self.an_xiayihang)

        # 时间 / 帧：切字幕列表和上面时间框按哪种看（照 AEG 的 Time / Frames）
        self._moshi_zu = QtWidgets.QButtonGroup(self)
        for zi, tishi, zhen in (
            ("时间", "开始/结束看时间", False),
            ("帧", "开始/结束看帧号", True),
        ):
            an = QtWidgets.QRadioButton(zi)
            an.setChecked(not zhen)
            an.setToolTip(tishi)
            an.setStyleSheet(_ys_xuanxiang())
            self._moshi_zu.addButton(an)
            _bot(an)
            if zhen:
                self.an_zhen = an
            else:
                self.an_shijian = an

        # 计数：[当前条/总条数/剩余条数]，贴在这一排最右（"时间 / 帧"右边那片空白）
        self.ji_shu = QtWidgets.QLabel("[0/0/0]")
        self.ji_shu.setObjectName("YsgHint")
        self.ji_shu.setToolTip("当前条 / 总条数 / 剩余条数")
        self.h3.addWidget(self.ji_shu)

        wai.addWidget(self.pai2)
        wai.addWidget(self.pai3)

        # ---- 往外发 ----
        self.gou_zhushi.toggled.connect(
            lambda kai: self._fa("zhushi", bool(kai))
        )
        self.gou_gen_tiao.toggled.connect(
            lambda kai: self._fa("gen_tiao", bool(kai))
        )
        self.gou_shishi_gun.toggled.connect(
            lambda kai: self._fa("shishi_gun", bool(kai))
        )
        self.gou_bofangtou_xuanzhong.toggled.connect(
            lambda kai: self._fa("bofangtou_xuanzhong", bool(kai))
        )
        self.xia_yang.currentTextChanged.connect(
            lambda ming: self._fa("yang", str(ming or "").strip())
        )
        # 说话人：下拉挑中 / 在框里打完（回车、焦点离开）才算改完，见 _shuo_gaile。
        # 不能一敲字就发 —— 每发一次外面就重写一遍字幕文件，逐字发会卡，而且
        # 候选表重建会把正打着的字清掉、光标蹦到末尾
        self.xia_shuo.activated.connect(self._shuo_gaile)
        self.xia_shuo.lineEdit().editingFinished.connect(self._shuo_gaile)
        self.an_yang.clicked.connect(lambda: self._fa("bianji", "yang"))
        self.an_xiayihang.clicked.connect(lambda: self._fa("xiayihang", True))
        self.shuzi_ceng.valueChanged.connect(lambda v: self._fa("ceng", int(v)))
        for jian, an in self._zi_anniu.items():
            an.toggled.connect(
                lambda kai, j=jian: self._fa(
                    "tag", (j, bool(kai), self._xuan_qu())
                )
            )
        self.an_fn.clicked.connect(self._xuan_ziti)
        for wei, an in self._yanse_anniu.items():
            an.clicked.connect(lambda _=False, w=wei: self._xuan_yanse(w))
        self.shuru_kaishi.editingFinished.connect(self._kaishi_wangou)
        self.shuru_jieshu.editingFinished.connect(self._jieshu_wangou)
        self.lian_shichang.editingFinished.connect(self._shichang_wangou)
        self.an_shijian.toggled.connect(
            lambda kai: kai and self._huan_moshi(False)
        )
        self.an_zhen.toggled.connect(
            lambda kai: kai and self._huan_moshi(True)
        )

    # ---- 小零件 ----
    def _shuzi(self, zui_xiao, zui_da, kuan, tishi):
        kuang = QtWidgets.QSpinBox()
        kuang.setRange(zui_xiao, zui_da)
        kuang.setMinimumWidth(kuan)
        kuang.setMaximumWidth(kuan + 26)
        kuang.setToolTip(tishi)
        kuang.setStyleSheet(_ys_shuzi())
        return kuang

    def _shijian_shuru(self, tishi):
        kuang = QtWidgets.QLineEdit()
        kuang.setMinimumWidth(78)
        kuang.setMaximumWidth(120)
        kuang.setAlignment(Qt.AlignCenter)     # 时间 / 帧号都居中，照 AEG 那样
        kuang.setToolTip(f"{tishi}（0:00:05.65 这种写法）")
        kuang.setStyleSheet(_ys_shuru())
        return kuang

    def _an_yangshi(self):
        c = _ys()
        return _ys_ci_anniu() + f"""
        QPushButton:checked {{
            background-color: {c['zhuse']};
            color: #ffffff;
            border-color: {c['zhuse']};
        }}
        """

    # ---- 宽了就并排（照 AEG 的 OnSize） ----
    def resizeEvent(self, shi):
        super().resizeEvent(shi)
        self._pai_yang()

    def _pai_yang(self):
        """第 3 排要不要并到第 2 排后面：够宽就并，不够就分两排"""
        if not self._bot:
            return
        if self._yao_kuan <= 0:
            # 两排各自排下来要多宽：量一次记着（并排以后就量不准了）
            self._yao_kuan = (
                self.h2.sizeHint().width()
                + self.h3.sizeHint().width()
                + 30
            )
        he = self.width() >= self._yao_kuan
        if he == self._bingpai:
            return
        self._bingpai = he
        if he:
            for kuang in list(self._bot):
                self.h2.insertWidget(self.h2.count() - 1, kuang)
            # 计数那个 [当前/总数/剩余] 也是第三排的，并排时要一起搬 ——
            # 它不在 _bot 里（不是按钮），以前留在这儿，第三排一藏它就跟着没了
            self.h2.addWidget(self.ji_shu)
            self.pai3.hide()
        else:
            for kuang in list(self._bot):
                self.h3.insertWidget(self.h3.count() - 1, kuang)
            self.h3.addWidget(self.ji_shu)
            self.pai3.show()

    def _fa(self, jian, zhi):
        if self._tian:
            return
        self.gongju_gaile.emit(jian, zhi)

    def _shuo_gaile(self):
        """说话人改完了（下拉挑的 / 打完了）：发给外面

        去重：同一次改动可能从两条路进来（下拉挑中 + 焦点离开，或者
        editingFinished + 焦点离开），值没变就不再发。
        """
        if self._tian:
            return
        ming = str(self.xia_shuo.currentText() or "").strip()
        if ming == self._shuo_yifa:
            return
        self._shuo_yifa = ming
        self._fa("shuo", ming)

    def eventFilter(self, duixiang, shijian):
        """样式下拉上滚轮：往上滚一格 = 上一个样式，往下滚 = 下一个

        换了之后走的是 currentTextChanged 那条老路，跟鼠标点选完全一样。
        事件吃掉，别让滚轮冒出去把外面的列表 / 时间轴滚走。

        说话人框（能打字那个）：焦点一离开就算"打完了"。照旧放行 ——
        LineEdit 自己的 focusOutEvent 还得跑，它可能也会发一次
        editingFinished，_shuo_gaile 里去重，不会发两遍。
        """
        if duixiang is self.xia_yang and shijian.type() == QtCore.QEvent.Wheel:
            bu = shijian.angleDelta().y()
            ge = self.xia_yang.count()
            if bu and ge:
                xin = self.xia_yang.currentIndex() + (-1 if bu > 0 else 1)
                self.xia_yang.setCurrentIndex(max(0, min(ge - 1, xin)))
            return True
        if duixiang is self.xia_shuo.lineEdit():
            if shijian.type() == QtCore.QEvent.FocusOut:
                self._shuo_gaile()
        return super().eventFilter(duixiang, shijian)

    def _kaishi_wangou(self):
        ms = self._du_shijian(self.shuru_kaishi)
        if ms is None:
            self._tian_shijian()
            return
        self._fa("qi", int(ms))

    def _jieshu_wangou(self):
        ms = self._du_shijian(self.shuru_jieshu)
        if ms is None:
            self._tian_shijian()
            return
        self._fa("zhi", int(ms))

    def _shichang_wangou(self):
        """改了时长：结束时间 = 开始时间 + 这个时长（开始时间不动，照 AEG）

        读不出来、或者算出来不比开始晚（时长不是正数），就把三个框还原。
        """
        chang = self._du_shijian(self.lian_shichang)
        if chang is None or chang <= 0:
            self._tian_shijian()
            return
        self._fa("zhi", int(self._qi_ms + chang))

    def _du_shijian(self, kuang):
        """读开始 / 结束框：看帧的时候框里是帧号，看时间的时候是时间。读不出来给 None"""
        t = str(kuang.text() or "").strip()
        if self._zhen:
            if not re.match(r"^\d+$", t):
                return None
            if kuang is self.lian_shichang:
                return _zhen_to_ms(int(t), self._fps)       # 时长：几帧
            # 开始框按"块头"认、结束框按"块尾"认（照 AEG，见 ms_tou_zhen）
            return _zhen_to_ms(
                int(t), self._fps, wei=(kuang is self.shuru_jieshu)
            )
        return _wenben_to_ms(t)

    def _huan_moshi(self, zhen):
        """切「时间 / 帧」：框里换成对应的写法，再告诉外面列表也跟着换"""
        zhen = bool(zhen)
        if zhen == self._zhen:
            return
        self._zhen = zhen
        self._tian_shijian()
        if self._tian:
            return
        self.gongju_gaile.emit("moshi", "zhen" if zhen else "shijian")

    def shezhi_jishu(self, xu, zong):
        """右下角那个 [当前/总数/剩余]

        xu 是当前选中的第几条（0 起算）—— 字幕列表选中的那条、或者时间轴上
        选中的那个块，单选才有；多选 / 没选中给 -1，这时候"当前"算 0。
        """
        try:
            zong = max(0, int(zong or 0))
        except (TypeError, ValueError):
            zong = 0
        try:
            xu = int(xu)
        except (TypeError, ValueError):
            xu = -1
        dang = xu + 1 if 0 <= xu < zong else 0
        self.ji_shu.setText(f"[{dang}/{zong}/{zong - dang}]")

    def shezhi_kaiguan(self, gen_tiao=True, shishi_gun=False,
                       bofangtou_xuanzhong=False):
        """外面读 ini 之后把三个开关的初始状态摆上（摆的时候不往外发信号）"""
        jiu = self._tian
        self._tian = True
        try:
            self.gou_gen_tiao.setChecked(bool(gen_tiao))
            self.gou_shishi_gun.setChecked(bool(shishi_gun))
            self.gou_bofangtou_xuanzhong.setChecked(
                bool(bofangtou_xuanzhong)
            )
        finally:
            self._tian = jiu

    def shezhi_moshi(self, zhen):
        """外面切了模式（列表那边）：radio 和时间框跟着换"""
        zhen = bool(zhen)
        if zhen != self._zhen:
            self._zhen = zhen
            if zhen:
                self.an_zhen.setChecked(True)
            else:
                self.an_shijian.setChecked(True)
        self._tian_shijian()

    def _tian_shijian(self):
        """把开始 / 结束 / 时长三个框按当前模式填上"""
        jiu = self._tian      # 外面可能正在填值，别给它提前解了
        self._tian = True
        try:
            if self._zhen:
                self.shuru_kaishi.setToolTip("开始时间")
                self.shuru_jieshu.setToolTip("结束时间")
                self.lian_shichang.setToolTip("该行持续时间")
                self.shuru_kaishi.setText(
                    _zhen_wenben(self._qi_ms, self._fps, wei=False)
                )
                self.shuru_jieshu.setText(
                    _zhen_wenben(self._zhi_ms, self._fps, wei=True)
                )
                self.lian_shichang.setText(
                    str(
                        max(
                            0,
                            ms_tou_zhen(self._zhi_ms, self._fps, wei=True)
                            - ms_tou_zhen(self._qi_ms, self._fps, wei=False)
                            + 1,
                        )
                    )
                )
            else:
                self.shuru_kaishi.setToolTip("开始时间")
                self.shuru_jieshu.setToolTip("结束时间")
                self.lian_shichang.setToolTip("该行持续时间")
                self.shuru_kaishi.setText(
                    _ass_shi_jian_wenben(self._qi_ms)
                )
                self.shuru_jieshu.setText(_ass_shi_jian_wenben(self._zhi_ms))
                self.lian_shichang.setText(
                    _ass_shi_jian_wenben(max(0, self._zhi_ms - self._qi_ms))
                )
        finally:
            self._tian = jiu

    def shezhi_fps(self, fps):
        """视频帧率给过来（按帧看时间要用）；不知道帧率就不让切到帧"""
        try:
            fps = float(fps or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        self._fps = max(0.0, fps)
        self.an_zhen.setEnabled(self._fps > 0)
        if self._fps <= 0 and self._zhen:
            self.an_shijian.setChecked(True)      # 会自己走 _huan_moshi
        elif self._zhen:
            self._tian_shijian()                  # 帧率换了，帧号得重算

    def shezhi_wenben_kuang(self, kuang):
        """外面把编辑框给进来：框里选中了一段字，按钮就只对那段动手（照 AEG）"""
        self._wenben_kuang = kuang

    def _xuan_qu(self):
        """编辑框里选中的那一段（起, 止）；没选东西给 None

        注意要在弹对话框之前问，弹完回来光标可能就没了。

        框里是带 \\N 标记的显示写法（比字幕文本多着真换行），位置得换算回字幕
        文本的坐标 —— 外面拿这个位置往字幕文本里插标签。
        """
        kuang = self._wenben_kuang
        if kuang is None:
            return None
        cur = kuang.textCursor()
        if not cur.hasSelection():
            return None
        qi, zhi = int(cur.selectionStart()), int(cur.selectionEnd())
        huan = getattr(kuang, "shuju_wei", None)
        if huan is not None:
            qi, zhi = huan(qi), huan(zhi)
        return (qi, zhi) if zhi > qi else None

    def _xuan_ziti(self):
        """fn 按钮：挑字体 + 字号 + 字形 + 下划线/删除线 + 颜色

        往这条字幕里写 \\fn \\fs \\b \\i \\u \\s \\c，跟 AEG 的 fn 按钮一个
        做法：只有跟原来那条不一样的才写。选「粗斜体」就是
        {\\fn宋体\\b1\\i1}。（AEG 那个框的颜色、下划线、删除线是坏的，
        它只认字体名和字号；我们这边三项都真写进去。）
        """
        if self._tian:
            return
        xuan = self._xuan_qu()
        ming, daxiao, cu, xie, xia, shan, se, hao = YsgFontDialog.tiao(
            self,
            self._ziti.family(),
            self._ziti_daxiao,
            "字体",
            self._ziti_cu,
            self._ziti_xie,
            self._ziti_xia,
            self._ziti_shan,
            self._ziti_se,
        )
        if not hao or not ming:
            return
        biao = ming
        if daxiao > 0 and daxiao != self._ziti_daxiao:
            biao += "\\fs" + str(daxiao)
        if cu != self._ziti_cu:
            biao += "\\b" + ("1" if cu else "0")
        if xie != self._ziti_xie:
            biao += "\\i" + ("1" if xie else "0")
        if xia != self._ziti_xia:
            biao += "\\u" + ("1" if xia else "0")
        if shan != self._ziti_shan:
            biao += "\\s" + ("1" if shan else "0")
        if se and str(se).upper() != str(self._ziti_se or "").upper():
            zi_se = QtGui.QColor(str(se))
            if zi_se.isValid():
                biao += "\\c" + _yanse_to_ass(zi_se)
        self._fa("tag", ("fn", biao, xuan))

    def _xuan_yanse(self, wei):
        """四个颜色按钮：挑一个颜色，往这条字幕里写 \\c / \\2c / \\3c / \\4c

        调色板是照 AEG 复刻的那一个（widgets/color_dialog.py）。行内 \\c 只写
        RGB，不带 alpha（要透明得另写 \\1a），所以这儿不给透明度那一栏。

        边调边看：调色板里每动一下颜色就把临时结果发出去（画面跟着变），
        点确定才真正写回去；取消就把原文还回来。跟 AEG 一样。
        """
        if self._tian:
            return
        xuan = self._xuan_qu()
        jiu_a = int(self._yanse_tou.get(wei, 0) or 0)
        qi = _yanse_qt(self._yanse.get(wei) or "#FFFFFF", 255 - jiu_a)

        def kan(se):
            self.shishi_yanse.emit(
                (wei, _yanse_to_ass(se), xuan, 255 - int(se.alpha()), jiu_a)
            )

        yan, hao = YsgColorDialog.tiao(
            self, qi, alpha=True, biaoti="选颜色", shishi=kan
        )
        self.shishi_yanse.emit(None)      # 撤掉预览（后面按确定的结果重来）
        if not hao or yan is None:
            return
        self._fa(
            "yanse",
            (wei, _yanse_to_ass(yan), xuan, 255 - int(yan.alpha()), jiu_a),
        )

    # ---- 往控件里填值 / 换候选 ----
    def shezhi_yangshi_ming(self, ming_liebiao):
        """样式下拉的候选（打开字幕 / 样式改完时给一次）"""
        jiu = self.xia_yang.currentText()
        self._tian = True
        self.xia_yang.clear()
        self.xia_yang.addItems([str(x) for x in (ming_liebiao or [])])
        if jiu:
            self.xia_yang.setCurrentText(jiu)
        self._tian = False

    def shezhi_shuo_ming(self, ming_liebiao):
        """说话人下拉的候选

        ming_liebiao 是宿主给的那份（打开字幕里出现过的说话人）；手打进来、
        候选表里还没有的名字接着留 —— 宿主那份是打开时认的，不会把刚打的
        收进去，一重建就没了，下次想选还得重打。
        """
        jiu = str(self.xia_shuo.currentText() or "")
        bao = [
            str(self.xia_shuo.itemText(i) or "")
            for i in range(self.xia_shuo.count())
        ]
        xin = [str(x) for x in (ming_liebiao or [])]
        for zi in bao + ([jiu] if jiu else []):
            if zi and zi not in xin:
                xin.append(zi)
        self._tian = True
        self.xia_shuo.clear()
        self.xia_shuo.addItems([""] + xin)
        if jiu:
            self.xia_shuo.setCurrentText(jiu)
        self._shuo_yifa = jiu.strip()
        self._tian = False

    def shezhi_gongju(self, fu, gs=None, wenben=None):
        """把当前这一条填进来；fu 空 = 没选中（整排灰掉）"""
        fu = dict(fu or {})
        gs = dict(gs or {})
        self._tian = True
        try:
            you = bool(fu)
            for kuang in (
                self.gou_zhushi, self.xia_yang, self.xia_shuo,
                self.shuzi_ceng, self.shuru_kaishi, self.shuru_jieshu,
                self.lian_shichang, self.an_fn, self.an_xiayihang,
            ):
                kuang.setEnabled(you)
            # 「编辑」不看有没有选中字幕：没选中也能开样式编辑管理器
            # （里面左侧那份「全部样式」列表想编哪条点哪条）
            self.an_yang.setEnabled(True)
            for an in list(self._zi_anniu.values()) + list(
                self._yanse_anniu.values()
            ):
                an.setEnabled(you)
            if not you:
                self.lian_zishu.setText("0")
                self.lian_shichang.setText(_ass_shi_jian_wenben(0))
                return
            self._tian_ming(self.xia_yang, fu.get("yang"), "Default")
            self._tian_ming(self.xia_shuo, fu.get("shuo"), "")
            self._shuo_yifa = str(fu.get("shuo") or "").strip()
            self.gou_zhushi.setChecked(bool(fu.get("zhushi")))
            self.lian_zishu.setText(str(_zuiduo_zishu(wenben)))
            self.shuzi_ceng.setValue(int(fu.get("ceng") or 0))
            self._qi_ms = int(fu.get("qi") or 0)
            self._zhi_ms = int(fu.get("zhi") or 0)
            self._tian_shijian()
            for jian, an in self._zi_anniu.items():
                an.setChecked(bool(gs.get(jian)))
            self._tian_ziti(gs)
            self._tian_yanse(gs)
        finally:
            self._tian = False

    def _tian_ming(self, kuang, ming, moren):
        """下拉里挑中这个名字；表里没有就先塞进去（免得显示成空白）"""
        ming = str(ming or "").strip() or str(moren or "")
        if ming and kuang.findText(ming) < 0:
            kuang.addItem(ming)
        kuang.setCurrentText(ming)

    def _tian_ziti(self, gs):
        zi = QtGui.QFont()
        ming = str(gs.get("font") or "").strip()
        if ming.startswith("@"):
            ming = ming[1:]
        if ming:
            zi.setFamily(ming)
        zi.setPixelSize(100)
        self._ziti = zi
        try:
            self._ziti_daxiao = max(
                0, int(round(float(gs.get("fs") or 0)))
            )
        except (TypeError, ValueError):
            self._ziti_daxiao = 0
        # 粗体 / 斜体 / 下划线 / 删除线 / 主色：字体框打开时就摆在这几项上
        self._ziti_cu = bool(gs.get("b"))
        self._ziti_xie = bool(gs.get("i"))
        self._ziti_xia = bool(gs.get("u"))
        self._ziti_shan = bool(gs.get("s"))
        se = str(gs.get("c1") or "#FFFFFF")
        if re.match(r"^#[0-9A-Fa-f]{6}$", se):
            self._ziti_se = se.upper()
        # AEG 的 fn 按钮就是两个字，提示也照它那一句（不带字体名）
        self.an_fn.setText("fn")
        self.an_fn.setToolTip("设置字体和大小")

    def _tian_yanse(self, gs):
        for wei, an in self._yanse_anniu.items():
            ming = str(gs.get(wei) or self._yanse.get(wei) or "#FFFFFF")
            if not re.match(r"^#[0-9A-Fa-f]{6}$", ming):
                ming = self._yanse.get(wei) or "#FFFFFF"
            self._yanse[wei] = ming
            # 这一色现在的透明度（ASS 口径：0 = 不透明）。调色板打开时先摆上它，
            # 调完跟它一样就不写 \1a —— AEG 也是不动透明度就只写 \c
            you = gs.get("a" + wei[1])
            try:
                you = int(round(float(255 if you is None else you)))
            except (TypeError, ValueError):
                you = 255
            self._yanse_tou[wei] = max(0, min(255, 255 - you))
            an.setStyleSheet(
                _ys_ci_anniu()
                + f"\nQPushButton {{ background-color: {ming}; }}"
            )


def _yanse_qt(ming, tou=255):
    """'#RRGGBB' + 不透明度 -> QColor（认不出来给白色）"""
    yan = QtGui.QColor(str(ming or "#FFFFFF"))
    if not yan.isValid():
        yan = QtGui.QColor("#FFFFFF")
    try:
        a = int(round(float(tou)))
    except (TypeError, ValueError):
        a = 255
    yan.setAlpha(max(0, min(255, a)))
    return yan


# 预览框里的字至少画这么高（像素）：预览框是整幅画面的缩略，40 号字按缩略比例
# 只剩几像素高、看不清。只改这一行就能调预览里字的大小。
YULAN_ZI_GAO = 30.0

_SHENG_SHU_GONGJU = None


def _shu_gongju():
    """画面那边的竖排字工具（字体名带 @ 的那一支躺倒要用）

    画面在 video_work_dialog 里，这边用到时才去拿 —— 文件头上导会绕成环形导入。
    """
    global _SHENG_SHU_GONGJU
    if _SHENG_SHU_GONGJU is None:
        from anylabeling.views.labeling.widgets.video_work_dialog import (
            _shi_shu, _shu_kuan, _shu_lu,
        )
        _SHENG_SHU_GONGJU = (_shi_shu, _shu_kuan, _shu_lu)
    return _SHENG_SHU_GONGJU


class _YangshiYulan(QtWidgets.QWidget):
    """样式预览：按当前样式把那几个字画出来（描边、阴影、缩放、旋转都照做）

    预览框当成整幅画面的缩略：对齐 1~9 加左/右/垂直边距照画面的比例摆（改哪个
    数字这儿都跟着动），字按缩略比例太小看不清，所以单独放大到看得清为止。
    """

    def __init__(self, parent=None, ziti_gongchang=None, jizhun=None):
        super().__init__(parent)
        self._zi = {}
        self._wen = "字体测试内容"
        self._bei = QtGui.QColor("#8E8E8E")
        self._jizhun_kuan = self._kan_jizhun_kuan(jizhun)
        # 造字体的函数（外面把画面里那个给进来）：字号、粗斜体、字距都一样
        self._ziti_gongchang = ziti_gongchang
        self.setMinimumHeight(104)

    @staticmethod
    def _kan_jizhun_kuan(jizhun):
        """画面基准宽（PlayResX）：预览按它算水平方向的比例"""
        try:
            return max(1.0, float(int((jizhun or (1280, 720))[0])))
        except (TypeError, ValueError, IndexError):
            return 1280.0

    def shezhi_jizhun(self, jizhun):
        self._jizhun_kuan = self._kan_jizhun_kuan(jizhun)
        self.update()

    def shezhi(self, zi, wen=None):
        self._zi = dict(zi or {})
        if wen is not None:
            self._wen = str(wen)
        self.update()

    def _na_ziti(self, zi):
        """当前样式对应的字体：跟画面里同一个造法"""
        if callable(self._ziti_gongchang):
            try:
                ziti = self._ziti_gongchang(zi)
                if isinstance(ziti, QtGui.QFont):
                    return ziti
            except Exception:  # noqa
                pass
        # 外面没给（单独试这个控件的时候）：按老规矩自己拼一个
        ming = str(zi.get("font") or "").strip().lstrip("@")
        ziti = QtGui.QFont()
        if ming:
            ziti.setFamily(ming)
        ziti.setPixelSize(max(1, int(round(max(1.0, float(zi.get("fs") or 40))))))
        ziti.setBold(bool(zi.get("b")))
        ziti.setItalic(bool(zi.get("i")))
        ziti.setUnderline(bool(zi.get("u")))
        ziti.setStrikeOut(bool(zi.get("s")))
        return ziti

    def paintEvent(self, shi):
        hua = QtGui.QPainter(self)
        hua.setRenderHint(QtGui.QPainter.Antialiasing, True)
        hua.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        hua.fillRect(self.rect(), self._bei)
        zi = self._zi

        def _shu(jian, moren):
            try:
                return float(str(zi.get(jian)).strip())
            except (TypeError, ValueError):
                return moren

        # 照 Aegisub 的样式预览来（src/subs_preview.cpp 的 SetStyle：alignment 强制
        # 成 5、三个边距清零）—— 预览框自己就是一整幅画面，所以字永远落在正中；改
        # 对齐 / 边距它不动。要看落位看画面那边（那边是跟着对齐边距走的）。
        jx = max(1.0, self._jizhun_kuan)
        s = max(1, self.width()) / jx            # 基准像素 -> 预览像素
        jy = max(1, self.height()) / s           # 预览这块高合多少基准像素
        ziti = self._na_ziti(zi)
        fm = QtGui.QFontMetricsF(ziti)
        wen = self._wen
        ming_zi = str(zi.get("font") or "").strip()
        _shi_shu, _shu_kuan, _shu_lu = _shu_gongju()
        shu_pai = _shi_shu(ming_zi)     # 字体名带 @ = 竖排那一支，字要躺倒
        fscx = max(0.01, _shu("fscx", 100.0) / 100.0)
        ml = mr = mv = 0.0               # AEG 把三个边距清零
        an = 5                           # AEG 把对齐钉在正中
        lie = (an - 1) % 3               # 0 左 / 1 中 / 2 右
        pai = (an - 1) // 3              # 0 下 / 1 中 / 2 上
        # 按缩略比例算，40 号字只剩几个像素高、看不清 —— 所以字单独放大到看得清
        # 为止（摆位还是同一套基准坐标，一点不动，只是字画大些；描边、阴影跟着
        # 一起放大，粗细看着才跟画面上一样）。
        z = 1.0
        if fm.height() > 0.1:
            z = max(1.0, YULAN_ZI_GAO / (fm.height() * s))
        if lie == 0:
            kong = self.width() - ml * s
        elif lie == 1:
            kong = self.width() - (ml + mr) * s
        else:
            kong = self.width() - mr * s
        kong = max(1.0, kong)
        kuan_hua_zi = (
            _shu_kuan(ziti, ming_zi, wen) if shu_pai
            else fm.horizontalAdvance(wen)
        ) * fscx
        if kuan_hua_zi > 0.1:
            z = min(z, max(1.0, kong * 0.98 / (kuan_hua_zi * s)))
        if abs(z - 1.0) > 0.01:
            ziti = QtGui.QFont(ziti)
            px = ziti.pixelSize()
            if px > 0:
                ziti.setPixelSize(max(1, int(round(px * z))))
            else:
                pt = ziti.pointSizeF()
                if pt > 0:
                    ziti.setPointSizeF(pt * z)
            if ziti.letterSpacingType() == QtGui.QFont.AbsoluteSpacing:
                ziti.setLetterSpacing(
                    QtGui.QFont.AbsoluteSpacing, ziti.letterSpacing() * z
                )
            fm = QtGui.QFontMetricsF(ziti)
        kuan_zi = (
            _shu_kuan(ziti, ming_zi, wen) if shu_pai
            else fm.horizontalAdvance(wen)
        )
        if lie == 0:
            ax = ml
        elif lie == 1:
            # 居中：在左右边距之间居中，左/右边距各推一半 —— 跟画面（libass）同一
            # 套算法，不是死钉在正中。
            ax = (jx + ml - mr) / 2.0
        else:
            ax = jx - mr
        if pai == 0:
            ay = jy - mv
        elif pai == 1:
            ay = jy / 2.0
        else:
            ay = mv
        kuan_hua = kuan_zi * fscx
        if lie == 0:
            x0 = ax
        elif lie == 1:
            x0 = ax - kuan_hua / 2.0
        else:
            x0 = ax - kuan_hua
        zong_gao = fm.ascent() + fm.descent()
        if pai == 0:
            ding = ay - zong_gao
        elif pai == 1:
            ding = ay - zong_gao / 2.0
        else:
            ding = ay
        zhong_x = x0 + kuan_hua / 2.0
        di = ding + fm.ascent()

        if shu_pai:
            lu = _shu_lu(ziti, ming_zi, wen, 0.0, 0.0)   # 每个字躺倒，横着排
        else:
            lu = QtGui.QPainterPath()
            lu.addText(0.0, 0.0, ziti, wen)
        # 挪到正中；\fscx 绕着字块中点拉、\frz 绕着中点那条基线转 —— 跟画面里
        # 一模一样（画面那边也是这么画的）
        hua.save()
        hua.scale(s, s)
        hua.translate(zhong_x, di)
        if abs(fscx - 1.0) > 0.001:
            hua.scale(fscx, 1.0)
        if abs(_shu("frz", 0.0)) > 0.01:
            hua.rotate(_shu("frz", 0.0))
        hua.translate(-kuan_zi / 2.0, 0.0)

        shad = max(0.0, _shu("shad", 0.0)) * z
        if shad > 0.1:
            hua.save()
            hua.translate(shad, shad)
            hua.fillPath(lu, _yanse_qt(zi.get("c4"), zi.get("a4", 140)))
            hua.restore()
        bord = max(0.0, _shu("bord", 0.0)) * z
        if bord > 0.1:
            bi_bi = QtGui.QPen(_yanse_qt(zi.get("c3"), zi.get("a3", 255)))
            bi_bi.setWidthF(bord * 2.0)
            bi_bi.setJoinStyle(QtCore.Qt.RoundJoin)
            bi_bi.setCapStyle(QtCore.Qt.RoundCap)
            hua.strokePath(lu, bi_bi)
        hua.fillPath(lu, _yanse_qt(zi.get("c1"), zi.get("a1", 255)))
        hua.restore()


class _ZitiXia(QtWidgets.QComboBox):
    """样式编辑器里的字体下拉：点开那一刻才把系统里几百个字体塞进去

    几百项一次塞好，Qt 每次量窗口尺寸都要把它们从头上到尾遍历一遍，点一下
    「编辑」就得多等一百多毫秒。所以先只放当前这一支，真要挑字体、把下拉
    点开的那一刻再补全（补全只要几毫秒，感觉不出来）。
    """

    def __init__(self, ziti_men, xian, parent=None):
        super().__init__(parent)
        self._ziti_men = [str(x) for x in (ziti_men or [])]
        self._xian = str(xian or "")
        self._man = False
        self.addItem(self._xian)

    def showPopup(self):
        if not self._man:
            self._man = True
            jiu = self.currentText()
            self.blockSignals(True)
            self.clear()
            self.addItems(self._ziti_men)
            if jiu and jiu not in self._ziti_men:
                self.insertItem(0, jiu)
            self.setCurrentText(jiu)
            self.blockSignals(False)
        super().showPopup()

    def shezhi_dangqian(self, ming):
        """把当前这支字体整个换掉（新建 / 复制样式时用）"""
        ming = str(ming or "")
        self._xian = ming
        self._man = False       # 下回点开下拉重新铺一遍
        self.blockSignals(True)
        self.clear()
        self.addItem(ming)
        self.blockSignals(False)


class ShuohuaCaoweiDialog(QtWidgets.QDialog):
    """【设置说话人+样式】配置管理（照 AEG 那个 Lua 脚本的配置窗口抄）

    12 个槽位，每个 = 说话人（能打字的输入框）+ 样式（下拉，候选是这份字幕
    里真有的样式名）。点「确定」才存进配置文件，之后按 F1~F12 或在字幕列表
    右键就能把选中的字幕套上对应槽位。
    """

    baocun = pyqtSignal(object)     # 点「确定」：把这份槽位配置递给外面写文件
    duqu = pyqtSignal()             # 点「读取颜色和样式」：让外面从字幕里捞回来

    def __init__(self, pei, yang_men=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("【设置说话人+样式GUI设置】/ 配置管理")
        self.setModal(False)        # 非模态：开着这个窗口照样能操作工作台
        # 能最小化，不挡路；关掉就销毁，下次打开重新读一遍配置
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self._cao = [dict(x) for x in (pei or [])]
        while len(self._cao) < CAOWEI_SHU:
            self._cao.append({"shuohua": "", "yangshi": "Default"})

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(10, 10, 10, 10)
        wai.setSpacing(6)

        wang = QtWidgets.QGridLayout()
        wang.setHorizontalSpacing(8)
        wang.setVerticalSpacing(3)
        for lie, zi in enumerate(("槽位", "说话人", "样式")):
            biao = QtWidgets.QLabel(zi)
            biao.setStyleSheet(_ys_biao_ti())
            wang.addWidget(biao, 0, lie)
        wang.setColumnStretch(1, 3)
        wang.setColumnStretch(2, 3)

        ming = [str(x) for x in (yang_men or []) if str(x) != ""]
        if "Default" not in ming:
            ming.insert(0, "Default")

        self.shuru = []
        self.xia = []
        for i in range(CAOWEI_SHU):
            biao = QtWidgets.QLabel(f"槽位{i + 1:02d}")
            biao.setStyleSheet(_ys_biao_ti())
            wang.addWidget(biao, i + 1, 0)

            shu = QtWidgets.QLineEdit(str(self._cao[i].get("shuohua") or ""))
            shu.setStyleSheet(_ys_shuru())
            shu.setPlaceholderText("说话人名")
            wang.addWidget(shu, i + 1, 1)

            xia = QtWidgets.QComboBox()
            xia.setEditable(True)       # 样式表里没列出来的名字也能手打
            xia.addItems(ming)
            xian = str(self._cao[i].get("yangshi") or "Default")
            if xia.findText(xian) < 0:
                xia.addItem(xian)
            xia.setCurrentText(xian)
            xia.setMaxVisibleItems(20)
            wang.addWidget(xia, i + 1, 2)

            self.shuru.append(shu)
            self.xia.append(xia)
        wai.addLayout(wang, 1)

        tishi = QtWidgets.QLabel(
            "修改后点确定保存，取消则不保存\n"
            "颜色代码清掉之后想再改一轮：点「读取颜色和样式」从字幕里读回来"
        )
        tishi.setStyleSheet(_ys_biao_ti())
        wai.addWidget(tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        duqu = QtWidgets.QPushButton("读取颜色和样式")
        duqu.setStyleSheet(_ys_ci_anniu())
        duqu.setToolTip(
            "从时间轴上的字幕里读回「说话人 + 样式」绑定，填进这 12 个槽位\n"
            "按字幕顺序扫：同一个人同一个样式只占一个槽位，谁先出现谁在前\n"
            "读完点「确定」才存；不点确定、直接取消就还是原来的配置"
        )
        quxiao = QtWidgets.QPushButton("取消")
        quxiao.setStyleSheet(_ys_ci_anniu())
        queding = QtWidgets.QPushButton("确定")
        queding.setStyleSheet(_ys_zhu_anniu())
        for x in (duqu, quxiao, queding):
            x.setFixedHeight(26)
            x.setMinimumWidth(72)
            an.addWidget(x)
        wai.addLayout(an)

        duqu.clicked.connect(self.duqu.emit)
        quxiao.clicked.connect(self.reject)
        queding.clicked.connect(self._queding)

    def _queding(self):
        """非模态窗口没有 exec_ 的返回值：这份配置用信号递给外面去写文件"""
        self.baocun.emit(self.caowei())
        self.accept()

    def caowei(self):
        """现在这份槽位配置（外面拿去写文件）"""
        return [
            {
                "shuohua": self.shuru[i].text().strip(),
                "yangshi": self.xia[i].currentText().strip() or "Default",
            }
            for i in range(CAOWEI_SHU)
        ]

    def chong_tian(self, cao):
        """外面改写了槽位配置（比如按颜色分完说话人）：把界面重填一遍"""
        cao = [dict(x) for x in (cao or [])]
        while len(cao) < CAOWEI_SHU:
            cao.append({"shuohua": "", "yangshi": "Default"})
        self._cao = cao[:CAOWEI_SHU]
        for i in range(CAOWEI_SHU):
            shuo = str(self._cao[i].get("shuohua") or "")
            yang = str(self._cao[i].get("yangshi") or "Default")
            self.shuru[i].setText(shuo)
            xia = self.xia[i]
            if yang and xia.findText(yang) < 0:
                xia.addItem(yang)
            xia.setCurrentText(yang)


class DazijiDialog(QtWidgets.QDialog):
    """打字机（逐字淡入）参数窗口（照 AEG 那个 Lua 脚本的界面抄）

    问三样：作用于哪些行 / 空格算不算一个字 / 用哪种模式，外加三个参数栏 ——
    照 Lua 全摆出来，哪个模式用哪一栏标签里写着，用不上的那两栏点不动。
    点「确定」发 baocun，外面照着给字幕加 {\\alphaFF\\t(50,50,1,\\alpha0}。
    """

    baocun = pyqtSignal(object)

    def __init__(self, she, parent=None):
        super().__init__(parent)
        self.setWindowTitle("【效果】打字机")
        self.setModal(True)
        she = dict(she or {})

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(10, 10, 10, 10)
        wai.setSpacing(6)

        shuo = QtWidgets.QLabel("打字机：每个字到点才冒出来")
        shuo.setStyleSheet(_ys_biao_ti())
        wai.addWidget(shuo)

        wang = QtWidgets.QGridLayout()
        wang.setHorizontalSpacing(8)
        wang.setVerticalSpacing(4)

        wang.addWidget(QtWidgets.QLabel("作用于哪些行"), 0, 0)
        self.xia_fanwei = QtWidgets.QComboBox()
        self.xia_fanwei.addItems(
            ("【自选】只作用于选中的行", "【全部】作用于全部行")
        )
        self.xia_fanwei.setCurrentIndex(
            1 if str(she.get("fanwei")) == "quanbu" else 0
        )
        wang.addWidget(self.xia_fanwei, 0, 1)

        wang.addWidget(QtWidgets.QLabel("把空格也算作一个字符（占时间）"), 1, 0)
        self.xia_kongge = QtWidgets.QComboBox()
        self.xia_kongge.addItems(("是", "否"))
        self.xia_kongge.setCurrentIndex(0 if she.get("kongge", True) else 1)
        wang.addWidget(self.xia_kongge, 1, 1)

        wang.addWidget(QtWidgets.QLabel("模式选择"), 2, 0)
        self.xia_moshi = QtWidgets.QComboBox()
        self.xia_moshi.addItems(
            (
                "【模式1】每个字符出现的时间间隔（毫秒）",
                "【模式2】全部字符出现的总时间占该行持续时间的百分之多少",
                "【模式3】全部字符出现的总时间是（毫秒）",
            )
        )
        try:
            mo = int(she.get("moshi", 1))
        except (TypeError, ValueError):
            mo = 1
        self.xia_moshi.setCurrentIndex(max(0, min(2, mo - 1)))
        wang.addWidget(self.xia_moshi, 2, 1)

        self.shuzi = []
        for i, (ming, moren, di, gao, jian) in enumerate(
            (
                ("【模式1】每个字符出现的时间间隔（毫秒）", 78, 1, 60000, "m1"),
                ("【模式2】全部字符出现的总时间占该行持续时间的百分比",
                 50, 1, 100, "m2"),
                ("【模式3】全部字符出现的总时间是（毫秒）",
                 1000, 1, 600000, "m3"),
            )
        ):
            biao = QtWidgets.QLabel(ming)
            wang.addWidget(biao, i + 3, 0)
            kuang = QtWidgets.QSpinBox()
            kuang.setRange(di, gao)
            try:
                kuang.setValue(int(she.get(jian, moren)))
            except (TypeError, ValueError):
                kuang.setValue(moren)
            wang.addWidget(kuang, i + 3, 1)
            self.shuzi.append(kuang)
        wai.addLayout(wang)

        tishi = QtWidgets.QLabel(
            "小提示：行里已有的特效标签（{\\pos…} 这类）原样留在最前面，不会被拆坏；\n"
            "处理完按 Ctrl+Z 能退回来。"
        )
        tishi.setStyleSheet(_ys_biao_ti())
        wai.addWidget(tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        quxiao = QtWidgets.QPushButton("取消")
        quxiao.setStyleSheet(_ys_ci_anniu())
        queding = QtWidgets.QPushButton("确定")
        queding.setStyleSheet(_ys_zhu_anniu())
        for x in (quxiao, queding):
            x.setFixedHeight(26)
            x.setMinimumWidth(72)
        an.addWidget(quxiao)
        an.addWidget(queding)
        wai.addLayout(an)

        quxiao.clicked.connect(self.reject)
        queding.clicked.connect(self._queding)
        self.xia_moshi.currentIndexChanged.connect(self._huan_moshi)
        self._huan_moshi()
        self.setMinimumWidth(470)

    def _huan_moshi(self):
        """三个参数栏只留当前模式下用得上的那个能改（其余灰掉，免得看错）"""
        dong = self.xia_moshi.currentIndex()
        for i, kuang in enumerate(self.shuzi):
            kuang.setEnabled(i == dong)

    def she(self):
        """现在这份参数（点过确定才有；没点过给空表）"""
        return getattr(self, "_she", {})

    def _queding(self):
        self._she = {
            "fanwei": "quanbu" if self.xia_fanwei.currentIndex() == 1 else "zixuan",
            "kongge": self.xia_kongge.currentIndex() == 0,
            "moshi": self.xia_moshi.currentIndex() + 1,
            "m1": int(self.shuzi[0].value()),
            "m2": int(self.shuzi[1].value()),
            "m3": int(self.shuzi[2].value()),
        }
        self.baocun.emit(dict(self._she))
        self.accept()


class KuohaoPaichuDialog(QtWidgets.QDialog):
    """【批量添加方括号】排除配置（照 AEG 那个 Lua 脚本的配置窗口抄）

    左列 = 排除关键词（说话人 / 样式里含它的不套），右列 = 排除符号（文本里
    已经有的不再套）。行数照原脚本：比现有条目多 5 行、至少 15 行，填满最后
    一行保存，下次打开就再多 5 行。
    """

    baocun = pyqtSignal(object)     # 点「确定」：把这份排除配置递给外面写文件

    def __init__(self, pei, parent=None):
        super().__init__(parent)
        self.setWindowTitle("【-批量添加方括号GUI】/ 配置")
        self.setModal(False)        # 非模态：开着这个窗口照样能操作工作台
        # 能最小化，不挡路；关掉就销毁，下次打开重新读一遍配置
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        ci = [str(x) for x in ((pei or {}).get("paichu_ci") or [])]
        fu = [str(x) for x in ((pei or {}).get("paichu_fuhao") or [])]

        hang = max(len(ci), len(fu)) + 5
        if hang < 15:
            hang = 15

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(10, 10, 10, 10)
        wai.setSpacing(6)

        shuo = QtWidgets.QLabel("排除配置（填满最后一行后保存，下次会自动增加更多行）")
        shuo.setStyleSheet(_ys_biao_ti())
        wai.addWidget(shuo)

        # ---- 自定义：正文外面套什么 ----
        zi = QtWidgets.QHBoxLayout()
        zi.setSpacing(6)
        zi.addWidget(QtWidgets.QLabel("正文左边加："))
        self.shuru_zuo = QtWidgets.QLineEdit(
            str((pei or {}).get("kuohao_zuo") or "「")
        )
        self.shuru_zuo.setStyleSheet(_ys_shuru())
        self.shuru_zuo.setMinimumWidth(180)
        zi.addWidget(self.shuru_zuo, 2)
        zi.addWidget(QtWidgets.QLabel("右边加："))
        self.shuru_you = QtWidgets.QLineEdit(
            str((pei or {}).get("kuohao_you") or "」")
        )
        self.shuru_you.setStyleSheet(_ys_shuru())
        self.shuru_you.setMinimumWidth(180)
        zi.addWidget(self.shuru_you, 2)
        wai.addLayout(zi)

        zhu = QtWidgets.QLabel(
            "这两栏可以写代码，括号要跟着写进去。比如左边 {\fnGen Jyuu Gothic "
            "Monospace Bold}「、右边 」{\r}"
        )
        zhu.setStyleSheet(_ys_biao_ti())
        wai.addWidget(zhu)

        # 套在哪儿：行首要是已经有渐变 / 发光那串代码，插在它们后面会被串里的
        # \r 重置掉（发光就没了），这时候得选「行最开头」，让 \r 先重置、
        # 后面那串标签再生效
        wei = QtWidgets.QHBoxLayout()
        wei.setSpacing(6)
        wei.addWidget(QtWidgets.QLabel("套在哪儿："))
        self.wei_zhengwen = QtWidgets.QRadioButton("正文开头（已有标签块之后）")
        self.wei_hangtou = QtWidgets.QRadioButton("行最开头（已有标签块之前）")
        dang = str((pei or {}).get("kuohao_weizhi") or "zhengwen")
        self.wei_hangtou.setChecked(dang == "hangtou")
        self.wei_zhengwen.setChecked(dang != "hangtou")
        zi_qun = QtWidgets.QButtonGroup(self)
        for x in (self.wei_zhengwen, self.wei_hangtou):
            zi_qun.addButton(x)
            wei.addWidget(x)
        wei.addStretch(1)
        wai.addLayout(wei)

        wang = QtWidgets.QGridLayout()
        wang.setHorizontalSpacing(6)
        wang.setVerticalSpacing(3)
        for lie, zi in enumerate(("排除关键词（说话人/样式）", "排除符号（文本内容）")):
            biao = QtWidgets.QLabel(zi)
            biao.setStyleSheet(_ys_biao_ti())
            wang.addWidget(biao, 0, lie * 2, 1, 2)
        wang.setColumnStretch(1, 2)
        wang.setColumnStretch(3, 2)

        self.shuru_ci = []
        self.shuru_fu = []
        for i in range(hang):
            wang.addWidget(QtWidgets.QLabel(f"{i + 1}:"), i + 1, 0)
            kuang = QtWidgets.QLineEdit(ci[i] if i < len(ci) else "")
            kuang.setStyleSheet(_ys_shuru())
            wang.addWidget(kuang, i + 1, 1)
            self.shuru_ci.append(kuang)

            wang.addWidget(QtWidgets.QLabel(f"{i + 1}:"), i + 1, 2)
            kuang = QtWidgets.QLineEdit(fu[i] if i < len(fu) else "")
            kuang.setStyleSheet(_ys_shuru())
            wang.addWidget(kuang, i + 1, 3)
            self.shuru_fu.append(kuang)
        wai.addLayout(wang, 1)

        tishi = QtWidgets.QLabel("提示：需要更多行？填满后保存，下次打开会自动增加5行")
        tishi.setStyleSheet(_ys_biao_ti())
        wai.addWidget(tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        quxiao = QtWidgets.QPushButton("取消")
        quxiao.setStyleSheet(_ys_ci_anniu())
        queding = QtWidgets.QPushButton("确定")
        queding.setStyleSheet(_ys_zhu_anniu())
        for x in (quxiao, queding):
            x.setFixedHeight(26)
            x.setMinimumWidth(72)
            an.addWidget(x)
        wai.addLayout(an)

        quxiao.clicked.connect(self.reject)
        queding.clicked.connect(self._queding)

    def _queding(self):
        """非模态窗口没有 exec_ 的返回值：这份配置用信号递给外面去写文件"""
        self.baocun.emit(self.paichu())
        self.accept()

    def paichu(self):
        """现在这份排除配置（外面拿去写文件）"""
        return {
            "paichu_ci": [
                k.text().strip() for k in self.shuru_ci if k.text().strip()
            ],
            "paichu_fuhao": [
                k.text().strip() for k in self.shuru_fu if k.text().strip()
            ],
            "kuohao_zuo": self.shuru_zuo.text(),
            "kuohao_you": self.shuru_you.text(),
            "kuohao_weizhi": (
                "hangtou" if self.wei_hangtou.isChecked() else "zhengwen"
            ),
        }


# 「新建样式」的默认字段（照 AEG 的 AssStyle 默认：Arial / 48 / 白字红次色 / 黑边黑影）
_YS_XIN_YANGSHI = {
    "name": "Default",
    "font": "Arial",
    "fs": 48.0,
    "c1": "#FFFFFF", "c2": "#FF0000", "c3": "#000000", "c4": "#000000",
    "a1": 255, "a2": 255, "a3": 255, "a4": 255,
    "b": False, "i": False, "u": False, "s": False,
    "fscx": 100.0, "fscy": 100.0, "fsp": 0.0, "frz": 0.0,
    "bord": 2.0, "shad": 2.0, "bs": 1, "an": 2,
    "ml": 0, "mr": 0, "mv": 0,
}


class YangshiBianjiDialog(QtWidgets.QDialog):
    """样式编辑器（照 AEG 的 DialogStyleEditor 抄）

    只摆我们画面里真认的东西：样式名 / 字体 / 字号 / 粗斜下删 / 四色 / 边距 /
    对齐 / 边框 / 阴影 / 缩放 / 旋转 / 间距。AEG 里的"编码"我们没有（字幕一律
    按 UTF-8 读写），"特效"那个字段我们的渲染不认，所以都不摆。

    改哪儿就发 gaile(整份样式字段)：外面拿去实时重画画面。点「确定 / 应用」
    再发 queren(整份样式字段)，外面这才写回 ASS。
    """

    gaile = pyqtSignal(object)
    queren = pyqtSignal(object)
    daziji = pyqtSignal(object)     # 「打字机」点了确定：参数交给外面去套用
    shanchu = pyqtSignal(str)       # 「删除样式」：要删的样式名，交给外面去删
    chexiao = pyqtSignal()          # 这个窗口里按了 Ctrl+Z：转给工作台去撤字幕
    chongzuo = pyqtSignal()         # Ctrl+Y
    caowei_duqu = pyqtSignal()      # 槽位窗口里点了「读取颜色和样式」：转给工作台去读字幕

    def __init__(self, ziduan, parent=None, ziti_men=None,
                 jizhun=None, ziti_gongchang=None, yang_men=None,
                 ming_jian_cha=None, kai_ku=None, yang_biao=None):
        super().__init__(parent)
        self.setWindowTitle("样式编辑管理器")
        self.setModal(False)        # 非模态：开着这个窗口照样能操作工作台
        # 能最小化，不挡路；关掉就销毁
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setMinimumWidth(780)
        self._ziduan = dict(ziduan or {})
        # 打开编辑器时那条样式的名字：新建 / 复制出来的新名字就挂在它后面
        self._yuan_ming = str(self._ziduan.get("name") or "").strip() or "Default"
        # 左侧「全部样式」列表：[(名字, 字段), ...]，就是这份字幕现在的样式表。
        # 点列表里一条就切过去编它 —— 不用先回主界面选字幕块、再回编辑器选样式。
        self._yang_biao = {}
        for _xiang in (yang_biao or []):
            if isinstance(_xiang, (list, tuple)) and len(_xiang) == 2:
                _ming = str(_xiang[0] or "").strip()
                if _ming and _ming.lower() not in {
                    x.lower() for x in self._yang_biao
                }:
                    self._yang_biao[_ming] = dict(_xiang[1] or {})
        if self._yuan_ming.lower() not in {x.lower() for x in self._yang_biao}:
            # 手上这条不在表里（新建 / 没开字幕）：补一条，别让列表空着
            self._yang_biao[self._yuan_ming] = dict(self._ziduan)
        # 样式名候选（给下面「自动化脚本」里的槽位配置用）
        self._yang_men = [str(x) for x in (yang_men or []) if str(x) != ""]
        # 名字检查：外面拿它拦「撞名 / 名字空」（返回 False 就不关窗口）。
        # 不传就是以前的规矩（外面自己收下再判）。
        self._ming_jian_cha = ming_jian_cha
        self._tian = False          # 正往控件里塞值：这会儿的变更信号不算用户改
        self._yanse = {}            # 四个色块现在的颜色（含不透明度）
        # 点过「新建样式 / 复制样式」：这一趟就是来加一条新的，不是改原来那条。
        # 外面靠它决定「要不要问用户把用旧名字的行一起改名」—— 新建就别问了。
        self._quan_xin = False
        self._sheng_cheng = set()   # 这个窗口里刚生成过的名字，免得连点两次重名

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(10, 10, 10, 10)
        wai.setSpacing(8)

        shen = QtWidgets.QHBoxLayout()
        shen.setSpacing(8)

        # ---- 左侧：全部样式（点一条就切过去编它）----
        ce = QtWidgets.QGroupBox("全部样式")
        ce.setFixedWidth(150)
        cg = QtWidgets.QVBoxLayout(ce)
        cg.setSpacing(6)
        self.lie_yangshi = QtWidgets.QListWidget()
        self.lie_yangshi.setToolTip(
            "这份字幕里的样式都列在这儿：点一条就切过去编它\n"
            "（切之前，手上这份会先「应用」出去）"
        )
        cg.addWidget(self.lie_yangshi, 1)
        shen.addWidget(ce)

        zhu = QtWidgets.QHBoxLayout()
        zhu.setSpacing(8)
        zuo = QtWidgets.QVBoxLayout()
        zuo.setSpacing(8)
        you = QtWidgets.QVBoxLayout()
        you.setSpacing(8)
        zhu.addLayout(zuo, 3)
        zhu.addLayout(you, 2)
        shen.addLayout(zhu, 1)
        wai.addLayout(shen, 1)

        # ---- 样式名 ----
        he = QtWidgets.QGroupBox("样式名")
        g = QtWidgets.QHBoxLayout(he)
        self.shuru_ming = QtWidgets.QLineEdit(str(self._ziduan.get("name") or ""))
        self.shuru_ming.setStyleSheet(_ys_shuru())
        self.shuru_ming.setToolTip("样式名（ASS 里 [V4+ Styles] 那一列的 Name）")
        g.addWidget(self.shuru_ming)
        zuo.addWidget(he)

        # ---- 字体 ----
        he = QtWidgets.QGroupBox("字体")
        g = QtWidgets.QVBoxLayout(he)
        h1 = QtWidgets.QHBoxLayout()
        xian = str(self._ziduan.get("font") or "").strip()
        ming_men = [str(x) for x in (ziti_men or [])]
        if not ming_men:
            try:
                ming_men = sorted(QtGui.QFontDatabase().families())
            except Exception:  # noqa
                ming_men = []
        if xian and xian not in ming_men:
            ming_men.insert(0, xian)        # 当前用的这支没在列表里也别丢了
        self.xia_ziti = _ZitiXia(ming_men, xian)
        self.xia_ziti.setEditable(True)     # 系统里没列出来的名字也能手打
        self.xia_ziti.setMaxVisibleItems(22)
        self.xia_ziti.setToolTip(
            "字体名（点右边箭头从系统装的字体里挑，也能手打）。"
            "前面带 @ 的是竖排，跟 AEG 一样"
        )
        h1.addWidget(self.xia_ziti, 1)
        self.shuzi_zihao = QtWidgets.QDoubleSpinBox()
        self.shuzi_zihao.setRange(0.0, 10000.0)
        self.shuzi_zihao.setDecimals(1)
        self.shuzi_zihao.setValue(float(self._ziduan.get("fs") or 40))
        self.shuzi_zihao.setFixedWidth(92)
        self.shuzi_zihao.setToolTip("字号（就是 ASS 里的 Fontsize）")
        h1.addWidget(self.shuzi_zihao)
        g.addLayout(h1)
        h2 = QtWidgets.QHBoxLayout()
        self.gou_zi = {}
        for jian, zi in (("b", "粗体"), ("i", "斜体"),
                        ("u", "下划线"), ("s", "删除线")):
            gou = QtWidgets.QCheckBox(zi)
            gou.setChecked(bool(self._ziduan.get(jian)))
            gou.setStyleSheet(_ys_xuanxiang())
            h2.addWidget(gou)
            self.gou_zi[jian] = gou
        h2.addStretch(1)
        g.addLayout(h2)
        zuo.addWidget(he)

        # ---- 颜色 ----
        he = QtWidgets.QGroupBox("颜色")
        g = QtWidgets.QHBoxLayout(he)
        self.an_yanse = {}
        for wei, zi in (("c1", "主要颜色"), ("c2", "次要颜色"),
                        ("c3", "边框"), ("c4", "阴影")):
            lie = QtWidgets.QVBoxLayout()
            biao = QtWidgets.QLabel(zi)
            biao.setAlignment(QtCore.Qt.AlignCenter)
            lie.addWidget(biao)
            an = QtWidgets.QPushButton()
            an.setFixedSize(66, 20)
            an.setToolTip(f"{zi}（点一下改，能调透明度）")
            an.setStyleSheet(_ys_ci_anniu())
            lie.addWidget(an)
            g.addLayout(lie)
            self.an_yanse[wei] = an
        g.addStretch(1)
        zuo.addWidget(he)

        # ---- 边距 / 对齐 ----
        he = QtWidgets.QGroupBox("边距 / 对齐")
        g = QtWidgets.QHBoxLayout(he)
        bian = QtWidgets.QHBoxLayout()
        self.shuzi_bian = {}
        for jian, zi in (("ml", "左"), ("mr", "右"), ("mv", "垂直")):
            lie = QtWidgets.QVBoxLayout()
            biao = QtWidgets.QLabel(zi)
            biao.setAlignment(QtCore.Qt.AlignCenter)
            lie.addWidget(biao)
            kuang = QtWidgets.QSpinBox()
            kuang.setRange(-9999, 99999)
            kuang.setValue(int(self._ziduan.get(jian) or 0))
            kuang.setFixedWidth(66)
            kuang.setToolTip(f"{zi}边距（像素）")
            lie.addWidget(kuang)
            bian.addLayout(lie)
            self.shuzi_bian[jian] = kuang
        g.addLayout(bian, 1)
        self.qian_duiqi = {}
        wang = QtWidgets.QGridLayout()
        for i, zhi in enumerate((7, 8, 9, 4, 5, 6, 1, 2, 3)):
            qian = QtWidgets.QRadioButton(str(zhi))
            qian.setToolTip(f"对齐 {zhi}（数字键盘那种排法）")
            qian.setStyleSheet(_ys_xuanxiang())
            wang.addWidget(qian, i // 3, i % 3)
            self.qian_duiqi[zhi] = qian
        g.addLayout(wang)
        zuo.addWidget(he)

        # ---- 自动化脚本 ----
        # 照 AEG 那两个 Lua 脚本：这里只放"配置"入口，改完存进配置文件；
        # 套用（批量加「」/ F1~F12 套槽位）放字幕列表右键菜单里。
        he = QtWidgets.QGroupBox("自动化脚本")
        g = QtWidgets.QVBoxLayout(he)
        g.setSpacing(6)
        self.an_caowei_peizhi = QtWidgets.QPushButton(
            "【设置说话人+样式】配置管理"
        )
        self.an_caowei_peizhi.setToolTip(
            "配 12 个槽位的说话人 / 样式。配完在字幕列表右键套用，或按 F1~F12\n"
            f"存在：{buju_peizhi_lu()}"
        )
        self.an_kuohao_peizhi = QtWidgets.QPushButton(
            "【-批量添加方括号】排除配置"
        )
        self.an_kuohao_peizhi.setToolTip(
            "配「批量加「」」要跳过的：说话人 / 样式里含这些词的、文本里已经有这些符号的\n"
            f"存在：{buju_peizhi_lu()}"
        )
        self.an_daziji = QtWidgets.QPushButton("【效果】打字机")
        self.an_daziji.setToolTip(
            "照 AEG 那个打字机脚本：给字幕逐字加 {\\alphaFF\\t(50,50,1,\\alpha0}，\n"
            "画面上一个字一个字冒出来。点开写参数，点「确定」就套用（Ctrl+Z 能退）"
        )
        for x in (self.an_caowei_peizhi, self.an_kuohao_peizhi, self.an_daziji):
            x.setStyleSheet(_ys_ci_anniu())
            x.setFixedHeight(26)
            g.addWidget(x)
        zuo.addWidget(he)
        zuo.addStretch(1)

        # ---- 边框 ----
        he = QtWidgets.QGroupBox("边框")
        g = QtWidgets.QGridLayout(he)
        g.addWidget(QtWidgets.QLabel("边框宽度"), 0, 0)
        self.shuzi_bord = QtWidgets.QDoubleSpinBox()
        self.shuzi_bord.setRange(0.0, 1000.0)
        self.shuzi_bord.setDecimals(1)
        self.shuzi_bord.setValue(float(self._ziduan.get("bord") or 0))
        self.shuzi_bord.setToolTip("描边宽度（像素）")
        g.addWidget(self.shuzi_bord, 0, 1)
        g.addWidget(QtWidgets.QLabel("阴影"), 1, 0)
        self.shuzi_shad = QtWidgets.QDoubleSpinBox()
        self.shuzi_shad.setRange(0.0, 1000.0)
        self.shuzi_shad.setDecimals(1)
        self.shuzi_shad.setValue(float(self._ziduan.get("shad") or 0))
        self.shuzi_shad.setToolTip("阴影距离（像素）")
        g.addWidget(self.shuzi_shad, 1, 1)
        g.addWidget(QtWidgets.QLabel("边框样式"), 2, 0)
        self.xia_kuangshi = QtWidgets.QComboBox()
        self.xia_kuangshi.addItems(["轮廓", "不透明背景"])
        self.xia_kuangshi.setCurrentIndex(
            1 if int(self._ziduan.get("bs") or 1) == 3 else 0
        )
        self.xia_kuangshi.setToolTip(
            "轮廓 = 字外面描一圈；不透明背景 = 字后面垫一块实心色"
        )
        g.addWidget(self.xia_kuangshi, 2, 1)
        you.addWidget(he)

        # ---- 大小 ----
        he = QtWidgets.QGroupBox("大小")
        g = QtWidgets.QGridLayout(he)
        self.shuzi_fscx = self._shuzi_biao(g, 0, "水平缩放 %", "左右拉宽 / 压窄（%）", 100.0)
        self.shuzi_fscy = self._shuzi_biao(g, 1, "垂直缩放 %", "上下拉高 / 压扁（%）", 100.0)
        self.shuzi_frz = self._shuzi_biao(g, 2, "旋转", "整条字转多少度", 0.0, -360.0, 360.0)
        self.shuzi_fsp = self._shuzi_biao(g, 3, "间距", "字和字之间多留多少像素", 0.0, -100.0, 1000.0)
        you.addWidget(he)

        # ---- 预览 ----
        he = QtWidgets.QGroupBox("预览")
        g = QtWidgets.QVBoxLayout(he)
        self.yulan = _YangshiYulan(
            ziti_gongchang=ziti_gongchang, jizhun=jizhun
        )
        g.addWidget(self.yulan, 1)
        self.shuru_ceshi = QtWidgets.QLineEdit("字体测试内容")
        self.shuru_ceshi.setStyleSheet(_ys_shuru())
        self.shuru_ceshi.setToolTip("预览用的字")
        g.addWidget(self.shuru_ceshi)
        you.addWidget(he, 1)

        # ---- 底下那排按钮 ----
        # 左边两个是样式表上的动作（照 AEG 样式管理器的 New / Copy）：只是把控件
        # 换成新的一份，真写进字幕还是得点「确定 / 应用」。
        an = QtWidgets.QHBoxLayout()
        self.an_xin = QtWidgets.QPushButton("新建样式")
        self.an_xin.setStyleSheet(_ys_ci_anniu())
        self.an_xin.setToolTip("照 AEG 的 New：一份全新默认样式（Arial / 48 / 白字）")
        self.an_fuzhi = QtWidgets.QPushButton("复制样式")
        self.an_fuzhi.setStyleSheet(_ys_ci_anniu())
        self.an_fuzhi.setToolTip(
            "照 AEG 的 Copy：照现在这份复制一份，名字自动加「 - Copy」\n"
            "（重名就往后排序号）"
        )
        self.an_shan = QtWidgets.QPushButton("删除样式")
        self.an_shan.setStyleSheet(_ys_ci_anniu())
        self.an_shan.setToolTip(
            "把手上正编的这条样式删掉\n"
            "（这条要是还有字幕行在用，那些行会回到 Default）"
        )
        for x in (self.an_xin, self.an_fuzhi, self.an_shan):
            x.setFixedHeight(26)
            x.setMinimumWidth(72)
            an.addWidget(x)
        # 「样式库」就摆这儿（原来在编辑区工具栏上，挪进来了）：
        # 点开样式管理器 —— 左边全局样式库、右边这份字幕的样式，两边互相搬。
        # 没给 kai_ku 的地方（比如从样式管理器里点开编辑器）就把这按钮收掉。
        self.an_yangku = QtWidgets.QPushButton("样式库")
        self.an_yangku.setStyleSheet(_ys_ci_anniu())
        self.an_yangku.setToolTip(
            "打开样式管理器：\n"
            "左边是全局样式库（换哪份字幕都能用），右边是这份字幕自己的样式；\n"
            "两边能互相搬（复制到当前字幕 / 存进样式库），也能新建 / 编辑 / 复制 / 删除"
        )
        self.an_yangku.setFixedHeight(26)
        self.an_yangku.setMinimumWidth(72)
        self.an_yangku.setVisible(kai_ku is not None)
        if kai_ku is not None:
            self.an_yangku.clicked.connect(lambda _c=False: kai_ku())
        an.addWidget(self.an_yangku)
        an.addStretch(1)
        self.an_quxiao = QtWidgets.QPushButton("取消")
        self.an_quxiao.setStyleSheet(_ys_ci_anniu())
        self.an_yingyong = QtWidgets.QPushButton("应用")
        self.an_yingyong.setStyleSheet(_ys_ci_anniu())
        self.an_queding = QtWidgets.QPushButton("确定")
        self.an_queding.setStyleSheet(_ys_zhu_anniu())
        for x in (self.an_quxiao, self.an_yingyong, self.an_queding):
            x.setFixedHeight(26)
            x.setMinimumWidth(72)
            an.addWidget(x)
        wai.addLayout(an)

        # ---- 填值 + 接线 ----
        self._tian_kongjian()
        self._jie_xinhao()
        self.an_quxiao.clicked.connect(self.reject)
        self.an_yingyong.clicked.connect(self._yingyong)
        self.an_queding.clicked.connect(self._queding)
        self.an_xin.clicked.connect(self._xin_jian_yangshi)
        self.an_fuzhi.clicked.connect(self._fuzhi_yangshi)
        self.an_shan.clicked.connect(self._shan_yangshi)
        # 左侧列表：换条 = 切过去编它（高亮挪动是高亮，不是用户点，blockSignals 挡了）
        self.lie_yangshi.currentRowChanged.connect(self._lie_huan_le)
        self._chong_liebiao()

    def _shuzi_biao(self, wang, hang, zi, tishi, moren,
                    zui_xiao=0.0, zui_da=10000.0):
        """一行「标签 + 数字框」，返回那个数字框"""
        wang.addWidget(QtWidgets.QLabel(zi), hang, 0)
        kuang = QtWidgets.QDoubleSpinBox()
        kuang.setRange(zui_xiao, zui_da)
        kuang.setDecimals(2)
        kuang.setValue(moren)
        kuang.setToolTip(tishi)
        wang.addWidget(kuang, hang, 1)
        return kuang

    def _tian_kongjian(self):
        """把样式字段填进各个控件（填的时候控件发的信号不算用户改）"""
        self._tian = True
        try:
            for wei in ("c1", "c2", "c3", "c4"):
                ming = str(self._ziduan.get(wei) or "#FFFFFF")
                if not re.match(r"^#[0-9A-Fa-f]{6}$", ming):
                    ming = "#FFFFFF"
                # 不透明度 0（全透）也是个正经值：别写 `or 255`，那样 0 会被
                # 当成"没填"顶成 255，全透的颜色一填进来就变成不透明
                zhi_tou = self._ziduan.get("a" + wei[1])
                try:
                    tou = (255 if zhi_tou is None or str(zhi_tou).strip() == ""
                           else int(zhi_tou))
                except (TypeError, ValueError):
                    tou = 255
                self._yanse[wei] = (ming, max(0, min(255, tou)))
            self._hua_yanse()
            an = int(self._ziduan.get("an") or 2)
            (self.qian_duiqi.get(an) or self.qian_duiqi[2]).setChecked(True)
            self.yulan.shezhi(self._shou_ji(), self.shuru_ceshi.text())
        finally:
            self._tian = False

    def _hua_yanse(self):
        for wei, an in self.an_yanse.items():
            ming, tou = self._yanse.get(wei, ("#FFFFFF", 255))
            an.setStyleSheet(
                _ys_ci_anniu()
                + f"\nQPushButton {{ background-color: {ming}; }}"
            )
            an.setText("" if tou >= 250 else f"{int(tou * 100 / 255)}%")
            an.setToolTip(
                f"现在：{ming}，不透明度 {int(tou * 100 / 255)}%（点一下改）"
            )

    def _jie_xinhao(self):
        for kuang in (
            self.shuru_ming, self.xia_ziti, self.shuzi_zihao,
            self.shuzi_bord, self.shuzi_shad, self.shuzi_fscx,
            self.shuzi_fscy, self.shuzi_frz, self.shuzi_fsp,
            self.shuru_ceshi,
        ):
            if isinstance(kuang, QtWidgets.QLineEdit):
                kuang.textChanged.connect(self._bian_le)
            elif isinstance(kuang, QtWidgets.QComboBox):
                kuang.currentTextChanged.connect(self._bian_le)
                kuang.currentIndexChanged.connect(self._bian_le)
            else:
                kuang.valueChanged.connect(self._bian_le)
        for kuang in self.shuzi_bian.values():
            kuang.valueChanged.connect(self._bian_le)
        for kuang in self.gou_zi.values():
            kuang.toggled.connect(self._bian_le)
        for kuang in self.qian_duiqi.values():
            kuang.toggled.connect(self._bian_le)
        for wei, kuang in self.an_yanse.items():
            kuang.clicked.connect(lambda _=False, w=wei: self._xuan_yanse(w))
        self.an_caowei_peizhi.clicked.connect(self._kai_caowei_peizhi)
        self.an_kuohao_peizhi.clicked.connect(self._kai_kuohao_peizhi)
        self.an_daziji.clicked.connect(self._kai_daziji)

        # Ctrl+Z / Ctrl+Y。这个窗口是非模态的：点完「打字机」确定，焦点还留在
        # 这儿，工作台那两个快捷键只管"活跃窗口"，收不到键 —— AEG 里自动化跑完
        # 能接着 Ctrl+Z 退回，这儿就把按键转给工作台去撤整份字幕。
        self.chexiao_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Z"), self
        )
        self.chexiao_jian.setContext(Qt.WindowShortcut)
        self.chexiao_jian.activated.connect(
            lambda: self._zhuan_chexiao("undo")
        )
        self.chongzuo_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Y"), self
        )
        self.chongzuo_jian.setContext(Qt.WindowShortcut)
        self.chongzuo_jian.activated.connect(
            lambda: self._zhuan_chexiao("redo")
        )

    def _zhuan_chexiao(self, dong):
        """这个窗口里按了 Ctrl+Z / Ctrl+Y

        焦点在本窗口的输入框里、那框里又有得撤（重做）时让输入框自己办，
        撤的是刚敲进去的那几个字；其余一律发信号给工作台，撤的是整份字幕
        —— 跟工作台里那个规矩一模一样，只是这儿得自己接一下：非模态窗口
        开着的时候，工作台那对快捷键收不到键。
        """
        zhu = QtWidgets.QApplication.focusWidget()
        if isinstance(
            zhu,
            (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
             QtWidgets.QPlainTextEdit),
        ):
            you = (
                zhu.isRedoAvailable() if dong == "redo"
                else zhu.isUndoAvailable()
            )
            if you:
                zhu.redo() if dong == "redo" else zhu.undo()
                return
        (self.chongzuo if dong == "redo" else self.chexiao).emit()

    def _kai_daziji(self):
        """打开「打字机」参数窗口；点「确定」就把参数交给工作台去套用

        顺带把这次的参数记进配置，下次打开还是上次填的那几个数。
        """
        pei = du_zidonghua_peizhi()
        dlg = DazijiDialog(dict(pei.get("daziji") or {}), self)
        if dlg.exec_() != QtWidgets.QDialog.Accepted:
            return
        she = dlg.she()
        if not she:
            return
        pei["daziji"] = she
        xie_zidonghua_peizhi(pei)
        self.daziji.emit(dict(she))

    def _kai_caowei_peizhi(self):
        """打开「说话人 + 样式」的槽位配置（12 个槽位）

        非模态：开着这个窗口照样能操作工作台（选中字幕、播放、改别的都行）。
        点「确定」才由 baocun 信号把配置交回来写文件。
        """
        jiu = getattr(self, "_caowei_chuang", None)
        if jiu is not None:
            jiu.showNormal()
            jiu.raise_()
            jiu.activateWindow()
            return
        pei = du_zidonghua_peizhi()
        dlg = ShuohuaCaoweiDialog(pei.get("caowei"), self._yang_men, self)
        self._caowei_chuang = dlg
        dlg.baocun.connect(self._cun_caowei_peizhi)
        # 「读取颜色和样式」：这个窗口拿不到字幕数据，转给工作台去读，
        # 读完再回到这个窗口填进去（见 video_work_dialog._duqu_shuohua_caowei）
        dlg.duqu.connect(self.caowei_duqu.emit)
        dlg.finished.connect(
            lambda _=0: setattr(self, "_caowei_chuang", None)
        )
        dlg.show()

    def _cun_caowei_peizhi(self, cao):
        """槽位配置窗口点了「确定」：写进配置文件"""
        pei = du_zidonghua_peizhi()
        pei["caowei"] = cao
        if not xie_zidonghua_peizhi(pei):
            QtWidgets.QMessageBox.warning(
                self, "配置写不进去",
                f"写不了这个文件：\n{buju_peizhi_lu()}\n"
                "看看软件根目录能不能写。",
            )

    def _kai_kuohao_peizhi(self):
        """打开「批量加「」」的排除配置

        非模态：点「确定」才由 baocun 信号把配置交回来写文件。
        """
        jiu = getattr(self, "_kuohao_chuang", None)
        if jiu is not None:
            jiu.showNormal()
            jiu.raise_()
            jiu.activateWindow()
            return
        pei = du_zidonghua_peizhi()
        dlg = KuohaoPaichuDialog(pei, self)
        self._kuohao_chuang = dlg
        dlg.baocun.connect(self._cun_kuohao_peizhi)
        dlg.finished.connect(
            lambda _=0: setattr(self, "_kuohao_chuang", None)
        )
        dlg.show()

    def _cun_kuohao_peizhi(self, paichu):
        """排除配置窗口点了「确定」：写进配置文件"""
        pei = du_zidonghua_peizhi()
        pei.update(paichu)
        if not xie_zidonghua_peizhi(pei):
            QtWidgets.QMessageBox.warning(
                self, "配置写不进去",
                f"写不了这个文件：\n{buju_peizhi_lu()}\n"
                "看看软件根目录能不能写。",
            )

    def _xuan_yanse(self, wei):
        """色块：开调色板（照 AEG 那个，带透明度），改完实时重画

        不用 QtWidgets.QColorDialog：Windows 上它走系统原生那个调色板，原生那套
        **压根没有 alpha**（ShowAlphaChannel 在原生对话框上是空转的），字幕颜色
        恰恰要调透明度。所以走自己那份照 AEG 复刻的（widgets/color_dialog.py）。
        """
        if self._tian:
            return
        ming, tou = self._yanse.get(wei, ("#FFFFFF", 255))
        qi = QtGui.QColor(ming)
        qi.setAlpha(tou)
        yan, hao = YsgColorDialog.tiao(self, qi, alpha=True, biaoti="选颜色")
        if not hao or yan is None:
            return
        self._yanse[wei] = (yan.name().upper(), yan.alpha())
        self._hua_yanse()
        self._bian_le()

    def _shou_ji(self):
        """把现在各控件的值收成一份样式字段（跟 ASS 的样式行一一对应）"""
        zi = dict(self._ziduan)
        zi["name"] = self.shuru_ming.text().strip() or "Default"
        zi["font"] = self.xia_ziti.currentText().strip()
        zi["fs"] = max(1.0, float(self.shuzi_zihao.value()))
        for jian, gou in self.gou_zi.items():
            zi[jian] = bool(gou.isChecked())
        for wei in ("c1", "c2", "c3", "c4"):
            ming, tou = self._yanse.get(wei, ("#FFFFFF", 255))
            zi[wei] = ming
            zi["a" + wei[1]] = int(tou)
        for jian, kuang in self.shuzi_bian.items():
            zi[jian] = int(kuang.value())
        for zhi, qian in self.qian_duiqi.items():
            if qian.isChecked():
                zi["an"] = int(zhi)
                break
        zi["bord"] = max(0.0, float(self.shuzi_bord.value()))
        zi["shad"] = max(0.0, float(self.shuzi_shad.value()))
        zi["bs"] = 3 if self.xia_kuangshi.currentIndex() == 1 else 1
        zi["fscx"] = max(0.01, float(self.shuzi_fscx.value()))
        zi["fscy"] = max(0.01, float(self.shuzi_fscy.value()))
        zi["frz"] = float(self.shuzi_frz.value())
        zi["fsp"] = float(self.shuzi_fsp.value())
        return zi

    def _bian_le(self, *_a):
        if self._tian:
            return
        zi = self._shou_ji()
        self.yulan.shezhi(zi, self.shuru_ceshi.text())
        self.gaile.emit(zi)

    def _yingyong(self):
        """「应用」：把现在这份交出去；外面不认这个名字就不交、返回 False"""
        zi = self._shou_ji()
        if self._ming_jian_cha is not None and not self._ming_jian_cha(zi):
            return False
        jiu = self._yuan_ming            # 出去之前先记住这条原来叫什么
        self.queren.emit(zi)
        # 左侧列表跟着改：改了名就把旧的摘掉，新名（或改过的这份）记上。
        # 名字没动、表里本来就有 —— 不重铺列表（省得把鼠标点的那条清掉）
        ming = str(zi.get("name") or "").strip() or jiu
        zai = any(k.lower() == ming.lower() for k in self._yang_biao)
        gai_ming = bool(jiu) and jiu.lower() != ming.lower()
        if gai_ming:
            for k in [k for k in self._yang_biao if k.lower() == jiu.lower()]:
                self._yang_biao.pop(k, None)
        self._yang_biao[ming] = dict(zi)
        if gai_ming or not zai:
            self._chong_liebiao()
        return True

    def _queding(self):
        if self._yingyong():
            self.accept()

    def ziduan(self):
        """现在这份字段（外面点完确定要拿它去改样式表）"""
        return self._shou_ji()

    def _ming_zhan_le(self, ming):
        """这个名字是不是已经被占了

        算三种：候选名单里的、名字框里现在这个、这个窗口里刚生成过的。
        """
        ming = str(ming or "").strip().lower()
        if not ming:
            return True
        if any(str(x).strip().lower() == ming for x in self._yang_men):
            return True
        if ming in self._sheng_cheng:
            return True
        kuang = getattr(self, "shuru_ming", None)
        return ming == str(kuang.text() if kuang is not None else "").strip().lower()

    def _wei_yi_ming(self, qi, hou="复制"):
        """照 AEG 的 unique_name，再在名字尾巴上写清楚这条是干什么来的

        「新建样式」叫「源样式名 - 新建」，「复制样式」叫「源样式名 - 复制」；
        还跟别的样式撞就往后面排序号。
        """
        qi = str(qi or "").strip() or "Default"
        ming = f"{qi} - {hou}"
        shu = 2
        while self._ming_zhan_le(ming):
            ming = f"{qi} - {hou} ({shu})"
            shu += 1
        self._sheng_cheng.add(ming.strip().lower())
        return ming

    # ---- 左侧「全部样式」列表 ----
    def _chong_liebiao(self):
        """按 _yang_biao 重铺左侧列表，高亮正编的那条（挪高亮不算用户点）"""
        bang = getattr(self, "lie_yangshi", None)
        if bang is None:
            return
        bang.blockSignals(True)
        try:
            bang.clear()
            for ming in self._yang_biao:
                bang.addItem(ming)
            self._liang_dangqian()
        finally:
            bang.blockSignals(False)

    def _liang_dangqian(self):
        """把高亮挪到正编的那条；这条不在列表里就取消高亮"""
        bang = getattr(self, "lie_yangshi", None)
        if bang is None:
            return
        zhao = -1
        for r in range(bang.count()):
            xiang = bang.item(r)
            if xiang is not None and (
                xiang.text().strip().lower() == self._yuan_ming.strip().lower()
            ):
                zhao = r
                break
        bang.blockSignals(True)
        try:
            bang.setCurrentRow(zhao)
        finally:
            bang.blockSignals(False)

    def _lie_huan_le(self, hang):
        """左侧列表点到另一条：切过去编它"""
        if self._tian:
            return
        try:
            xiang = self.lie_yangshi.item(int(hang))
        except (TypeError, ValueError):
            xiang = None
        if xiang is None:
            return
        self._qie_yangshi(str(xiang.text() or "").strip())

    def _qie_yangshi(self, ming):
        """点左侧列表里另一条样式：手上这份先「应用」出去，再切过去编它

        手上这份名字不合法（空的 / 撞名）就原地不动 —— 跟点「应用」一个规矩，
        免得切过去把没落地的改动丢了。
        """
        ming = str(ming or "").strip()
        if not ming or ming.lower() == self._yuan_ming.strip().lower():
            self._liang_dangqian()
            return
        if not self._yingyong():        # 先把手上这份交出去
            self._liang_dangqian()
            return
        zi = dict(self._yang_biao.get(ming) or self._ziduan)
        zi["name"] = ming
        self._yuan_ming = ming
        self._quan_xin = False          # 切的这条是改，不是新建
        self._chong_liebiao()
        self._tian_quanbu(zi)
        self._liang_dangqian()

    def _tian_quanbu(self, ziduan):
        """把一整份样式字段重新填回各个控件（新建 / 复制样式时用）"""
        self._ziduan = dict(ziduan or {})
        self._tian = True
        try:
            self.shuru_ming.setText(str(self._ziduan.get("name") or ""))
            self.xia_ziti.shezhi_dangqian(str(self._ziduan.get("font") or ""))
            self.shuzi_zihao.setValue(float(self._ziduan.get("fs") or 40))
            for jian, gou in self.gou_zi.items():
                gou.setChecked(bool(self._ziduan.get(jian)))
            for jian, kuang in self.shuzi_bian.items():
                kuang.setValue(int(self._ziduan.get(jian) or 0))
            self.shuzi_bord.setValue(float(self._ziduan.get("bord") or 0))
            self.shuzi_shad.setValue(float(self._ziduan.get("shad") or 0))
            self.xia_kuangshi.setCurrentIndex(
                1 if int(self._ziduan.get("bs") or 1) == 3 else 0
            )
            self.shuzi_fscx.setValue(float(self._ziduan.get("fscx") or 100))
            self.shuzi_fscy.setValue(float(self._ziduan.get("fscy") or 100))
            self.shuzi_frz.setValue(float(self._ziduan.get("frz") or 0))
            self.shuzi_fsp.setValue(float(self._ziduan.get("fsp") or 0))
        finally:
            self._tian = False
        self._tian_kongjian()       # 颜色 / 对齐 / 预览（它自己管 _tian）
        self._bian_le()

    def chong_du(self, yang_biao):
        """外面改了当前字幕的样式表（从样式库复制过来 / 删了样式）：重读一遍

        左侧「全部样式」按新表重铺，正编的那条（按名字认）字段也换成最新的 ——
        不然框里还显示旧的字体 / 颜色，一点「确定」就把旧值又写回 ASS 了，
        看着就像"替换了个寂寞"。
        """
        xin = {}
        for xiang in (yang_biao or []):
            if isinstance(xiang, (list, tuple)) and len(xiang) == 2:
                ming = str(xiang[0] or "").strip()
                if ming:
                    xin[ming] = dict(xiang[1] or {})
        if not xin:
            return
        self._yang_biao = xin
        zhao = next(
            (k for k in xin if k.lower() == self._yuan_ming.strip().lower()),
            None,
        )
        if zhao is not None:
            zi = dict(xin[zhao])
            zi["name"] = zhao
            self._tian_quanbu(zi)
        # 列表无论正编那条在不在都要重铺：_tian_quanbu 只填控件不碰左侧列表，
        # 只调它的话新复制进来的那条要等点一下别的样式才冒出来
        self._chong_liebiao()

    def _xin_jian_yangshi(self):
        """「新建样式」：控件换成一份干净默认（照 AEG 的 New）"""
        zi = dict(_YS_XIN_YANGSHI)
        zi["name"] = self._wei_yi_ming(self._yuan_ming, "新建")
        self._quan_xin = True       # 这是新建，不是改原来那条
        self._tian_quanbu(zi)

    def _fuzhi_yangshi(self):
        """「复制样式」：照现在这份复制一份（照 AEG 的 Copy）"""
        zi = self._shou_ji()
        zi["name"] = self._wei_yi_ming(self._yuan_ming, "复制")
        self._quan_xin = True       # 这是新增一条，不是改原来那条
        self._tian_quanbu(zi)

    def _shan_yangshi(self):
        """「删除样式」：把手上正编的这条从样式表里拿掉

        先问一句 —— 这条可能还有字幕行在用，删了那些行会回到 Default。
        删完自动切到列表里剩下的一条（一条不剩就摆一份 Default 出来）。
        """
        ming = str(self._yuan_ming or "").strip()
        if not ming:
            return
        if len(self._yang_biao) <= 1:
            QtWidgets.QMessageBox.information(
                self, "就剩这一条了",
                f"这份字幕只剩「{ming}」一条样式，删了就没样式可用了。",
            )
            return
        if not wen_shi_fou(
            self, "删除样式",
            f"把样式「{ming}」删掉？",
            "用到这条样式的字幕行会回到 Default。",
            shi="是", fou="否", moren_shi=True,
        ):
            return
        # 删表里这条，再叫外面把样式表里的那一行也拿掉
        for k in [k for k in self._yang_biao if k.lower() == ming.lower()]:
            self._yang_biao.pop(k, None)
        self.shanchu.emit(ming)
        # 切到列表里剩下的一条；一条不剩就摆一份 Default
        xin = next(iter(self._yang_biao), "")
        if not xin:
            zi = dict(_YS_XIN_YANGSHI)
            zi["name"] = "Default"
            self._yang_biao["Default"] = zi
            xin = "Default"
        zi = dict(self._yang_biao.get(xin) or {})
        zi["name"] = xin
        self._yuan_ming = xin
        self._quan_xin = False
        self._chong_liebiao()
        self._tian_quanbu(zi)

    def quan_xin(self):
        """这一趟是不是「新建 / 复制」出来的新样式（外面拿它跳过改名询问）"""
        return self._quan_xin

    def yuan_ming(self):
        """这条样式现在的名字：外面拿它判断这一次是「改」还是「新建」"""
        return self._yuan_ming

    def she_zhi_le(self, ming):
        """外面已经写进去了：这条以后就叫 ming，再来一趟就是改它"""
        ming = str(ming or "").strip()
        if ming:
            self._yuan_ming = ming
            self._ziduan["name"] = ming
        self._quan_xin = False


class YangshiGuanliDialog(QtWidgets.QDialog):
    """样式管理器（照 AEG 的 DialogStyleManager 抄）

    左：全局样式库 —— 一个库一个 .sty 文件（跟 gongzuotai.ini 摆在一块），
        换哪份字幕都能拿来用。
    右：当前这份字幕自己的样式（就是 ASS 里 [V4+ Styles] 那几张）。
    两边都能 新建 / 编辑 / 复制 / 删除、上下移 / 置顶置底 / 排序；中间两个
    按钮互相搬：库 -> 字幕、字幕 -> 库（同名会问一句要不要覆盖，照 AEG）。

    窗口自己不管字幕长什么样：字幕那份样式怎么读怎么写全靠「接口」那几招
    （见下面用到的 ym_jiao_* ），库这边它自己读写 .sty 文件。
    """

    gaile = pyqtSignal()        # 字幕那边的样式表动过了（外面刷新下拉 + 重画）

    def __init__(self, jiekou, du_hang, zuo_hang, parent=None,
                 ziti_men=None, jizhun=None, ziti_gongchang=None):
        super().__init__(parent)
        self.setWindowTitle("样式管理器")
        self.setModal(False)        # 非模态：开着照样能操作工作台
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setMinimumSize(780, 440)

        self._jiekou = jiekou                    # 字幕那边的口子
        self._du_hang = du_hang                  # 若干行原文 -> [(名字, 字段)]
        self._zuo_hang = zuo_hang                # (名字, 字段) -> 一行原文
        self._ziti_men = ziti_men
        self._jizhun = jizhun
        self._ziti_gongchang = ziti_gongchang

        self._ku = ""                            # 现在在哪个库
        self._ku_men = []                        # 这个库里的 [(名字, 字段)]
        self._bianji_chuang = None                # 正开着的样式编辑器

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(10, 10, 10, 10)
        wai.setSpacing(8)

        # ---- 上面：换库 / 新建库 / 删库（照 AEG 的 Catalog 那一排）----
        he = QtWidgets.QGroupBox("样式库目录")
        g = QtWidgets.QHBoxLayout(he)
        self.xia_ku = QtWidgets.QComboBox()
        self.xia_ku.setMinimumWidth(200)
        self.xia_ku.setToolTip("换一个样式库（一个库就是一个 .sty 文件）")
        g.addWidget(self.xia_ku, 1)
        self.an_ku_xin = QtWidgets.QPushButton("新建库")
        self.an_ku_xin.setStyleSheet(_ys_ci_anniu())
        self.an_ku_xin.setFixedHeight(24)
        g.addWidget(self.an_ku_xin)
        self.an_ku_shan = QtWidgets.QPushButton("删除库")
        self.an_ku_shan.setStyleSheet(_ys_ci_anniu())
        self.an_ku_shan.setFixedHeight(24)
        g.addWidget(self.an_ku_shan)
        wai.addWidget(he)

        # ---- 主体：左边库、右边当前字幕（两边摆法一模一样）----
        zhu = QtWidgets.QHBoxLayout()
        zhu.setSpacing(8)
        ku_kuang, self.lib_ku, self.an_ku, self.an_ku_dong = self._zuo_yi_bian(
            "样式库", "复制到当前字幕 →"
        )
        jiao_kuang, self.lib_jiao, self.an_jiao, self.an_jiao_dong = (
            self._zuo_yi_bian("当前字幕", "← 存进样式库")
        )
        zhu.addWidget(ku_kuang, 1)
        zhu.addWidget(jiao_kuang, 1)
        wai.addLayout(zhu, 1)

        # ---- 底下：提示行 + 关闭 ----
        di = QtWidgets.QHBoxLayout()
        di.setSpacing(8)
        self.lian_ti_shi = QtWidgets.QLabel("")
        self.lian_ti_shi.setStyleSheet(_ys_biao_ti())
        di.addWidget(self.lian_ti_shi, 1)
        self.an_guanbi = QtWidgets.QPushButton("关闭")
        self.an_guanbi.setStyleSheet(_ys_ci_anniu())
        self.an_guanbi.setFixedHeight(26)
        self.an_guanbi.setMinimumWidth(72)
        di.addWidget(self.an_guanbi)
        wai.addLayout(di)

        self._jie_xinhao()
        self._chong_ku()
        self._chong_ku_liebiao()
        self._chong_jiao_liebiao()

    # ---------------------------------------------------------- 摆界面
    def _zuo_yi_bian(self, biao_ti, shang_biao):
        """摆一边（两边一个样）：列表 + 右边一排上下移箭头 + 底下一排按钮

        返回 (这一块的框, 列表, {箭头名: 按钮}, {动作名: 按钮})。
        """
        kuang = QtWidgets.QGroupBox(biao_ti)
        w = QtWidgets.QVBoxLayout(kuang)
        w.setSpacing(6)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(4)
        libiao = QtWidgets.QListWidget()
        libiao.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        libiao.setMinimumHeight(220)
        hang.addWidget(libiao, 1)
        jian = QtWidgets.QVBoxLayout()
        jian.setSpacing(2)
        jian.addStretch(1)
        pao = {}
        for ming, zi, ti_shi in (
            ("shang", "↑", "往上挪一格"),
            ("ding", "⇈", "挪到最前"),
            ("xia", "↓", "往下挪一格"),
            ("di", "⇊", "挪到最后"),
            ("pai", "A", "按名字排序"),
        ):
            an = QtWidgets.QPushButton(zi)
            an.setFixedSize(26, 24)
            an.setToolTip(ti_shi)
            an.setStyleSheet(_ys_ci_anniu())
            jian.addWidget(an)
            pao[ming] = an
        jian.addStretch(1)
        hang.addLayout(jian)
        w.addLayout(hang, 1)

        an_ban = QtWidgets.QPushButton(shang_biao)
        an_ban.setStyleSheet(_ys_ci_anniu())
        an_ban.setFixedHeight(26)
        an_ban.setToolTip(shang_biao)
        w.addWidget(an_ban)
        pao["ban"] = an_ban      # 这个按钮也要能取到（_jie_xinhao / _geng_xin_anniu 都按名字拿）

        an_men = QtWidgets.QHBoxLayout()
        an_men.setSpacing(4)
        dong = {}
        for ming, zi in (("xin", "新建"), ("bianji", "编辑"),
                         ("fuzhi", "复制"), ("shan", "删除")):
            an = QtWidgets.QPushButton(zi)
            an.setStyleSheet(_ys_ci_anniu())
            an.setFixedHeight(26)
            an.setMinimumWidth(62)
            an_men.addWidget(an)
            dong[ming] = an
        w.addLayout(an_men)
        return kuang, libiao, pao, dong

    def _jie_xinhao(self):
        self.xia_ku.currentIndexChanged.connect(self._ku_huan_le)
        self.an_ku_xin.clicked.connect(self._ku_xin)
        self.an_ku_shan.clicked.connect(self._ku_shan_zhengge)
        self.an_guanbi.clicked.connect(self.close)

        self.an_ku["ban"].clicked.connect(self._ku_dao_jiao)
        self.an_jiao["ban"].clicked.connect(self._jiao_dao_ku)

        self.an_ku_dong["xin"].clicked.connect(self._ku_xin_yangshi)
        self.an_ku_dong["bianji"].clicked.connect(self._ku_bianji_yangshi)
        self.an_ku_dong["fuzhi"].clicked.connect(self._ku_fuzhi_yangshi)
        self.an_ku_dong["shan"].clicked.connect(self._ku_shan_yangshi)

        self.an_jiao_dong["xin"].clicked.connect(self._jiao_xin_yangshi)
        self.an_jiao_dong["bianji"].clicked.connect(self._jiao_bianji_yangshi)
        self.an_jiao_dong["fuzhi"].clicked.connect(self._jiao_fuzhi_yangshi)
        self.an_jiao_dong["shan"].clicked.connect(self._jiao_shan_yangshi)

        for libiao, an_men, ku_bian in (
            (self.lib_ku, self.an_ku, True),
            (self.lib_jiao, self.an_jiao, False),
        ):
            libiao.itemSelectionChanged.connect(self._geng_xin_anniu)
            libiao.itemDoubleClicked.connect(
                lambda _x, k=ku_bian: (
                    self._ku_bianji_yangshi() if k else self._jiao_bianji_yangshi()
                )
            )
            for ming in ("shang", "ding", "xia", "di", "pai"):
                an_men[ming].clicked.connect(
                    lambda _c=False, k=ku_bian, m=ming: self._nuo_yi_nuo(k, m)
                )

    # ---------------------------------------------------------- 填 / 刷新
    @staticmethod
    def _tian_liebiao(libiao, ming_men, xuan=None):
        """往列表里塞名字，塞完把 xuan 里那几个选上"""
        libiao.clear()
        for x in ming_men or []:
            libiao.addItem(str(x))
        if xuan:
            yao = {str(x).strip().lower() for x in xuan}
            for i in range(libiao.count()):
                if libiao.item(i).text().strip().lower() in yao:
                    libiao.item(i).setSelected(True)

    @staticmethod
    def _xuan_ming(libiao):
        """列表里选中的那些名字"""
        return [x.text() for x in libiao.selectedItems()]

    def _ku_huan_le(self):
        self._ku = self.xia_ku.currentText()
        self._chong_ku_liebiao()

    def _chong_ku(self, xuan=None):
        """重画上面的库下拉（尽量还选着原来那个）"""
        jiu = self._ku or self.xia_ku.currentText()
        ming_men = lie_ku()
        self.xia_ku.blockSignals(True)
        self.xia_ku.clear()
        self.xia_ku.addItems(ming_men)
        if jiu and jiu in ming_men:
            self.xia_ku.setCurrentText(jiu)
        self.xia_ku.blockSignals(False)
        self._ku = self.xia_ku.currentText()
        self._shuo()

    def _chong_ku_liebiao(self, xuan=None):
        """重画库里的样式列表"""
        self._ku_men = self._du_hang(du_ku(self._ku)) if self._ku else []
        self._tian_liebiao(self.lib_ku, [x for x, _z in self._ku_men], xuan)
        self._shuo()
        self._geng_xin_anniu()

    def _chong_jiao_liebiao(self, xuan=None):
        """重画当前字幕的样式列表"""
        ming_men = list(self._jiekou.ym_jiao_lie())
        self._tian_liebiao(self.lib_jiao, ming_men, xuan)
        self._shuo()
        self._geng_xin_anniu()

    def _shuo(self, wen=""):
        """底下那行提示：说一句 + 现在两边各有多少条"""
        zi = f"样式库「{self._ku or '（没有）'}」{len(self._ku_men)} 条"
        try:
            zi += f" · 当前字幕 {len(self._jiekou.ym_jiao_lie())} 条"
        except Exception:  # noqa
            pass
        self.lian_ti_shi.setText((str(wen) + "　" if wen else "") + zi)

    def _geng_xin_anniu(self, *_a):
        """选了什么就开什么按钮（照 AEG 的 UpdateButtons）"""
        self.an_ku_shan.setEnabled(bool(lie_ku()) and len(lie_ku()) > 1)
        ku_xuan = self._xuan_ming(self.lib_ku)
        jiao_xuan = self._xuan_ming(self.lib_jiao)

        self.an_ku_dong["bianji"].setEnabled(len(ku_xuan) == 1)
        self.an_ku_dong["fuzhi"].setEnabled(len(ku_xuan) == 1)
        self.an_ku_dong["shan"].setEnabled(bool(ku_xuan))
        self.an_ku["ban"].setEnabled(bool(ku_xuan))

        self.an_jiao_dong["bianji"].setEnabled(len(jiao_xuan) == 1)
        self.an_jiao_dong["fuzhi"].setEnabled(len(jiao_xuan) == 1)
        self.an_jiao_dong["shan"].setEnabled(bool(jiao_xuan))
        self.an_jiao["ban"].setEnabled(bool(jiao_xuan))

        for libiao, an_men in (
            (self.lib_ku, self.an_ku), (self.lib_jiao, self.an_jiao)
        ):
            wei = [libiao.row(x) for x in libiao.selectedItems()]
            shu = libiao.count()
            yi = len(wei) == 1
            an_men["shang"].setEnabled(yi and wei[0] > 0)
            an_men["ding"].setEnabled(yi and wei[0] > 0)
            an_men["xia"].setEnabled(yi and wei[0] < shu - 1)
            an_men["di"].setEnabled(yi and wei[0] < shu - 1)
            an_men["pai"].setEnabled(shu > 1)

    # ---------------------------------------------------------- 库：整个库
    def _ku_xin(self):
        """新建一个库"""
        ming, _ok = QtWidgets.QInputDialog.getText(
            self, "新建样式库", "库名（就是一个 .sty 文件的名字）："
        )
        ming = str(ming or "").strip()
        if not ming:
            return
        if ku_zai(ming):
            QtWidgets.QMessageBox.warning(
                self, "样式库名重复", f"已经有一个叫「{ming}」的库了，换个名字。"
            )
            return
        ming = xin_ku(ming)
        if not ming:
            self._shuo("这个库建不出来（名字里的字文件名里不能用？）")
            return
        self._ku = ming
        self._chong_ku()
        self._chong_ku_liebiao()
        self._shuo(f"样式库「{ming}」建好了")

    def _ku_shan_zhengge(self):
        """删掉整个库"""
        if len(lie_ku()) <= 1:
            return
        if not wen_shi_fou(
            self, "确认删除",
            f"把样式库「{self._ku}」连同里面的样式一起删掉？",
        ):
            return
        jiu = self._ku
        shan_ku(jiu)
        self._ku = ""
        self._chong_ku()
        self._chong_ku_liebiao()
        self._shuo(f"样式库「{jiu}」删掉了")

    # ---------------------------------------------------------- 库：里面的样式
    def _ku_cun_hang(self, hang, xuan=None, shuo=""):
        """把库里的样式行写回 .sty 文件，然后重画"""
        if not xie_ku(self._ku, hang):
            self._shuo(f"这个库写不进去（{self._ku}）")
            return False
        self._chong_ku_liebiao(xuan)
        if shuo:
            self._shuo(shuo)
        return True

    @staticmethod
    def _wei_yi_ming(ming, yi_you):
        """照 AEG 的 unique_name：重名加「 - Copy」，还重就往后排序号"""
        ming = str(ming or "").strip() or "Default"
        di = {str(x).strip().lower() for x in yi_you}
        if ming.lower() not in di:
            return ming
        xin = f"{ming} - Copy"
        shu = 2
        while xin.lower() in di:
            xin = f"{ming} - Copy ({shu})"
            shu += 1
        return xin

    def _ku_zhao(self, ming):
        """在当前库里找一条样式，返回字段；找不到给 None"""
        ming = str(ming or "").strip().lower()
        for x, zi in self._ku_men:
            if x.strip().lower() == ming:
                return zi
        return None

    def _ku_xin_yangshi(self):
        """库里新建一条样式"""
        if not self._ku:
            return
        zi = dict(_YS_XIN_YANGSHI)
        zi["name"] = self._wei_yi_ming(zi["name"], [x for x, _z in self._ku_men])
        self._kai_bianji(True, zi, "")

    def _ku_bianji_yangshi(self):
        """改库里选中的那一条"""
        xuan = self._xuan_ming(self.lib_ku)
        if len(xuan) != 1:
            return
        zi = self._ku_zhao(xuan[0])
        if zi is None:
            return
        self._kai_bianji(True, dict(zi), xuan[0])

    def _ku_fuzhi_yangshi(self):
        """照库里这条复制一份（名字自动不重）"""
        xuan = self._xuan_ming(self.lib_ku)
        if len(xuan) != 1:
            return
        zi = self._ku_zhao(xuan[0])
        if zi is None:
            return
        zi = dict(zi)
        zi["name"] = self._wei_yi_ming(
            zi.get("name"), [x for x, _z in self._ku_men]
        )
        self._kai_bianji(True, zi, "")

    def _ku_shan_yangshi(self):
        """从库里删掉选中的那几条"""
        xuan = self._xuan_ming(self.lib_ku)
        if not xuan:
            return
        if not wen_shi_fou(
            self, "确认删除",
            f"从样式库「{self._ku}」里删掉这 {len(xuan)} 条样式？",
        ):
            return
        di = {x.strip().lower() for x in xuan}
        hang = [
            self._zuo_hang(x, z) for x, z in self._ku_men
            if x.strip().lower() not in di
        ]
        self._ku_cun_hang(hang, shuo=f"从库里删掉 {len(xuan)} 条")

    # ---------------------------------------------------------- 字幕：里面的样式
    def _jiao_xin_yangshi(self):
        """字幕里新建一条样式"""
        zi = dict(_YS_XIN_YANGSHI)
        zi["name"] = self._wei_yi_ming(
            zi["name"], list(self._jiekou.ym_jiao_lie())
        )
        self._kai_bianji(False, zi, "")

    def _jiao_bianji_yangshi(self):
        xuan = self._xuan_ming(self.lib_jiao)
        if len(xuan) != 1:
            return
        self._kai_bianji(
            False, dict(self._jiekou.ym_jiao_du(xuan[0])), xuan[0]
        )

    def _jiao_fuzhi_yangshi(self):
        xuan = self._xuan_ming(self.lib_jiao)
        if len(xuan) != 1:
            return
        zi = dict(self._jiekou.ym_jiao_du(xuan[0]))
        zi["name"] = self._wei_yi_ming(
            zi.get("name"), list(self._jiekou.ym_jiao_lie())
        )
        self._kai_bianji(False, zi, "")

    def _jiao_shan_yangshi(self):
        xuan = self._xuan_ming(self.lib_jiao)
        if not xuan:
            return
        if not wen_shi_fou(
            self, "确认删除",
            f"把当前字幕里的这 {len(xuan)} 条样式删掉？",
        ):
            return
        if self._jiekou.ym_jiao_shan(xuan):
            self._chong_jiao_liebiao()
            self.gaile.emit()
            self._shuo(f"字幕里删掉 {len(xuan)} 条样式")

    # ---------------------------------------------------------- 两边互相搬
    def _wen_yi_ci_chong_ming(self, chong, zong, na_bian):
        """同名的一次问完（AEG 是撞一个问一次，一次搬几十条就要点几十回）

        点「是」= 同名的全都覆盖；点「否」= 跳过同名的，只把新的搬过去。
        """
        li = "、".join(f"「{x}」" for x in chong[:6])
        if len(chong) > 6:
            li += f"等 {len(chong)} 条"
        return wen_shi_fou(
            self, "样式名冲突",
            f"这次要搬 {zong} 条样式，其中 {len(chong)} 条在{na_bian}里已经有同名的：{li}。",
            "点「是」同名的全部覆盖；点「否」跳过同名的，只加新样式。",
        )

    def _ku_dao_jiao(self):
        """「复制到当前字幕 →」（照 AEG 的 Copy to current script）

        同名的不逐条弹框，一次问完。
        """
        xuan = self._xuan_ming(self.lib_ku)
        if not xuan:
            return
        yao = [(m, self._ku_zhao(m)) for m in xuan]
        yao = [(m, z) for m, z in yao if z is not None]     # 库里查不到的跳过
        if not yao:
            return
        yi = {x.strip().lower() for x in self._jiekou.ym_jiao_lie()}
        chong = [m for m, _z in yao if m.strip().lower() in yi]
        if chong and not self._wen_yi_ci_chong_ming(
            chong, len(yao), "当前字幕"
        ):
            yao = [(m, z) for m, z in yao if m.strip().lower() not in yi]
        cheng = []
        for ming, zi in yao:
            if self._jiekou.ym_jiao_cun("", zi):
                cheng.append(ming)
        if cheng:
            self._chong_jiao_liebiao(cheng)
            self.gaile.emit()
            self._shuo(f"复制了 {len(cheng)} 条样式到当前字幕")
        else:
            self._shuo("一条也没搬过去（同名的都跳过了？）")

    def _jiao_dao_ku(self):
        """「← 存进样式库」（照 AEG 的 Copy to storage）

        同名的不逐条弹框，一次问完。
        """
        xuan = self._xuan_ming(self.lib_jiao)
        if not xuan or not self._ku:
            return
        yi = {x.strip().lower() for x, _z in self._ku_men}
        chong = [m for m in xuan if m.strip().lower() in yi]
        if chong and not self._wen_yi_ci_chong_ming(
            chong, len(xuan), f"样式库「{self._ku}」"
        ):
            xuan = [m for m in xuan if m.strip().lower() not in yi]
        hang = [self._zuo_hang(x, z) for x, z in self._ku_men]
        cheng = []
        for ming in xuan:
            xin_hang = self._zuo_hang(ming, self._jiekou.ym_jiao_du(ming))
            if not xin_hang:
                continue
            if ming.strip().lower() in yi:
                for i, (x, _z) in enumerate(self._ku_men):
                    if x.strip().lower() == ming.strip().lower():
                        hang[i] = xin_hang
                        break
            else:
                hang.append(xin_hang)
                yi.add(ming.strip().lower())
            cheng.append(ming)
        if cheng:
            self._ku_cun_hang(
                hang, cheng, f"存进库「{self._ku}」 {len(cheng)} 条"
            )
        else:
            self._shuo("一条也没存进去（同名的都跳过了？）")

    # ---------------------------------------------------------- 上下移 / 排序
    @staticmethod
    def _pai_hou(ming_men, xuan, dong):
        """照 AEG 的 MoveStyles：把选中的那几条挪一挪，返回新的顺序"""
        men = list(ming_men)
        xuan = [x for x in (xuan or []) if x in men]
        if not xuan:
            return men
        wei = sorted(men.index(x) for x in xuan)
        if dong == "pai":
            return sorted(men)
        if len(wei) == 1:
            i = wei[0]
            if dong == "shang" and i > 0:
                men[i - 1], men[i] = men[i], men[i - 1]
            elif dong == "xia" and i < len(men) - 1:
                men[i], men[i + 1] = men[i + 1], men[i]
            elif dong == "ding":
                men.insert(0, men.pop(i))
            elif dong == "di":
                men.append(men.pop(i))
            return men
        kuai = [men[i] for i in wei]
        if dong == "shang" and wei[0] > 0:
            for i in wei:
                men[i - 1], men[i] = men[i], men[i - 1]
        elif dong == "xia" and wei[-1] < len(men) - 1:
            for i in reversed(wei):
                men[i], men[i + 1] = men[i + 1], men[i]
        elif dong == "ding":
            men = kuai + [x for x in men if x not in kuai]
        elif dong == "di":
            men = [x for x in men if x not in kuai] + kuai
        return men

    def _nuo_yi_nuo(self, ku_bian, dong):
        """点了上下移 / 排序：库那边就写文件，字幕那边就交回工作台去重排"""
        if ku_bian:
            xuan = self._xuan_ming(self.lib_ku)
            shun = self._pai_hou([x for x, _z in self._ku_men], xuan, dong)
            zi_men = {x: z for x, z in self._ku_men}
            hang = []
            for x in shun:
                xin = self._zuo_hang(x, zi_men.get(x) or {})
                if xin:
                    hang.append(xin)
            self._ku_cun_hang(hang, xuan)
            return
        xuan = self._xuan_ming(self.lib_jiao)
        shun = self._pai_hou(list(self._jiekou.ym_jiao_lie()), xuan, dong)
        if self._jiekou.ym_jiao_pai(shun):
            self._chong_jiao_liebiao(xuan)
            self.gaile.emit()

    # ---------------------------------------------------------- 样式编辑器
    def _ming_jian_cha(self, ku_bian, jiu_ming):
        """名字检查：空的 / 跟同一边别的样式撞了就拦下来（照 AEG 的 Apply）

        返回一个函数给样式编辑器，它返回 False 就不关窗口、让他改名字。
        jiu_ming 可以给个函数（延迟取编辑器「现在正编的那条」）—— 编辑器左侧
        能切换样式，正编的那条会变，名字检查得跟着走。
        """
        def _cha(z):
            jiu = jiu_ming() if callable(jiu_ming) else jiu_ming
            xin = str(z.get("name") or "").strip()
            if not xin:
                QtWidgets.QMessageBox.warning(
                    self, "名字不能空", "样式名不能是空的，随便起一个。"
                )
                return False
            if xin.lower() == str(jiu or "").strip().lower() and jiu:
                return True
            if ku_bian:
                yi = [x for x, _z in self._ku_men]
            else:
                yi = list(self._jiekou.ym_jiao_lie())
            if any(str(x).strip().lower() == xin.lower() for x in yi):
                QtWidgets.QMessageBox.warning(
                    self, "样式名重复",
                    f"这边已经有叫「{xin}」的样式了，换个名字。",
                )
                return False
            return True

        return _cha

    def _kai_bianji(self, ku_bian, zi, jiu_ming):
        """开样式编辑器（库那边 / 字幕那边共用同一个编辑器）"""
        jiu = self._bianji_chuang
        if jiu is not None:
            jiu.showNormal()
            jiu.raise_()
            jiu.activateWindow()
            return
        yi = (
            [x for x, _z in self._ku_men] if ku_bian
            else list(self._jiekou.ym_jiao_lie())
        )
        # 编辑器左侧那份「全部样式」：库那边就是库里的，字幕那边是当前字幕的
        zi_biao = (
            [(x, z) for x, z in self._ku_men] if ku_bian
            else [(x, self._jiekou.ym_jiao_du(x)) for x in yi]
        )
        dlg = YangshiBianjiDialog(
            zi, self, self._ziti_men, self._jizhun, self._ziti_gongchang,
            yang_men=yi,
            # 正编的那条会随左侧切换变：这俩都延迟取，别钉在开窗时的名字上
            ming_jian_cha=self._ming_jian_cha(ku_bian, lambda: dlg.yuan_ming()),
            yang_biao=zi_biao,
        )
        self._bianji_chuang = dlg
        dlg.queren.connect(
            lambda z: self._luo_ku(dlg.yuan_ming(), z) if ku_bian
            else self._luo_jiao(dlg.yuan_ming(), z)
        )
        # 编辑器底部「删除样式」：库那边删库里的，字幕那边删当前字幕的
        dlg.shanchu.connect(
            lambda m: self._shan_ku(m) if ku_bian else self._shan_jiao(m)
        )
        dlg.finished.connect(lambda _=0: setattr(self, "_bianji_chuang", None))
        dlg.show()

    def _luo_ku(self, jiu_ming, zi):
        """样式编辑器点了「确定 / 应用」，改的是样式库里的那一条"""
        xin = str(zi.get("name") or "").strip() or "Default"
        xin_hang = self._zuo_hang(xin, zi)
        if not xin_hang:
            self._shuo("这份样式写不出来，没存")
            return
        zhao = -1
        for i, (x, _z) in enumerate(self._ku_men):
            if x.strip().lower() == str(jiu_ming or "").strip().lower():
                zhao = i
                break
        hang = [self._zuo_hang(x, z) for x, z in self._ku_men]
        if zhao >= 0:
            hang[zhao] = xin_hang
            shuo = f"样式「{xin}」改好了"
        else:
            hang.append(xin_hang)
            shuo = f"样式「{xin}」加进库了"
        if self._ku_cun_hang(hang, [xin]):
            self._shuo(shuo)

    def _luo_jiao(self, jiu_ming, zi):
        """样式编辑器点了「确定 / 应用」，改的是当前字幕里的那一条"""
        xin = str(zi.get("name") or "").strip() or "Default"
        if not self._jiekou.ym_jiao_cun(jiu_ming, zi):
            self._shuo("字幕这份样式没写进去（字幕还没打开样式表？）")
            return
        self._chong_jiao_liebiao([xin])
        self.gaile.emit()
        self._shuo(f"字幕的样式「{xin}」{'改好了' if jiu_ming else '加上了'}")

    def _shan_ku(self, ming):
        """样式编辑器里点了「删除样式」：从库里删掉那一条"""
        ming = str(ming or "").strip()
        if not ming:
            return
        hang = [
            self._zuo_hang(x, z) for x, z in self._ku_men
            if x.strip().lower() != ming.lower()
        ]
        self._ku_cun_hang(hang, shuo=f"库里删掉样式「{ming}」")

    def _shan_jiao(self, ming):
        """样式编辑器里点了「删除样式」：从当前字幕的样式表里删掉那一条"""
        ming = str(ming or "").strip()
        if not ming:
            return
        if self._jiekou.ym_jiao_shan([ming]):
            self._chong_jiao_liebiao()
            self.gaile.emit()
            self._shuo(f"字幕里删掉样式「{ming}」")


class _JuZhongDelegate(QtWidgets.QStyledItemDelegate):
    """单元格文字按「字形实际占的高度」垂直居中

    Qt 默认是按字体的 ascent + descent 那个框居中，可这个框上下不对称：
    ascent 留得宽，中文在基线以下又只占一点点。照那个框算出来虽然数学上居中，
    看着却偏下（上面空得多、下面挤）。这里把底（背景 / 选中底色 / 序号列黑底）
    交给底层画，文字自己按量出来的字形框定基线，上下留白一样多。
    """

    def paint(self, hua, xuan, ci):
        xuan = QtWidgets.QStyleOptionViewItem(xuan)
        self.initStyleOption(xuan, ci)
        wen = xuan.text
        xuan.text = ""      # 底照画，但别让底层顺手把字画了
        kang = (
            xuan.widget.style()
            if xuan.widget is not None
            else QtWidgets.QApplication.style()
        )
        kang.drawControl(
            QtWidgets.QStyle.CE_ItemViewItem, xuan, hua, xuan.widget
        )
        if not wen:
            return
        kuang = kang.subElementRect(
            QtWidgets.QStyle.SE_ItemViewItemText, xuan, xuan.widget
        )
        heng = xuan.displayAlignment & (
            Qt.AlignLeft | Qt.AlignRight | Qt.AlignHCenter | Qt.AlignJustify
        )
        # 左对齐的列（样式 / 说话人 / 文本）左边留几个像素，别贴着格线；
        # 居中的列不动（时间那几列本来就窄，再挤就把字挤成省略号了）
        if kuang.width() > 12:
            if heng == 0 or heng & (Qt.AlignLeft | Qt.AlignJustify):
                kuang = kuang.adjusted(5, 0, 0, 0)
            elif heng & Qt.AlignRight:
                kuang = kuang.adjusted(0, 0, -5, 0)
        liang = QtGui.QFontMetricsF(xuan.font)
        xia = liang.tightBoundingRect("国")    # 字形真正占的那块（不是整行框）
        if xia.isEmpty():
            xia = liang.boundingRect("国")
        # 上下居中按**整个格子**算，不能按 kuang 算 —— subElementRect 给回来的是
        # 文字自己那块大小（跟字一样高），它的中心不在格子中间，照它算就偏上。
        # 也不要用 QRect.center()：高度是偶数时它取 floor，会白白少半个像素
        ji = (
            xuan.rect.top() + xuan.rect.height() / 2.0
            - (xia.top() + xia.bottom()) / 2.0
        )   # 基线
        if xuan.textElideMode != Qt.ElideNone and kuang.width() > 0:
            wen = liang.elidedText(wen, xuan.textElideMode, kuang.width())
        se = QtGui.QColor(ZIMU_LIEBIAO_ZI)
        qian = ci.data(Qt.ForegroundRole)
        if isinstance(qian, QtGui.QBrush):
            se = qian.color()
        elif xuan.state & QtWidgets.QStyle.State_Selected:
            se = QtGui.QColor("#ffffff")
        hua.save()
        hua.setFont(xuan.font)
        hua.setPen(QtGui.QPen(se))
        hua.drawText(
            QtCore.QRectF(
                kuang.left(),
                ji - liang.ascent(),
                kuang.width(),
                liang.height() + 4,
            ),
            int(heng) | int(Qt.TextSingleLine) | int(Qt.AlignTop),
            wen,
        )
        hua.restore()


class _ZimuLiebiaoBiao(QtWidgets.QTableWidget):
    """字幕列表那张表：Ctrl+滚轮 改字号

    字号滚完在表的右上角闪一下（跟编辑框那个浮标一个意思，免得瞎调），
    存在 gongzuotai.ini 里，下次开软件还是这个大小。
    字号一改，行高、表头高、各列宽一起按比例跟着变（照 AEG：表格整个跟着字走）。
    列宽只看字号、不看窗口多宽（AEG 的 SetColumnWidths 也是字号一变才重算），
    文本列写死一个很宽的值 —— 字幕长了直接出屏，表格不跟着撑大，也没横向滚动。
    """

    xiayitiao = pyqtSignal()    # 焦点在这张表上按回车：换到下一条字幕
    yao_yidong = pyqtSignal(int)    # Alt+↑ / Alt+↓：选中的行整批挪一格（-1 上 / 1 下）

    HANG_GAO_JICHU = 24         # 基准行高（字号没超过它的时候就这么高）
    TOU_GAO_JICHU = 26          # 基准表头高
    SHIJIAN_LIE = (1, 2)        # 开始时间 / 结束时间这两列（宽度按文字实算）
    WENBEN_KUAN = 5000          # 文本列的宽（照 AEG 源码里文本列 Width() 的 5000）

    def __init__(self, hang=0, lie=0, parent=None):
        super().__init__(hang, lie, parent)
        self.setItemDelegate(_JuZhongDelegate(self))
        self._zihao = du_liebiao_zihao()
        self._lie_kuan_jichu = ()       # 基准列宽（按 ZIMU_LIEBIAO_ZIHAO_MOREN 号字定的），外面给
        self._wenben_lie = 0            # 文本列在第几列（外面给；它吃剩余宽度）
        self._pai_zhu = False           # 正在铺列宽（防 resize 来回触发）
        self._yingyong()
        self._zihao_ti = QtWidgets.QLabel(self)
        self._zihao_ti.setStyleSheet(_ys_zihao_ti())
        self._zihao_ti.hide()
        self._zihao_ti_ji = QtCore.QTimer(self)
        self._zihao_ti_ji.setSingleShot(True)
        self._zihao_ti_ji.timeout.connect(self._zihao_ti.hide)

    def zihao(self):
        return self._zihao

    def shezhi_liekuan_jizhun(self, lie_kuan, wenben_lie=None):
        """把"默认字号下各列多宽"交给表管，之后字号一变列宽自己按比例缩

        wenben_lie 是文本列在第几列（不给就当成最后一列）—— 文本列吃剩余的
        宽度，得知道是哪一列。
        """
        self._lie_kuan_jichu = tuple(lie_kuan or ())
        if wenben_lie is not None:
            self._wenben_lie = int(wenben_lie)
        elif self._lie_kuan_jichu:
            self._wenben_lie = len(self._lie_kuan_jichu) - 1
        self._yingyong()

    def _yingyong(self):
        """把样式、字体、行高、列宽按当前字号摆上（字号一改就得重摆一次）

        字体除了写进样式表，这里再用代码设一遍：样式表里那个 font-family
        在表头那一块不总是认，代码设上去表头和表体才是一个脸。
        列宽交给 _pai_liekuan：它保证所有列加起来不超出视口宽（不出现横向滚动）。
        """
        self.setStyleSheet(_ys_zimu_biao(self._zihao))
        ziti = _liebiao_ziti_ming()
        zi = QtGui.QFont(self.font())
        if ziti:
            zi.setFamily(ziti)
        zi.setPixelSize(int(self._zihao))
        zi.setBold(True)         # 编辑框也是粗的，列表跟它一个脸
        self.setFont(zi)
        tou = self.horizontalHeader()
        if tou is not None:
            tou.setFont(zi)
        self.verticalHeader().setDefaultSectionSize(
            max(self.HANG_GAO_JICHU, self._zihao + 12)
        )
        bi = self._zihao / float(max(1, ZIMU_LIEBIAO_ZIHAO_MOREN))
        self._pai_liekuan()
        if tou is not None:
            tou.setFixedHeight(
                max(self.TOU_GAO_JICHU, int(round(self.TOU_GAO_JICHU * bi)))
            )

    def _pai_liekuan(self):
        """列宽只跟字号走，不看窗口多大（照 AEG 的 SetColumnWidths：字号/字体一变
        重算一次，窗口拉伸不重算）

        各列宽 = 基准宽 × 字号比；时间那两列按文字实宽兜底。文本列宽度写死
        WENBEN_KUAN（AEG 源码里文本列 Width() 直接 return 5000）—— 字幕长了就是
        出屏幕，表格不跟着撑大，也没有横向滚动条。
        """
        if not self._lie_kuan_jichu or self._pai_zhu:
            return
        lie_shu = self.columnCount()
        if lie_shu <= 0:
            return
        self._pai_zhu = True
        try:
            # 基准宽只给了前几列（文本列没给），少的用最后一个补
            jichu = list(self._lie_kuan_jichu)
            if len(jichu) < lie_shu:
                jichu += [jichu[-1]] * (lie_shu - len(jichu))
            wen = max(0, min(self._wenben_lie, lie_shu - 1))
            fm = QtGui.QFontMetrics(self.font())
            bi = self._zihao / float(max(1, ZIMU_LIEBIAO_ZIHAO_MOREN))
            # 时间那两列按字的实际宽度算：光按比例缩不够，字号一大会被省略号截成 0:02:18…
            shi_kuan = fm.horizontalAdvance("0:00:00.000") + 20
            for lie in range(lie_shu):
                if lie == wen:
                    kuan = self.WENBEN_KUAN
                else:
                    kuan = int(round(jichu[lie] * bi))
                    if lie in self.SHIJIAN_LIE:
                        kuan = max(kuan, shi_kuan)
                self.setColumnWidth(lie, max(10, kuan))
        finally:
            self._pai_zhu = False

    def scrollContentsBy(self, dx, dy):
        """横向一律不滚（AEG 的字幕列表也没有横向滚动），只让它竖着滚"""
        super().scrollContentsBy(0, dy)

    def keyPressEvent(self, event):
        """回车 = 换到下一条字幕（AEG 的列表里也是这个手感）

        Alt + ↑ / Alt + ↓ = 把选中的行整批往上 / 往下挪一格（照 AEG 的
        Move line up / Move line down，挪的是行在文件里的先后，时间不改）。
        """
        if event.modifiers() & Qt.AltModifier and event.key() in (
            Qt.Key_Up, Qt.Key_Down
        ):
            self.yao_yidong.emit(-1 if event.key() == Qt.Key_Up else 1)
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.xiayitiao.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def shezhi_zihao(self, zihao, ji=True):
        """改字号（超范围夹到上下限）；返回改完之后的字号"""
        zihao = max(
            ZIMU_LIEBIAO_ZIHAO_ZUI_XIAO,
            min(ZIMU_LIEBIAO_ZIHAO_ZUIDA, int(zihao)),
        )
        if zihao != self._zihao:
            self._zihao = zihao
            self._yingyong()
            if ji:
                xie_liebiao_zihao(zihao)     # 记住，下次开软件还是这个大小
        return self._zihao

    def _tan_zihao_ti(self):
        """滚完字号在表右上角闪一下：「字号 20」「字号 100（最大）」"""
        shuo = f"字号 {self._zihao}"
        if self._zihao >= ZIMU_LIEBIAO_ZIHAO_ZUIDA:
            shuo += "（最大）"
        elif self._zihao <= ZIMU_LIEBIAO_ZIHAO_ZUI_XIAO:
            shuo += "（最小）"
        self._zihao_ti.setText(shuo)
        self._zihao_ti.adjustSize()
        self._zihao_ti.move(
            max(4, self.width() - self._zihao_ti.width() - 18), 8
        )
        self._zihao_ti.show()
        self._zihao_ti.raise_()
        self._zihao_ti_ji.start(1200)

    def wheelEvent(self, event):
        """带 Ctrl 的滚轮改字号；不带 Ctrl 的还是正常上下滚"""
        if not (event.modifiers() & Qt.ControlModifier):
            super().wheelEvent(event)
            return
        gun = event.angleDelta().y()
        if gun == 0:
            super().wheelEvent(event)
            return
        self.shezhi_zihao(self._zihao + (1 if gun > 0 else -1))
        self._tan_zihao_ti()
        event.accept()


class _YincangXuanxiangDialog(QtWidgets.QDialog):
    """字幕列表的「隐藏项目」：勾上哪一列，列表里就不显示那一列

    非模态小窗（show 不是 exec）：开着照样能点列表、拖时间轴、改字幕。
    勾一下立刻生效，不用再点确定 —— 边看表边挑最直观。
    """

    hide_gai = pyqtSignal(object)       # 勾了哪几列（列号集合）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("隐藏项目")
        # 还是工作台底下的小窗（不在任务栏单独占一格），只是多给一个最小化按钮
        self.setWindowFlags(
            Qt.Dialog
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowCloseButtonHint
            | Qt.WindowMinimizeButtonHint
        )
        self.setModal(False)        # 非模态：开着照样能点列表、拖时间轴
        self.setMinimumWidth(190)
        bu = QtWidgets.QVBoxLayout(self)
        bu.setContentsMargins(16, 14, 16, 14)
        bu.setSpacing(7)

        shuo = QtWidgets.QLabel("勾上 = 列表里不显示这一列")
        shuo.setObjectName("YsgHint")
        shuo.setWordWrap(True)
        bu.addWidget(shuo)
        bu.addSpacing(2)

        self._gou = {}
        for lie, ming in ZimuBianjiMianban.LIE_KE_YINCANG:
            gou = QtWidgets.QCheckBox(ming)
            gou.stateChanged.connect(self._fa)
            bu.addWidget(gou)
            self._gou[int(lie)] = gou

        bu.addSpacing(4)
        quan = QtWidgets.QPushButton("全部显示")
        quan.clicked.connect(self._quan_bu)
        bu.addWidget(quan)
        guan = QtWidgets.QPushButton("关闭")
        guan.clicked.connect(self.close)
        bu.addWidget(guan)

    def shezhi_zhuangtai(self, lie_set):
        """按外面记着的状态摆好勾选（不往回发信号，免得自己触发自己）"""
        lie_set = set(int(x) for x in (lie_set or ()))
        for lie, gou in self._gou.items():
            gou.blockSignals(True)
            gou.setChecked(lie in lie_set)
            gou.blockSignals(False)

    def _fa(self, *_a):
        self.hide_gai.emit(
            {lie for lie, gou in self._gou.items() if gou.isChecked()}
        )

    def _quan_bu(self):
        for gou in self._gou.values():
            gou.setChecked(False)


class ZimuBianjiMianban(QtWidgets.QSplitter):
    """字幕编辑：上面字幕列表（一张 ASS 字段表），下面编辑区

    列表选中 = 选中时间轴上对应的字幕块；在编辑区改字 = 直接改那一条。
    回车 = 换到下一条字幕（列表往下走一行，时间轴块和播放头一起跟过去）；
    Shift + 回车 = 在这条字幕里换行（一条能有好几行）。
    上下两块中间能拖着改占比（跟「硬字幕提取」那一页一个手感）。

    列表照着 ASS 的字段来：序号 / 开始时间 / 结束时间 / 字/秒 / 样式 / 说话人 /
    文本。样式、说话人是打开字幕文件时从那行的 Style / Name 带过来的；没有原
    文件（OCR 新提取的）就是 Default 和空。
    """

    xuan_zhong = pyqtSignal(int)            # 列表里选了第几条（-1 = 取消）
    xuan_zhong_duo = pyqtSignal(list)       # 列表里多选 / 全选：选中的这一批行号
    tiaozheng = pyqtSignal(int)             # 请求跳到某个 ms（这个面板里等价于"某条的开头"）
    zimu_qi_tiao = pyqtSignal(int)          # 选了某条 -> 请求跳到这条的开头（块头，认帧按 AEG 的 START）
    wenben_gaile = pyqtSignal(int, str)     # 正在打字：第几条的文字改成了什么
    bianji_wancheng = pyqtSignal(int, str)  # 离开编辑框：这一条改完了
    gongju_gaile = pyqtSignal(str, object)  # 工具栏改了哪一样（见 _ZimuGongjulan）
    shishi_yanse = pyqtSignal(object)       # 调色板里拖着的临时颜色（还没点确定）
    yao_yidong = pyqtSignal(int)            # 列表里 Alt+↑ / Alt+↓：选中的行整批挪一格
    suoding_gaile = pyqtSignal(bool)        # 「锁定代码」开关变了（时间轴那边跟着换显示）
    ziti_yulan = pyqtSignal(int, str, str)  # 字体面板扫过某支字体：第几条 + 字体名 + 换了名字的整行文本
    ziti_yulan_qing = pyqtSignal()          # 预览撤掉（鼠标挪开 / 面板关掉）

    LIE = ("#", "开始时间", "结束时间", "字/秒", "样式", "说话人", "文本")
    LIE_ZHEN = ("#", "开始帧", "结束帧", "字/秒", "样式", "说话人", "文本")
    LIE_KUAN = (40, 78, 78, 44, 68, 74)     # 前几列的宽度（文本列吃掉剩下的）
    # 表头左对齐的列：样式 / 说话人 / 文本。文本列宽是 5000，居中的话
    # "文本"两个字会飘到列中间（视口外），表头就成了空白 —— 跟 AEG 一样左对齐
    LIE_TOU_ZUO = (4, 5, 6)
    # 「隐藏项目」能勾的列：(列号, 写给人看的名字)。#列不给隐藏
    LIE_KE_YINCANG = (
        (1, "开始时间"),
        (2, "结束时间"),
        (3, "字/秒"),
        (4, "样式"),
        (5, "说话人"),
        (6, "文本"),
    )
    LIE_WENBEN = 6                          # 文本列是第几列
    HANG_GAO = 24                           # 一行多高

    def __init__(self, parent=None):
        super().__init__(Qt.Vertical, parent)
        self.setHandleWidth(9)
        # 允许拖到 0：字幕列表 / 字幕编辑区都能被直接挤没（校对轴的时候用不上）
        self.setChildrenCollapsible(True)
        self._zimu = []
        self._fujia = []        # 每条的字段表（样式 / 说话人 / 层 / 边距 / 特效 / 注释）
        self._xu = -1           # 手动选中（正在编辑）的是第几条
        self._bofang_hang = -1  # 播放头正停在第几条（列表里涂蓝底的那行）
        self._tian = False      # 正往框里塞文字，这时候的 textChanged 不算用户改
        self._fps = 0.0         # 视频帧率：按帧看时间用（外面 shezhi_fps 给）
        self._zhen = False      # 时间那两列显示帧号还是时间
        self.zidong_tiao = True  # 列表里点一条 -> 画面跟不跟着跳（外面那个开关定）

        # 上块：字幕列表
        shang = QtWidgets.QFrame()
        shang.setObjectName("YsgPanel")
        # 「字幕列表」这一整块（标题 + 那张表）留着给外面搬：做字幕时整块挪到
        # 窗口下方，打轴时留在右栏。搬的时候连标题、条数、表一起走。
        self.lie_biao_kuang = shang
        self._shang_bu = QtWidgets.QVBoxLayout(shang)
        shang_bu = self._shang_bu
        shang_bu.setContentsMargins(12, 10, 12, 10)
        shang_bu.setSpacing(6)

        # 「字幕列表」标题 + 条数那行。铺到窗口下方时要整行收掉（照 AEG 顶格
        # 显示），所以裹成一个控件 —— 收的时候连它占的间距一起没收
        self.lie_biao_tou = QtWidgets.QWidget()
        ding = QtWidgets.QHBoxLayout(self.lie_biao_tou)
        ding.setContentsMargins(0, 0, 0, 0)
        ding.setSpacing(6)
        ding.addWidget(_biaoti_wenben("字幕列表"))
        ding.addStretch(1)
        self.shu_wenben = QtWidgets.QLabel("0 条")
        self.shu_wenben.setObjectName("YsgHint")
        ding.addWidget(self.shu_wenben)
        shang_bu.addWidget(self.lie_biao_tou)

        shang_bu.addWidget(self._jian_biao(), 1)

        # 下块：编辑区
        xia = QtWidgets.QFrame()
        xia.setObjectName("YsgPanel")
        # 「字幕编辑区」这一整块也留着给外面搬（四层布局时单独占一层）
        self.bianji_kuang = xia
        xia_bu = QtWidgets.QVBoxLayout(xia)
        xia_bu.setContentsMargins(12, 10, 12, 10)
        xia_bu.setSpacing(6)

        self.shi_wenben = QtWidgets.QLabel("（没有选中字幕）")
        self.shi_wenben.setObjectName("YsgHint")
        # 「输入补全」开关摆这一行右边：打了字会照字幕文件里已有的句子补
        self.gou_buchong = QtWidgets.QCheckBox("输入补全")
        self.gou_buchong.setStyleSheet(_ys_xuanxiang())
        self.gou_buchong.setToolTip(
            "打字时按当前这份字幕里已有的句子补全（像代码补全那样）\n"
            "候选只来自本片字幕：停下来 0.1 秒就在光标下面列几条\n"
            "↑↓ 挑、空格 / 回车上屏、Esc 关掉，也可以直接点\n"
            "取消勾选就彻底不弹（状态记在 gongzuotai.ini）"
        )
        self.gou_buchong.setChecked(du_bianji_buchong())
        tou_hang = QtWidgets.QHBoxLayout()
        tou_hang.setSpacing(6)
        tou_hang.addWidget(self.shi_wenben, 1)
        tou_hang.addWidget(self.gou_buchong)
        xia_bu.addLayout(tou_hang)

        # 编辑区上方那排字段（照 AEG 的主工具栏）：改哪一样就往外发哪一样
        self.gongjulan = _ZimuGongjulan()
        self.gongjulan.gongju_gaile.connect(self.gongju_gaile.emit)
        self.gongjulan.shishi_yanse.connect(self.shishi_yanse.emit)
        xia_bu.addWidget(self.gongjulan)

        self.kuang = _ZimuWenbenKuang()
        self.kuang.setStyleSheet(_ys_bianji_kuang(self.kuang.zihao()))
        self.kuang.setMinimumHeight(80)
        self.kuang.setEnabled(False)
        self.kuang.textChanged.connect(self._wenben_bian)
        self.kuang.likai.connect(self._bianji_wancheng)
        self.kuang.xiayitiao.connect(self._xia_yi_tiao)
        # 「锁定代码」开关一变：列表里的文本列当场重写一遍，再往外说一声
        self.kuang.suoding_gaile.connect(self._suoding_bian)
        # 字体面板扫字体：画面那边拿它做临时预览（带上「现在编辑第几条」）
        self.kuang.ziti_yulan.connect(self._ziti_yulan_fa)
        self.kuang.ziti_yulan_qing.connect(self.ziti_yulan_qing.emit)
        # 上排那些按钮得能看到编辑框里选中了哪一段（选了就只改那一段）
        self.gongjulan.shezhi_wenben_kuang(self.kuang)
        xia_bu.addWidget(self.kuang, 1)

        # 输入补全：开关先摆好，候选等整表塞进来时再灌（见 shezhi_zimu）
        self.kuang.shezhi_buchong_kai(self.gou_buchong.isChecked())
        self.gou_buchong.toggled.connect(self._buchong_bian_le)

        self.addWidget(shang)
        self.addWidget(xia)
        self.setSizes([320, 240])

    def _bc_chi_jian(self):
        """重建补全候选（正在编辑的那一条不算，免得拿自己补自己）"""
        try:
            self.kuang.shezhi_buchong_ci(
                self._buchong_ci_men(self._xu if self._xu >= 0 else None)
            )
        except Exception:      # noqa
            pass

    def shezhi_liebiao_dingge(self, dingge):
        """字幕列表铺到窗口下方时把「标题 + 条数」那行收掉（照 AEG 顶格显示）

        AEG 的列表铺在下面时就直接顶到边上，头上不留标题；收掉之后上边距
        也一并归零，不然还空着一条。
        """
        self.lie_biao_tou.setVisible(not dingge)
        self._shang_bu.setContentsMargins(12, 0 if dingge else 10, 12, 10)

    def _jian_biao(self):
        """字幕列表本体：ASS 那套字段摆成一张带网格的表"""
        biao = _ZimuLiebiaoBiao(0, len(self.LIE))
        self.biao = biao
        self._she_tou()
        biao.verticalHeader().setVisible(False)
        biao.setShowGrid(True)
        biao.setWordWrap(False)
        biao.setAlternatingRowColors(False)
        biao.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        # 能多选：Ctrl+A 全选、Shift + 鼠标点击连选一片、Ctrl + 鼠标点击点一条
        biao.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        biao.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        biao.setHorizontalScrollMode(
            QtWidgets.QAbstractItemView.ScrollPerPixel
        )
        biao.setVerticalScrollMode(
            # 竖着按"行"滚，不按像素滚：按像素滚会停在半行上，
            # 顶上一行只露出半截字，看着很怪
            QtWidgets.QAbstractItemView.ScrollPerItem
        )
        # 样式、行高、列宽、表头高都归 _ZimuLiebiaoBiao 管（跟着 Ctrl+滚轮 调的字号走）
        tou = biao.horizontalHeader()
        tou.setHighlightSections(False)
        tou.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)  # 列宽能拖着改
        tou.setStretchLastSection(False)    # 文本列宽自己算，不交给 Qt 拉
        # 横向滚动条永远不出来：列宽由 _pai_liekuan 铺满视口，字幕再长也只
        # 在文本列里被裁（照 AEG：字幕出屏幕就是出屏幕，表格不会跟着撑大）
        biao.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        biao.shezhi_liekuan_jizhun(self.LIE_KUAN, self.LIE_WENBEN)
        biao.itemSelectionChanged.connect(self._xuan_zhong_bian)
        # 双击某一行：不管「画面跟随」开没开，画面都跳到这一条的开头（照 AEG）
        biao.cellDoubleClicked.connect(self._shuangji_hang)
        biao.xiayitiao.connect(self._xia_yi_tiao)   # 列表里按回车 = 换下一条
        # Alt+↑ / Alt+↓ = 整批挪行，具体怎么挪是外面的事（照 AEG 的 Move line up/down）
        biao.yao_yidong.connect(self.yao_yidong)
        # 「隐藏项目」按上次记着的勾选把列藏起来（头一回 = 一列都不藏）
        # 右键菜单不在这儿挂：统一由工作台那张菜单出（见 _tan_liebiao_caidan），
        # 这儿再挂一份会把原有菜单顶掉
        self._yincang = du_liebiao_yincang()
        for lie, _ming in self.LIE_KE_YINCANG:
            biao.setColumnHidden(int(lie), int(lie) in self._yincang)
        return biao

    def _kai_yincang_kuang(self):
        """开「隐藏项目」小窗：勾选框，非模态，开着照样能改字幕"""
        kuang = getattr(self, "_yincang_kuang", None)
        if kuang is None:
            kuang = _YincangXuanxiangDialog(self)
            kuang.hide_gai.connect(self._she_yincang)
            self._yincang_kuang = kuang
        kuang.shezhi_zhuangtai(self._yincang)
        # 第一次开放在工作台窗口正中
        if not kuang.isVisible() and kuang.pos().isNull():
            ding = self.window()
            if ding is not None:
                kuang.adjustSize()
                kuang.move(
                    ding.x() + (ding.width() - kuang.width()) // 2,
                    ding.y() + (ding.height() - kuang.height()) // 2,
                )
        kuang.show()
        kuang.raise_()
        kuang.activateWindow()

    def _she_yincang(self, lie_set):
        """勾选变了：哪几列藏起来，顺手记进 ini，下次打开照旧"""
        self._yincang = set(int(x) for x in (lie_set or ()))
        for lie, _ming in self.LIE_KE_YINCANG:
            self.biao.setColumnHidden(int(lie), int(lie) in self._yincang)
        xie_liebiao_yincang(self._yincang)

    def _tou_wenben(self):
        """表头文字：看帧的时候那两列写成「开始帧 / 结束帧」"""
        return self.LIE_ZHEN if self._zhen else self.LIE

    def _she_tou(self):
        """铺表头（文字 + 对齐）

        对齐照 AEG：样式 / 说话人这两列的数据是左对齐的，表头也跟着左对齐，
        居中会跟下面的字对不上、很跳。其余列仍是居中。
        """
        self.biao.setHorizontalHeaderLabels(list(self._tou_wenben()))
        for lie in self.LIE_TOU_ZUO:
            xiang = self.biao.horizontalHeaderItem(lie)
            if xiang is not None:
                xiang.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)

    def shezhi_fps(self, fps):
        """视频帧率给过来（按帧看时间要用）"""
        try:
            fps = float(fps or 0.0)
        except (TypeError, ValueError):
            fps = 0.0
        self._fps = max(0.0, fps)
        self.gongjulan.shezhi_fps(self._fps)
        if self._zhen:      # 帧率变了，帧号得重算
            self._chong_xie_shijian()

    def shezhi_xianshi_moshi(self, zhen):
        """看时间 / 看帧：表头和时间那两列一起换（"zhen"/"shijian" 字符串也认）"""
        if isinstance(zhen, str):
            zhen = str(zhen).strip().lower() == "zhen"
        zhen = bool(zhen)
        if zhen == self._zhen:
            return
        self._zhen = zhen
        self._she_tou()
        self.gongjulan.shezhi_moshi(zhen)
        self._chong_xie_shijian()

    def _chong_xie_shijian(self):
        """按当前模式把每一行的时间列重写一遍"""
        for i, (qi, zhi, wenben) in enumerate(self._zimu):
            self._xie_hang(i, qi, zhi, wenben)

    def _suoding_bian(self, kai):
        """「锁定代码」开关变了一下：列表文本列当场重写，再往外说一声

        （顺手走 _xie_hang 那一套，时间列跟着重写一遍，不碍事。）
        """
        self._chong_xie_shijian()
        self.suoding_gaile.emit(bool(kai))

    # ---- 外部接口 ----
    def shezhi_zimu(self, zimu, xuan=None, fujia=None):
        """整份字幕换掉（打开字幕 / 删除 / 合并 / 时间改完）

        fujia = 每条的字段表（样式 / 说话人 / 层 / 边距 / 特效 / 注释），跟 zimu
        一一对应；不给就全用默认。老写法（样式, 说话人）两元的也认。
        """
        self._zimu = [tuple(x) for x in (zimu or [])]
        self._fujia = []
        for i in range(len(self._zimu)):
            fu = {}
            if fujia is not None and i < len(fujia) and fujia[i]:
                jiu = fujia[i]
                if isinstance(jiu, dict):
                    fu = dict(jiu)
                else:
                    fu = {"yang": jiu[0], "shuo": jiu[1] if len(jiu) > 1 else ""}
            fu["yang"] = str(fu.get("yang") or "Default")
            fu["shuo"] = str(fu.get("shuo") or "")
            self._fujia.append(fu)
        self.biao.blockSignals(True)
        # 建表期间把视图刷新也关掉：1300 行 × 7 列近一万个 item，每 setItem
        # 都让视图重算一遍布局/重绘，整表建完要等好几秒（界面直接无响应）。
        # 关掉之后只在最后开闸时统一刷一次。
        self.biao.setUpdatesEnabled(False)
        self.biao.clearContents()
        self.biao.setRowCount(len(self._zimu))
        for i, (qi, zhi, wenben) in enumerate(self._zimu):
            # she_di=False：新格子本来就没底色，普通行的空刷子不设（省 1300×6
            # 次 setBackground）；注释行的橘底在下面单独补，不丢
            self._xie_hang(i, qi, zhi, wenben, she_di=False)
        # 注释行的橘底单独补一遍：只有注释行设，普通行仍是空刷子（不设）
        for i, fu in enumerate(self._fujia):
            if fu.get("zhushi") and i != self._bofang_hang:
                di = self._hang_dise(i)
                for lie in range(1, self.biao.columnCount()):
                    xiang = self.biao.item(i, lie)
                    if xiang is not None:
                        xiang.setBackground(di)
        self.biao.setUpdatesEnabled(True)
        self.biao.blockSignals(False)
        self.shu_wenben.setText(f"{len(self._zimu)} 条")
        self._xu = -1
        self._bofang_hang = -1      # 整表重建了，蓝底由下一次刷播放头重涂
        self.shezhi_xuan_zhong(-1 if xuan is None else int(xuan))
        # 候选池由 shezhi_xuan_zhong 那边重建（会排掉正在编辑的那一条）

    def _buchong_ci_men(self, paichu=None):
        """整份字幕里能拿来补全的片段：每行正文 + 按标点切开的短句

        paichu = 正在编辑的那一条（不算它，免得"拿自己补自己"补出重复的字）
        """
        men = []
        for i, (_qi, _zhi, wen) in enumerate(self._zimu):
            if paichu is not None and i == int(paichu):
                continue
            chun = _chun_wen(wen)
            chun = chun.replace("\\N", " ").replace("\\n", " ")
            chun = " ".join(chun.split())
            if len(chun) < 2:
                continue
            men.append(chun)
            for duan in re.split(r"[，。！？、,.!?;；:：…—～\s]+", chun):
                duan = duan.strip("「」『』（）()【】[]<>《》\"'“”‘’ ")
                if len(duan) >= 2:
                    men.append(duan)
        # 去重（同一个名字开头的句子往往重复很多，不去重的话 8 条名额全被
        # 一模一样的候选占满，真正想找的那条排不进来）
        chu = []
        yong = set()
        for w in men:
            if w in yong:
                continue
            yong.add(w)
            chu.append(w)
        return chu

    def _buchong_bian_le(self, kai):
        """「输入补全」勾了 / 取消了"""
        self.kuang.shezhi_buchong_kai(bool(kai))
        xie_bianji_buchong(bool(kai))

    def shezhi_bofang_ms(self, ms, gensui=True):
        """播放头到哪一条了：把那一行涂成"正播到"的底色（蓝），跟着滚动

        gensui=False 就只涂色、不滚动列表。暂停着的时候必须这样 —— 整表重
        建（打注释、改字段）会把"上一行是哪一行"忘掉，紧接着那次刷新就拿着
        还没动的播放头位置去滚列表，列表"啪"地跳回最顶上；等真正的定位回来
        又滚下去，看着就是列表来回闪。播放中才跟着滚。

        跟手动选中的那一行各管各的 —— 正播行用格子自己的背景色（蓝），
        选中行用样式表里的选中色（绿），样式表的优先级更高，所以两行撞在
        一起时显示的是绿色（编辑优先），播放走开了又回到本来的配色。
        """
        try:
            ms = int(ms)
        except (TypeError, ValueError):
            return
        xu = -1
        for i, (qi, zhi, _wenben) in enumerate(self._zimu):
            if int(qi) <= ms <= int(zhi):
                xu = i
                break
        if xu == self._bofang_hang:
            return
        jiu = self._bofang_hang
        self._bofang_hang = xu
        zhu = QtGui.QBrush(QtGui.QColor(ZIMU_LIEBIAO_BOFANG))  # 正播行：蓝底 + 白字
        bai = QtGui.QBrush(QtGui.QColor("#ffffff"))
        yuan = QtGui.QBrush()                               # 空刷子 = 还原默认
        for hang in (jiu, xu):
            if hang < 0:
                continue
            for lie in range(self.biao.columnCount()):
                xiang = self.biao.item(hang, lie)
                if xiang is None:
                    continue
                if hang == xu:
                    xiang.setBackground(zhu)
                    xiang.setForeground(bai)
                elif lie == 0:
                    # 序号列有自己那套黑底白字（照 AEG），别还原成默认配色
                    xiang.setBackground(
                        QtGui.QBrush(QtGui.QColor(ZIMU_LIEBIAO_XU_DISE))
                    )
                    xiang.setForeground(
                        QtGui.QBrush(QtGui.QColor(ZIMU_LIEBIAO_XU_ZI))
                    )
                else:
                    xiang.setBackground(self._hang_dise(hang))
                    xiang.setForeground(yuan)
        if xu >= 0 and gensui:
            xiang = self.biao.item(xu, 0)
            if xiang is not None:
                self.biao.scrollToItem(
                    xiang, QtWidgets.QAbstractItemView.EnsureVisible
                )

    def shezhi_yangshi_ming(self, ming_liebiao):
        """样式下拉的候选（外面从 ASS 的样式表里读出来给）"""
        self.gongjulan.shezhi_yangshi_ming(ming_liebiao)

    def shezhi_shuo_ming(self, ming_liebiao):
        """说话人下拉的候选"""
        self.gongjulan.shezhi_shuo_ming(ming_liebiao)

    def shezhi_gongju(self, fu, gs=None, wenben=None):
        """把当前这条的字段和"实际生效的样式"填进上面那排"""
        self.gongjulan.shezhi_gongju(fu, gs, wenben)

    def hang_fu(self, xu):
        """第 xu 条的字段表（外面要往 ASS 里写的时候用）"""
        xu = int(xu)
        if not (0 <= xu < len(self._fujia)):
            return {}
        return dict(self._fujia[xu])

    def shezhi_fujia_zhi(self, fu_men):
        """整份字段换成外面算好的这份，只刷「样式 / 说话人」两列

        以前列表自己留着开工时那份 _fujia，字段在外面被改过（⑨分说话人、删样式、
        分轨道…）它不知道，结果列表一直显示旧名字，编辑区上面那排却是新的。
        这里只改那两格，不重建表、不丢选中、不动播放行那个蓝底。
        """
        if not fu_men:
            return
        if len(fu_men) != len(self._zimu):
            return
        self._fujia = [dict(x or {}) for x in fu_men]
        for i, fu in enumerate(self._fujia):
            yang = str(fu.get("yang") or "Default")
            shuo = str(fu.get("shuo") or "")
            for lie, t in ((4, yang), (5, shuo)):
                xiang = self.biao.item(i, lie)
                if xiang is not None and xiang.text() != t:
                    xiang.setText(t)

    def gai_hang_fu(self, xu, fu):
        """外面改了这一条的字段：本地这份和列表里那两列跟上"""
        xu = int(xu)
        if not (0 <= xu < len(self._fujia)) or not fu:
            return
        self._fujia[xu].update(dict(fu))
        qi, zhi, wenben = self._zimu[xu]
        self._xie_hang(xu, qi, zhi, wenben)

    def shezhi_xuan_zhong(self, xu, chongjian=True):
        """选中第几条：列表跟着选，编辑区换成它的文字

        chongjian=False：不重建补全候选。播放中播放头选中每跨一条字幕都会
        走到这儿，而重建一次候选要把整份字幕逐行去标签、拆句、去重（几百行
        时一次几十毫秒）—— 播放时用户不会去点候选，跳过它，暂停 / 手动点
        选的时候照旧重建（那时 chongjian 是默认的 True）。
        """
        xu = int(xu)
        if xu < 0 or xu >= len(self._zimu):
            xu = -1
        self._xu = xu
        if self.biao.currentRow() != xu:
            self.biao.blockSignals(True)
            if xu < 0:
                self.biao.setCurrentCell(-1, -1)
                self.biao.clearSelection()
            else:
                self.biao.setCurrentCell(xu, 0)
            self.biao.blockSignals(False)
            if xu >= 0:
                xiang = self.biao.item(xu, 0)
                if xiang is not None:
                    self.biao.scrollToItem(
                        xiang, QtWidgets.QAbstractItemView.EnsureVisible
                    )
        self._tian_dangqian(xu)
        # 换到这一条：候选池当场重建一遍（把刚才在上一条里敲进去的句子收进来，
        # 同时把这一条自己排除掉）。只有换条时才重建，打字过程中不重建 ——
        # 打到一半候选池跟着变，弹出来的东西会跳。
        # 一条都没选上（载入整份字幕 / 清空选择）时不建：没有当前条，补全根本
        # 弹不出来，而 1300 多条时建一次要把整份字幕逐行去标签、拆句、去重，
        # 白等几百毫秒（用户随后点中任何一条都会照常重建，xu >= 0 那条路）
        if chongjian and xu >= 0:
            self._bc_chi_jian()

    def chong_jian_houxuan(self):
        """补一次补全候选（播放暂停后外面喊这个：播放中跳过了重建）"""
        self._bc_chi_jian()

    def _tian_dangqian(self, xu, duo=0):
        """把编辑区换成第 xu 条的文字 / 字段（左侧列表的选择不动）

        多选时也走这儿：拿这批的最后一条当"当前条"，上面那排（样式下拉、字符
        按钮…）才好使 —— 但列表的高亮还是整批，不会改成单选。duo 是这批的
        条数，2 条以上就把那句写成"选中了 N 个字幕"。
        """
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            xu = -1
        self._xu = xu
        wenben = "" if xu < 0 else str(self._zimu[xu][2])
        if int(duo) >= 2:
            self.shi_wenben.setText(f"选中了 {int(duo)} 个字幕")
        elif xu < 0:
            self.shi_wenben.setText("（没有选中字幕）")
        else:
            self.shi_wenben.setText(f"第 {xu + 1} 条")
        self.kuang.setEnabled(xu >= 0)
        if self.kuang.wenben() != wenben:
            self._tian = True
            self.kuang.shezhi_wenben(wenben)
            self._tian = False
        # 光标落到这条的末尾：换过来接着敲字就是往后接，不会插到最前面
        self.kuang.moveCursor(QtGui.QTextCursor.End)
        # 上面那排跟着换成这一条的（外面随后还会把"实际生效的样式"再填一遍）
        fu = {}
        if xu >= 0:
            fu = dict(self._fujia[xu]) if xu < len(self._fujia) else {}
            fu["qi"], fu["zhi"] = self._zimu[xu][0], self._zimu[xu][1]
        self.gongjulan.shezhi_gongju(fu, None)
        self._shua_jishu()

    def _shua_jishu(self):
        """右下角计数刷新：当前选中的单条 / 总条数 / 剩余条数"""
        self.gongjulan.shezhi_jishu(self._xu, len(self._zimu))

    def zimu_liebiao(self):
        return list(self._zimu)

    def dangqian_xu(self):
        """现在编辑的是第几条；没选中给 -1"""
        return self._xu

    def suoding(self):
        """「锁定代码」开着没开（编辑框右键那个开关）"""
        return bool(self.kuang.suoding())

    def xia_yi_tiao(self):
        """换到下一条字幕（时间轴上按回车时外面喊这个），跟编辑区回车一个走法"""
        self._xia_yi_tiao()

    def gai_wenben_ji(self, xu, wenben):
        """外面改了这一条的字（编辑区正在打字）：本地这份和列表项跟上

        编辑框里的字就是用户自己敲的，不用回填，免得光标乱跳。
        """
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        qi, zhi, jiu = self._zimu[xu]
        wenben = str(wenben or "")
        if wenben == jiu:
            return
        self._zimu[xu] = (qi, zhi, wenben)
        self._xie_hang(xu, qi, zhi, wenben)
        # 刚敲进去的这句先不急着进候选池：等换到别的条目时一次重建
        # （打字中途重建候选池，正在弹的那份列表会跟着变）

    # ---- 内部 ----
    def _hang_dise(self, hang):
        """这一行本来的底色：注释行涂橘红，普通行不涂（空刷子 = 跟样式表走）"""
        fu = self._fujia[hang] if 0 <= int(hang) < len(self._fujia) else {}
        if fu.get("zhushi"):
            return QtGui.QBrush(QtGui.QColor(YANSE_ZHUSHI_HANG))
        return QtGui.QBrush()

    def _xie_hang(self, i, qi, zhi, wenben, she_di=True):
        """把第 i 行那几格填上（格子还没有就新建）

        she_di=False：不碰底色。建新表时用（格子全是新的，本来就没底色，
        普通行再设一遍空刷子是 1300 行 × 6 列白设，建表时纯等）；改字段后
        重刷的老路子照旧 True（那儿要靠它把注释橘底清掉）。
        """
        fu = self._fujia[i] if i < len(self._fujia) else {}
        yang = str(fu.get("yang") or "Default")
        shuo = str(fu.get("shuo") or "")
        if self._zhen:
            # 开始列按"块头"认、结束列按"块尾"认（照 AEG，见 ms_tou_zhen）
            qi_wen = _zhen_wenben(qi, self._fps, wei=False)
            zhi_wen = _zhen_wenben(zhi, self._fps, wei=True)
        else:
            qi_wen = _ass_shi_jian_wenben(qi)
            zhi_wen = _ass_shi_jian_wenben(zhi)
        # 「锁定代码」开着时，列表的文本列也只摆台词（第一个 { 到最后一个 } 那段不摆）
        xian = (
            _suoding_chun_wen(wenben)
            if self.kuang.suoding()
            else str(wenben or "")
        )
        zi = (
            str(i + 1),
            qi_wen,
            zhi_wen,
            str(_zishu_miao(qi, zhi, wenben)),
            yang,
            shuo,
            xian.replace("\n", "\\N"),
        )
        for lie, t in enumerate(zi):
            xiang = self.biao.item(i, lie)
            if xiang is None:
                xiang = QtWidgets.QTableWidgetItem(t)
                if lie < 4:
                    xiang.setTextAlignment(Qt.AlignCenter)
                if lie == 0:
                    # 序号列照 AEG：黑底白字（这一列不吃注释行那层暗色，见下面）
                    xiang.setBackground(
                        QtGui.QBrush(QtGui.QColor(ZIMU_LIEBIAO_XU_DISE))
                    )
                    xiang.setForeground(
                        QtGui.QBrush(QtGui.QColor(ZIMU_LIEBIAO_XU_ZI))
                    )
                self.biao.setItem(i, lie, xiang)
            elif xiang.text() != t:
                xiang.setText(t)
        # 注释行整行涂暗一档，一眼看出哪几条是藏起来的
        # （正在播的那一行归 shezhi_bofang_ms 管，别抢它的蓝底）
        # 从第 1 列起：第 0 列是序号列，它有自己那套黑底白字，别覆盖掉
        if she_di and i != self._bofang_hang:
            di = self._hang_dise(i)
            for lie in range(1, self.biao.columnCount()):
                xiang = self.biao.item(i, lie)
                if xiang is not None:
                    xiang.setBackground(di)

    def xuan_zhong_hang(self):
        """列表里现在选中了哪几行（从小到大排好）；一条没选是空表"""
        mo = self.biao.selectionModel()
        if mo is None:
            return []
        return sorted(int(i.row()) for i in mo.selectedRows())

    def shezhi_xuan_zhong_duo(self, hang):
        """外部（时间轴框选 / Ctrl+A 全选 / 别处选了）要把列表整批选中

        列表高亮整批跟；编辑区那边拿这批的最后一条当"当前条"，让上面那排
        （样式下拉、字符按钮…）照样能点、能改。
        """
        hang = sorted(
            {int(x) for x in (hang or []) if 0 <= int(x) < len(self._zimu)}
        )
        mo = self.biao.model()
        if not hang or mo is None:
            return
        xuan = QtCore.QItemSelection()
        for i in hang:
            xuan.select(mo.index(i, 0), mo.index(i, self.LIE_WENBEN))
        self.biao.blockSignals(True)
        self.biao.selectionModel().select(
            xuan, QtCore.QItemSelectionModel.ClearAndSelect
        )
        self.biao.blockSignals(False)
        self._shuaxin_zhushi_kuang(hang)
        self._tian_dangqian(hang[-1], len(hang))
        # 跟列表里 Ctrl+A 一样：落一下再按最终选择重写一遍那句提示
        QtCore.QTimer.singleShot(0, self._shua_duo_tishi)

    def _shua_duo_tishi(self):
        """按列表现在的选择，把编辑区那句提示重写一遍（多选才写）

        Ctrl+A 的过程中选择会变好几下发信号，中间那几下的刷新可能把"选中了
        N 个字幕"压回"第 N 条"，所以选择落定后再按最终状态写一次。
        """
        hang = self.xuan_zhong_hang()
        if len(hang) >= 2:
            self._tian_dangqian(hang[-1], len(hang))

    def _shuaxin_zhushi_kuang(self, hang):
        """多选时把「注释」勾选框按这一批的状态显示：全都已经是注释才勾上

        这样"再点一下"就是把这批全设成注释，不会反过来把它们全取消掉。
        """
        dou = all(
            bool((self._fujia[i] if i < len(self._fujia) else {}).get("zhushi"))
            for i in hang
        )
        gou = self.gongjulan.gou_zhushi
        jiu = gou.blockSignals(True)
        gou.setChecked(bool(dou))
        gou.blockSignals(jiu)

    def _xuan_zhong_bian(self, *_a):
        """列表里选中变了：往外同步

        只选一条 = 老规矩（时间轴选中它，播放头跳到它开头）；多选
        （Ctrl+A 全选 / Shift + 鼠标点击连选 / Ctrl + 鼠标点击点选）= 只把
        这一批行号给外面，不跳播放头 —— 批量设注释、批量删除都用它。
        """
        hang = self.xuan_zhong_hang()
        if len(hang) >= 2:
            self._shuaxin_zhushi_kuang(hang)
            self.xuan_zhong_duo.emit(hang)
            # 编辑区跟着切到这批的最后一条：上面那排（样式下拉…）才好使，
            # 那句提示写"选中了 N 个字幕"（Ctrl+A 全选也是走这儿）
            self._tian_dangqian(hang[-1], len(hang))
            # Ctrl+A 会让选择变好几下（先一行、再全选），中间那几下按单选刷过
            # 的提示可能把计数压回去 —— 落一下再按最终选择重写一遍，稳
            QtCore.QTimer.singleShot(0, self._shua_duo_tishi)
            return
        if not hang:
            self.shezhi_xuan_zhong(-1)
            self.xuan_zhong.emit(-1)
            return
        hang = int(hang[0])
        if hang == self._xu:
            return          # 同一行里换列，不算又选了一次
        self.shezhi_xuan_zhong(hang)
        self.xuan_zhong.emit(hang)
        if self.zidong_tiao:
            # 「选中字幕时画面跟着跳」关掉时：只选中，播放头和画面都不动
            self.zimu_qi_tiao.emit(int(self._zimu[hang][0]))

    def shezhi_zidong_tiao(self, kai):
        """「选中字幕时画面跟着跳」开关（照 AEG）：关了 = 点列表只选中，画面不动"""
        self.zidong_tiao = bool(kai)

    def _shuangji_hang(self, hang, _lie=0):
        """双击列表里某一行：只有「画面跟随」关着的时候才跳画面

        分工是这样：
        - 开了「画面跟随」：单击就跳，双击这时候不该多干一份事；
        - 关了「画面跟随」：单击只选中、画面不动，想去看这一条就双击。

        选中那一步单击时已经做完了（行都亮着了），这儿只发跳转。所以不去
        碰 shezhi_xuan_zhong：多此一举，还会跟单击那条路抢着发两遍。
        """
        if self.zidong_tiao:
            return          # 单击已经跳过了，双击不再重复
        hang = int(hang)
        if not (0 <= hang < len(self._zimu)):
            return
        self.zimu_qi_tiao.emit(int(self._zimu[hang][0]))

    def _xia_yi_tiao(self):
        """回车：选列表的下一行 —— 时间轴块、播放头一起跟过去

        到头了就原地不动（不往回转，也不新建）。
        """
        if self._xu < 0:
            return
        xia = self._xu + 1
        if xia >= len(self._zimu):
            return
        self.shezhi_xuan_zhong(xia)
        self.xuan_zhong.emit(xia)
        self.zimu_qi_tiao.emit(int(self._zimu[xia][0]))

    def _ziti_yulan_fa(self, ming, xin_wen):
        """字体面板扫过某支字体：往外说「第几条 + 换了这处名字的整行文本」"""
        if self._xu < 0:
            return
        self.ziti_yulan.emit(int(self._xu), str(ming), str(xin_wen))

    def _wenben_bian(self):
        """编辑区里打字 -> 实时往后传（不重建列表，只改这一条）"""
        if self._tian or self._xu < 0:
            return
        self.wenben_gaile.emit(self._xu, self.kuang.wenben())

    def _bianji_wancheng(self):
        """点走 / 焦点离开编辑框 -> 这一条改完了"""
        if self._xu < 0:
            return
        self.bianji_wancheng.emit(self._xu, self.kuang.wenben())


# =====================================================================
# 上块：设置（模型 / 区域 / 场景检测 / 检测 / OCR / 输出 / 跑法）
# =====================================================================
class ShezhiMianban(QtWidgets.QWidget):
    """实时推理和硬字幕提取的所有开关都在这里；勾不勾 OCR 决定是哪一件事"""

    kaishi_qingqiu = pyqtSignal(str)    # "gensui" 跟随播放 / "saomiao" 全片扫描
    tingzhi_qingqiu = pyqtSignal()
    kuang_xuan_qingqiu = pyqtSignal()   # 请求在工作台的视频画面上框选
    quyu_biangeng = pyqtSignal(object)  # 区域变了 -> 让画面区重画
    quyu_zhemo_biangeng = pyqtSignal(bool)  # 「不使用遮罩」开关变了 -> 画面跟着不涂黑/涂黑
    huamian_jingzhi = pyqtSignal(bool)  # 「扫描时画面静止」被改了 -> 正在扫描的话马上生效
    yanse_qingqiu = pyqtSignal()        # ⑨ 文字颜色提取：独立跑，不掺和硬字幕提取
    yanse_xuan_qingqiu = pyqtSignal()   # ⑨ 文字颜色提取：只跑时间轴上选中的那几条
    shuohua_qingqiu = pyqtSignal()      # ⑨ 按颜色分说话人：扫全片的颜色 + 括号，分好说话人/样式

    def __init__(self, zhu=None, parent=None):
        super().__init__(parent)
        self.zhu = zhu                  # 视频工作台，用来当弹框父窗口、取视频信息
        self.lujing = ""
        self.fps = 0.0
        self.kuan = 0
        self.gao = 0
        self.zong_zhen = 0
        self.quyu = None                # (x,y,w,h) 或 None
        self.moxing_lu = ""             # 检测模型 YAML
        self.ocr_lu = ""                # OCR 模型 YAML
        # ⑨ 文字颜色提取的模型 YAML：默认就指软件自带那个 Manga-OCR
        self.yanse_moxing_lu = (
            YANSE_MOXING_MOREN if osp.isfile(YANSE_MOXING_MOREN) else ""
        )
        # ⑨ 文字颜色提取：回写时那条描边的颜色（宽度那个在下面，是个数字框）
        self.yanse_bian_se = QtGui.QColor(YANSE_BIAN_SE_MOREN)
        self.ocr_guolv = []
        self.zhengzai = False
        self._kaishi_shike = 0.0        # 这次跑起来的时刻（算已用 / 预计完成）
        self._zhuang_wan = False        # 界面还在摆 / 还在载入：这期间一律不往回存设置
        self._jian_ui()
        self.zhuang_lishi()             # 载入上次用过的检测模型
        self.zhuang_ocr_lishi()         # 载入上次用过的 OCR 模型
        self.zhuang_quyu_lishi()        # 载入框选过的区域
        self.zhuang_tishiyin()          # 载入提取完的提示音设置
        self.zhuang_ocr_kaiguan()       # 载入 OCR 那一组（启用勾 / YAML / 相似度 / 优先长文本 / 过滤规则）
        self.zhuang_tiqu_shezhi()       # 载入 ①③⑤⑦ 那些选项（检测 / 场景 / 其它 / 怎么跑）
        self._shuaxin_lian_dong()
        self._zhuang_wan = True         # 摆完了，往后改动才存

    # ------------------------------------------------------------------
    # 界面
    # ------------------------------------------------------------------
    def _jian_ui(self):
        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(0, 0, 0, 0)
        wai.setSpacing(0)

        gun = QtWidgets.QScrollArea()
        gun.setWidgetResizable(True)
        gun.setFrameShape(QtWidgets.QFrame.NoFrame)
        gun.setStyleSheet(_ys_huadongqu())
        gun.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        wai.addWidget(gun, 1)

        nei = QtWidgets.QWidget()
        gun.setWidget(nei)
        bu = QtWidgets.QVBoxLayout(nei)
        bu.setContentsMargins(12, 10, 12, 10)
        bu.setSpacing(9)

        # ---- 标题 ----
        t = _biaoti_wenben("实时推理 / 硬字幕提取")
        bu.addWidget(t)
        bu.addWidget(_zici_wenben(
            "勾上 OCR 就是硬字幕提取（按字幕段存图 + SRT）；"
            "不勾就是实时推理（只画框 + 存图）。"
        ))

        # ---- 检测模型 ----
        bu.addWidget(_biaoti_wenben("① 检测模型（YAML）"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_xuan_moxing = QtWidgets.QPushButton("选择 YAML…")
        self.a_xuan_moxing.setStyleSheet(_ys_ci_anniu())
        self.a_xuan_moxing.clicked.connect(self._xuan_moxing)
        hang.addWidget(self.a_xuan_moxing)
        self.moxing_xiala = QtWidgets.QComboBox()
        self.moxing_xiala.addItem("-- 历史模型 --", "")
        self.moxing_xiala.currentIndexChanged.connect(self._lishi_moxing)
        hang.addWidget(self.moxing_xiala, 1)
        bu.addLayout(hang)
        self.moxing_wenben = _zici_wenben("未选择")
        bu.addWidget(self.moxing_wenben)

        hang2 = QtWidgets.QHBoxLayout()
        hang2.setSpacing(6)
        self.gou_yolo = QtWidgets.QCheckBox("启用检测")
        self.gou_yolo.setChecked(True)
        self.gou_yolo.setStyleSheet(_ys_xuanxiang())
        self.gou_yolo.stateChanged.connect(self._shuaxin_lian_dong)
        self.gou_yolo.stateChanged.connect(self._cun_tiqu_shezhi)
        hang2.addWidget(self.gou_yolo)
        hang2.addStretch(1)
        hang2.addWidget(QtWidgets.QLabel("置信度"))
        self.zhixin_du = QtWidgets.QSpinBox()
        self.zhixin_du.setRange(1, 100)
        self.zhixin_du.setValue(50)
        self.zhixin_du.setSuffix("%")
        self.zhixin_du.setFixedWidth(64)
        self.zhixin_du.setStyleSheet(_ys_shuzi())
        self.zhixin_du.valueChanged.connect(self._cun_tiqu_shezhi)
        hang2.addWidget(self.zhixin_du)
        bu.addLayout(hang2)

        hang3 = QtWidgets.QHBoxLayout()
        hang3.setSpacing(6)
        hang3.addWidget(QtWidgets.QLabel("只检测类别"))
        self.leibie_shuru = QtWidgets.QLineEdit("changfangtiao")
        self.leibie_shuru.setPlaceholderText("留空 = 全部；多个用逗号隔开")
        self.leibie_shuru.setStyleSheet(_ys_shuru())
        self.leibie_shuru.editingFinished.connect(self._cun_tiqu_shezhi)
        hang3.addWidget(self.leibie_shuru, 1)
        bu.addLayout(hang3)

        # ---- 区域 ----
        bu.addWidget(_biaoti_wenben("② 检测区域"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_kuang_xuan = QtWidgets.QPushButton("框选区域")
        self.a_kuang_xuan.setStyleSheet(_ys_ci_anniu())
        self.a_kuang_xuan.clicked.connect(self._kuang_xuan)
        hang.addWidget(self.a_kuang_xuan)
        self.a_quan_hua = QtWidgets.QPushButton("整图")
        self.a_quan_hua.setStyleSheet(_ys_ci_anniu())
        self.a_quan_hua.clicked.connect(self._quan_hua)
        hang.addWidget(self.a_quan_hua)
        hang.addStretch(1)
        bu.addLayout(hang)
        # 框选区域还留着，只是画面上不把框外压黑：想整幅看视频时勾它，
        # 硬字幕提取 / 四层布局照样按这块区域干活
        self.gou_bu_zhemo = QtWidgets.QCheckBox("不使用遮罩")
        self.gou_bu_zhemo.setToolTip(
            "勾上：框选区域照旧留着（提取、四层布局都按它来），但画面上不再把\n"
            "框外涂黑，整幅视频都看得见\n"
            "不勾（默认）：框外压黑，只看得到检测区域那一块"
        )
        self.gou_bu_zhemo.setStyleSheet(_ys_xuanxiang())
        self.gou_bu_zhemo.toggled.connect(self._bu_zhemo_bian_le)
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        hang.addWidget(self.gou_bu_zhemo)
        hang.addStretch(1)
        bu.addLayout(hang)
        self.quyu_wenben = _zici_wenben("区域：全画面")
        bu.addWidget(self.quyu_wenben)
        self.quyu_xiala = QtWidgets.QComboBox()
        self.quyu_xiala.addItem("-- 历史区域 --", None)
        self.quyu_xiala.setToolTip("选一条用过的区域，直接套到画面上")
        self.quyu_xiala.currentIndexChanged.connect(self._lishi_quyu)
        bu.addWidget(self.quyu_xiala)

        # ---- 场景检测 ----
        bu.addWidget(_biaoti_wenben("③ 场景检测（跳过静止画面，快）"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.gou_changjing = QtWidgets.QCheckBox("启用")
        self.gou_changjing.setChecked(True)
        self.gou_changjing.setStyleSheet(_ys_xuanxiang())
        self.gou_changjing.stateChanged.connect(self._shuaxin_lian_dong)
        self.gou_changjing.stateChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_changjing)
        hang.addStretch(1)
        hang.addWidget(QtWidgets.QLabel("灵敏度"))
        self.changjing_yuzhi = QtWidgets.QSpinBox()
        self.changjing_yuzhi.setRange(1, 100)
        self.changjing_yuzhi.setValue(70)
        self.changjing_yuzhi.setToolTip("越大越敏感：1 = 要差 10% 才算变化；100 = 差 0.1% 就算")
        self.changjing_yuzhi.setFixedWidth(58)
        self.changjing_yuzhi.setStyleSheet(_ys_shuzi())
        self.changjing_yuzhi.valueChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.changjing_yuzhi)
        hang.addWidget(QtWidgets.QLabel("每"))
        self.jiance_jiange = QtWidgets.QSpinBox()
        self.jiance_jiange.setRange(1, 30)
        self.jiance_jiange.setValue(1)
        self.jiance_jiange.setToolTip("每 N 帧比一次；调大更快，但可能漏")
        self.jiance_jiange.setFixedWidth(48)
        self.jiance_jiange.setStyleSheet(_ys_shuzi())
        self.jiance_jiange.valueChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.jiance_jiange)
        hang.addWidget(QtWidgets.QLabel("帧"))
        bu.addLayout(hang)

        # ---- OCR ----
        bu.addWidget(_biaoti_wenben("④ OCR（勾上 = 硬字幕提取）"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.gou_ocr = QtWidgets.QCheckBox("启用 OCR 去重")
        self.gou_ocr.setStyleSheet(_ys_xuanxiang())
        self.gou_ocr.stateChanged.connect(self._shuaxin_lian_dong)
        self.gou_ocr.stateChanged.connect(self._cun_ocr_kaiguan)
        hang.addWidget(self.gou_ocr)
        self.a_guolv = QtWidgets.QPushButton("过滤规则…")
        self.a_guolv.setStyleSheet(_ys_ci_anniu())
        self.a_guolv.clicked.connect(self._bian_guolv)
        hang.addWidget(self.a_guolv)
        self.gou_youxian_chang = QtWidgets.QCheckBox("优先长文本")
        self.gou_youxian_chang.setChecked(True)
        self.gou_youxian_chang.setStyleSheet(_ys_xuanxiang())
        self.gou_youxian_chang.setToolTip(
            "新文字包含旧文字时用新的：OCR 不会凭空多出字，长的那条更可靠"
        )
        hang.addWidget(self.gou_youxian_chang)
        self.gou_youxian_chang.stateChanged.connect(self._cun_ocr_kaiguan)
        hang.addStretch(1)
        hang.addWidget(QtWidgets.QLabel("相似度"))
        self.ocr_xiangsi = QtWidgets.QSpinBox()
        self.ocr_xiangsi.setRange(50, 100)
        self.ocr_xiangsi.setValue(70)
        self.ocr_xiangsi.setSuffix("%")
        self.ocr_xiangsi.setFixedWidth(64)
        self.ocr_xiangsi.setStyleSheet(_ys_shuzi())
        hang.addWidget(self.ocr_xiangsi)
        self.ocr_xiangsi.valueChanged.connect(self._cun_ocr_kaiguan)
        bu.addLayout(hang)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_xuan_ocr = QtWidgets.QPushButton("选择 OCR YAML…")
        self.a_xuan_ocr.setStyleSheet(_ys_ci_anniu())
        self.a_xuan_ocr.clicked.connect(self._xuan_ocr)
        hang.addWidget(self.a_xuan_ocr)
        self.ocr_xiala = QtWidgets.QComboBox()
        self.ocr_xiala.addItem("-- 历史路径 --", "")
        self.ocr_xiala.currentIndexChanged.connect(self._lishi_ocr)
        hang.addWidget(self.ocr_xiala, 1)
        bu.addLayout(hang)
        self.ocr_wenben = _zici_wenben("未选择")
        bu.addWidget(self.ocr_wenben)

        # ---- 其它 ----
        bu.addWidget(_biaoti_wenben("⑤ 其它"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(10)
        self.gou_kuaisu = QtWidgets.QCheckBox("快速模式")
        self.gou_kuaisu.setChecked(True)
        self.gou_kuaisu.setStyleSheet(_ys_xuanxiang())
        self.gou_kuaisu.setToolTip("只在场景变化时才跑检测，快很多")
        self.gou_kuaisu.stateChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_kuaisu)
        self.gou_tiaoxiangsi = QtWidgets.QCheckBox("跳过相似帧")
        self.gou_tiaoxiangsi.setChecked(True)
        self.gou_tiaoxiangsi.setStyleSheet(_ys_xuanxiang())
        self.gou_tiaoxiangsi.setToolTip(
            "只在「不勾 OCR」时有意义：相邻帧几乎一样就不重复存图"
        )
        self.gou_tiaoxiangsi.stateChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_tiaoxiangsi)
        self.gou_tiaoshi = QtWidgets.QCheckBox("调试模式")
        self.gou_tiaoshi.setStyleSheet(_ys_xuanxiang())
        self.gou_tiaoshi.setToolTip("额外输出检测图 / 场景图 / OCR 文字，排查问题时用")
        self.gou_tiaoshi.stateChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_tiaoshi)
        hang.addStretch(1)
        bu.addLayout(hang)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.gou_shaizhen = QtWidgets.QCheckBox("筛帧加速")
        self.gou_shaizhen.setChecked(True)
        self.gou_shaizhen.setStyleSheet(_ys_xuanxiang())
        self.gou_shaizhen.setToolTip(
            "字幕那一块没变就直接沿用上一帧：YOLO 和 OCR 都省掉，快很多\n"
            "取消勾：回到改动前那套（只按整块画面静止来跳，字幕部分照跑）"
        )
        self.gou_shaizhen.stateChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_shaizhen)
        hang.addStretch(1)
        hang.addWidget(QtWidgets.QLabel("兜底帧数"))
        self.doudi_zhen = QtWidgets.QSpinBox()
        self.doudi_zhen.setRange(1, 60)
        self.doudi_zhen.setValue(CHUSHAI_JIAN_GE_ZHEN)
        self.doudi_zhen.setToolTip(
            "筛帧时字幕没变最多连跳几帧，就强制放行一帧跑 YOLO 兜底\n"
            "调大更快，但字幕在别处长出来时发现得晚一点"
        )
        self.doudi_zhen.setFixedWidth(58)
        self.doudi_zhen.setStyleSheet(_ys_shuzi())
        self.doudi_zhen.valueChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.doudi_zhen)
        hang.addWidget(QtWidgets.QLabel("检测间隔"))
        self.yolo_jiance_jiange = QtWidgets.QSpinBox()
        self.yolo_jiance_jiange.setRange(1, 180)
        self.yolo_jiance_jiange.setValue(YOLO_JIANCE_JIANGE_MOREN)
        self.yolo_jiance_jiange.setToolTip(
            "快速模式（⑤）下 YOLO 每 N 帧至少跑一次（不看有没有字幕）\n"
            "全画面时新字幕刚冒头就靠它探到\n"
            "调大更快，但字幕发现得晚一点；调小更准更慢"
        )
        self.yolo_jiance_jiange.setFixedWidth(58)
        self.yolo_jiance_jiange.setStyleSheet(_ys_shuzi())
        self.yolo_jiance_jiange.valueChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.yolo_jiance_jiange)
        bu.addLayout(hang)

        # ---- 输出 ----
        bu.addWidget(_biaoti_wenben("⑥ 输出目录"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.shuchu_shuru = QtWidgets.QLineEdit()
        self.shuchu_shuru.setStyleSheet(_ys_shuru())
        hang.addWidget(self.shuchu_shuru, 1)
        self.a_shuchu = QtWidgets.QPushButton("浏览…")
        self.a_shuchu.setStyleSheet(_ys_ci_anniu())
        self.a_shuchu.clicked.connect(self._xuan_shuchu)
        hang.addWidget(self.a_shuchu)
        bu.addLayout(hang)
        bu.addWidget(_zici_wenben("每张图都会配一个同名 JSON（框 + OCR 文字）"))

        # ---- 跑法 ----
        bu.addWidget(_biaoti_wenben("⑦ 怎么跑"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(10)
        self.xuan_gensui = QtWidgets.QRadioButton("跟随播放")
        self.xuan_gensui.setChecked(True)
        self.xuan_gensui.setStyleSheet(_ys_xuanxiang())
        self.xuan_gensui.setToolTip("边放边推理，看框的效果；跑不过来会自动丢帧")
        self.xuan_gensui.toggled.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.xuan_gensui)
        self.xuan_saomiao = QtWidgets.QRadioButton("全片扫描")
        self.xuan_saomiao.setStyleSheet(_ys_xuanxiang())
        self.xuan_saomiao.setToolTip("不播放，整条视频跑一遍，跑完出图 + SRT")
        self.xuan_saomiao.toggled.connect(self._shuaxin_lian_dong)
        self.xuan_saomiao.toggled.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.xuan_saomiao)
        hang.addStretch(1)
        bu.addLayout(hang)

        # 扫描时画面静止：省掉"整图转 RGB + 递给界面重画"的开销
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.gou_huamian_budong = QtWidgets.QCheckBox("扫描时画面静止")
        self.gou_huamian_budong.setStyleSheet(_ys_xuanxiang())
        self.gou_huamian_budong.setToolTip(
            "全片扫描时画面不再一帧一帧跟着刷，把刷新的开销省下来换速度。\n"
            "正在扫描时也能随时改，改完马上生效，不用停下重来。\n"
            "进度条和已用/预计时间照常走，跑完把最后一帧钉在画面上。"
        )
        self.gou_huamian_budong.toggled.connect(self.huamian_jingzhi)
        self.gou_huamian_budong.toggled.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.gou_huamian_budong)
        hang.addStretch(1)
        bu.addLayout(hang)

        # ---- 提取完提示音 ----
        bu.addWidget(_biaoti_wenben("⑧ 提取完提示音"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.gou_tishiyin = QtWidgets.QCheckBox("提取完成后播放提示音")
        self.gou_tishiyin.setChecked(True)
        self.gou_tishiyin.setStyleSheet(_ys_xuanxiang())
        self.gou_tishiyin.setToolTip(
            "全片扫描跑完自动播一个 WAV，人不用守着屏幕等。"
        )
        self.gou_tishiyin.stateChanged.connect(self._cun_tishiyin)
        hang.addWidget(self.gou_tishiyin)
        hang.addStretch(1)
        bu.addLayout(hang)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.tishiyin_shuru = QtWidgets.QLineEdit()
        self.tishiyin_shuru.setStyleSheet(_ys_shuru())
        self.tishiyin_shuru.setPlaceholderText("提示音 WAV 文件路径")
        self.tishiyin_shuru.editingFinished.connect(self._cun_tishiyin)
        hang.addWidget(self.tishiyin_shuru, 1)
        self.a_tishiyin = QtWidgets.QPushButton("选择 WAV…")
        self.a_tishiyin.setStyleSheet(_ys_ci_anniu())
        self.a_tishiyin.clicked.connect(self._xuan_tishiyin)
        hang.addWidget(self.a_tishiyin)
        bu.addLayout(hang)
        self.tishiyin_wenben = _zici_wenben("")
        bu.addWidget(self.tishiyin_wenben)

        # ---- ⑨ 文字颜色提取（独立功能：跟硬字幕提取没关系，单独跑）----
        bu.addWidget(_biaoti_wenben("⑨ 文字颜色提取"))
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_xuan_yanse = QtWidgets.QPushButton("选择模型 YAML…")
        self.a_xuan_yanse.setStyleSheet(_ys_ci_anniu())
        self.a_xuan_yanse.setToolTip(
            "选 Manga-OCR (DBNet+48px) 那个模型：它只出文字颜色，不出文字"
        )
        self.a_xuan_yanse.clicked.connect(self._xuan_yanse_moxing)
        hang.addWidget(self.a_xuan_yanse)
        self.yanse_moxing_wenben = _zici_wenben("")
        hang.addWidget(self.yanse_moxing_wenben, 1)
        bu.addLayout(hang)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_yanse = QtWidgets.QPushButton("提取全部")
        self.a_yanse.setStyleSheet(_ys_ci_anniu())
        self.a_yanse.setToolTip(
            "给时间轴上每条字幕取一次文字颜色，写到每条开头 {\\c&H......&}\n"
            "取图跟切片一个走法：切片设置里的「中间值」那一帧\n"
            "取色范围跟硬字幕的「② 检测区域」走：整图就整图，框了区域就只取那块\n"
            "跟硬字幕提取无关：不勾 OCR 也能单独跑"
        )
        self.a_yanse.clicked.connect(lambda *_: self.yanse_qingqiu.emit())
        hang.addWidget(self.a_yanse)
        self.a_yanse_xuan = QtWidgets.QPushButton("提取选中")
        self.a_yanse_xuan.setStyleSheet(_ys_ci_anniu())
        self.a_yanse_xuan.setToolTip(
            "只给时间轴上「选中」的那几条字幕取颜色，用来单步试一小段\n"
            "取色口径跟批量那个完全一样（切片「中间值」那一帧 + ② 检测区域）\n"
            "先在时间轴上选中字幕块，再点这个"
        )
        self.a_yanse_xuan.clicked.connect(
            lambda *_: self.yanse_xuan_qingqiu.emit()
        )
        hang.addWidget(self.a_yanse_xuan)
        self.a_shuohua = QtWidgets.QPushButton("用颜色设置样式和说话人")
        self.a_shuohua.setStyleSheet(_ys_ci_anniu())
        self.a_shuohua.setToolTip(
            "扫时间轴上每条字幕的文字颜色，把颜色相近的合成一个人\n"
            "带「」或（）的算对话 → 说话人1 / 说话人2 …（每种颜色一个）\n"
            "没带括号的算旁白 → 说话人就叫「旁白」\n"
            "点开先弹个预览框给你过目（色块 / 条数 / 名字 / 样式都能改）\n"
            "确定才写进每条的字幕样式 + 说话人，并重写 ASS"
        )
        self.a_shuohua.clicked.connect(
            lambda *_: self.shuohua_qingqiu.emit()
        )
        hang.addWidget(self.a_shuohua)
        hang.addStretch(1)
        bu.addLayout(hang)

        # 取哪一种颜色：文字内部的色 / 外圈描边的色。
        # 取的那一种从画面里认；另一种用下面那个按钮定的颜色（按钮上写的名字
        # 会跟着这里换：取文字色时它写"描边颜色"，取描边色时它写"文字颜色"）
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        hang.addWidget(QtWidgets.QLabel("提取"))
        self.xuan_yanse_wen = QtWidgets.QRadioButton("文字颜色")
        self.xuan_yanse_wen.setToolTip(
            "取文字内部的颜色（默认）：\\c 用取到的色，描边用下面那个按钮定的色"
        )
        self.xuan_yanse_wen.setStyleSheet(_ys_xuanxiang())
        hang.addWidget(self.xuan_yanse_wen)
        self.xuan_yanse_bian = QtWidgets.QRadioButton("描边颜色")
        self.xuan_yanse_bian.setToolTip(
            "取文字外圈那条描边的颜色：\\3c 用取到的色，文字内部用下面那个按钮定的色\n"
            "碰上「白字 + 彩色描边」那种片子就切到这个"
        )
        self.xuan_yanse_bian.setStyleSheet(_ys_xuanxiang())
        hang.addWidget(self.xuan_yanse_bian)
        self._mubiao_zu = QtWidgets.QButtonGroup(self)
        self._mubiao_zu.addButton(self.xuan_yanse_wen)
        self._mubiao_zu.addButton(self.xuan_yanse_bian)
        self.xuan_yanse_wen.setChecked(True)
        self.xuan_yanse_wen.toggled.connect(self._mubiao_bian_le)
        hang.addStretch(1)
        bu.addLayout(hang)

        # 取色回写时那条描边：颜色 + 宽度，都在这儿自己定
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_yanse_bian_se = QtWidgets.QPushButton("描边颜色")
        self.a_yanse_bian_se.setStyleSheet(_ys_ci_anniu())
        self.a_yanse_bian_se.setToolTip(
            "取色写进字幕时，文字的描边用哪个颜色\n"
            "点一下弹调色板，选完就在这个按钮上显示出来"
        )
        self.a_yanse_bian_se.clicked.connect(self._xuan_yanse_bian_se)
        hang.addWidget(self.a_yanse_bian_se)
        hang.addWidget(QtWidgets.QLabel("描边宽度"))
        self.yanse_bian_kuan = QtWidgets.QSpinBox()
        self.yanse_bian_kuan.setRange(0, YANSE_BIAN_KUAN_ZUI_DA)
        self.yanse_bian_kuan.setValue(YANSE_BIAN_KUAN_MOREN)
        self.yanse_bian_kuan.setToolTip(
            "取色写进字幕时那条描边多粗\n"
            "0 = 不要描边；出厂默认 5"
        )
        self.yanse_bian_kuan.setFixedWidth(58)
        self.yanse_bian_kuan.setStyleSheet(_ys_shuzi())
        self.yanse_bian_kuan.valueChanged.connect(self._cun_tiqu_shezhi)
        hang.addWidget(self.yanse_bian_kuan)
        hang.addStretch(1)
        bu.addLayout(hang)
        self._she_yanse_bian_se(QtGui.QColor(YANSE_BIAN_SE_MOREN), ji_ini=False)

        bu.addWidget(_zici_wenben(
            "单独跑的功能。先有视频 + 检测区域 + 时间轴字幕块（硬字幕提取出来的，"
            "或拖一份 ASS / SRT 进来），再点「提取全部」。"
        ))

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        self.a_kaishi = QtWidgets.QPushButton("开始")
        self.a_kaishi.setStyleSheet(_ys_zhu_anniu())
        self.a_kaishi.clicked.connect(self._dian_kaishi)
        hang.addWidget(self.a_kaishi)
        self.jindu = QtWidgets.QProgressBar()
        self.jindu.setRange(0, 1000)
        self.jindu.setValue(0)
        self.jindu.setTextVisible(False)
        self.jindu.setStyleSheet(_ys_jindu())
        hang.addWidget(self.jindu, 1)
        bu.addLayout(hang)

        self.zhuangtai = _zici_wenben("未开始")
        self.zhuangtai.setWordWrap(True)
        bu.addWidget(self.zhuangtai)
        bu.addStretch(1)

        self._shuaxin_lian_dong()

    # ------------------------------------------------------------------
    # 联动
    # ------------------------------------------------------------------
    def _zhuang_lian_dong(self):
        """锁定 / 解锁（锁的是"清空视频后不能点开始"这类，不是运行中锁定）"""
        you = bool(self.lujing)
        # 开始/停止是同一个按钮，跑起来之后它就是停止按钮，任何时候都得能点
        self.a_kaishi.setEnabled(you)
        for w in (self.a_xuan_moxing, self.a_kuang_xuan, self.quyu_xiala,
                  self.a_quan_hua, self.a_xuan_ocr,
                  self.a_xuan_yanse, self.a_yanse):
            w.setEnabled(you and not self.zhengzai)

    def _shuaxin_lian_dong(self):
        huo = not self.zhengzai
        chang = self.gou_changjing.isChecked()
        self.changjing_yuzhi.setEnabled(chang and huo)
        self.jiance_jiange.setEnabled(chang and huo)

        yolo = self.gou_yolo.isChecked()
        self.zhixin_du.setEnabled(yolo and huo)
        self.leibie_shuru.setEnabled(yolo and huo)
        self.a_xuan_moxing.setEnabled(huo)
        self.moxing_xiala.setEnabled(huo)

        ocr = self.gou_ocr.isChecked()
        for w in (self.ocr_xiangsi, self.a_guolv, self.gou_youxian_chang,
                  self.a_xuan_ocr, self.ocr_xiala):
            w.setEnabled(ocr and huo)
        # 跳相似帧只在"不勾 OCR"（实时推理）时有意义
        self.gou_tiaoxiangsi.setEnabled((not ocr) and huo)

        for w in (self.gou_kuaisu, self.gou_tiaoshi, self.a_shuchu,
                  self.shuchu_shuru, self.quyu_xiala,
                  self.xuan_gensui, self.xuan_saomiao):
            w.setEnabled(huo)
        # 画面动不动只有全片扫描用得上，跟随播放时它是灰的。
        # 扫描过程中也一直能点：改完马上作用到正在跑的扫描，不用停下重来。
        self.gou_huamian_budong.setEnabled(self.xuan_saomiao.isChecked())
        self._zhuang_lian_dong()

    def _suoding(self, suoding):
        self.zhengzai = bool(suoding)
        self.a_kaishi.setText("停止" if suoding else "开始")
        self._shuaxin_lian_dong()

    # ------------------------------------------------------------------
    # 视频
    # ------------------------------------------------------------------
    def shezhi_video(self, lujing, fps, kuan, gao, zong_zhen):
        if not lujing or lujing == self.lujing:
            return
        self.lujing = lujing
        self.fps = float(fps or 0.0)
        self.kuan = int(kuan or 0)
        self.gao = int(gao or 0)
        self.zong_zhen = int(zong_zhen or 0)
        self.quyu = None
        self.quyu_wenben.setText("区域：全画面")
        self.quyu_biangeng.emit(None)
        # 换片子了：下拉回到"-- 历史区域 --"，但条目留着
        self.quyu_xiala.blockSignals(True)
        self.quyu_xiala.setCurrentIndex(0)
        self.quyu_xiala.blockSignals(False)
        self.shuchu_shuru.setText(shuchu_mulu(lujing))
        self.qingkong_jindu()
        self.zhuangtai.setText("未开始")
        self._shuaxin_lian_dong()

    def qingkong_jindu(self):
        self.jindu.setValue(0)
        self._kaishi_shike = 0.0

    def jindu_gengxin(self, zhen_hao, zong_zhen, yi_cun):
        if zong_zhen > 0:
            self.jindu.setValue(
                max(0, min(1000, int(zhen_hao / float(zong_zhen) * 1000)))
            )
        wen = f"已处理 {zhen_hao}/{zong_zhen} 帧 · 已存 {yi_cun} 张"

        # 已用时间 + 预计完成时刻
        if self._kaishi_shike > 0:
            yong = max(0.0, time.time() - self._kaishi_shike)
            wen += f" · 已用 {_haoshi_wenben(yong)}"
            sheng = max(0, int(zong_zhen) - int(zhen_hao))
            if sheng <= 0:
                wen += " · 已完成"
            elif zhen_hao >= YUJI_ZUI_SHAO_ZHEN:
                yuji = yong / float(zhen_hao) * sheng
                wancheng = time.strftime(
                    "%H:%M:%S", time.localtime(time.time() + yuji)
                )
                wen += f" · 预计 {wancheng} 完成（还需 {_haoshi_wenben(yuji)}）"
        self.zhuangtai.setText(wen)

    def zhuangtai_shezhi(self, wenben):
        self.zhuangtai.setText(wenben)

    def tiqu_yongshi(self):
        """这次跑的总用时（12:34 / 1:02:34），没开始过就给空串

        起点是点「开始」那一下记的（含模型加载，跟底栏「已用」一个口径）。
        """
        qi = float(self._kaishi_shike or 0.0)
        if qi <= 0:
            return ""
        return _haoshi_wenben(time.time() - qi)

    # ------------------------------------------------------------------
    # 参数快照
    # ------------------------------------------------------------------
    def canyu(self):
        return {
            "quyu": self.quyu,
            "changjing": self.gou_changjing.isChecked(),
            "changjing_yuzhi": self.changjing_yuzhi.value(),
            "jiance_jiange": self.jiance_jiange.value(),
            "yong_yolo": self.gou_yolo.isChecked(),
            "zhixin_du": self.zhixin_du.value() / 100.0,
            "leibie": self.leibie_shuru.text().strip(),
            "kuaisu": self.gou_kuaisu.isChecked(),
            "ocr": self.gou_ocr.isChecked(),
            "ocr_xiangsi": self.ocr_xiangsi.value() / 100.0,
            "ocr_guolv": list(self.ocr_guolv),
            "ocr_youxian_chang": self.gou_youxian_chang.isChecked(),
            "cun_tu": True,
            "tiao_xiangsi": self.gou_tiaoxiangsi.isChecked(),
            "shaizhen": self.gou_shaizhen.isChecked(),
            "doudi_zhen": self.doudi_zhen.value(),
            "yolo_jiance_jiange": self.yolo_jiance_jiange.value(),
            "huamian_budong": self.gou_huamian_budong.isChecked(),
            "tiaoshi": self.gou_tiaoshi.isChecked(),
            "shuchu": self.shuchu_shuru.text().strip(),
            "fps": self.fps,
            "kuan": self.kuan,
            "gao": self.gao,
            "zong_zhen": self.zong_zhen,
            "moxing_lu": self.moxing_lu,
            "ocr_lu": self.ocr_lu,
        }

    # ------------------------------------------------------------------
    # 选择模型 / 区域 / 目录
    # ------------------------------------------------------------------
    def _xuan_yanse_moxing(self):
        """⑨ 文字颜色提取：挑模型 YAML（要 Manga-OCR 那个）"""
        lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择文字颜色模型 YAML", "",
            "YAML 配置 (*.yaml *.yml);;所有文件 (*)",
        )
        if not lujing:
            return
        self._she_yanse_moxing(lujing)

    def _she_yanse_moxing(self, lujing, ji_ini=True):
        """摆好 ⑨ 用的模型路径 + 文字；ji_ini=False 时不往回存（载入界面那会儿用）"""
        self.yanse_moxing_lu = str(lujing or "")
        if self.yanse_moxing_lu:
            self.yanse_moxing_wenben.setText(
                "模型：" + osp.basename(self.yanse_moxing_lu)
            )
            self.yanse_moxing_wenben.setToolTip(self.yanse_moxing_lu)
        else:
            self.yanse_moxing_wenben.setText("没选模型（要 Manga-OCR 那个）")
            self.yanse_moxing_wenben.setToolTip("")
        if ji_ini:
            self._cun_tiqu_shezhi()

    def yanse_mubiao(self):
        """⑨ 这回取的是哪种颜色："wen" 文字内部 / "bian" 外圈描边"""
        an = getattr(self, "xuan_yanse_bian", None)
        return "bian" if (an is not None and an.isChecked()) else "wen"

    def _mubiao_bian_le(self, *_):
        """切了「取文字色 / 取描边色」：按钮上换个名字，顺手存进 ini"""
        se = getattr(self, "yanse_bian_se", None)
        if se is not None:
            self._she_yanse_bian_se(se, ji_ini=False)
        self._cun_tiqu_shezhi()

    def _xuan_yanse_bian_se(self):
        """⑨ 描边颜色：弹主界面「边框颜色」点开的那一个调色板

        跟主界面那个一模一样：不带透明度那一栏（alpha=False），就一个色板 +
        色条 + RGB/HSL/HSV 数字 + ASS/HTML + 取色器 + 最近用过。
        """
        yan, hao = YsgColorDialog.tiao(
            self, self.yanse_bian_se, alpha=False, biaoti="选颜色"
        )
        if not hao or yan is None:
            return
        self._she_yanse_bian_se(yan)

    def _she_yanse_bian_se(self, se, ji_ini=True):
        """摆好 ⑨ 那条描边的颜色：按钮本身当色块，上面写上色号

        ji_ini=False 时不往回存（载入界面那会儿用）。
        """
        se = QtGui.QColor(se) if se is not None else QtGui.QColor(255, 255, 255)
        se.setAlpha(255)                    # 主界面那个调色板不带透明度，一律不透明
        self.yanse_bian_se = se
        se_hao = se.name().upper()          # #RRGGBB
        # 这个按钮写的是"另一种颜色"的名字：取文字色时它是描边色，取描边色时
        # 它是文字内部色（取的那一种是从画面里认出来的，不用在这儿定）
        ming = "文字颜色" if self.yanse_mubiao() == "bian" else "描边颜色"
        self.a_yanse_bian_se.setText(f"{ming} {se_hao}")
        # 按钮底就是这条描边色：底色亮就写黑字，暗就写白字，保证看得清
        liang = (se.red() * 299 + se.green() * 587 + se.blue() * 114) / 1000.0
        se_zi = "#000000" if liang > 140 else "#FFFFFF"
        self.a_yanse_bian_se.setStyleSheet(
            _ys_ci_anniu()
            + "QPushButton {"
            + f" background-color: {se_hao}; color: {se_zi};"
            + f" border: 1px solid {se_hao};"
            + "}"
        )
        self.a_yanse_bian_se.setToolTip(
            (
                f"取文字颜色时，描边用这个颜色（{se_hao}）\n"
                if ming == "描边颜色"
                else f"取描边颜色时，文字内部用这个颜色（{se_hao}）\n"
            )
            + "点一下弹主界面「边框颜色」那个调色板"
        )
        if ji_ini:
            self._cun_tiqu_shezhi()

    def _xuan_moxing(self):
        lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择检测模型 YAML", "",
            "YAML 配置 (*.yaml *.yml);;所有文件 (*)",
        )
        if not lujing:
            return
        self._she_moxing(lujing, ji_lishi=True)

    def _she_moxing(self, lujing, ji_lishi=False):
        self.moxing_lu = lujing
        self.moxing_wenben.setText(f"已选：{osp.basename(lujing)}")
        self.moxing_wenben.setToolTip(lujing)
        if ji_lishi:
            self._ji_lishi_moxing(lujing)

    def _ji_lishi_moxing(self, lujing):
        from anylabeling.views.labeling.utils.video import _lu_yigui

        lishi = [_lu_yigui(p) for p in self._du_lishi_moxing()]
        lu = _lu_yigui(lujing)
        if lu in lishi:
            lishi.remove(lu)
        lishi.insert(0, lu)
        lishi = lishi[:MOXING_LISHI_TIAO]
        self._cun_lishi_moxing(lishi)
        self._zhuang_lishi_moxing(lishi)

    @staticmethod
    def _jiu_lishi_wenjian():
        """老版本把模型历史存在 C 盘用户目录；只用来搬一次家，搬完不再用"""
        return osp.join(osp.expanduser("~"), ".ysg_video_jiance_moxing.json")

    def _cun_lishi_moxing(self, lishi):
        """检测模型历史写进 gongzuotai.ini（绿色软件，东西都放自己目录）"""
        try:
            pei = buju_qsettings()
            pei.setValue(
                MOXING_LISHI_JIAN,
                "\n".join(str(p) for p in lishi[:MOXING_LISHI_TIAO]),
            )
            pei.sync()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：存模型历史失败 {cuowu}")

    def _du_lishi_moxing(self):
        try:
            pei = buju_qsettings()
            if pei.contains(MOXING_LISHI_JIAN):
                ming = _ini_mingdan(pei, MOXING_LISHI_JIAN) or []
            else:
                # 头一次：把 C 盘那个老 json 搬进 ini（老文件留着不动）
                from anylabeling.views.labeling.utils.video import _lu_yigui

                ming = []
                try:
                    jiu = self._jiu_lishi_wenjian()
                    if osp.exists(jiu):
                        with open(jiu, "r", encoding="utf-8") as f:
                            ming = [_lu_yigui(p) for p in (json.load(f) or [])]
                except Exception as cuowu:  # noqa
                    logger.warning(f"视频工作台：搬旧模型历史失败 {cuowu}")
                    ming = []
                if ming:
                    self._cun_lishi_moxing(ming)
            return [p for p in ming if osp.exists(p)]
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：读模型历史失败 {cuowu}")
            return []

    def _zhuang_lishi_moxing(self, lishi):
        self.moxing_xiala.blockSignals(True)
        self.moxing_xiala.clear()
        self.moxing_xiala.addItem("-- 历史模型 --", "")
        for p in lishi:
            self.moxing_xiala.addItem(osp.basename(p), p)
        self.moxing_xiala.setCurrentIndex(0)
        self.moxing_xiala.blockSignals(False)

    def _lishi_moxing(self, _xu):
        p = self.moxing_xiala.currentData()
        if p:
            self._she_moxing(p)

    def zhuang_lishi(self):
        """填历史下拉，并默认选中最近用过的那个"""
        lishi = self._du_lishi_moxing()
        self._zhuang_lishi_moxing(lishi)
        if lishi:
            self.moxing_xiala.setCurrentIndex(1)
            self._she_moxing(lishi[0])

    def _xuan_ocr(self):
        lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择 OCR 模型 YAML", "",
            "YAML 配置 (*.yaml *.yml);;所有文件 (*)",
        )
        if not lujing:
            return
        self._she_ocr(lujing, ji_lishi=True)
        self._cun_ocr_kaiguan()

    def _she_ocr(self, lujing, ji_lishi=False):
        self.ocr_lu = lujing
        self.ocr_wenben.setText(f"已选：{osp.basename(lujing)}")
        self.ocr_wenben.setToolTip(lujing)
        if ji_lishi:
            try:
                from anylabeling.views.labeling.utils.video import (
                    save_ocr_path_history,
                )

                save_ocr_path_history(lujing)
            except Exception as cuowu:  # noqa
                logger.warning(f"视频工作台：存 OCR 历史失败 {cuowu}")

    def _lishi_ocr(self, _xu):
        p = self.ocr_xiala.currentData()
        if p:
            self._she_ocr(p)
            self._cun_ocr_kaiguan()

    def zhuang_ocr_lishi(self):
        try:
            from anylabeling.views.labeling.utils.video import (
                load_ocr_path_history,
            )

            lishi = load_ocr_path_history()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：读 OCR 历史失败 {cuowu}")
            lishi = []
        self.ocr_xiala.blockSignals(True)
        self.ocr_xiala.clear()
        self.ocr_xiala.addItem("-- 历史路径 --", "")
        for p in lishi:
            self.ocr_xiala.addItem(osp.basename(p), p)
        self.ocr_xiala.setCurrentIndex(0)
        if lishi:
            # 这一句也得掐着信号放：不掐的话会触发 _lishi_ocr -> _cun_ocr_kaiguan，
            # 而这时候「启用 OCR」那个勾还没从 ini 恢复（zhuang_ocr_kaiguan 在后头跑），
            # 等于拿默认的「没勾」把 ini 盖掉 —— 重启后勾就没了。
            self.ocr_xiala.setCurrentIndex(1)
        self.ocr_xiala.blockSignals(False)
        if lishi:
            self._she_ocr(lishi[0])

    def _cun_ocr_kaiguan(self, *_):
        """OCR 这一组（启用勾 / YAML / 相似度 / 优先长文本 / 过滤规则）改一下就存进
        gongzuotai.ini，下次开软件还是这个样"""
        if not self._zhuang_wan:
            return          # 界面还在载入：这会儿的值不是用户改的，别往回存
        try:
            pei = buju_qsettings()
            pei.setValue(OCR_KAI_PEIZHI, bool(self.gou_ocr.isChecked()))
            pei.setValue(OCR_LU_PEIZHI, self.ocr_lu or "")
            pei.setValue(OCR_XIANGSI_PEIZHI, int(self.ocr_xiangsi.value()))
            pei.setValue(
                OCR_YOUXIAN_PEIZHI, bool(self.gou_youxian_chang.isChecked())
            )
            # 用换行拼成一条普通字符串存：QSettings 直接存列表会写成
            # @Variant(...) 那种怪格式，读不回来。规则里本来就可能有 | ，所以
            # 不能用 | 拼。
            pei.setValue(
                OCR_GUOLV_PEIZHI, "\n".join(str(x) for x in (self.ocr_guolv or []))
            )
            pei.sync()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：存 OCR 设置失败 {cuowu}")

    def zhuang_ocr_kaiguan(self):
        """开面板时把 OCR 这一组摆回上次的样子；没存过就用默认"""
        try:
            pei = buju_qsettings()
            kai = pei.value(OCR_KAI_PEIZHI, None)
            lu = pei.value(OCR_LU_PEIZHI, None)
            xiangsi = pei.value(OCR_XIANGSI_PEIZHI, None)
            youxian = pei.value(OCR_YOUXIAN_PEIZHI, None)
            guolv = _ini_mingdan(pei, OCR_GUOLV_PEIZHI)
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：读 OCR 设置失败 {cuowu}")
            return
        # 摆值的时候先掐掉信号：免得摆到一半就把 ini 又写回去、自己盖掉自己
        for kj in (self.gou_ocr, self.ocr_xiangsi, self.gou_youxian_chang):
            kj.blockSignals(True)
        try:
            if kai is not None:
                self.gou_ocr.setChecked(_ini_shi_bushi(kai))
            if lu:
                self._she_ocr(str(lu))
            if xiangsi is not None:
                try:
                    self.ocr_xiangsi.setValue(int(xiangsi))
                except Exception:       # noqa
                    pass
            if youxian is not None:
                self.gou_youxian_chang.setChecked(_ini_shi_bushi(youxian))
            if guolv is not None:
                self.ocr_guolv = guolv
        finally:
            for kj in (self.gou_ocr, self.ocr_xiangsi, self.gou_youxian_chang):
                kj.blockSignals(False)

    def _cun_tiqu_shezhi(self, *_):
        """①③⑤⑦ 这些选项（检测 / 场景检测 / 其它 / 怎么跑）改一下就存进
        gongzuotai.ini，下次开软件还是这个样"""
        if not self._zhuang_wan:
            return          # 界面还在载入：这会儿的值不是用户改的，别往回存
        try:
            pei = buju_qsettings()
            pei.setValue(TIQU_YOLO_KAI, bool(self.gou_yolo.isChecked()))
            pei.setValue(TIQU_ZHIXIN, int(self.zhixin_du.value()))
            pei.setValue(TIQU_LEIBIE, self.leibie_shuru.text().strip())
            pei.setValue(
                TIQU_CHANGJING_KAI, bool(self.gou_changjing.isChecked())
            )
            pei.setValue(TIQU_CHANGJING_MIN, int(self.changjing_yuzhi.value()))
            pei.setValue(TIQU_JIANCE_JIANGE, int(self.jiance_jiange.value()))
            pei.setValue(TIQU_KUAISU, bool(self.gou_kuaisu.isChecked()))
            pei.setValue(TIQU_TIAOXIANGSI, bool(self.gou_tiaoxiangsi.isChecked()))
            pei.setValue(TIQU_TIAOSHI, bool(self.gou_tiaoshi.isChecked()))
            pei.setValue(TIQU_SHAIZHEN, bool(self.gou_shaizhen.isChecked()))
            pei.setValue(TIQU_DOUDI_ZHEN, int(self.doudi_zhen.value()))
            pei.setValue(
                TIQU_YOLO_JIANCE_JIANGE, int(self.yolo_jiance_jiange.value())
            )
            pei.setValue(
                TIQU_PAOFA,
                "saomiao" if self.xuan_saomiao.isChecked() else "gensui",
            )
            pei.setValue(
                TIQU_HUAMIAN_BUDONG, bool(self.gou_huamian_budong.isChecked())
            )
            pei.setValue(TIQU_YANSE_MOXING, str(self.yanse_moxing_lu or ""))
            pei.setValue(
                TIQU_YANSE_BIAN_SE,
                QtGui.QColor(self.yanse_bian_se).name().upper(),
            )
            pei.setValue(
                TIQU_YANSE_BIAN_TOU,
                255 - QtGui.QColor(self.yanse_bian_se).alpha(),
            )
            pei.setValue(
                TIQU_YANSE_BIAN_KUAN, int(self.yanse_bian_kuan.value())
            )
            pei.setValue(TIQU_YANSE_MUBIAO, self.yanse_mubiao())
            pei.setValue(
                TIQU_QUYU_BU_ZHEMO, bool(self.gou_bu_zhemo.isChecked())
            )
            pei.sync()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：存提取设置失败 {cuowu}")

    def zhuang_tiqu_shezhi(self):
        """开面板时把 ①③⑤⑦ 那些选项摆回上次的样子；没存过的就用代码里的默认"""
        try:
            pei = buju_qsettings()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：读提取设置失败 {cuowu}")
            return

        def _kai(jian, moren):
            zhi = pei.value(jian, None)
            if zhi is None:
                return moren
            return _ini_shi_bushi(zhi)

        def _shu(jian, moren, zui_xiao, zui_da):
            zhi = pei.value(jian, None)
            if zhi is None:
                return moren
            try:
                return max(zui_xiao, min(zui_da, int(zhi)))
            except (TypeError, ValueError):
                return moren

        # 摆值之前把信号掐住：免得摆到一半又往回存（_zhuang_wan 这会儿还是
        # False 兜着，这里是双保险）
        kao = (self.gou_yolo, self.zhixin_du, self.leibie_shuru,
               self.gou_changjing, self.changjing_yuzhi, self.jiance_jiange,
               self.gou_kuaisu, self.gou_tiaoxiangsi, self.gou_tiaoshi,
               self.gou_shaizhen, self.doudi_zhen, self.yolo_jiance_jiange,
               self.xuan_gensui, self.xuan_saomiao,
               self.gou_huamian_budong, self.gou_bu_zhemo)
        for w in kao:
            w.blockSignals(True)
        try:
            self.gou_yolo.setChecked(_kai(TIQU_YOLO_KAI, True))
            self.gou_bu_zhemo.setChecked(_kai(TIQU_QUYU_BU_ZHEMO, False))
            self.zhixin_du.setValue(_shu(TIQU_ZHIXIN, 50, 1, 100))
            leibie = pei.value(TIQU_LEIBIE, None)
            if leibie is not None:
                self.leibie_shuru.setText(str(leibie))
            self.gou_changjing.setChecked(_kai(TIQU_CHANGJING_KAI, True))
            self.changjing_yuzhi.setValue(_shu(TIQU_CHANGJING_MIN, 70, 1, 100))
            self.jiance_jiange.setValue(_shu(TIQU_JIANCE_JIANGE, 1, 1, 30))
            self.gou_kuaisu.setChecked(_kai(TIQU_KUAISU, True))
            self.gou_tiaoxiangsi.setChecked(_kai(TIQU_TIAOXIANGSI, True))
            self.gou_tiaoshi.setChecked(_kai(TIQU_TIAOSHI, False))
            self.gou_shaizhen.setChecked(_kai(TIQU_SHAIZHEN, True))
            self.doudi_zhen.setValue(
                _shu(TIQU_DOUDI_ZHEN, CHUSHAI_JIAN_GE_ZHEN, 1, 60)
            )
            self.yolo_jiance_jiange.setValue(
                _shu(TIQU_YOLO_JIANCE_JIANGE, YOLO_JIANCE_JIANGE_MOREN, 1, 180)
            )
            paofa = pei.value(TIQU_PAOFA, None)
            if paofa is not None:
                if str(paofa).strip().lower() in ("saomiao", "quanpian",
                                                  "true", "1"):
                    self.xuan_saomiao.setChecked(True)
                else:
                    self.xuan_gensui.setChecked(True)
            self.gou_huamian_budong.setChecked(
                _kai(TIQU_HUAMIAN_BUDONG, False)
            )
        finally:
            for w in kao:
                w.blockSignals(False)

        # ⑨ 文字颜色提取的模型：存过的用存的，没存过就用软件自带那个 Manga-OCR
        lu = pei.value(TIQU_YANSE_MOXING, None)
        lu = str(lu).strip() if lu else ""
        if not lu:
            lu = YANSE_MOXING_MOREN if osp.isfile(YANSE_MOXING_MOREN) else ""
        self._she_yanse_moxing(lu, ji_ini=False)

        # ⑨ 取色回写时那条描边：颜色 + 透明度 + 宽度（都没存过就用出厂的白/不透/5）
        se_hao = pei.value(TIQU_YANSE_BIAN_SE, None)
        se_hao = str(se_hao).strip() if se_hao else ""
        se = QtGui.QColor(se_hao if se_hao else YANSE_BIAN_SE_MOREN)
        if not se.isValid():
            se = QtGui.QColor(YANSE_BIAN_SE_MOREN)
        se.setAlpha(
            255 - _shu(TIQU_YANSE_BIAN_TOU, YANSE_BIAN_TOU_MOREN,
                       0, YANSE_BIAN_TOU_ZUI_DA)
        )
        for w in (self.yanse_bian_kuan,):
            w.blockSignals(True)
        try:
            # 上次选的是「取文字色」还是「取描边色」：先把开关摆好，按钮上的
            # 名字才对得上
            self.xuan_yanse_wen.blockSignals(True)
            self.xuan_yanse_bian.blockSignals(True)
            try:
                if str(pei.value(TIQU_YANSE_MUBIAO, "wen") or "wen") == "bian":
                    self.xuan_yanse_bian.setChecked(True)
                else:
                    self.xuan_yanse_wen.setChecked(True)
            finally:
                self.xuan_yanse_wen.blockSignals(False)
                self.xuan_yanse_bian.blockSignals(False)
            self._she_yanse_bian_se(se, ji_ini=False)
            self.yanse_bian_kuan.setValue(
                _shu(
                    TIQU_YANSE_BIAN_KUAN, YANSE_BIAN_KUAN_MOREN,
                    0, YANSE_BIAN_KUAN_ZUI_DA,
                )
            )
        finally:
            for w in (self.yanse_bian_kuan,):
                w.blockSignals(False)

        # 上次用的检测区域：先摆好（这会儿没视频，等打开视频再往画面上套）
        qu = self.quyu_baocun()
        if qu:
            self.shezhi_quyu(qu, ji_lishi=False)

    def _kuang_xuan(self):
        """在工作台的视频画面上框选检测区域（不弹窗）"""
        if not self.lujing or self.kuan <= 0 or self.gao <= 0:
            QtWidgets.QMessageBox.warning(self, "提示", "先打开一个视频")
            return
        self.kuang_xuan_qingqiu.emit()

    def kuang_xuan_zhuangtai(self, kaishi):
        """框选开始了 / 结束了 -> 换按钮文字"""
        self.a_kuang_xuan.setText("退出框选" if kaishi else "框选区域")

    def shezhi_quyu(self, quyu, ji_lishi=True):
        """画面区框好了 -> 更新这里记的区域和文字"""
        if quyu:
            self.quyu = tuple(int(v) for v in quyu)
            x, y, w, h = self.quyu
            self.quyu_wenben.setText(f"区域：({x},{y}) {w}x{h}")
            if ji_lishi:
                self._ji_lishi_quyu(self.quyu)
            self._cun_quyu_zuihou(self.quyu)
        else:
            self.quyu = None
            self.quyu_wenben.setText("区域：全画面")
            self._cun_quyu_zuihou(None)

    def _cun_quyu_zuihou(self, qu):
        """把「这次用的区域」记进 gongzuotai.ini：下次开视频直接套回来

        清空（点「整图」）就把这条擦掉，下次不会又冒出个不该有的框。
        """
        try:
            pei = buju_qsettings()
            if qu:
                pei.setValue(QUYU_ZUIHOU_JIAN, self._quyu_yi_wen(qu))
            else:
                pei.remove(QUYU_ZUIHOU_JIAN)
            pei.sync()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：存上次的区域失败 {cuowu}")

    def quyu_baocun(self):
        """ini 里记着的上次那块区域；没有 / 读不出来给 None"""
        try:
            zhi = buju_qsettings().value(QUYU_ZUIHOU_JIAN, None)
        except Exception:      # noqa
            return None
        if zhi is None:
            return None
        return self._wen_yi_quyu(zhi)

    def zuijin_quyu(self):
        """最后一次框过的区域（画面右键「恢复框选区域」用）

        优先拿区域历史第一条 —— 点「整图」会把 QUYU_ZUIHOU_JIAN 擦掉，
        但历史那条不动，所以框过就总能找回来。历史是空的才退回 ini 里那条。
        """
        lishi = self._du_lishi_quyu()
        if lishi:
            return lishi[0]
        return self.quyu_baocun()

    def _quan_hua(self):
        # 走 shezhi_quyu：标签、ini 里记的那条一起清掉（下次不会再自动套回来）
        self.shezhi_quyu(None, ji_lishi=False)
        self.quyu_biangeng.emit(None)

    def bu_yong_zhemo(self):
        """② 那个「不使用遮罩」勾没勾：勾了 = 画面上不把框外压黑"""
        return bool(self.gou_bu_zhemo.isChecked())

    def _bu_zhemo_bian_le(self, kai):
        """「不使用遮罩」被勾上 / 取消了：叫画面重画，顺手存进 ini

        发出去的是「遮罩开不开」：勾了不使用遮罩 -> False（不涂黑）。
        """
        self.quyu_zhemo_biangeng.emit(not bool(kai))
        self._cun_tiqu_shezhi()

    # ------------------------------------------------------------------
    # 框选区域的历史（跟模型历史一个路子，存在 gongzuotai.ini 里）
    # ------------------------------------------------------------------
    @staticmethod
    def _jiu_quyu_lishi_wenjian():
        """老版本把区域历史存在 C 盘用户目录；只用来搬一次家，搬完不再用"""
        return osp.join(osp.expanduser("~"), ".ysg_video_quyu_lishi.json")

    @staticmethod
    def _quyu_yi_wen(qu):
        """区域 -> ini 里存的那串  x,y,w,h"""
        return "%d,%d,%d,%d" % tuple(int(v) for v in qu)

    @staticmethod
    def _wen_yi_quyu(wen):
        """那串 x,y,w,h -> 区域；不对就返回 None"""
        bu = [x.strip() for x in str(wen).split(",")]
        if len(bu) != 4:
            return None
        try:
            return tuple(int(v) for v in bu)
        except ValueError:
            return None

    def _cun_lishi_quyu(self, lishi):
        """区域历史写进 gongzuotai.ini（绿色软件，东西都放自己目录）"""
        try:
            pei = buju_qsettings()
            pei.setValue(
                QUYU_LISHI_JIAN,
                "\n".join(self._quyu_yi_wen(q)
                          for q in lishi[:QUYU_LISHI_TIAO]),
            )
            pei.sync()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：存区域历史失败 {cuowu}")

    def _du_lishi_quyu(self):
        try:
            pei = buju_qsettings()
            if pei.contains(QUYU_LISHI_JIAN):
                gui = [self._wen_yi_quyu(x)
                       for x in (_ini_mingdan(pei, QUYU_LISHI_JIAN) or [])]
                gui = [q for q in gui if q is not None]
            else:
                # 头一次：把 C 盘那个老 json 搬进 ini（老文件留着不动）
                gui = []
                try:
                    jiu = self._jiu_quyu_lishi_wenjian()
                    if osp.exists(jiu):
                        with open(jiu, "r", encoding="utf-8") as f:
                            for x in (json.load(f) or []):
                                if (isinstance(x, (list, tuple))
                                        and len(x) == 4):
                                    try:
                                        gui.append(tuple(int(v) for v in x))
                                    except (TypeError, ValueError):
                                        continue
                except Exception as cuowu:  # noqa
                    logger.warning(f"视频工作台：搬旧区域历史失败 {cuowu}")
                    gui = []
                if gui:
                    self._cun_lishi_quyu(gui)
            return gui[:QUYU_LISHI_TIAO]
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：读区域历史失败 {cuowu}")
            return []

    def _ji_lishi_quyu(self, quyu):
        qu = tuple(int(v) for v in quyu)
        lishi = [x for x in self._du_lishi_quyu() if x != qu]
        lishi.insert(0, qu)
        lishi = lishi[:QUYU_LISHI_TIAO]
        self._cun_lishi_quyu(lishi)
        self._zhuang_lishi_quyu(lishi)

    def _zhuang_lishi_quyu(self, lishi):
        """把历史填进下拉；不碰当前选中的区域"""
        self.quyu_xiala.blockSignals(True)
        self.quyu_xiala.clear()
        self.quyu_xiala.addItem("-- 历史区域 --", None)
        for x, y, w, h in lishi:
            self.quyu_xiala.addItem(f"{x},{y}  {w}x{h}", (x, y, w, h))
        self.quyu_xiala.setCurrentIndex(0)
        self.quyu_xiala.blockSignals(False)

    def zhuang_quyu_lishi(self):
        self._zhuang_lishi_quyu(self._du_lishi_quyu())

    def _lishi_quyu(self, xu):
        """从历史里选了一条 -> 直接套到画面上"""
        if xu <= 0:
            return
        qu = self.quyu_xiala.itemData(xu)
        if not qu:
            return
        self.shezhi_quyu(qu, ji_lishi=False)
        self.quyu_biangeng.emit(self.quyu)

    def _bian_guolv(self):
        try:
            from anylabeling.views.labeling.utils.video import (
                OcrFilterDialog,
                load_ocr_filter_rules,
            )

            if not self.ocr_guolv:
                self.ocr_guolv = list(load_ocr_filter_rules() or [])
            dlg = OcrFilterDialog(self, self.ocr_guolv)
            if dlg.exec_():
                self.ocr_guolv = list(dlg.get_rules() or [])
                logger.info(f"视频工作台：OCR 过滤规则 {len(self.ocr_guolv)} 条")
                self._cun_ocr_kaiguan()
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：过滤规则打不开 {cuowu}")
            QtWidgets.QMessageBox.warning(self, "提示", f"打不开：{cuowu}")

    def _xuan_shuchu(self):
        qi = self.shuchu_shuru.text().strip() or osp.expanduser("~")
        mulu = QtWidgets.QFileDialog.getExistingDirectory(
            self, "选择输出目录", qi
        )
        if mulu:
            self.shuchu_shuru.setText(mulu)

    # ------------------------------------------------------------------
    # 提取完提示音
    # ------------------------------------------------------------------
    def _xuan_tishiyin(self):
        """挑一个 WAV 当「提取完成」的提示音"""
        qi = self.tishiyin_shuru.text().strip()
        if not qi or not osp.exists(qi):
            qi = TISHIYIN_MOREN
        lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择提示音（WAV）", osp.dirname(qi) or qi,
            "WAV 音频 (*.wav);;所有文件 (*)",
        )
        if lujing:
            self.tishiyin_shuru.setText(lujing)
            self._cun_tishiyin()

    def _shuaxin_tishiyin_wenben(self):
        """底下那行小字：选的文件在不在，一眼能看出来"""
        lu = self.tishiyin_shuru.text().strip()
        if not lu:
            self.tishiyin_wenben.setText("还没选提示音文件 —— 跑完不会响")
        elif osp.exists(lu):
            self.tishiyin_wenben.setText("找到：" + osp.basename(lu))
        else:
            self.tishiyin_wenben.setText("找不到这个文件：" + lu)

    def _cun_tishiyin(self, *_):
        """勾了 / 改了路径就立刻存进 gongzuotai.ini，下次开软件还在"""
        self._shuaxin_tishiyin_wenben()
        try:
            pei = buju_qsettings()
            pei.setValue(TISHIYIN_KAI_PEIZHI, bool(self.gou_tishiyin.isChecked()))
            pei.setValue(TISHIYIN_PEIZHI, self.tishiyin_shuru.text().strip())
            pei.sync()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：存提示音设置失败 {cuowu}")

    def zhuang_tishiyin(self):
        """开面板时把上次的提示音设置摆回去；没存过就用默认那条"""
        kai = True
        lu = TISHIYIN_MOREN
        try:
            pei = buju_qsettings()
            zhi = pei.value(TISHIYIN_KAI_PEIZHI, None)
            if zhi is not None:
                kai = str(zhi).strip().lower() in ("true", "1", "yes", "是")
            zhi = pei.value(TISHIYIN_PEIZHI, None)
            if zhi is not None:
                lu = str(zhi)
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：读提示音设置失败 {cuowu}")
        self.gou_tishiyin.setChecked(kai)
        self.tishiyin_shuru.setText(lu)
        self._shuaxin_tishiyin_wenben()

    def bo_wancheng_tishiyin(self):
        """提取跑完叫一声：开着开关、文件也在 才播（异步，不卡界面）"""
        if not self.gou_tishiyin.isChecked():
            return
        lu = self.tishiyin_shuru.text().strip()
        if not lu or not osp.exists(lu):
            logger.warning(f"视频工作台：提示音文件找不到，没播 {lu}")
            return
        try:
            import winsound

            winsound.PlaySound(lu, winsound.SND_FILENAME | winsound.SND_ASYNC)
            logger.info(f"视频工作台：跑完提示音 {osp.basename(lu)}")
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：提示音放不出来 {cuowu}")

    # ------------------------------------------------------------------
    # 开始 / 停止
    # ------------------------------------------------------------------
    def _dian_kaishi(self):
        if self.zhengzai:
            self.tingzhi_qingqiu.emit()
            return

        if not self.lujing:
            QtWidgets.QMessageBox.warning(self, "提示", "先打开一个视频")
            return
        if not self.gou_yolo.isChecked() and not self.gou_changjing.isChecked():
            QtWidgets.QMessageBox.warning(
                self, "提示", "「启用检测」和「场景检测」至少勾一个"
            )
            return
        if self.gou_yolo.isChecked() and not self.moxing_lu:
            QtWidgets.QMessageBox.warning(
                self, "提示", "先选检测模型的 YAML"
            )
            return
        if self.gou_ocr.isChecked() and not self.ocr_lu:
            QtWidgets.QMessageBox.warning(
                self, "提示", "勾了 OCR，就得先选 OCR 模型的 YAML"
            )
            return
        if not self.shuchu_shuru.text().strip():
            QtWidgets.QMessageBox.warning(self, "提示", "先选输出目录")
            return

        paofa = "gensui" if self.xuan_gensui.isChecked() else "saomiao"
        self._kaishi_shike = time.time()
        self.kaishi_qingqiu.emit(paofa)
