# -*- coding: utf-8 -*-
"""视频工作台（打开视频后进入的界面）

界面结构：
    顶部    文件名 + 分辨率/帧率信息 + 右上角功能按钮
    中间    视频画面（左） + 参数区（右）      两块之间可拖拽
    底部    时间轴（刻度尺 + 音频波形 + 播放头）  与上面之间可拖拽

播放内核：
    画面 = OpenCV 逐帧读取（能画检测框、能直接喂模型、能逐帧步进）
        取帧线程只把"最新一帧"放在一个格子里，主线程定时来取走。
        不逐帧往主线程扔大图 —— 那样事件队列会越堆越长，帧率掉一半
        且画面越放越延迟。现在主线程慢了就自然丢帧，时间轴不出错。
        缩放和 BGR->RGB 都在取帧线程里做完，主线程只负责贴图。
        播放时临时把系统定时器精度提到 1ms（不然 msleep 会多睡十几毫秒，
        画面会一帧帧变慢，看着像慢动作）。
    声音 = Qt 播放器只出声不出画（mp4 内嵌音轨 / 外挂 wav 都能播）
    波形 = ffmpeg 把音轨解成 8kHz 单声道，算每毫秒的振幅包络
        解析时每块之间会歇一下（JIE_LIU_HAO_MIAO），不然十几秒内
        一个核被吃满，打开视频的头几秒画面会卡。

入口：文件 -> 打开视频文件
"""

import bisect
import ctypes
import ctypes.wintypes
import json
import math
import os
import os.path as osp
import re
import shutil
import struct
import subprocess
import time
import unicodedata
from collections import OrderedDict

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.widgets.color_dialog import YsgColorDialog
from anylabeling.views.labeling.widgets.video_infer_panel import (
    CAOWEI_SHU,
    YANSE_KUANG,
    YANSE_KUANG_ZI,
    YANSE_ZIMU,
    YANSE_ZIMU_BIAN_A,
    YANSE_ZIMU_BIAN_B,
    YANSE_ZIMU_QIU,
    YANSE_ZIMU_XUAN,
    YANSE_ZIMU_ZAI,
    YANSE_ZIMU_ZI,
    YANSE_ZIMU_ZI_AN,
    YANSE_ZIMU_LIANG,
    ZIMU_GAO_MOREN,
    ZIMU_GAO_ZUI_XIAO,
    ZIMU_GAO_ZUIDA,
    ZIMU_TOUMING_DU,
    SaomiaoXiancheng,
    ShezhiMianban,
    TuiliXiancheng,
    YangshiBianjiDialog,
    YangshiGuanliDialog,
    ZhenChuli,
    ZimuMianban,
    ZimuBianjiMianban,
    buju_qsettings,
    du_zidonghua_peizhi,
    ms_tou_zhen,
    qing_kong_shuchu,
    wen_shi_fou,
    xie_zidonghua_peizhi,
    zhen_tou_ms,
    zimu_charu_weizhi,
)
from anylabeling.views.labeling.widgets.video_work_search import (
    SuoSuoDialog,
    XuanZeDialog,
)
from anylabeling.views.labeling.widgets.video_work_styles import (
    du_ku as yangshiku_du,
    lie_ku as yangshiku_lie,
    que_bao_moren_ku as yangshiku_que_bao,
)

try:
    from PyQt5.QtMultimedia import QMediaContent, QMediaPlayer

    _YOU_YINPIN = True
except Exception:  # noqa
    _YOU_YINPIN = False


# =====================================================================
# 用户可调参数（只改这一段）
# =====================================================================
ZHUTI = "light"                   # 界面主题：dark 深色 / light 浅色
SHIJIANZHOU_GAO = 130             # 时间轴（波形）初始高度，之后可以拖着改
SUOFANG_ZUIDA = 500.0             # 时间轴最大放大倍数（1 = 整条铺满）
SUOFANG_ZUI_XIAO = 1.0            # 时间轴最小放大倍数（1 = 整条铺满）
SUOFANG_MOREN = 15.0              # 打开视频时时间轴的默认放大倍数（1 = 整条铺满，字幕块会缩成一小条看不清）
BO_CAN_YANG_LV = 8000             # 波形解码采样率（单声道）
BO_HAO_MIAO = 1                   # 波形每格 = 多少毫秒（越细越清晰、越费内存）
JIE_LIU_HAO_MIAO = 12             # 解析音频时每块之间歇多少毫秒（0 = 不歇）
BO_WANCHENG_MIAO = 1200           # 波形解完后"波形就绪"在带上停留多久（毫秒）
BO_ZHONG_GAO = 1                  # 波形带中线的粗细（像素）
BEISU_LIEBIAO = [                     # 倍速下拉里可选的倍速（跟 Arctime 一样，从快到慢排）
    4.0, 2.5, 2.0, 1.75, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25,
]
MO_REN_BEISU = 1.0                # 打开视频时的默认倍速
BEISU_KUANG_KUAN = 56             # 倍速框宽度：嫌框大就往小改（比如 48），字被裁就往大改（比如 62）
MO_REN_YINLIANG = 70              # 默认音量 0-100
JINGYIN = False                   # 是否静音启动
FANGXIANG_JIAN_GE_MIAO = 0.5      # 方向键：隔这么久没按就当新的一串，重新从当前位置起步
DINGWEI_SHOUWEI_MIAO = 1.0        # 定位守卫：等这么久还没等到要的那一帧，就当它不会来了，别再拦着
GUNDONG_BU_BI = 0.1               # 时间轴上滚一格滚轮，视野往左右挪多少（占一屏的比例）
BO_FANGDA_MOREN = 1.0             # 波形振幅缩放：1 = 原样，越大波形越饱满
BO_FANGDA_ZUI_XIAO = 0.2          # 波形振幅缩放最小倍数
BO_FANGDA_ZUIDA = 50.0            # 波形振幅缩放最大倍数
QUYU_SHOU_RONG = 6                # 检测区域框「抓边」的容差（屏幕像素）：鼠标离框线这么近
                                  # 就算抓住了那条边 / 那个角，拖着就能改大小（嫌难点就加大）
QUYU_ZUI_XIAO = 16                # 拖检测区域时最小留多大（视频原始像素），别拖成一条线
YANSE_QUYU = "#00E5FF"            # 检测区域框颜色（在视频画面上框选时）
YANSE_ZHEMO = "#FF8A00"           # 字幕遮罩（\clip）框颜色，跟检测区域区分开
YANSE_DINGWEI = "#FFC800"         # 拖放模式：锚点方块的颜色（选中的那条）
# 拖放模式：画面上别的行（没选中的）锚点方块的颜色，照 AEG 的
# Lines Primary rgb(187,0,0)（src/libresrc/default_config.json 的 Visual Tools）
YANSE_DINGWEI_TA = "#BB0000"
DINGWEI_KUAI_BAN = 8              # 锚点方块半边长（像素）
YANSE_SHILIANG = "#00C8FF"        # 遮盖矢量图：选中时的框和 8 个手柄的颜色
SHILIANG_SHOU_BAN = 3             # 手柄方块半边长（像素）
SHILIANG_SHOU_BAN_JIA = 3         # 认手柄时再放宽几个像素（太小不好按）
YANSE_CHONGDIE = "#FFC107"        # 字幕块摞在一起时，时间轴顶端那个 L 形标记的颜色
CHONGDIE_L_GAO = 26               # 那个 L 形标记的竖线往上竖多高（竖到时间轴的刻度条里）
CHONGDIE_SHEN_ALPHA = 75          # 摞在一起的那一段压深多少（0-255，越大越深）
ZIMU_LIEBIAO_GAO = 280            # 「字幕列表」被换到下方时，那一栏的初始高度
WEIZHI_PEIZHI_JIAN = "jiemian/liebiao_zai_xia"   # 记住"谁在下面"用的配置项名
JIEMIAN_ZHENGGE_JIAN = "jiemian/chuangkou_weizhi"    # 记住窗口位置 + 大小
JIEMIAN_TAB_JIAN = "jiemian/tab_ye"                  # 记住右侧停在哪个标签页
JIEMIAN_BILI_JIAN = "jiemian/fenlan_bili2"           # 记住各处拖的分栏位置
                                                     # （2：改成「左列整列画面」之后
                                                     #  老存的位置对不上，换一把新键）
JIEMIAN_ZUOYOU_DUO = "jiemian/zuoyou_tuoguo"         # 左右大分栏你自己拖过没有
JIEMIAN_PUMAN_JIAN = "jiemian/huamian_puman"         # 记住「画面铺满整列」还是「画面在上栏」
JIEMIAN_SI_CENG_JIAN = "jiemian/si_ceng_bili"        # 记住四层布局里各层拖过的高度
JIEMIAN_CANG_KUANG = "jiemian/quyu_cang_kuang"       # 记住选区那条虚线框藏没藏
JIEMIAN_YINLIANG = "jiemian/yinliang"                # 记住音量滑块拉到多少
JIEMIAN_SUOFANG_JIAN = "jiemian/shijianzhou_suofang"  # 记住时间轴的放大倍数
JIEMIAN_MEIHANG_GAO = "jiemian/meihang_gao"          # 记住字幕块每行多高
JIEMIAN_BO_FANGDA = "jiemian/bo_fangda"              # 记住波形振幅放大倍数
JIEMIAN_ZIMU_TIAO_JIAN = "jiemian/zimu_tiao"         # 记住画面下方那条独立字幕条开不开
JIEMIAN_GEN_TIAO = "jiemian/gen_tiao"                # 记住「选中字幕时画面跟着跳」开关
JIEMIAN_SHISHI_GUN = "jiemian/shishi_gun"            # 记住「时间轴实时滚动」开关
JIEMIAN_BOFANGTOU_XUANZHONG = "jiemian/bofangtou_xuanzhong"  # 记住「播放头选中」开关
JIEMIAN_HEBING_YUZHI = "jiemian/shuohua_hebing"      # 记住⑨分说话人的「合并阈值」
JIEMIAN_FENZU_GUIZE = "jiemian/shuohua_fenzu_guize"  # 记住⑨分说话人用哪条「分组规则」
JIEMIAN_XINJIAN_XUANZHONG = "jiemian/xinjian_zimu_xuanzhong"  # 记住「建完字幕块顺手选中它」
JIEMIAN_SUOLVETU = "jiemian/shijianzhou_suolvetu"   # 记住时间轴上「显示缩略图」开没开
JIEMIAN_CANG_SHIPIN = "jiemian/ceng_cang_shipin"     # 记住「隐藏视频区域」开没开
JIEMIAN_CANG_LIEBIAO = "jiemian/ceng_cang_liebiao"   # 记住「隐藏字幕列表」开没开
JIEMIAN_CANG_BIANJI = "jiemian/ceng_cang_bianji"     # 记住「隐藏字幕编辑区」开没开
JIEMIAN_CANG_ZHOU = "jiemian/ceng_cang_shijianzhou"  # 记住「隐藏时间轴」开没开
JIEMIAN_BIANJI_HUAN = "jiemian/bianji_huan_zhou"     # 记住「字幕编辑区和时间轴互换」开没开
JIEMIAN_CENG_SHUN = "jiemian/ceng_shun"              # 记住三块区域从上到下的排列（如 lie,bian,zhou）
JIEMIAN_SHIPIN_YOU = "jiemian/shipin_zai_you"        # 记住视频列在右边（1）还是左边（0）
JIEMIAN_TIANZI = "jiemian/tianzi"                     # 记住田字布局（左列画面+时间轴）开没开
JIEMIAN_TIANZI_BILI = "jiemian/tianzi_bili"           # 记住田字下排左右两块的宽度
JIEMIAN_TIANZI_SHANG = "jiemian/tianzi_shang"         # 记住田字上排左右两块的宽度
JIEMIAN_TIANZI_XIA_GAO = "jiemian/tianzi_xia_gao"     # 旧版田字里时间轴那块的高度（留着兼容老配置）
JIEMIAN_TIANZI_XIAN = "jiemian/tianzi_xian"           # 田字四条线：上竖线,下竖线,左横线,右横线（像素）
# 「块间隔帧」：A / D / T 贴边对齐时留出的帧数。正数 = 往左（时间更早），
# 负数 = 往右（时间更晚），0 = 可丁可卯贴上去（老行为）
JIEMIAN_JIANGE_A = "dazhou/jiange_a"                  # A：本块尾贴下一块头时留几帧
JIEMIAN_JIANGE_D = "dazhou/jiange_d"                  # D：本块头贴上一块尾时留几帧
JIEMIAN_JIANGE_T = "dazhou/jiange_t"                  # T：下一块头贴本块尾时留几帧
# 四块区域：内部名 / 右键菜单上那一行字 / 记在 gongzuotai.ini 的哪一项
CENG_CANG_JIAN = (
    ("shipin", "隐藏视频区域", JIEMIAN_CANG_SHIPIN),
    ("liebiao", "隐藏字幕列表", JIEMIAN_CANG_LIEBIAO),
    ("bianji", "隐藏字幕编辑区", JIEMIAN_CANG_BIANJI),
    ("zhou", "隐藏时间轴", JIEMIAN_CANG_ZHOU),
)
CHEXIAO_ZUIDA = 100               # 撤销栈最多留几版（照 AEG 的 Limits/Undo Levels）
CHEXIAO_HEBING_MIAO = 1.5         # 同一类动作连着做，隔这么近就算一笔（长按挪块不刷爆栈）
ZIMU_HOUZHUI = (".srt", ".ass", ".ssa")   # 认得的字幕文件后缀（拖进窗口就载入）
SHIPIN_HOUZHUI = (                        # 认得的视频文件后缀（拖进窗口就换片）
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv", ".wmv",
    ".ts", ".asf", ".mpg", ".mpeg",
)
ZIMU_TIAO_GAO = 34                # 画面下方那条字幕对照条的高度
ZIMU_TIAO_ZIHAO = 15              # 字幕对照条的字号
XINJIAN_ZIMU_MS = 3000            # 新建字幕块多长（毫秒）：按回车建空白块、插入行都用它
#                                  （AEG 那边 Default Duration 默认也是 3000）
# 按住 J 拉范围时那条预览框的颜色：橘黄，跟已经存在的蓝色字幕块一眼分得开
JIAN_QU_YANSE = "#F07427"
# 关掉的轨道：块还画（能点能改），只是整块变灰，跟开着的蓝块一眼分得开
GUAN_HANG_DI = "#6e6e73"
GUAN_HANG_BIAN = "#3a3a3c"
ZIDONG_BAOCUN_MIAO = 60           # 自动保存间隔（秒）：隔这么久、字幕又变过，就存一份带时间戳的进「自动保存」
ZIDONG_BAOCUN_JIA = "自动保存"     # 自动保存文件夹名（跟字幕文件建在同一层）
ZIDONG_BEIFEN_JIA = "自动备份"     # 自动备份文件夹名（跟字幕文件建在同一层）
HUA_ZIMU_JIZHUN = (1280, 720)     # 没打开 ASS（比如 SRT）时的基准分辨率：字号、位置都按它的比例缩放
HUA_ZIMU_ZIHAO = 46.0             # 没打开 ASS 时画面里字幕的字号（按上面的基准分辨率算）
HUA_ZIMU_BEI_JIAO = 30.0          # 没打开 ASS 时字幕离画面底部 / 左右的距离（按基准分辨率算）
HUA_ZIMU_FANGDA = 16              # 画字幕时先把字放大这么多倍再缩回来（字号只能取整数，放大再缩才够准）
SHIPIN_FILTER = (
    "视频文件 (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.flv *.wmv "
    "*.ts *.asf *.mpg *.mpeg);;所有文件 (*)"
)
# ---- 时间轴切片（把「拖拽ass来对视频进行截图…」那个脚本集成进来）----
QIEPIAN_MOSHI_ZHONG = "zhong"       # 中间值模式：每条字幕截 1 张（取开始/结束的中点）
QIEPIAN_MOSHI_QIANHOU = "qianhou"   # 前后轴模式：每条截 2 张（开始、结束各一张）
QIEPIAN_JIA_ZHONG = "中间值切片"      # 中间值模式的输出文件夹名
QIEPIAN_JIA_QIAN = "前轴切片"         # 前后轴模式「开始点」的输出文件夹名
QIEPIAN_JIA_HOU = "后轴切片"          # 前后轴模式「结束点」的输出文件夹名
# VideoSubFinder 的文件名尾巴（跟脚本里那串一致，方便沿用老流程）
QIEPIAN_WENJIAN_WEI = "_0000007841440029614401080"
# 切片取帧：要的那一帧比手上这帧往后不超过这么多帧，就一帧帧 grab 过去；
# 超了、或者要往回，才做一次定位（定位 = 从关键帧重解，很贵）
QIEPIAN_TUI_JIN_ZHEN = 240
# 时间微调的几种模式（左边给界面看，右边是存进 ini 的值，跟脚本里的字符串一致）
QIEPIAN_WEITIAO = (
    ("延后 N 帧", "delay_frames"),
    ("提前 N 帧", "advance_frames"),
    ("延后 N 秒", "delay_seconds"),
    ("提前 N 秒", "advance_seconds"),
)
QIEPIAN_PEI = "qiepian/"            # 切片设置记在 ini 里的项名前缀
QIEPIAN_YANSE_DIAN = "#C060FF"      # 预览切片点：字幕块里那根紫线
# =====================================================================


B = QtWidgets.QStyle     # 按钮图标用 Qt 自带的标准图标编号


# ---------------------------------------------------------------------
# 配色
# ---------------------------------------------------------------------
_YANSE_AN = {
    "zhuse": "#0A84FF",
    "zhuse_hover": "#409CFF",
    "beijing": "#1c1c1e",
    "beijing2": "#2c2c2e",
    "mian": "#2c2c2e",
    "mian_hover": "#3a3a3c",
    "mian_anxia": "#48484a",
    "biankuang": "#3a3a3c",
    "biankuang_liang": "#48484a",
    "wenzi": "#f5f5f7",
    "wenzi_ci": "#aeaeb2",
    "gundong": "#48484a",
    "gundong_hover": "#636366",
    "hong": "#FF453A",
    "juzi": "#FF9F0A",
    "qing": "#30D158",
    "bo": "#c7c7cc",
    "bo_zhong": "#373839",
    "bo_di": "#1c1c1e",
}

_YANSE_LIANG = {
    "zhuse": "#0071e3",
    "zhuse_hover": "#0077ED",
    "beijing": "#ffffff",
    "beijing2": "#F9F9F9",
    "mian": "#f5f5f7",
    "mian_hover": "#e5e5e5",
    "mian_anxia": "#d5d5d5",
    "biankuang": "#E5E5E5",
    "biankuang_liang": "#d2d2d7",
    "wenzi": "#1d1d1f",
    "wenzi_ci": "#86868b",
    "gundong": "#c1c1c1",
    "gundong_hover": "#a8a8a8",
    "hong": "#FF453A",
    "juzi": "#FF9F0A",
    "qing": "#30D158",
    "bo": "#9aa0a6",
    "bo_zhong": "#F0F0F1",
    "bo_di": "#ffffff",
}


def _ys():
    return _YANSE_AN if ZHUTI == "dark" else _YANSE_LIANG


def _shijian_wenben(ms, fps=0.0):
    """毫秒 -> 时:分:秒:帧"""
    ms = max(0, int(ms or 0))
    zong_miao = ms // 1000
    zhen = _ms_zhen(ms, fps) % max(1, int(round(fps or 0) or 1))
    if not fps or fps <= 0:
        zhen = 0
    h, r = divmod(zong_miao, 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{zhen:02d}"


def _ms_zhen(ms, fps):
    """毫秒 -> 帧号（照抄 AEG 的 FrameAtTime(毫秒, EXACT)）

    源码：Aegisub-main/libaegisub/common/vfr.cpp 第 197 行起。播放头在第几帧
    走的就是"默认（EXACT）"这条路 —— src/video_controller.cpp 第 192 行的
    FrameAtTime(start_ms + 播放过去的时间)，类型没给，默认就是 EXACT。

        EXACT(t) = 最大的 n 使 timecodes[n] <= t
                 = ceil((t + 1) * fps / 1000) - 1

    （timecodes[n] = n * 1000 / fps 向下截断，见 vfr.cpp 第 144 行。那个 +1
      是"截断"逼出来的：int(n * 1000 / fps) <= t 等价于 n * 1000 / fps < t + 1）

    它跟"四舍五入"不是一回事：1429 / 30 这种除不尽的帧长，同一个毫秒四舍
    五入给 1430，AEG 给 1429 —— "AEG 显示 1429、我们显示 1428"就是这么来的。
    帧率不知道就给 0。
    """
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return 0
    k = int(math.ceil((max(0, int(ms or 0)) + 1) * fps / 1000.0))
    return max(0, k - 1)


def _zhen_ms(zhen, fps):
    """帧号 -> 毫秒（照抄 AEG 的 TimeAtFrame，定位 / 播放头用）

    源码：Aegisub-main/libaegisub/common/vfr.cpp 第 225 行起的默认（EXACT）
    分支 —— 帧率固定时就是 timecodes[帧号] = 帧号 * 1000 / fps（向下截断）。

    末了再收 1 毫秒：除不尽时（1429 / 30 = 47633.33…）这个值比那一帧真正的
    开头小一丁点，mpv 会落到前一帧上（界面写 1429，画面是 1428）。收 1 毫秒
    正好落进这一帧里头，而按 EXACT 认回来还是这一帧，不会跨到下一帧去。
    帧率不知道就给 0。
    """
    try:
        fps = float(fps or 0.0)
    except (TypeError, ValueError):
        fps = 0.0
    if fps <= 0:
        return 0
    return max(0, int(max(0, int(zhen)) * 1000.0 / fps) + 1)


def _shijian_zhen_wenben(ms, zhen):
    """底栏那个时间显示，照 Aegisub 的视频窗时间框：

        `0:40:08.666 - 72260`

    前面是 时:分:秒.毫秒，后面跟当前帧号，中间空格 - 空格。
    时间码和帧号都是 Aegisub 原样的写法。
    """
    ms = max(0, int(ms or 0))
    h, r = divmod(ms // 1000, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}.{ms % 1000:03d} - {max(0, int(zhen or 0))}"


def _zhen_tu_huan(zhen_rgb):
    """cv2 RGB ndarray -> QImage（缩放和转色已在取帧线程做完，这里只包装）"""
    if zhen_rgb is None:
        return QtGui.QImage()
    h, w = zhen_rgb.shape[:2]
    if w <= 0 or h <= 0:
        return QtGui.QImage()
    return QtGui.QImage(
        zhen_rgb.data, w, h, zhen_rgb.strides[0], QtGui.QImage.Format_RGB888
    ).copy()


# ---------------------------------------------------------------------
# 样式
# ---------------------------------------------------------------------
class _JunfenTabBar(QtWidgets.QTabBar):
    """标签均分整条标签栏的宽度

    Qt 只把标签栏摆到"标签刚好放得下"那么宽（宽度取 sizeHint），右栏窄的时候
    右边会空出一大块，标签也各自按文字长短缩着排。这里直接报"跟右栏一样宽"，
    Qt 给的宽度就是整条右栏，标签再按数量均分。
    """

    def sizeHint(self):
        da = super().sizeHint()
        zhu = self.parentWidget()
        if zhu is None:
            return da
        return QtCore.QSize(zhu.width(), da.height())

    def tabSizeHint(self, i):
        da = super().tabSizeHint(i)
        jun = self.width() // max(1, self.count())
        return QtCore.QSize(max(da.width(), jun), da.height())


# 编辑区里所有输入框（单行框 / 下拉框 / 数字框）统一的内容高度：照 AEG 那样
# 一排框高低对齐。改这一个数，整片界面的输入框一起变。
SHURU_GAO = 22


def _yangshi_quanju():
    c = _ys()
    return f"""
    QDialog#YsgVideoWork {{
        background-color: {c['beijing']};
    }}
    QDialog#YsgVideoWork QLabel {{
        color: {c['wenzi']};
        background: transparent;
    }}
    QFrame#YsgPreview, QFrame#YsgTimeline, QFrame#YsgPanel {{
        background-color: {c['beijing']};
        border: 1px solid {c['biankuang']};
        border-radius: 8px;
    }}
    QFrame#YsgPreviewFooter, QFrame#YsgTimelineBar {{
        background-color: {c['beijing2']};
        border: none;
    }}
    QLabel#YsgMeta {{
        color: {c['wenzi_ci']};
        font-size: 12px;
    }}
    QDialog#YsgVideoWork QCheckBox {{
        color: {c['wenzi']};
        font-size: 12px;
        background: transparent;
    }}
    QLabel#YsgPanelTitle {{
        color: {c['wenzi']};
        font-size: 13px;
        font-weight: 600;
    }}
    QLabel#YsgTimeNow {{
        color: {c['zhuse']};
        font-family: Consolas, monospace;
        font-size: 11px;
        font-weight: 700;
    }}
    QLabel#YsgHint {{
        color: {c['wenzi_ci']};
        font-size: 12px;
    }}
    QLabel#YsgZimuTiao {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang']};
        border-radius: 6px;
        font-size: {ZIMU_TIAO_ZIHAO}px;
        padding: 0 12px;
    }}
    QComboBox {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 22px 3px 8px;
        font-size: 12px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QComboBox:focus {{
        border: 1px solid {c['zhuse']};
    }}
    QLineEdit {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QLineEdit:disabled {{ color: {c['wenzi_ci']}; }}
    QSpinBox, QDoubleSpinBox {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 4px;
        font-size: 12px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QSpinBox:disabled, QDoubleSpinBox:disabled {{ color: {c['wenzi_ci']}; }}
    QComboBox QLineEdit {{
        background: transparent;
        border: none;
        border-radius: 0;
        padding: 0;
        min-height: 0px;
        max-height: 16777215px;
    }}
    QComboBox::drop-down {{
        border: none;
        width: 18px;
    }}
    QComboBox::down-arrow {{
        image: url(:/images/images/caret-down.svg);
        width: 9px;
        height: 14px;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang']};
        selection-background-color: {c['zhuse']};
        selection-color: #ffffff;
        outline: none;
    }}
    QScrollBar#YsgShijianZhouTiao:horizontal {{
        border: none;
        background-color: {c['beijing2']};
        height: 8px;
        margin: 0;
    }}
    QScrollBar#YsgShijianZhouTiao::handle:horizontal {{
        background-color: {c['gundong']};
        min-width: 20px;
        border-radius: 4px;
    }}
    QScrollBar#YsgShijianZhouTiao::handle:horizontal:hover {{
        background-color: {c['gundong_hover']};
    }}
    QScrollBar#YsgShijianZhouTiao::add-line:horizontal,
    QScrollBar#YsgShijianZhouTiao::sub-line:horizontal {{
        width: 0;
        border: none;
        background: transparent;
    }}
    QScrollBar#YsgShijianZhouTiao::add-page:horizontal,
    QScrollBar#YsgShijianZhouTiao::sub-page:horizontal {{
        background: transparent;
    }}
    QTabWidget#YsgRightTabs::pane {{
        border: none;
        background-color: {c['beijing']};
    }}
    QTabWidget#YsgRightTabs QTabBar::tab {{
        background-color: {c['beijing2']};
        color: {c['wenzi_ci']};
        border: 1px solid {c['biankuang']};
        border-bottom: none;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
        padding: 7px 10px;
        font-size: 12px;
        margin-right: 2px;
    }}
    QTabWidget#YsgRightTabs QTabBar::tab:hover:!selected {{
        background-color: {c['mian_hover']};
        color: {c['wenzi']};
    }}
    QTabWidget#YsgRightTabs QTabBar::tab:selected {{
        background-color: {c['beijing']};
        color: {c['zhuse']};
        font-weight: 600;
        border-color: {c['biankuang_liang']};
    }}
    QTabWidget#YsgRightTabs QTabBar::tab:selected:hover {{
        background-color: {c['beijing']};
        color: {c['zhuse']};
    }}
    QTabWidget#YsgRightTabs QTabBar::tab:disabled {{
        color: {c['wenzi_ci']};
    }}
    QSplitter::handle {{ background-color: transparent; border-radius: 3px; }}
    QSplitter::handle:horizontal {{ width: 9px; }}
    QSplitter::handle:vertical {{ height: 9px; }}
    QSplitter::handle:hover {{ background-color: {c['zhuse']}; }}
    QWidget#YsgShangXiaGang {{ background-color: transparent; border-radius: 3px; }}
    QWidget#YsgShangXiaGang:hover {{ background-color: {c['zhuse']}; }}
    """


def _ys_tubiao():
    c = _ys()
    # 图标固定压在浅色小方块上 —— 系统标准图标是深色的，
    # 给个浅底才不会在深色主题里糊成一片
    return f"""
    QPushButton {{
        background-color: #ffffff;
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 4px;
        font-size: 12px;
        min-width: 22px;
        max-width: 22px;
        min-height: 22px;
        max-height: 22px;
        padding: 0px;
    }}
    QPushButton:hover {{
        background-color: {c['mian_hover']};
        border-color: {c['zhuse']};
    }}
    QPushButton:checked {{
        background-color: #ffffff;
        border: 2px solid {c['zhuse']};
    }}
    QPushButton:pressed {{ background-color: {c['mian_anxia']}; }}
    QPushButton:disabled {{
        background-color: {c['beijing2']};
        color: {c['wenzi_ci']};
        border-color: {c['biankuang']};
    }}
    """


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
        padding: 0 14px;
        min-height: 32px;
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
        font-size: 13px;
        padding: 0 14px;
        min-height: 32px;
    }}
    QPushButton:hover {{ background-color: {c['mian_hover']}; }}
    QPushButton:disabled {{
        color: {c['wenzi_ci']};
        border-color: {c['biankuang']};
    }}
    """


def _ys_ci_anniu_xiao():
    """视频底栏用的小号文字按钮（打开字幕 / 保存字幕）

    底栏那行控件都只有 22px 高，用普通按钮（32px）会整条撑高。
    """
    c = _ys()
    return f"""
    QPushButton {{
        background-color: {c['mian']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 4px;
        font-size: 11px;
        padding: 0 8px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QPushButton:hover {{ background-color: {c['mian_hover']}; }}
    QPushButton:disabled {{
        color: {c['wenzi_ci']};
        border-color: {c['biankuang']};
    }}
    """


def _ys_huadong_tiao():
    c = _ys()
    return f"""
    QSlider::groove:horizontal {{
        height: 4px;
        border-radius: 2px;
        background: {c['biankuang_liang']};
    }}
    QSlider::sub-page:horizontal {{
        height: 4px;
        border-radius: 2px;
        background: {c['zhuse']};
    }}
    QSlider::handle:horizontal {{
        width: 12px;
        height: 12px;
        margin: -5px 0;
        border-radius: 6px;
        background: {c['beijing']};
        border: 1px solid {c['biankuang_liang']};
    }}
    QSlider::handle:horizontal:hover {{ border-color: {c['zhuse']}; }}
    """


def _ys_shuru():
    """普通输入框（QLineEdit）：跟本文件里下拉框那套一个长相"""
    c = _ys()
    return f"""
    QLineEdit {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QLineEdit:disabled {{ color: {c['wenzi_ci']}; }}
    """


def _ys_xiao_xiang():
    """小号下拉框 / 数值框：倍速、时间轴缩放这种只装两三个字的框

    通用那套的内边距是照普通输入框定的，套在这种小框上会白占一片宽度，
    这里单独来一套，箭头也收窄。
    """
    c = _ys()
    return f"""
    QComboBox, QSpinBox {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 4px;
        font-size: 12px;
        min-height: {SHURU_GAO}px;
        max-height: {SHURU_GAO}px;
    }}
    QComboBox {{ padding: 3px 12px 3px 4px; }}
    QSpinBox {{ padding: 3px 0px 3px 6px; }}
    QComboBox::drop-down {{ width: 12px; }}
    QComboBox QAbstractItemView {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang']};
        selection-background-color: {c['zhuse']};
        selection-color: #ffffff;
        outline: none;
    }}
    """


def _tupian_lu(ming):
    """软件自带的按钮图片（放 anylabeling/resources/images 下）的完整路径"""
    gen = osp.dirname(
        osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
    )
    return osp.join(gen, "resources", "images", ming)


def _shezhi_tubiao(anniu, tubiao):
    """给按钮换图标：Qt 系统标准图标（传枚举）或自带的 png（传文件名 / 路径）"""
    if tubiao is None:
        anniu.setIcon(QtGui.QIcon())
        return
    if isinstance(tubiao, str):
        anniu.setIcon(QtGui.QIcon(_tupian_lu(tubiao)))
        anniu.setIconSize(QtCore.QSize(16, 16))
        return
    anniu.setIcon(QtWidgets.QApplication.style().standardIcon(tubiao))
    anniu.setIconSize(QtCore.QSize(12, 12))


def _tubiao_anniu(tubiao, tishi, cao, wenben=""):
    """统一的小方形按钮（图标用 Qt 系统标准图标，稳）"""
    a = QtWidgets.QPushButton()
    a.setStyleSheet(_ys_tubiao())
    a.setToolTip(tishi)
    a.setCursor(Qt.PointingHandCursor)
    _shezhi_tubiao(a, tubiao)
    if wenben:
        a.setText(wenben)
    if cao is not None:
        a.clicked.connect(cao)
    return a


# ---------------------------------------------------------------------
# 播放时把系统定时器精度提到 1ms
#   Windows 默认睡眠粒度约 15ms，msleep(17) 实际会睡到 30ms 上下，
#   画面就会一帧帧变慢。播放期间临时提高精度，播完还原。
# ---------------------------------------------------------------------
WINMM = None
try:
    import ctypes

    WINMM = ctypes.WinDLL("winmm")
except Exception:  # noqa
    WINMM = None

_JINGDU_CISHU = 0


def _tigao_jingdu():
    global _JINGDU_CISHU
    if WINMM is None:
        return
    try:
        if _JINGDU_CISHU == 0:
            WINMM.timeBeginPeriod(1)
        _JINGDU_CISHU += 1
    except Exception:  # noqa
        pass


def _huifu_jingdu():
    global _JINGDU_CISHU
    if WINMM is None:
        return
    try:
        _JINGDU_CISHU = max(0, _JINGDU_CISHU - 1)
        if _JINGDU_CISHU == 0:
            WINMM.timeEndPeriod(1)
    except Exception:  # noqa
        pass


# 取帧定位：拿这个片子实测过（720p、30fps、关键帧 10 秒一个）
#   · 顺着往下 read 一帧         7 ms
#   · 重新 set 定位再 read 一帧  0.1 ~ 2.1 秒
# 差这么多是因为 OpenCV 一 set 就跳回目标前面那个关键帧，再一帧一帧解到目标；
# 关键帧 300 帧一个，落得离关键帧最远时就等于要解 299 帧 ≈ 2 秒 —— 前后挪帧
# 时"字幕切过去了画面还在后头"就是这么来的。所以：
#   · 往前挪（含"下一帧"）-> 顺着 read 往下追，7ms
#   · 往回挪             -> 翻缓存里刚显示过的帧，瞬间
#   · 跳得远             -> 才准 set
ZHEN_SHUNDU_ZUI_DUO = 30            # 往前挪不超过这么多帧就顺着读，不 set
ZHEN_HOU_TUI_BEIHUAN = 30           # 暂停时定位，顺手把目标前面这么多帧也解出来存着
ZHEN_HUANCUN_ZUI_DUO = 96           # 往回退最多能退多少帧（更远就得重新定位）
ZHEN_HUANCUN_ZUI_DA = 192 * 1024 * 1024   # 这份帧缓存最多占多少内存


# ---------------------------------------------------------------------
# mpv 播放内核（libmpv）
#   解码 / 声音 / 定位 / 变速 / 时钟全交给 mpv —— 跟 ArcTime 用的是同一个
#   引擎，所以拖播放头跟手，不会像 OpenCV 那样一次定位几百毫秒到两秒。
#   画面：mpv 渲染进 Qt 的 OpenGL 画布（不是另开一个窗口），所以画面上叠的
#         字幕、检测框、框选还是我们自己用 QPainter 画，一行都不用改。
#   dll：软件根目录下 mpv\libmpv-2.dll（跟 gongzuotai.ini 平级）
# ---------------------------------------------------------------------
MPV_JIA = "mpv"                       # 播放内核放软件根目录下这个文件夹里
MPV_DLL_MING = "libmpv-2.dll"

# 拖着播放头走时，每隔这么多毫秒看一眼鼠标在哪（毫秒）。
# 指针一秒能挪上百个位置，每个位置都发一发 seek 会把 mpv 淹了 —— 反而一
# 张新图都出不来。所以按这个节拍看一眼，每次只把"当前最新位置"交出去，中
# 间滑过的位置一律扔掉。
# 交出去的定位是精确到帧的：画面永远落在鼠标指着的那一帧上，不将就。真正
# 发给 mpv 的节奏由解码速度决定（上一发解完了才发下一个，见
# DINGWEI_CHAO_SHI_MS），这个节拍只是"看鼠标"的频率。
# 只改这一行：数越小越不容易漏掉鼠标位置、mpv 越吃力；数越大越省。
TUO_SEEK_JIAN_GE_MS = 40

# 一次定位最多认它"还没落地"多久（毫秒）。定位是一发一发排队的：上一发没
# 落地就不发下一发（互相打断的话每一发都解不完，画面一直是残的）。落地靠
# mpv 的 PLAYBACK_RESTART 事件通知；正常情况这个值用不到，只有那事件没来
# 时才靠它把队列放行，免得卡死。
# 只改这一行：一般不用动。
DINGWEI_CHAO_SHI_MS = 800

# 给 mpv 的参数（想调画质 / 性能就改这里）
MPV_CANSHU = [
    ("vo", "libmpv"),              # 画面由我们自己取去渲染（不另开窗口）
    ("gpu-api", "opengl"),
    ("hwdec", "auto-safe"),        # 硬解优先，4K / 高码率省 CPU
    ("keep-open", "yes"),          # 播到结尾留住最后一帧
    ("keep-open-pause", "yes"),
    ("idle", "yes"),
    ("pause", "yes"),              # 载入先停着，等按播放
    # 定位默认不精确到帧：一按播放头就拖的时候，每一次都精确到帧得从关键帧
    # 重解几百帧，画面根本追不上鼠标。拖的过程用不精确的（落最近的关键帧，
    # 二三十毫秒），松手那一下再补一发精确的落到位。
    ("hr-seek", "no"),
    ("osc", "no"),                 # 不要 mpv 自己的那套界面
    ("osd-level", "0"),
    # 不许 mpv 显示任何字幕：我们是字幕编辑工具，字幕是自己画在画面上的。
    # sub-auto 是"自动加载同目录同名字幕"（mpv 默认 fuzzy），sid 管内封软字幕。
    ("sub-auto", "no"),
    ("sid", "no"),
    ("input-default-bindings", "no"),
    ("input-vo-keyboard", "no"),
    ("terminal", "no"),
    ("msg-level", "all=no"),
]

MPV_RENDER_PARAM_INVALID = 0
MPV_RENDER_PARAM_API_TYPE = 1
MPV_RENDER_PARAM_OPENGL_INIT_PARAMS = 2
MPV_RENDER_PARAM_OPENGL_FBO = 3
MPV_RENDER_PARAM_FLIP_Y = 4

MPV_FORMAT_FLAG = 3
MPV_FORMAT_DOUBLE = 5

MPV_EVENT_NONE = 0
MPV_EVENT_END_FILE = 7
MPV_EVENT_FILE_LOADED = 8
# 一次定位（seek）真正落地了：mpv 解到目标位置、画面已就位。定位排队就靠
# 这个事件判"上一发完事了没有"（不能看 time-pos —— 命令一发出去它就报目标
# 位置了，比画面早）。
MPV_EVENT_PLAYBACK_RESTART = 21

# mpv_render_context_update() 返回的标记：该渲染了。
# 注意：重画（画面没变）也带这个标记，它区分不了"真出了新视频帧"。
MPV_RENDER_UPDATE_FRAME = 1

# 问"接下来要画的这一帧到底是什么帧"用的（mpv_render_context_get_info）。
# 只有真解出来的新视频帧才算数：重画（画面没变）和重复上一帧都不算 ——
# 那两种时候画面上还是老那一帧，字幕跟着换就跑到画面前头去了。
MPV_RENDER_PARAM_NEXT_FRAME_INFO = 11
ZHEN_PRESENT = 1 << 0   # 有一帧要画（重画也算）
ZHEN_REDRAW = 1 << 1    # 不是真新解出来的视频帧，只是重画
ZHEN_REPEAT = 1 << 2    # 要求把上一帧一模一样再画一遍

GL_COLOR_BUFFER_BIT = 0x00004000


class _MpvRenderParam(ctypes.Structure):
    _fields_ = [("leixing", ctypes.c_int), ("shuju", ctypes.c_void_p)]


class _MpvOpenglInitParams(ctypes.Structure):
    _fields_ = [
        ("qu_hanshu", ctypes.c_void_p),      # get_proc_address 回调
        ("shangxiawen", ctypes.c_void_p),    # 上面那个回调的上下文
    ]


class _MpvOpenglFbo(ctypes.Structure):
    _fields_ = [
        ("fbo", ctypes.c_int),
        ("kuan", ctypes.c_int),
        ("gao", ctypes.c_int),
        ("nei_geshi", ctypes.c_int),
    ]


class _MpvZhenXinxi(ctypes.Structure):
    """mpv_render_frame_info：接下来要画的那一帧的说明（标记 + 该显示的时刻）"""

    _fields_ = [
        ("biaozhi", ctypes.c_uint64),
        ("mubiao_shike", ctypes.c_int64),
    ]


class _MpvEvent(ctypes.Structure):
    _fields_ = [
        ("shi_jian", ctypes.c_int),
        ("cuowu", ctypes.c_int),
        ("huifu_id", ctypes.c_uint64),
        ("shuju", ctypes.c_void_p),
    ]


_OPENGL32 = None
_KERNEL32 = None


def _qu_gl_hanshu(_shangxiawen, mingzi):
    """mpv 来问 OpenGL 函数地址时给它（wglGetProcAddress 先，再退到导出的）"""
    global _OPENGL32, _KERNEL32
    if _OPENGL32 is None:
        try:
            _OPENGL32 = ctypes.WinDLL("opengl32")
            _OPENGL32.wglGetProcAddress.argtypes = [ctypes.c_char_p]
            _OPENGL32.wglGetProcAddress.restype = ctypes.c_void_p
            _OPENGL32.glClear.argtypes = [ctypes.c_uint]
            _OPENGL32.glClearColor.argtypes = [ctypes.c_float] * 4
        except Exception:  # noqa
            _OPENGL32 = False
            return None
    if not _OPENGL32:
        return None
    try:
        dizhi = _OPENGL32.wglGetProcAddress(mingzi)
    except Exception:  # noqa
        dizhi = None
    if dizhi:
        return dizhi
    try:
        if _KERNEL32 is None:
            _KERNEL32 = ctypes.WinDLL("kernel32")
            _KERNEL32.GetProcAddress.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            _KERNEL32.GetProcAddress.restype = ctypes.c_void_p
        return _KERNEL32.GetProcAddress(_OPENGL32._handle, mingzi)
    except Exception:  # noqa
        return None


_MPV_DLL = None                # 载进来的 libmpv（整个进程一份）
_MPV_JIAZAI_CUO = ""           # 载入失败的原因
_API_TYPE_OPENGL = ctypes.c_char_p(b"opengl")


def mpv_dll_lu():
    """libmpv-2.dll 的绝对路径：软件根目录下 mpv\（不写死盘符 / 目录名）"""
    gen = osp.dirname(
        osp.dirname(osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__)))))
    )
    return osp.join(gen, MPV_JIA, MPV_DLL_MING)


def jiazai_mpv():
    """载入 libmpv，把要用到的函数签名标好（只做一次）"""
    global _MPV_DLL, _MPV_JIAZAI_CUO
    if _MPV_DLL is not None:
        return _MPV_DLL
    lu = mpv_dll_lu()
    if not osp.isfile(lu):
        _MPV_JIAZAI_CUO = f"没找到播放内核：{lu}"
        return None
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(osp.dirname(lu))
        except Exception:  # noqa
            pass
    try:
        d = ctypes.CDLL(lu)
    except Exception as e:  # noqa
        _MPV_JIAZAI_CUO = f"载入播放内核失败：{e}"
        return None
    d.mpv_create.restype = ctypes.c_void_p
    d.mpv_initialize.argtypes = [ctypes.c_void_p]
    d.mpv_initialize.restype = ctypes.c_int
    d.mpv_set_option_string.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
    ]
    d.mpv_set_option_string.restype = ctypes.c_int
    d.mpv_set_property_string.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
    ]
    d.mpv_set_property_string.restype = ctypes.c_int
    d.mpv_get_property.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p,
    ]
    d.mpv_get_property.restype = ctypes.c_int
    d.mpv_command.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p)]
    d.mpv_command.restype = ctypes.c_int
    d.mpv_wait_event.argtypes = [ctypes.c_void_p, ctypes.c_double]
    d.mpv_wait_event.restype = ctypes.POINTER(_MpvEvent)
    d.mpv_error_string.argtypes = [ctypes.c_int]
    d.mpv_error_string.restype = ctypes.c_char_p
    d.mpv_terminate_destroy.argtypes = [ctypes.c_void_p]
    d.mpv_render_context_create.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.POINTER(_MpvRenderParam),
    ]
    d.mpv_render_context_create.restype = ctypes.c_int
    d.mpv_render_context_render.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_MpvRenderParam),
    ]
    d.mpv_render_context_render.restype = ctypes.c_int
    d.mpv_render_context_update.argtypes = [ctypes.c_void_p]
    d.mpv_render_context_update.restype = ctypes.c_uint64
    d.mpv_render_context_set_update_callback.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    d.mpv_render_context_report_swap.argtypes = [ctypes.c_void_p]
    d.mpv_render_context_free.argtypes = [ctypes.c_void_p]
    # 问"接下来这一帧是不是真新视频帧"用的。老版本 mpv 没这个函数 —— 那就
    # 不标签名，用的时候自己会发现（见 HuamianQu._zhe_yi_zhen_shi_xin_zhen）。
    try:
        d.mpv_render_context_get_info.argtypes = [
            ctypes.c_void_p, _MpvRenderParam,
        ]
        d.mpv_render_context_get_info.restype = ctypes.c_int
    except AttributeError:
        pass
    _MPV_DLL = d
    return d


class MpvBofang(QtCore.QObject):
    """libmpv 封装：播放这一件事全归它

    对外的名字跟老的取帧线程对齐（zanting / jixu / tiaozheng / zhen_hao /
    shezhi_beisu / tingzhi / daowei），外面那一堆调用点基本不用动。
    """

    daowei = pyqtSignal()          # 播到结尾了（跟老的一样）
    xin_zhen = pyqtSignal()        # 有新画面了，画布收到就重画

    def __init__(self, parent=None):
        super().__init__(parent)
        self._d = jiazai_mpv()
        self.h = None
        self.fps = 30.0
        self.lujing = ""
        self.suo_dao = None        # 老接口留的占位（缩放交给 mpv）
        self.zhen_hook = None      # 老接口留的占位（跟随播放推理另开一路解码）
        self._yinliang = int(MO_REN_YINLIANG)
        self._beisu = float(MO_REN_BEISU)
        self._daowei_bao = False
        self._zai_ru_wan = False     # 片子真载入完了没有
        self._dai_dingwei = None     # 载入完成前先攒着的那次定位
        # 定位排队：一次只让一发 seek 在飞。
        #   后一发会把前一发的解码打断 —— 每一发都解不完，画面就一直是残的，
        #   直到你松手那一发才真解出来（那 1 秒延迟就是这么来的）。所以有在
        #   飞的就先不发，只记下最新位置（_dai_fa），等它落地（mpv 发
        #   PLAYBACK_RESTART）立刻把最新的那发补出去。
        self._seek_fa_hao = 0        # 已发出的定位编号
        self._seek_luo_di = 0        # 已确认落地的定位编号
        self._seek_fa_shi = 0.0      # 上一发是什么时候发出去的（兜底用）
        self._dai_fa = None          # 有在飞时攒着的最新目标 (秒, 精确?)
        if self._d is None:
            logger.error(f"视频工作台：{_MPV_JIAZAI_CUO}")
            return
        self._kai()

    # ---- 内核 ----
    def _cuo(self, hao):
        try:
            return self._d.mpv_error_string(hao).decode("utf-8", "ignore")
        except Exception:  # noqa
            return str(hao)

    def _mingling(self, *can):
        """给 mpv 下命令（参数一律 UTF-8，中文路径也认）"""
        if self.h is None:
            return False
        bu = (ctypes.c_char_p * (len(can) + 1))()
        for i, can_shu in enumerate(can):
            bu[i] = str(can_shu).encode("utf-8")
        bu[len(can)] = None
        return self._d.mpv_command(self.h, bu) >= 0

    def _she(self, ming, zhi):
        if self.h is None:
            return
        self._d.mpv_set_property_string(
            self.h, ming.encode("utf-8"), str(zhi).encode("utf-8")
        )

    def _shi_ma(self, ming):
        """读一个"是 / 不是"的属性；读不到当 False"""
        if self.h is None:
            return False
        zhi = ctypes.c_int(0)
        hao = self._d.mpv_get_property(
            self.h, ming.encode("utf-8"), MPV_FORMAT_FLAG, ctypes.byref(zhi)
        )
        return bool(zhi.value) if hao >= 0 else False

    def _shuzi(self, ming, moren=0.0):
        """读一个数字属性（time-pos / duration 这种）"""
        if self.h is None:
            return moren
        zhi = ctypes.c_double(0.0)
        hao = self._d.mpv_get_property(
            self.h, ming.encode("utf-8"), MPV_FORMAT_DOUBLE, ctypes.byref(zhi)
        )
        return float(zhi.value) if hao >= 0 else moren

    def _kai(self):
        """建内核 + 设参数（只建一次，换视频是 loadfile）"""
        if self.h is not None:
            return True
        self.h = self._d.mpv_create()
        if not self.h:
            logger.error("视频工作台：播放内核创建失败")
            return False
        for ming, zhi in MPV_CANSHU + [("volume", str(self._yinliang))]:
            hao = self._d.mpv_set_option_string(
                self.h, ming.encode("utf-8"), zhi.encode("utf-8")
            )
            if hao < 0:
                logger.warning(
                    f"视频工作台：mpv 参数 {ming}={zhi} 没设上（{self._cuo(hao)}）"
                )
        hao = self._d.mpv_initialize(self.h)
        if hao < 0:
            logger.error(f"视频工作台：播放内核初始化失败 {self._cuo(hao)}")
            self.h = None
            return False
        return True

    def dakai(self, lu):
        """换片子"""
        self.lujing = lu or ""
        self._daowei_bao = False
        self._zai_ru_wan = False
        self._dai_dingwei = None
        self._dai_fa = None
        self._seek_fa_hao = self._seek_luo_di = 0
        if not self._kai():
            return False
        return self._mingling("loadfile", lu, "replace")

    def zanting(self):
        self._she("pause", "yes")

    def jixu(self):
        self._she("pause", "no")

    def shezhi_bofang_zhongdian(self, miao):
        """给 mpv 划一条播放终点线：到那儿它自己停，画面正留在前一帧上

        照 Aegisub 的 video/play/line（src/video_controller.cpp 第 164 行）：
        AEG 是 audioController->PlayRange(Start, End) 声音播到块尾，画面用
        10ms 定时器推到 end_frame（= FrameAtTime(块尾, END) + 1）之前就 Stop()，
        停下的那一刻画面留在块尾那一帧。我们这边声音和画面都在 mpv 里，就
        把这条终点线交给 mpv 自己（属性 end）：它到线就停，画面正好留住块尾
        那一帧、声音也正好播到那儿。

        靠我们轮询盯着再喊停总慢半拍，那半拍里下一帧已经画出来了 —— 结尾闪
        一下下一行就是这么来的。miao=None 表示撤掉终点线（一路播下去）。
        （撤的时候填一个天文数字当"无限"：这个 mpv 的 end 不认 no / inf，
        填了直接报 unsupported format。）
        """
        if miao is None:
            self._she("end", "1e9")
            return
        self._she("end", "%.6f" % max(0.0, float(miao)))

    def dingwei_luo_di(self):
        """上回发出去的定位落地了没有（画面真到那一帧了）

        靠 mpv 的 PLAYBACK_RESTART 认（见 pai_shijian）；万一那事件没来，
        超过兜底时长也当落地，免得一直干等。
        """
        return not self._zai_fei()

    def zai_bofang(self):
        return not self._shi_ma("pause")

    def daowei_ma(self):
        """播到结尾没有"""
        return self._shi_ma("eof-reached")

    def shijian_ms(self):
        return int(round(max(0.0, self._shuzi("time-pos", 0.0)) * 1000))

    def shichang_ms(self):
        return int(round(max(0.0, self._shuzi("duration", 0.0)) * 1000))

    def zhen_hao(self):
        """现在在第几帧（照 AEG 认帧号的规矩：看这个时刻落在哪一帧）"""
        return _ms_zhen(self.shijian_ms(), self.fps)

    def tiaozheng(self, zhen_hao, dan_bu=False, jingque=True):
        """定位到某一帧（排队：一次只让一发在飞）

        定位是精确到帧的：mpv 得从前面那个关键帧一路解到目标帧，几百毫秒。
        这期间要是又发一发（拖动时鼠标一直在动），mpv 会把前一发扔掉重来 ——
        每一发都解不完，画面就一直是残的，直到你松手那一发才真解出来。
        所以这里排队：有在飞的就只记下最新位置，等它落地（PLAYBACK_RESTART）
        立刻把最新的补出去。画面的节奏跟着解码速度走，但每一发都真解出来。
        （dan_bu 是老接口留下的，mpv 不需要，收下不用）
        """
        # 定位落在 AEG 那一帧的时刻上（_zhen_ms 里收的 1 毫秒保证 mpv 落进
        # 这一帧里头），按 AEG 的 EXACT 认回来还是同一帧，不会差一帧。
        zhen_hao = max(0, int(zhen_hao))
        miao = _zhen_ms(zhen_hao, self.fps) / 1000.0
        chang = self.shichang_ms() / 1000.0
        if chang > 0:
            miao = min(miao, max(0.0, chang - 0.001))
        self._pai_tiaozheng(miao, bool(jingque))

    def _zai_fei(self):
        """有一发定位还没落地？

        落地靠 mpv 的 PLAYBACK_RESTART 事件（不能看 time-pos：命令一发出去
        它就报目标位置了，比画面早）。万一那事件没来，超过兜底时长就当落地，
        免得整条队列卡死。
        """
        if self._seek_fa_hao <= self._seek_luo_di:
            return False
        if time.perf_counter() - self._seek_fa_shi > DINGWEI_CHAO_SHI_MS / 1000.0:
            self._seek_luo_di = self._seek_fa_hao
            return False
        return True

    def _pai_tiaozheng(self, miao, jingque):
        """把一次定位交给队列：能发就发，不能发就先攒着（只留最新那份）"""
        miao = max(0.0, float(miao))
        if self.h is None:
            return
        if not self._zai_ru_wan:
            # 片子还没载入完：先攒着，等载入完再定位。
            # （载入期间发出去的 seek 会被丢掉 —— 那一帧就永远等不到了）
            self._dai_dingwei = (miao, jingque)
            return
        if self._zai_fei():
            self._dai_fa = (miao, jingque)
            return
        self._fa_tiaozheng(miao, jingque)

    def _fa_tiaozheng(self, miao, jingque):
        self._seek_fa_hao += 1
        self._seek_fa_shi = time.perf_counter()
        self._mingling(
            "seek", "%.6f" % max(0.0, float(miao)),
            "absolute+exact" if jingque else "absolute",
        )

    def tiaozheng_miao(self, miao, jingque=True):
        self._pai_tiaozheng(miao, bool(jingque))

    def tiaozheng_ms(self, ms, jingque=True):
        self.tiaozheng_miao(max(0, int(ms)) / 1000.0, jingque=jingque)

    def zhen_bu(self, fangxiang):
        """走一帧（正数前进、负数后退），下成了返回真

        用 mpv 自己的单帧步进：前进是接着往下解一帧，后退是翻它自己的回退
        缓存，都是十几毫秒。走 seek 那条路每一下都得回关键帧重解，几百毫秒，
        而且往前和往后一样慢 —— 这就是挪一帧画面跟不上的原因。
        """
        if self.h is None:
            return False
        return self._mingling(
            "frame-step" if fangxiang >= 0 else "frame-back-step"
        )

    def shezhi_beisu(self, beisu):
        self._beisu = max(0.05, float(beisu or 1.0))
        self._she("speed", "%g" % self._beisu)

    def shezhi_yinliang(self, zhi):
        self._yinliang = max(0, min(100, int(zhi)))
        self._she("volume", str(self._yinliang))

    def yinliang(self):
        return int(self._yinliang)

    def pai_shijian(self):
        """顺手排一下 mpv 的事件队列（没人取的话它会一直攒着）

        顺带认一下"载入完了没有"：载入期间发出去的定位先攒着，等它载入完
        再补上，不然那一下会被丢掉。
        """
        if self.h is None:
            return
        for _ in range(64):
            e = self._d.mpv_wait_event(self.h, 0.0)
            if not e or e.contents.shi_jian == MPV_EVENT_NONE:
                break
            if e.contents.shi_jian == MPV_EVENT_FILE_LOADED:
                self._zai_ru_wan = True
                if self._dai_dingwei is not None:
                    miao, jingque = self._dai_dingwei
                    self._dai_dingwei = None
                    self._fa_tiaozheng(miao, jingque)
            elif e.contents.shi_jian == MPV_EVENT_END_FILE:
                self._zai_ru_wan = False
            elif e.contents.shi_jian == MPV_EVENT_PLAYBACK_RESTART:
                # 上一发定位落地了（画面已经到那一帧）
                self._seek_luo_di = self._seek_fa_hao
        # 前一发落地了、还攒着新位置没发 -> 立刻补上。
        # （拖动中手停住不再产生新位置时，就靠这一条把攒的那份消化掉）
        if self._dai_fa is not None and not self._zai_fei():
            miao, jingque = self._dai_fa
            self._dai_fa = None
            self._fa_tiaozheng(miao, jingque)

    def tingzhi(self):
        """停播并卸掉当前文件（内核留着，下次 loadfile 直接用）"""
        if self.h is None:
            return
        self._mingling("stop")
        self.lujing = ""
        self._daowei_bao = False
        self._zai_ru_wan = False
        self._dai_dingwei = None
        self._dai_fa = None
        self._seek_fa_hao = self._seek_luo_di = 0

    def guan(self):
        """整个关掉（关窗口时）"""
        if self.h is None:
            return
        try:
            self._d.mpv_terminate_destroy(self.h)
        except Exception:  # noqa
            pass
        self.h = None

    def chongtou(self):
        """把内核整个换一个（画面控件搬到别的窗口时用）

        mpv 一个内核只认一个渲染上下文 —— include/mpv/render.h 里写着
        "Currently, only at most 1 context can exists per mpv core"，而且这个
        上下文跟建它时那个 OpenGL 上下文绑死（"it must be the same OpenGL
        context as the mpv_render_context was created with"）。画面控件一换顶层
        窗口，GL 上下文就换了，老上下文作废、同一个内核上也再建不出第二个来。
        所以整个内核重开一个：新内核 + 新渲染上下文，跟刚打开程序走的是同一条路。

        调它之前，画布那边必须先用老 GL 上下文把渲染上下文松掉
        （HuamianQu.shifang —— render.h 里要求内核销毁前先 free 上下文）。
        外面拿的都是这个对象，句柄换了调用点一行都不用动。
        """
        if self._d is None:
            return False
        self.guan()                       # 老内核连同它的渲染上下文一起送走
        if not self._kai():
            return False
        self.shezhi_beisu(self._beisu)    # 倍速自己补上（音量 _kai 里带上了）
        return True


class _YinpinDaiLi:
    """把原来那个 Qt 音频播放器换成 mpv —— 声音也归播放内核

    方法名照旧，外面写 setVolume / volume / play / pause / stop /
    setPlaybackRate 的地方一行都不用改。定位不在这儿做（统一走 mpv 的
    seek，画面和声音一起走）。
    """

    def __init__(self, mpv):
        self.mpv = mpv

    def setMedia(self, *_a):
        pass

    def setPosition(self, _ms):
        pass

    def play(self):
        self.mpv.jixu()

    def pause(self):
        self.mpv.zanting()

    def stop(self):
        self.mpv.zanting()

    def setVolume(self, zhi):
        self.mpv.shezhi_yinliang(zhi)

    def volume(self):
        return self.mpv.yinliang()

    def setPlaybackRate(self, beisu):
        self.mpv.shezhi_beisu(beisu)


# ---------------------------------------------------------------------
# 视频取帧线程
#   OpenCV 逐帧读取。以前画面靠它，现在画面归 mpv 了，这一路只留给
#   「跟随播放做推理」用（只喂模型，不显示、不转色、不留缓存）。
# ---------------------------------------------------------------------
class _ZhenDuQu(QtCore.QThread):
    """OpenCV 逐帧读取。支持暂停、定位、变速、单帧步进。"""

    daowei = pyqtSignal()                   # 播到结尾

    def __init__(self, lujing, fps, parent=None):
        super().__init__(parent)
        self.lujing = lujing
        self.fps = float(fps or 30.0)
        self._yunxing = True
        self._zanting = True
        self._beisu = 1.0
        self._tiaozheng = None              # 请求定位到的 (帧号, 是不是一下一下挪)
        self._dangqian = 0
        self._chong_ji_zhun = False         # 改倍速时要求重设时间基准
        self.suo_dao = None                 # (宽,高) 显示尺寸；None = 原尺寸
        self._zui_xin = None                # 最新一帧 (RGB, 帧号)，主线程来取
        self._xiaci = 0                     # 读取器内部"下一帧"是第几号（顺着读记的）
        self._huan_cun = OrderedDict()      # 刚显示过的帧 {帧号: RGB}，往回退帧直接取
        self._huan_cun_zi = 0               # 上面这份缓存一共占了多少字节
        # 推理用：每读一帧原图（BGR，不缩放）就回调一次；
        # 为 None 表示没开推理，一帧都不往外送，不白耗内存
        self.zhen_hook = None
        # 只喂模型（跟随播放做推理）：不转色、不留缓存、不往主线程送图
        self.zhi_tuili = False
        # 跟着 mpv 的播放时间走：返回"现在播到第几秒"，None = 不跟
        self.pace_hook = None

    # ---- 外部控制 ----
    def zanting(self):
        self._zanting = True

    def jixu(self):
        self._zanting = False

    def qu_zui_xin(self):
        """给主线程取最新帧；取走就清空，永远不会堆积、不会延迟累积"""
        zhen = self._zui_xin
        self._zui_xin = None
        return zhen

    def shezhi_beisu(self, beisu):
        self._beisu = max(0.05, float(beisu or 1.0))
        self._chong_ji_zhun = True

    def tiaozheng(self, zhen_hao, dan_bu=False):
        """请求定位到第 zhen_hao 帧

        dan_bu=True = 一下一下挪（方向键 / 点一下定位），不是鼠标拖着扫。
        这种就把目标前面一段也顺手解出来存着，往回退帧同样是瞬间。
        """
        self._tiaozheng = (max(0, int(zhen_hao)), bool(dan_bu))

    def zhen_hao(self):
        return self._dangqian

    def tingzhi(self):
        self._yunxing = False
        self.wait(3000)
        self._huan_cun.clear()
        self._huan_cun_zi = 0

    # ---- 帧转换（缩放和转色都放本线程，主线程只管画）----
    def _zhen_zhuan(self, zhen):
        kao = self.suo_dao
        if kao:
            bw, bh = int(kao[0]), int(kao[1])
            if bw > 0 and bh > 0 and (
                zhen.shape[1] != bw or zhen.shape[0] != bh
            ):
                zhen = cv2.resize(zhen, (bw, bh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(zhen, cv2.COLOR_BGR2RGB)

    def _cun_zhen(self, hao, rgb):
        """把已经显示过的那一帧留在缓存里

        留着是为了往回退帧：往回退只能靠 set 重新定位，一次几百毫秒到两秒，
        卡就卡在这。缓存里有就直接取，往前、往回一样快。
        """
        if hao in self._huan_cun:
            return
        self._huan_cun[hao] = rgb
        self._huan_cun_zi += int(rgb.nbytes)
        while (
            len(self._huan_cun) > ZHEN_HUANCUN_ZUI_DUO
            or self._huan_cun_zi > ZHEN_HUANCUN_ZUI_DA
        ):
            _, jiu = self._huan_cun.popitem(last=False)   # 丢最老的那帧
            self._huan_cun_zi -= int(jiu.nbytes)

    def _song_zhen(self, zhen, hao):
        """把原始帧交给推理（钩子里只是丢进槽位，很快，不拖慢读取）"""
        if self.zhen_hook is None:
            return
        try:
            self.zhen_hook(zhen, hao)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：送推理失败 {cuowu}")

    def _deng_bofang(self):
        """只喂模型的那一路：读到画面前头去了就等一等（跟着 mpv 播放走）"""
        hs = self.pace_hook
        if hs is None:
            return
        while self._yunxing and not self._zanting:
            dq = hs()
            if dq is None:
                break
            if self._dangqian / max(1e-6, self.fps) <= dq + 0.25:
                break
            self.msleep(4)

    def _dao_mubiao(self, cap, mubiao, dan_bu=False):
        """走到第 mubiao 帧，返回它的 RGB（拿不到返回 None）

        三条路，按开销从便宜到贵：
          1. 缓存里有（刚显示过 / 刚顺手解过）-> 直接拿，瞬间；
          2. 正好在前面不远 -> 顺着 read 往下追，一帧 7ms；
          3. 别的（往回退得远、大跨度跳）-> 只能 set 重新定位。
        """
        # 0) 只喂模型的那一路：定位一下、读一帧丢给钩子就完事，
        #    不转色、不留缓存、不往主线程送（省内存也省时间）
        if self.zhi_tuili:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(mubiao)))
            chenggong, zhen = cap.read()
            if not chenggong or zhen is None:
                return None
            self._dangqian = int(mubiao)
            self._xiaci = self._dangqian + 1
            self._song_zhen(zhen, self._dangqian)
            return None

        # 1) 刚显示过：直接翻缓存，往前往回都是瞬间
        jiu = self._huan_cun.get(mubiao)
        if jiu is not None:
            return jiu

        # 2) 在前面不远（含"下一帧"）：顺着读过去，别 set。一下一下挪的时候
        #    中间跳过的帧也一并收进缓存（往前跳 20 帧再往回退一帧也不用定位）。
        tiao = mubiao - self._xiaci
        if 0 <= tiao <= ZHEN_SHUNDU_ZUI_DUO:
            hao = self._xiaci
            xian = None
            while hao <= mubiao:
                chenggong, zhen = cap.read()
                if not chenggong or zhen is None:
                    return None
                if dan_bu or hao == mubiao:
                    xian = self._zhen_zhuan(zhen)
                    self._cun_zhen(hao, xian)
                hao += 1
            self._xiaci = hao
            return xian

        # 3) 剩下的只能重新定位。定位这一下不管目标是哪一帧都要跳回它前面那个
        #    关键帧再解过来，所以一下一下挪的时候干脆从目标前面一点起步，把
        #    中间这几帧顺手收进缓存 —— 往回退帧就不用再定位了，前后一样快。
        hou = ZHEN_HOU_TUI_BEIHUAN if dan_bu else 0
        qi = max(0, mubiao - hou)
        cap.set(cv2.CAP_PROP_POS_FRAMES, qi)
        xian = None
        hao = qi
        while hao <= mubiao:
            chenggong, zhen = cap.read()
            if not chenggong or zhen is None:
                return None
            xian = self._zhen_zhuan(zhen)
            self._cun_zhen(hao, xian)
            hao += 1
        self._xiaci = hao
        return xian

    # ---- 线程体 ----
    def run(self):
        cap = cv2.VideoCapture(self.lujing)
        if not cap.isOpened():
            logger.error(f"视频工作台：打不开视频 {self.lujing}")
            self.daowei.emit()
            return

        self._xiaci = 0                         # 刚打开，读到的下一帧是第 0 帧
        _tigao_jingdu()
        try:
            ji_zhun = time.perf_counter()       # 基准时刻
            ji_zhun_zhen = self._dangqian       # 基准时刻对应的帧号
            while self._yunxing:
                if self._chong_ji_zhun:
                    self._chong_ji_zhun = False
                    ji_zhun = time.perf_counter()
                    ji_zhun_zhen = self._dangqian

                if self._tiaozheng is not None:
                    mubiao, dan_bu = self._tiaozheng
                    self._tiaozheng = None
                    xian = self._dao_mubiao(cap, mubiao, dan_bu)
                    if xian is not None:
                        self._dangqian = mubiao
                        self._cun_zhen(mubiao, xian)
                        self._zui_xin = (xian, mubiao)
                    ji_zhun = time.perf_counter()
                    ji_zhun_zhen = self._dangqian
                    if self._zanting:
                        continue

                if self._zanting:
                    self.msleep(10)
                    ji_zhun = time.perf_counter()
                    ji_zhun_zhen = self._dangqian
                    continue

                chenggong, zhen = cap.read()
                if not chenggong or zhen is None:
                    self.daowei.emit()
                    break
                self._dangqian += 1
                self._xiaci = self._dangqian + 1
                if self.zhi_tuili:
                    # 只喂模型：读到画面前头去了就等 MPV 一下，别跑飞
                    self._deng_bofang()
                    self._song_zhen(zhen, self._dangqian)
                    continue
                # 原始帧先交给推理（钩子里只是丢进槽位，很快，不拖慢播放）
                self._song_zhen(zhen, self._dangqian)
                xian = self._zhen_zhuan(zhen)
                self._cun_zhen(self._dangqian, xian)
                self._zui_xin = (xian, self._dangqian)

                # 关键：按"这一帧本该出现的绝对时刻"校准，而不是按上一帧花了多久
                # 来睡。msleep 在 Windows 上总会多睡几毫秒，用相对睡眠会一帧帧累积
                # 误差，越播越慢（慢动作）；用绝对时刻则下一帧自动把欠账补回来。
                su_du = max(1e-6, self.fps * self._beisu)
                mubiao_shi = ji_zhun + (
                    self._dangqian - ji_zhun_zhen
                ) / su_du
                shengyu = mubiao_shi - time.perf_counter()
                if shengyu > 0.0015:
                    self.msleep(max(1, int(shengyu * 1000)))
        finally:
            cap.release()
            _huifu_jingdu()


# ---------------------------------------------------------------------
# 音频波形：解码线程
# ---------------------------------------------------------------------
_FFMPEG_LUJING = None


def zhao_ffmpeg():
    """找 ffmpeg：优先 imageio-ffmpeg 自带的，其次系统 PATH 里的"""
    global _FFMPEG_LUJING
    if _FFMPEG_LUJING is None:
        lujing = ""
        try:
            import imageio_ffmpeg  # noqa

            lujing = imageio_ffmpeg.get_ffmpeg_exe() or ""
        except Exception:  # noqa
            lujing = ""
        if not lujing or not osp.isfile(lujing):
            lujing = shutil.which("ffmpeg") or ""
        _FFMPEG_LUJING = lujing
    return _FFMPEG_LUJING


class _BofangXiancheng(QtCore.QThread):
    """后台用 ffmpeg 解音轨，边解边算每格的最大/最小振幅（画波形用）"""

    kuaijie = pyqtSignal(int, object, object)   # 起始格号, 最大数组, 最小数组
    jieshu = pyqtSignal(str)                    # 空串 = 解完；否则是出错原因

    def __init__(self, lujing, parent=None):
        super().__init__(parent)
        self.lujing = lujing
        self._yunxing = True
        self._jincheng = None
        self._mei_ge = max(
            1, int(round(BO_CAN_YANG_LV * BO_HAO_MIAO / 1000.0))
        )

    def tingzhi(self):
        self._yunxing = False
        if self._jincheng is not None:
            try:
                self._jincheng.kill()
            except Exception:  # noqa
                pass
            self._jincheng = None
        self.wait(3000)

    def run(self):
        ff = zhao_ffmpeg()
        if not ff:
            self.jieshu.emit("没找到 ffmpeg（可 pip install imageio-ffmpeg）")
            return
        mingling = [
            ff,
            "-nostdin",
            "-v",
            "error",
            "-i",
            self.lujing,
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(BO_CAN_YANG_LV),
            "-f",
            "s16le",
            "-",
        ]
        biaozhi = 0
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            biaozhi = subprocess.CREATE_NO_WINDOW
        try:
            self._jincheng = subprocess.Popen(
                mingling,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                creationflags=biaozhi,
            )
        except Exception as e:  # noqa
            self.jieshu.emit(f"启动 ffmpeg 失败：{e}")
            return

        mei = self._mei_ge
        buf = b""
        ge_hao = 0
        try:
            while self._yunxing:
                shuju = self._jincheng.stdout.read(65536)
                if not shuju:
                    break
                buf += shuju
                zong = len(buf) // 2
                if zong < mei:
                    continue
                ge_shu = zong // mei
                a = np.frombuffer(buf[: ge_shu * mei * 2], dtype="<i2")
                a = a.reshape(ge_shu, mei)
                self.kuaijie.emit(
                    ge_hao,
                    a.max(axis=1).astype(np.int16),
                    a.min(axis=1).astype(np.int16),
                )
                ge_hao += ge_shu
                buf = buf[ge_shu * mei * 2:]
                # 每解一块歇一下：不然 ffmpeg 会把一个核吃满，把画面解码挤掉，
                # 打开视频的头十几秒画面就一直卡。
                if JIE_LIU_HAO_MIAO > 0:
                    self.msleep(JIE_LIU_HAO_MIAO)
        except Exception as e:  # noqa
            self._yunxing = False
            self.jieshu.emit(f"解析音频出错：{e}")
            return
        finally:
            if self._jincheng is not None:
                try:
                    self._jincheng.kill()
                except Exception:  # noqa
                    pass
                self._jincheng = None
        if not self._yunxing:
            return
        if ge_hao <= 0:
            self.jieshu.emit("这段视频没有音轨")
            return
        self.jieshu.emit("")


# ---------------------------------------------------------------------
# 时间轴缩略图的抽帧线程
#   只读文件、自己开一路解码器，跟 mpv 播放那一路各走各的 —— 抽帧时
#   播放/拖动不受影响，反过来也不会把播放卡住。
#   每次只抽"这一屏看得见的那些时刻"，抽完缓存起来；换屏再补。
# ---------------------------------------------------------------------
class _SuolvetuXiancheng(QtCore.QThread):
    """后台抽一段缩略图：一次定位到段首，然后顺着往下解

    为什么不是每个时刻都 seek 一次：长 GOP 的 AVC 每 seek 一次都要从关键帧
    重解一遍，1080p 一个 seek 上百毫秒，一屏十几张就慢得没法看。段内是连续
    的时刻，只需要第一次定位，后面 grab 丢掉中间帧即可（grab 比 read 轻）。
    撞上跨太远的那一张，再补一次 seek 比空解几百帧划算。
    """

    chu_tu = pyqtSignal(int, int, int, object)   # 世代号, 网格ms, 实际ms, QImage
    TIAO_ZUI_YUAN = 90          # 两张隔超过这么多帧就重新 seek（别硬 grab 过去）

    def __init__(self, dai_hao, lujing, shi_jian, kuan, gao, parent=None):
        super().__init__(parent)
        self.dai_hao = int(dai_hao)
        self.lujing = lujing
        self.shi_jian = list(shi_jian)   # [(网格ms, 实际ms), ...] 递增
        self.kuan = max(8, int(kuan))
        self.gao = max(8, int(gao))
        self._yunxing = True

    def jiao_ting(self):
        """只举牌，不等人（几路一起停时先都举牌，再逐个 wait）"""
        self._yunxing = False

    def tingzhi(self):
        """外面要关窗 / 换片子：叫停并等它退出（最多两秒）"""
        self._yunxing = False
        self.wait(2000)

    def _kai(self):
        """开解码器：先试硬件解码（1080p 软解抽帧太慢），不行再退回普通打开"""
        try:
            cap = cv2.VideoCapture(
                self.lujing,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY],
            )
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:  # noqa
            pass
        try:
            cap = cv2.VideoCapture(self.lujing)
            return cap if cap.isOpened() else None
        except Exception:  # noqa
            return None

    def run(self):
        cap = None
        try:
            cap = self._kai()
            if cap is None:
                return
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
            xianzai = -1        # 解码器现在停在第几帧（-1 表示不知道，得先定位）
            for wang_ms, zhen_ms in self.shi_jian:
                if not self._yunxing:
                    break
                mu_biao = max(0, int(round(zhen_ms / 1000.0 * fps)))
                if (
                    xianzai < 0
                    or mu_biao < xianzai
                    or mu_biao - xianzai > self.TIAO_ZUI_YUAN
                ):
                    try:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, mu_biao)
                    except Exception:  # noqa
                        xianzai = mu_biao
                    xianzai = mu_biao
                # 顺序往下丢帧到目标（grab 只解不复原，比一张张 read 快）
                while xianzai < mu_biao and self._yunxing:
                    try:
                        if not cap.grab():
                            break
                    except Exception:  # noqa
                        break
                    xianzai += 1
                ok, zhen = False, None
                try:
                    ok, zhen = cap.read()
                except Exception:  # noqa
                    ok = False
                xianzai += 1
                if not ok or zhen is None:
                    xianzai = -1
                    continue
                if not self._yunxing:
                    break
                try:
                    tu = self._suo(zhen)
                except Exception:  # noqa
                    continue
                if tu is None:
                    continue
                self.chu_tu.emit(self.dai_hao, int(wang_ms), int(zhen_ms), tu)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：抽缩略图出错 {cuowu}")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:  # noqa
                    pass

    def _suo(self, zhen):
        """按格子比例裁好再缩：铺满一格不留黑边，也不会把人拉扁"""
        h0, w0 = zhen.shape[:2]
        if h0 <= 0 or w0 <= 0:
            return None
        bi = max(self.kuan / float(w0), self.gao / float(h0))
        w1 = max(self.kuan, int(round(w0 * bi)))
        h1 = max(self.gao, int(round(h0 * bi)))
        xiao = cv2.resize(
            zhen,
            (w1, h1),
            interpolation=cv2.INTER_AREA if bi < 1 else cv2.INTER_LINEAR,
        )
        y0 = max(0, (h1 - self.gao) // 2)
        x0 = max(0, (w1 - self.kuan) // 2)
        xiao = xiao[y0 : y0 + self.gao, x0 : x0 + self.kuan]
        rgb = cv2.cvtColor(xiao, cv2.COLOR_BGR2RGB)
        return QtGui.QImage(
            rgb.data,
            self.kuan,
            self.gao,
            3 * self.kuan,
            QtGui.QImage.Format_RGB888,
        ).copy()


# ---------------------------------------------------------------------
# 视频下方那条刻度进度条
#   刻度：照 Aegisub 的音频刻度尺（src/audio_display.cpp 的
#         AudioDisplayTimeline::Paint）—— 按"每秒占多少像素"决定一格代表
#         多少毫秒、每几格算一个主刻度；刻度贴着底边往上画，长的 6px、
#         短的 3px；只有主刻度写时间，写不下（要压到上一个了）就跳过。
#   指针：照 Aegisub 视频窗口的滑块（src/video_slider.cpp 的
#         VideoSlider::OnPaint）—— 一个朝上的小三角加一条竖线。
#   点 / 拖 = 定位。
# ---------------------------------------------------------------------
JINDU_TIAO_GAO = 14                      # 进度条高度（只有刻度 + 指针，不写时间）


class ShipinJinduTiao(QtWidgets.QWidget):
    """视频下方的刻度进度条：整条片子的进度（不跟时间轴缩放走）"""

    dingwei = pyqtSignal(int)     # 点 / 拖 -> 要定位到的毫秒
    tuo_kaishi = pyqtSignal()     # 鼠标按下去、准备拖播放头了
    tuo_jieshu = pyqtSignal()     # 手松了（拖播放头结束）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(JINDU_TIAO_GAO)
        # 不设最小宽度：进度条横着能拉多窄就多窄，别拿它当分栏的底线
        self.setMinimumWidth(1)
        self.setCursor(Qt.PointingHandCursor)
        self._shichang = 0        # 整条多长（毫秒）
        self._dangqian = 0        # 播放头在哪（毫秒）
        self._tuozhe = False

    # ---- 外面喂数据 ----
    def shezhi_shichang(self, ms):
        self._shichang = max(0, int(ms))
        self.update()

    def shezhi_bofangtou(self, ms):
        ms = max(0, int(ms))
        if ms == self._dangqian:
            return
        self._dangqian = ms
        self.update()

    # ---- 鼠标：点 / 拖定位 ----
    def _x_dui_hao_miao(self, x):
        kuan = self.width() - 10
        if kuan <= 0 or self._shichang <= 0:
            return 0
        bi = (x - 5) / float(kuan)
        return int(round(max(0.0, min(1.0, bi)) * self._shichang))

    def mousePressEvent(self, shi_jian):
        if shi_jian.button() == Qt.LeftButton:
            self._tuozhe = True
            self.tuo_kaishi.emit()
            self.dingwei.emit(self._x_dui_hao_miao(shi_jian.x()))

    def mouseMoveEvent(self, shi_jian):
        if self._tuozhe:
            self.dingwei.emit(self._x_dui_hao_miao(shi_jian.x()))

    def mouseReleaseEvent(self, shi_jian):
        if shi_jian.button() == Qt.LeftButton:
            if self._tuozhe:
                self._tuozhe = False
                self.tuo_jieshu.emit()
                # 松手这一下再定一次位：拖动过程里音视频都没跟着走，
                # 这回才真正落到帧上（画面 + 音频一次到位）
                self.dingwei.emit(self._x_dui_hao_miao(shi_jian.x()))

    # ---- 一格代表多少毫秒（照 AEG 按每秒像素数选）----
    def _dan_wei(self):
        kuan = max(1, self.width() - 10)
        miao = self._shichang / 1000.0
        if miao <= 0:
            return 1000, 10
        px_sec = kuan / miao
        for yu, dan, mo in (
            (3000.0, 1, 10),           # 毫秒
            (300.0, 10, 10),           # 厘秒
            (30.0, 100, 10),           # 分秒
            (3.0, 1000, 10),           # 秒
            (1.0 / 3.0, 10000, 6),     # 十秒
            (1.0 / 9.0, 60000, 10),    # 分钟
            (1.0 / 90.0, 600000, 6),   # 十分钟
        ):
            if px_sec > yu:
                return dan, mo
        return 3600000, 10             # 小时

    def paintEvent(self, _shi_jian):
        c = _ys()
        hua = QtGui.QPainter(self)
        kuan, gao = self.width(), self.height()
        di = gao - 1
        # 底边线
        hua.setPen(QtGui.QPen(QtGui.QColor(c["biankuang_liang"])))
        hua.drawLine(0, di, kuan, di)
        if self._shichang <= 0 or kuan <= 12:
            return

        dan, mo = self._dan_wei()
        zong = float(self._shichang)
        kuai = float(kuan - 10)

        # 刻度线：跟 Aegisub 的刻度条一样只有长短刻度，不写时间
        hao = 0
        hua.setPen(QtGui.QPen(QtGui.QColor(c["wenzi_ci"])))
        while True:
            x = 5 + int(round(hao / zong * kuai))
            if x > kuan - 5:
                break
            if int(round(hao / float(dan))) % mo == 0:
                hua.drawLine(x, di - 6, x, di - 1)
            else:
                hua.drawLine(x, di - 4, x, di - 1)
            hao += dan

        # 指针：一条蓝柱子，压着刻度（不要箭头）
        x = 5 + int(round(self._dangqian / zong * kuai))
        yan = QtGui.QColor(c["zhuse"])
        hua.setPen(QtGui.QPen(yan))
        hua.setBrush(QtGui.QBrush(yan))
        hua.drawRect(x - 1, 1, 3, di - 1)


# ---------------------------------------------------------------------
# 视频画面
# ---------------------------------------------------------------------
class HuamianQu(QtWidgets.QOpenGLWidget):
    """视频画面：mpv 把视频直接渲染到这块 OpenGL 画布上

    画面上叠的东西（检测区域虚线、检测框、字幕）还是我们用 QPainter 画，
    跟以前一模一样 —— 只是底下那张视频不再是我们自己贴的图了。

    另外留了一条老路：外面把整张图塞进来（全片扫描时那样）就直接画那张图，
    这时候不让 mpv 插手，免得两边打架。
    """

    chicun_bian = pyqtSignal()      # 控件尺寸变了 -> 外面重算该把帧缩到多大
    quyu_bian = pyqtSignal(object)  # 框选完了 -> (x,y,w,h) 原始像素；没框成 -> None
    zhemo_bian = pyqtSignal(object)  # 字幕遮罩画完了 -> (左,上,右,下) 脚本坐标；没画成 -> None
    shiliang_bian = pyqtSignal(object)  # 遮盖矢量图框完了 -> (左,上,右,下) 脚本坐标；没框成 -> None
    xin_zhen_dao = pyqtSignal(bool)  # mpv 那边说该重画了（真出新帧 -> True）
    youjian = pyqtSignal(object)    # 画面里点了右键 -> 控件坐标 QPoint（菜单归外面弹）
    shuangji = pyqtSignal(object)   # 标准模式双击画面 -> 控件坐标 QPoint
    pos_tuo_qi = pyqtSignal(object)  # 拖放模式按下锚点方块 -> (第几条, 脚本坐标 (x,y))
    pos_tuo = pyqtSignal(object)    # 拖放模式正拖着 -> 脚本坐标 (x,y)（实时）
    pos_tuo_wan = pyqtSignal(object)  # 拖放模式松手 -> 脚本坐标 (x,y)（这一下要落盘）
    kuang_dian = pyqtSignal(int)      # 点在某个遮盖矢量图的框里 -> 第几条（选中它）
    kuang_tuo_qi = pyqtSignal(object)  # 按住矢量图的框/手柄 -> (第几条, 哪个手柄, 脚本坐标)
    kuang_tuo = pyqtSignal(object)    # 正拖着矢量图 -> (脚本 x, 脚本 y, 修饰键)
    kuang_tuo_wan = pyqtSignal(object)  # 松手 -> 同上（这一下要落盘）
    zimu_chong_hua = pyqtSignal()   # 画面里那层字幕重画过了（拖放方块按它校准）

    def __init__(self, parent=None):
        super().__init__(parent)
        # 拖分栏不许被拦：画面这块原来卡着 360x240 的最小尺寸，分栏拖到那儿
        # 就再也拖不动了。明确压到 1 —— 拖到多小都随你，画面自己等比缩。
        self.setMinimumSize(1, 1)
        self.setAttribute(Qt.WA_OpaquePaintEvent, True)
        self._tupian = None
        self._shipin_kuan = 0        # 视频原始宽高（不依赖当前帧就能算显示尺寸）
        self._shipin_gao = 0
        self._kuang = []             # 检测框 [(名字, 分数, (x1,y1,x2,y2))] 原始像素
        self._quyu = None            # 检测区域 (x,y,w,h) 原始像素；None = 整图
        # ② 那个「不使用遮罩」：False（默认）= 框外压黑；True = 只画一圈虚线，
        # 整幅视频都看得见（区域还留着，提取 / 四层布局照旧按它来）
        self._quyu_zhemo = True
        # 画面上那条选区虚线框显不显示（视频右键「隐藏选区框」）：只影响画不画，
        # 区域本身一直留着
        self._quyu_kuang_xian = True
        # 只看框选的这一块（四层布局的第 1 层）：(x, y, w, h) 原始像素。
        # 跟 _quyu 不是一回事 —— _quyu 是"框外压暗"，这块是"只显示这一块"，
        # 交给 mpv 的 video-crop 真裁掉，画面放大铺满整个控件。
        self._kan_qu = None
        self._zai_tuo_quyu = False   # 正按着检测区域的边 / 角 / 框里拖
        self._quyu_shou = None       # 鼠标压在检测区域的哪儿（"l"/"r"/"t"/"b"/"lt"… / "nei"）
        self._tuo_quyu_qi = None     # 拖检测区域按下那一刻的账（手柄 / 起始框 / 按点）
        self._zimu = []              # 现在要叠在画面上的字幕（外面算好塞进来）
        self._zimu_jizhun = HUA_ZIMU_JIZHUN   # 字幕坐标的基准分辨率
        self._zai_kuang_xuan = False  # 是否正处于框选状态
        self._kuang_xuan_yong = "quyu"  # 这次框选干什么用："quyu" 检测区域 / "zhemo" 字幕遮罩
        # 鼠标模式：标准的（双击画面 = 把选中的字幕搬过去）/ 拖放的（拖锚点方块
        # 移动字幕）。照 AEG 那两种 visual tool（src/visual_tool_cross.cpp /
        # visual_tool_drag.cpp），右键菜单里切换。
        self._shu_biao_mo = "biaozhun"
        self._dingwei_kuai = None    # 拖放模式：选中字幕的锚点方块（控件坐标 QPoint）
        self._dingwei_kuai_xu = None  # 那个方块是第几条字幕的（别的行方块靠它让位）
        self._zai_tuo_pos = False    # 正按着锚点方块拖
        # 上一次画字幕层时，各条字幕的锚点落在哪（脚本坐标）：{第几条: (x, y)}
        self._maodian_ji = {}
        # 遮盖矢量图：上一笔真画出来的框（脚本坐标）+ 对齐 + \pN
        # {第几条: (左, 上, 右, 下, \an, \pN)}；拖角/拖边算的就是这个框
        self._kuang_ji = {}
        self._shiliang_kuang = None   # 选中的那条矢量图在画面上的框（控件坐标 QRectF）
        self._shiliang_xu = None      # 那是第几条
        self._zai_tuo_kuang = False   # 正按着矢量图的框/手柄拖
        self._kuang_shou = None       # 拖的是哪个手柄（"nw"…"w" / "nei" = 框里）
        self._tuo_qi = None          # 拖拽起点（原始像素）
        self._tuo_dao = None         # 拖拽终点（原始像素）
        # 画面上方飘的小提示（保存完给个明确反馈，不然按了 Ctrl+S 心里没底）
        self._tishi = ""
        self._tishi_dao = 0.0
        # mpv 渲染上下文（建一次，关窗口时释放）
        self._mpv = None             # MpvBofang
        self._render = None
        self._hui_c = None           # mpv 的回调，得留着引用，不然会被回收
        self._gl_qu = None
        self._guan_le = False        # 已经松开了，mpv 再回调就别理它
        # 字幕层缓存：(指纹, QImage)。画面上叠的那层字幕逐字量宽度、折行、
        # 描边加填充，比贴一张现成的图贵几十倍，而它只在"换条 / 淡入淡出
        # 进度变了 / 画面尺寸变了"时才真不一样 —— 播放时一秒 30 帧里绝大
        # 多数帧画出来的东西一个像素都不差，白画。
        self._zimu_tu = None
        # mpv 每出来一帧、重画之前先叫外面一声：外面按 mpv 这一帧的时刻把
        # 画面上那层字幕换好（拖动时字幕得跟画面一起出，不能跑在画面前头）
        self._huan_zhen_hui = None
        self.xin_zhen_dao.connect(self._shuo_hua, Qt.QueuedConnection)
        self.setMouseTracking(True)

    # ---- 检测区域 ----
    def quyu(self):
        return self._quyu

    def shezhi_quyu(self, quyu):
        """从外面同步区域（面板清空/换视频时用）"""
        self._quyu = tuple(int(v) for v in quyu) if quyu else None
        self.update()

    # ---- 只看框选的那一块（四层布局第 1 层）----------------------
    def kan_qu(self):
        """现在只看的是哪一块（视频原始像素）；看整幅时给 None"""
        return self._kan_qu

    def shezhi_quyu_zhemo(self, kai):
        """② 「不使用遮罩」：True = 框外不涂黑，整幅视频都看得见（框还画着）"""
        self._quyu_zhemo = bool(kai)
        self.update()

    def quyu_kuang_xian(self):
        """画面上那条选区虚线框现在显不显示"""
        return self._quyu_kuang_xian

    def shezhi_quyu_kuang_xian(self, kai):
        """视频右键「隐藏选区框」：不显示虚线框，区域本身一个字都不动"""
        self._quyu_kuang_xian = bool(kai)
        self.update()

    def shezhi_kan_qu(self, qu):
        """只显示框选的这一块：mpv 真裁掉框外，剩下这块放大铺满控件

        坐标还是按视频原始像素算（字幕、遮罩、拖放方块都不变），只是画的时候
        把原点挪到框的左上角、比例换成"框宽 -> 控件宽"。
        """
        qu = tuple(int(v) for v in qu) if qu else None
        if qu == self._kan_qu:
            return
        self._kan_qu = qu
        self._gao_mpv_crop()
        self._zimu_tu = None            # 字幕层缓存作废（基准变了）
        self.chicun_bian.emit()
        self.update()

    def _gao_mpv_crop(self):
        """把「只看这一块」告诉 mpv：video-crop=WxH+X+Y（视频像素）

        空串 = 撤掉裁剪，恢复整幅。mpv 0.36 起才有这个属性，读不到就什么都不做
        （画面照样是整幅，只是不放大）。
        """
        mpv = getattr(self, "_mpv", None)
        if mpv is None or getattr(mpv, "h", None) is None:
            return
        qu = self._kan_qu
        if qu:
            x, y, w, h = qu
            # 夹在视频范围内：拖框拖出界也不能把裁剪尺寸报大
            vw = int(self._shipin_kuan or 0)
            vh = int(self._shipin_gao or 0)
            if vw > 0 and vh > 0:
                x = max(0, min(x, vw - 1))
                y = max(0, min(y, vh - 1))
                w = max(1, min(w, vw - x))
                h = max(1, min(h, vh - y))
            zhi = f"{max(1, w)}x{max(1, h)}+{max(0, x)}+{max(0, y)}"
        else:
            zhi = ""
        try:
            mpv._she("video-crop", zhi)
        except Exception:  # noqa
            pass

    def _kan_chi(self):
        """显示用的 (原点x, 原点y, 宽, 高)：看区域时是区域，否则整幅"""
        if self._kan_qu:
            x, y, w, h = self._kan_qu
            return float(x), float(y), float(max(1, w)), float(max(1, h))
        w, h = self._shipin_kuan, self._shipin_gao
        if (w <= 0 or h <= 0) and self._tupian is not None and not self._tupian.isNull():
            w, h = self._tupian.width(), self._tupian.height()
        return 0.0, 0.0, float(max(0, w)), float(max(0, h))

    def zai_kuang_xuan(self):
        return self._zai_kuang_xuan

    def kaishi_kuang_xuan(self, yong="quyu"):
        """进框选状态。yong：\"quyu\" 框检测区域 / \"zhemo\" 画字幕遮罩 / \"shiliang\" 画遮盖矢量图"""
        self._zai_kuang_xuan = True
        self._kuang_xuan_yong = yong
        if yong == "quyu":
            self._quyu_kuang_xian = True    # 重新框区域:那条框得显出来，不然画完看不见
        self._tuo_qi = None
        self._tuo_dao = None
        self._zai_tuo_quyu = False    # 别让"拖旧框"半路插进来
        self._tuo_quyu_qi = None
        self._quyu_shou = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def tingzhi_kuang_xuan(self):
        self._zai_kuang_xuan = False
        self._tuo_qi = None
        self._tuo_dao = None
        self._zai_tuo_quyu = False
        self._tuo_quyu_qi = None
        self._quyu_shou = None
        # 松手后光标照 AEG：就是系统箭头，不搞小手（两种鼠标模式都一样）
        self.setCursor(Qt.ArrowCursor)
        self.update()

    # ---- 鼠标模式：标准（双击定位）/ 拖放（拖锚点方块移动），照 AEG 的两种工具 ----
    def shu_biao_mo(self):
        return self._shu_biao_mo

    def shezhi_shu_biao_mo(self, mo):
        """切鼠标模式。拖放模式才在画面上摆锚点方块，标准模式把它收掉"""
        self._shu_biao_mo = "tuofang" if mo == "tuofang" else "biaozhun"
        if self._shu_biao_mo != "tuofang":
            self._zai_tuo_pos = False
            self._dingwei_kuai = None
            self._dingwei_kuai_xu = None
            self._zai_tuo_kuang = False
            self._kuang_shou = None
            self._shiliang_kuang = None
            self._shiliang_xu = None
        if not self._zai_kuang_xuan:
            self.setCursor(Qt.ArrowCursor)   # 照 AEG：拖放模式也是系统箭头
        self.update()

    def shezhi_dingwei_kuai(self, dian, xu=None):
        """拖放模式选中那条的锚点方块摆在哪（控件坐标 QPoint）；None = 收起来不画

        xu 是这条是第几条（画别的行方块时给它让位、按它走选中色）。
        """
        xin = (
            QtCore.QPoint(int(dian.x()), int(dian.y())) if dian is not None else None
        )
        if xin is None:
            self._dingwei_kuai_xu = None
        if xin == self._dingwei_kuai and xu == self._dingwei_kuai_xu:
            return          # 没挪就别重画（字幕层每次重画都会来问一遍）
        self._dingwei_kuai = xin
        self._dingwei_kuai_xu = None if xu is None else int(xu)
        self.update()

    def tiao_maodian(self, xu):
        """第 xu 条字幕锚在控件哪个点 —— 拿画面真画那一笔算出来的值

        画面里那层字幕是逐条画上去的，画的时候顺手把锚点记在了那条身上
        （见 _hua_ass_tiao 末尾）。拖放方块直接用这个，跟画面显示必然一致，
        不会出现"方块和字幕差了十万八千里"。这条此刻不在画面上（播放头没压
        着它）就给 None。
        """
        jd = self._maodian_ji.get(int(xu))
        if jd is None:
            return None
        return self.kongjian_zuobiao(jd[0], jd[1])

    # ---- 遮盖矢量图：框住的那块能拖角改长宽 / 拖里面挪位置 ----
    def tiao_kuang_juben(self, xu):
        """第 xu 条矢量图画出来的框（脚本坐标）+ 它对的对齐 + \\pN

        跟锚点一个道理：这是画面真画那一笔量出来的，手柄照它摆、拖完也算回
        \\fscx/\\fscy/\\pos，两边永远对得上。这条此刻不在画面上就给 None。
        """
        ju = self._kuang_ji.get(int(xu))
        return tuple(ju) if ju else None

    def tiao_kuang(self, xu):
        """第 xu 条矢量图画在控件哪个框里（QRectF）；没这条给 None"""
        ju = self._kuang_ji.get(int(xu))
        if not ju:
            return None
        q = self.kongjian_zuobiao(ju[0], ju[1])
        r = self.kongjian_zuobiao(ju[2], ju[3])
        if q is None or r is None:
            return None
        return QtCore.QRectF(
            QtCore.QPointF(q), QtCore.QPointF(r)
        ).normalized()

    def shezhi_shiliang_kuang(self, kuang, xu=None):
        """拖放模式：选中的那条矢量图的框摆在哪（控件坐标 QRectF）；None = 收起来

        xu = 那是第几条（画框的时候按它认是哪条；拖别的东西拖到一半时也不认错）。
        """
        xin = None
        if kuang is not None:
            xin = QtCore.QRectF(kuang).normalized()
        xu = None if xu is None else int(xu)
        if xin == self._shiliang_kuang and xu == self._shiliang_xu:
            return
        self._shiliang_kuang = xin
        self._shiliang_xu = xu
        self.update()

    def _shou_wei_zhi(self):
        """矢量图那 8 个手柄在控件坐标里各在哪（四角 + 四边中点）"""
        r = self._shiliang_kuang
        if r is None:
            return {}
        cx = (r.left() + r.right()) / 2.0
        cy = (r.top() + r.bottom()) / 2.0
        return {
            "nw": (r.left(), r.top()), "n": (cx, r.top()),
            "ne": (r.right(), r.top()), "w": (r.left(), cy),
            "e": (r.right(), cy), "sw": (r.left(), r.bottom()),
            "s": (cx, r.bottom()), "se": (r.right(), r.bottom()),
        }

    def _shou_bing(self, dian):
        """鼠标压在选中矢量图的哪个手柄上；在框里给 "nei"；没压着给 None"""
        r = self._shiliang_kuang
        if r is None or self._shiliang_xu is None:
            return None
        b = float(SHILIANG_SHOU_BAN + SHILIANG_SHOU_BAN_JIA)
        for shou, (x, y) in self._shou_wei_zhi().items():
            if abs(dian.x() - x) <= b and abs(dian.y() - y) <= b:
                return shou
        if r.contains(QtCore.QPointF(dian)):
            return "nei"
        return None

    def _shiliang_zai(self, dian):
        """点在哪个遮盖矢量图的框里 -> 第几条（选中的那条先认；都认不到给 None）"""
        for xu in sorted(
            self._kuang_ji, key=lambda x: (x != self._shiliang_xu, x)
        ):
            ju = self._kuang_ji[xu]
            q = self.kongjian_zuobiao(ju[0], ju[1])
            r = self.kongjian_zuobiao(ju[2], ju[3])
            if q is None or r is None:
                continue
            kuang = QtCore.QRectF(
                QtCore.QPointF(q), QtCore.QPointF(r)
            ).normalized()
            if kuang.contains(QtCore.QPointF(dian)):
                return int(xu)
        return None

    # ---- 画面上飘的小提示（保存完给人一个明确的反馈） ----
    def xianshi_tishi(self, wen, miao=1.6):
        """在画面上方飘一条小提示，过一会儿自己消失

        保存字幕这类动作做完必须让人看得见 —— 不然会反复按 Ctrl+S 试探。
        """
        self._tishi = str(wen or "")
        self._tishi_dao = time.time() + float(miao)
        self.update()
        QtCore.QTimer.singleShot(
            int(float(miao) * 1000) + 40, self._tishi_gai_mei
        )

    def _tishi_gai_mei(self):
        """到点了就把提示收掉（期间又飘了新的一条就不动它）"""
        if not self._tishi or time.time() < self._tishi_dao:
            return
        self._tishi = ""
        self.update()

    def _hua_tishi(self, huabi):
        """把这条提示画在画面上方正中（盖在字幕层上面）"""
        if not self._tishi:
            return
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
        ziti = QtGui.QFont(huabi.font())
        ziti.setPointSize(max(11, int(self.height() / 46)))
        ziti.setBold(True)
        huabi.setFont(ziti)
        kuang = huabi.fontMetrics().boundingRect(self._tishi).adjusted(
            -18, -10, 18, 10
        )
        kuang.moveCenter(
            QtCore.QPoint(self.width() // 2, max(34, int(self.height() * 0.07)))
        )
        huabi.setPen(Qt.NoPen)
        huabi.setBrush(QtGui.QColor(0, 0, 0, 180))
        huabi.drawRoundedRect(kuang, 8, 8)
        huabi.setPen(QtGui.QColor(255, 255, 255))
        huabi.drawText(kuang, Qt.AlignCenter, self._tishi)
        huabi.restore()

    def _zai_dingwei_kuai(self, dian):
        """鼠标是不是压在这个锚点方块上（留了点富余，好按）"""
        if self._dingwei_kuai is None:
            return False
        return (
            abs(dian.x() - self._dingwei_kuai.x()) <= DINGWEI_KUAI_BAN + 2
            and abs(dian.y() - self._dingwei_kuai.y()) <= DINGWEI_KUAI_BAN + 2
        )

    def _an_xia_de_kuai(self, dian):
        """拖放模式按下时压在第几条的方块上；没压到给 None

        选中那条的方块先认（拖着的时候它跟鼠标走），再认别的行的
        （照 AEG 的 GetFeatureAt：压住谁就是谁的）。
        """
        if self._shu_biao_mo != "tuofang":
            return None
        if self._zai_dingwei_kuai(dian):
            return self._dingwei_kuai_xu
        for xu, jd in self._maodian_ji.items():
            d = self.kongjian_zuobiao(jd[0], jd[1])
            if d is None:
                continue
            if (
                abs(dian.x() - d.x()) <= DINGWEI_KUAI_BAN + 2
                and abs(dian.y() - d.y()) <= DINGWEI_KUAI_BAN + 2
            ):
                return int(xu)
        return None

    # ---- 坐标换算：控件像素 <-> 视频原始像素 ----
    def _suofang_bi(self):
        """显示用的原始像素 -> 控件像素的比例；算不出来给 0"""
        mubiao = self.mubiao_qu()
        _qx, _qy, iw, _ih = self._kan_chi()
        if iw <= 0 or mubiao.width() <= 0:
            return 0.0, mubiao
        return mubiao.width() / float(iw), mubiao

    def _dao_yuanshi(self, dian):
        """控件里的点 -> 视频原始像素（夹在画面内）"""
        bi, mubiao = self._suofang_bi()
        if bi <= 0:
            return None
        qx, qy, iw, ih = self._kan_chi()
        x = qx + (dian.x() - mubiao.left()) / bi
        y = qy + (dian.y() - mubiao.top()) / bi
        return (
            max(qx, min(qx + float(iw), x)),
            max(qy, min(qy + float(ih), y)),
        )

    def _quyu_kongjian_ju(self):
        """检测区域 -> 屏幕坐标 (x1, y1, x2, y2)；没区域 / 没画面返回 None"""
        qu = self._quyu
        if not qu:
            return None
        mubiao = self.mubiao_qu()
        if mubiao.width() <= 0:
            return None
        qx, qy, iw, _ih = self._kan_chi()
        if iw <= 0:
            return None
        bi = mubiao.width() / float(iw)
        x1 = mubiao.left() + (qu[0] - qx) * bi
        y1 = mubiao.top() + (qu[1] - qy) * bi
        return (x1, y1, x1 + qu[2] * bi, y1 + qu[3] * bi)

    def _quyu_shou_ming(self, dian):
        """鼠标压在检测区域的哪儿：边（"l"/"r"/"t"/"b"）/ 角（俩拼起来）/ "nei"（框里）

        没设检测区域、或鼠标没挨着它，返回 None。
        """
        if self._kan_qu:
            # 只看框选区域时，整幅画面就是那个框 —— 再让它能拖着改，
            # 左键点哪儿都会被它抢走，字幕拖不动、遮罩也画不了
            return None
        if not self._quyu_kuang_xian:
            # 虚线框藏起来时不接鼠标：看不见的框不该抢左键
            return None
        ju = self._quyu_kongjian_ju()
        if ju is None:
            return None
        x1, y1, x2, y2 = ju
        x = float(dian.x())
        y = float(dian.y())
        rong = QUYU_SHOU_RONG
        if x < x1 - rong or x > x2 + rong or y < y1 - rong or y > y2 + rong:
            return None
        ming = ""
        if abs(y - y1) <= rong:
            ming += "t"
        if abs(y - y2) <= rong:
            ming += "b"
        if abs(x - x1) <= rong:
            ming += "l"
        if abs(x - x2) <= rong:
            ming += "r"
        if not ming:
            # 框里面：拖放模式下这块要留给锚点方块 / 矢量图手柄，不抢
            return None if self._shu_biao_mo == "tuofang" else "nei"
        return ming

    def _tuo_quyu_dao(self, dian):
        """按着的手柄把检测区域改到鼠标这儿（dian = 视频原始像素）

        框里拖 = 整体挪，尺寸不变；边 / 角拖 = 只动那一条边。
        最小留 QUYU_ZUI_XIAO 像素，别拖成一条线；整体挪不让框出画面。
        """
        qi = self._tuo_quyu_qi
        yuan = self.yuan_chicun()
        if qi is None or dian is None or yuan is None:
            return
        iw, ih = float(yuan[0]), float(yuan[1])
        qx, qy, qw, qh = (float(v) for v in qi["qu"])
        x, y = float(dian[0]), float(dian[1])
        if qi["shou"] == "nei":
            nx = min(max(0.0, qx + (x - qi["an_x"])), max(0.0, iw - qw))
            ny = min(max(0.0, qy + (y - qi["an_y"])), max(0.0, ih - qh))
            self._quyu = (
                int(round(nx)), int(round(ny)),
                int(round(qw)), int(round(qh)),
            )
            return
        shou = qi["shou"]
        x2 = qx + qw
        y2 = qy + qh
        zui = float(QUYU_ZUI_XIAO)
        if "l" in shou:
            qx = min(max(0.0, x), x2 - zui)
        if "r" in shou:
            x2 = max(min(iw, x), qx + zui)
        if "t" in shou:
            qy = min(max(0.0, y), y2 - zui)
        if "b" in shou:
            y2 = max(min(ih, y), qy + zui)
        self._quyu = (
            int(round(qx)), int(round(qy)),
            int(round(x2 - qx)), int(round(y2 - qy)),
        )

    def _geng_xin_quyu_guangbiao(self, dian):
        """鼠标挨着检测区域就把光标换成对应形状（离开换回系统箭头）"""
        shou = self._quyu_shou_ming(dian)
        if shou == self._quyu_shou:
            return
        self._quyu_shou = shou
        if shou is None:
            self.setCursor(Qt.ArrowCursor)
        elif shou == "nei":
            self.setCursor(Qt.SizeAllCursor)
        elif ("t" in shou and "l" in shou) or ("b" in shou and "r" in shou):
            self.setCursor(Qt.SizeFDiagCursor)
        elif ("t" in shou and "r" in shou) or ("b" in shou and "l" in shou):
            self.setCursor(Qt.SizeBDiagCursor)
        elif "l" in shou or "r" in shou:
            self.setCursor(Qt.SizeHorCursor)
        else:
            self.setCursor(Qt.SizeVerCursor)

    def _tuo_chu_de_qu(self):
        """拖出来的矩形 -> (x,y,w,h) 原始像素；太小当没拖"""
        if self._tuo_qi is None or self._tuo_dao is None:
            return None
        x1, y1 = self._tuo_qi
        x2, y2 = self._tuo_dao
        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1
        w = int(round(x2 - x1))
        h = int(round(y2 - y1))
        if w < 8 or h < 8:
            return None
        return (int(round(x1)), int(round(y1)), w, h)

    def _qu_zhuan_juben(self, qu):
        """拖出来的 (x,y,w,h) 视频原始像素 -> 脚本坐标 (左,上,右,下)

        ASS 的 \\clip 写在脚本坐标系里（PlayRes），不是视频像素。AEG 的
        ToScriptCoords 也是这么换算的（脚本坐标 = 视频像素 × 脚本分辨率 / 视频尺寸）。
        """
        yuan = self.yuan_chicun()
        if not qu or yuan is None:
            return None
        jw, jh = self._zimu_jizhun
        bi_x = float(jw) / float(yuan[0])
        bi_y = float(jh) / float(yuan[1])
        return (
            int(round(qu[0] * bi_x)),
            int(round(qu[1] * bi_y)),
            int(round((qu[0] + qu[2]) * bi_x)),
            int(round((qu[1] + qu[3]) * bi_y)),
        )

    # ---- 鼠标：框选 / 拖放 ----
    def mousePressEvent(self, event):
        if not self._zai_kuang_xuan and event.button() == Qt.LeftButton:
            # 已经画好的检测区域：鼠标压在它的边 / 角 / 框里就能直接拖着改，
            # 不用再点一次「框选区域」重画一遍
            shou = self._quyu_shou_ming(event.pos())
            if shou is not None:
                dian = self._dao_yuanshi(event.pos())
                if dian is not None and self._quyu:
                    self._zai_tuo_quyu = True
                    self._quyu_shou = shou
                    self._tuo_quyu_qi = {
                        "shou": shou,
                        "qu": tuple(self._quyu),
                        "an_x": float(dian[0]),
                        "an_y": float(dian[1]),
                    }
                    event.accept()
                    return
        if self._zai_kuang_xuan and event.button() == Qt.LeftButton:
            dian = self._dao_yuanshi(event.pos())
            if dian is not None:
                self._tuo_qi = dian
                self._tuo_dao = dian
                event.accept()
                return
        if self._shu_biao_mo == "tuofang" and event.button() == Qt.LeftButton:
            # 遮盖矢量图：先认选中那条的手柄 / 框里（拖长宽 / 挪位置），
            # 再认锚点方块（老一套），最后认别的矢量图的框（点一下 = 选中它）
            shou = self._shou_bing(event.pos())
            if shou is not None:
                self._zai_tuo_kuang = True
                self._kuang_shou = shou
                zu = self.juben_zuobiao(event.pos())
                if zu is not None:
                    self.kuang_tuo_qi.emit((self._shiliang_xu, shou, zu))
                event.accept()
                return
            xu = self._an_xia_de_kuai(event.pos())
            if xu is not None:
                # 按住了画面上某一行的锚点方块：开始拖（位置由外面记，这里只管报坐标）
                # 照 AEG：拖着的时候光标还是系统箭头，不变小手
                self._zai_tuo_pos = True
                zu = self.juben_zuobiao(event.pos())
                if zu is not None:
                    self.pos_tuo_qi.emit((xu, zu))
                event.accept()
                return
            xu = self._shiliang_zai(event.pos())
            if xu is not None:
                # 点在一条矢量图的框里（还不是选中的那条）：把它选中，框就出来了
                self.kuang_dian.emit(int(xu))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._zai_tuo_quyu:
            dian = self._dao_yuanshi(event.pos())
            if dian is not None:
                self._tuo_quyu_dao(dian)
                self.update()
            event.accept()
            return
        if self._zai_kuang_xuan and self._tuo_qi is not None:
            dian = self._dao_yuanshi(event.pos())
            if dian is not None:
                self._tuo_dao = dian
                self.update()
            event.accept()
            return
        if self._zai_tuo_kuang:
            zu = self.juben_zuobiao(event.pos())
            if zu is not None:
                # 框摆到哪儿由外面按 AEG 那套数值算（1 像素 = 1.25 个点），算完
                # 直接 shezhi_shiliang_kuang 摆回来；这儿只管报坐标
                self.kuang_tuo.emit((zu[0], zu[1], self._xiu_shi_ming(event)))
            event.accept()
            return
        if self._zai_tuo_pos:
            zu = self.juben_zuobiao(event.pos())
            if zu is not None:
                self._dingwei_kuai = event.pos()    # 方块跟着鼠标走，别等外面回话
                self.pos_tuo.emit(zu)
                self.update()
            event.accept()
            return
        if (
            not self._zai_kuang_xuan
            and not self._zai_tuo_kuang
            and not self._zai_tuo_pos
        ):
            # 没在干别的：鼠标挨着检测区域就换光标，暗示这儿能拖
            self._geng_xin_quyu_guangbiao(event.pos())
        super().mouseMoveEvent(event)

    @staticmethod
    def _xiu_shi_ming(event):
        """拖的时候按着的修饰键：shift 保长宽比 / alt 以中心缩放"""
        xiu = []
        m = event.modifiers() if event is not None else Qt.NoModifier
        if m & Qt.ShiftModifier:
            xiu.append("shift")
        if m & Qt.AltModifier:
            xiu.append("alt")
        return tuple(xiu)

    def mouseDoubleClickEvent(self, event):
        """标准模式：双击画面 = 把选中的字幕搬到这个点（照 AEG 的 cross 工具）

        拖放模式不认双击 —— 那会儿鼠标是拿来拖锚点的；框选期间也不认。
        """
        # 双击的头一下会先按一次左键，可能刚把"拖检测区域"点起来；双击这里收掉，
        # 免得接着一动鼠标把检测区域也拖走了
        self._zai_tuo_quyu = False
        self._tuo_quyu_qi = None
        if (
            self._shu_biao_mo == "biaozhun"
            and not self._zai_kuang_xuan
            and event.button() == Qt.LeftButton
        ):
            self.shuangji.emit(event.pos())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event):
        if self._zai_tuo_quyu and event.button() == Qt.LeftButton:
            # 松开才往外报：拖的过程中只在自己这儿动，松手这一下才真生效。
            # 区域一点没变（只是点了一下）就不报，免得白记一条历史。
            qi = self._tuo_quyu_qi
            qu = tuple(self._quyu) if self._quyu else None
            yuan = tuple(qi["qu"]) if qi else None
            self._zai_tuo_quyu = False
            self._tuo_quyu_qi = None
            if qu and qu != yuan:
                self.quyu_bian.emit(qu)
            self.update()
            event.accept()
            return
        if self._zai_tuo_kuang and event.button() == Qt.LeftButton:
            self._zai_tuo_kuang = False
            self.setCursor(Qt.ArrowCursor)   # 照 AEG：松手也是系统箭头
            zu = self.juben_zuobiao(event.pos())
            if zu is not None:
                self.kuang_tuo_wan.emit(
                    (zu[0], zu[1], self._xiu_shi_ming(event))
                )
            else:
                self.kuang_tuo_wan.emit(None)
            self.update()
            event.accept()
            return
        if self._zai_tuo_pos and event.button() == Qt.LeftButton:
            self._zai_tuo_pos = False
            self.setCursor(Qt.ArrowCursor)   # 照 AEG：松手也是系统箭头
            zu = self.juben_zuobiao(event.pos())
            if zu is not None:
                self._dingwei_kuai = event.pos()
            self.pos_tuo_wan.emit(zu)      # 松手这一下才真写进字幕文件
            self.update()
            event.accept()
            return
        if (
            self._zai_kuang_xuan
            and event.button() == Qt.LeftButton
            and self._tuo_qi is not None
        ):
            dian = self._dao_yuanshi(event.pos())
            if dian is not None:
                self._tuo_dao = dian
            qu = self._tuo_chu_de_qu()
            yong = self._kuang_xuan_yong
            self.tingzhi_kuang_xuan()
            if yong == "zhemo":
                # 画字幕遮罩：报脚本坐标出去，外面写进那条字幕的 \clip
                self.zhemo_bian.emit(self._qu_zhuan_juben(qu) if qu else None)
            elif yong == "shiliang":
                # 画遮盖矢量图：报脚本坐标出去，外面新建一条 \p1 的方块盖住那儿
                self.shiliang_bian.emit(self._qu_zhuan_juben(qu) if qu else None)
            elif qu:
                self._quyu = qu
                self.quyu_bian.emit(qu)
            else:
                self.quyu_bian.emit(None)   # 只是点了一下，不改已有区域
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        """画面里点右键：交给外面弹菜单（复制坐标 / 拆分视频，照 AEG）

        菜单本身归主窗口弹（它才知道当前字幕基准分辨率、独立窗口开没开），
        这儿只把"在哪个点按的"报上去，控件坐标，外面自己换算。
        """
        self.youjian.emit(event.pos())
        event.accept()

    def juben_zuobiao(self, dian):
        """画面里的点 -> 脚本坐标 (x, y)，照 Aegisub 的 ToScriptCoords

        AEG 右键菜单里"复制坐标到剪贴板"拷的就是这个坐标系里的值
        （src/command/video.cpp 的 video_copy_coordinates ->
        GetMousePosition().Str()），而 GetMousePosition 走的是
        src/visual_tool.cpp 的 ToScriptCoords：

            脚本坐标 = 视频像素 × 脚本分辨率 / 视频尺寸

        我们照这个来：先用 _dao_yuanshi 还原到视频原始像素（去黑边、去缩放），
        再按画面的基准分辨率（ASS 的 PlayRes）缩放。没视频给 None。
        """
        yuan = self.yuan_chicun()
        if yuan is None:
            return None
        d = self._dao_yuanshi(dian)
        if d is None:
            return None
        jw, jh = self._zimu_jizhun
        return (
            float(d[0]) * float(jw) / float(yuan[0]),
            float(d[1]) * float(jh) / float(yuan[1]),
        )

    def kongjian_zuobiao(self, jx, jy):
        """脚本坐标 (x,y) -> 控件坐标 QPoint（juben_zuobiao 的反过程）

        拖放模式拿它算锚点方块该画在哪；没视频给 None。
        """
        yuan = self.yuan_chicun()
        if yuan is None:
            return None
        bi, mubiao = self._suofang_bi()
        if bi <= 0:
            return None
        jw, jh = self._zimu_jizhun
        ix = float(jx) * float(yuan[0]) / float(jw)
        iy = float(jy) * float(yuan[1]) / float(jh)
        qx, qy, _qw, _qh = self._kan_chi()
        return QtCore.QPoint(
            int(round(mubiao.left() + (ix - qx) * bi)),
            int(round(mubiao.top() + (iy - qy) * bi)),
        )

    def shezhi_kuang(self, kuang):
        """更新检测框（视频原始像素坐标），空列表 = 清掉"""
        self._kuang = list(kuang or [])
        self.update()

    def dangqian_kuang(self):
        """画面现在正显示着的那几个检测框（跟随播放要用：没检测的帧别把它擦了）"""
        return list(self._kuang)

    def qingkong_kuang(self):
        if self._kuang:
            self._kuang = []
            self.update()

    def shezhi_shipin_chicun(self, kuan, gao):
        self._shipin_kuan = max(0, int(kuan or 0))
        self._shipin_gao = max(0, int(gao or 0))
        self.chicun_bian.emit()

    def yuan_chicun(self):
        """视频原始尺寸 -> (宽, 高)；没视频给 None"""
        if self._shipin_kuan <= 0 or self._shipin_gao <= 0:
            return None
        return (self._shipin_kuan, self._shipin_gao)

    def xianshi_chicun(self):
        """该把帧缩到多大 -> (宽, 高)；算不出来给 None"""
        qu = self.mubiao_qu()
        if qu.width() <= 8 or qu.height() <= 8:
            return None
        return (qu.width(), qu.height())

    def shezhi_zhen(self, qimage):
        self._tupian = qimage
        self.update()

    def shezhi_zimu(self, tiao, jizhun=None):
        """画面里要叠的字幕：[{"hang": [文字行...], "gs": 格式}]，空列表 = 不画

        外面（主窗口）按播放头算好再塞进来，这儿只管画。一样就不重画。
        """
        if jizhun:
            kuan = max(1, int(jizhun[0]))
            gao = max(1, int(jizhun[1]))
            self._zimu_jizhun = (kuan, gao)
        tiao = list(tiao or [])
        if tiao == self._zimu:
            return
        self._zimu = tiao
        # 锚点底账马上算好：光看格式就定，跟字体排版无关。不能等真画那一笔
        # 再记 —— 那一笔有缓存，指纹没变就不画、账就一直空着，画面上别的行
        # 的拖放方块会一个都出不来。
        self._maodian_ji = {
            int(t.get("xu", -1)): _zimu_maodian_zhi(
                t.get("gs") or {}, self._zimu_jizhun
            )
            for t in tiao
        }
        self.update()

    def qingkong(self):
        self._tupian = None
        self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.chicun_bian.emit()

    def mubiao_qu(self):
        """画面在控件里的实际显示矩形"""
        w = max(1, self.width())
        h = max(1, self.height())
        _qx, _qy, iw, ih = self._kan_chi()
        if iw <= 0 or ih <= 0:
            return QtCore.QRect()
        bi = min(w / float(iw), h / float(ih))
        tw = max(1, int(round(iw * bi)))
        th = max(1, int(round(ih * bi)))
        return QtCore.QRect((w - tw) // 2, (h - th) // 2, tw, th)

    # ---- mpv：把视频渲染进这块画布 ----
    def shezhi_mpv(self, mpv):
        """接上播放内核（真正的渲染上下文等 GL 起来了再建，见 zhunbei_mpv）"""
        self._mpv = mpv

    def zhunbei_mpv(self):
        """保证渲染上下文已建好

        必须赶在载入视频之前建好 —— mpv 那边要是载入时还没看到渲染上下文，
        它就自己去开一个窗口（那画面就跑到我们控件外面去了）。
        """
        if self._render is not None:
            return True
        try:
            # 先把 GL 上下文拉起来（Qt 会在这一步把 initializeGL 叫起来）
            self.makeCurrent()
            self.doneCurrent()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：OpenGL 还没准备好（{cuowu}）")
        self._jian_render()
        return self._render is not None

    def initializeGL(self):
        self._jian_render()

    def _jian_render(self):
        """建 mpv 的渲染上下文（得 GL 已就绪 + 已有内核句柄，两个都齐了才建）"""
        if self._render is not None or self._mpv is None or self._guan_le:
            return          # _guan_le：已经松手了（关窗口），别再建
        handle = getattr(self._mpv, "h", None)
        if handle is None:
            return
        d = jiazai_mpv()
        if d is None:
            return
        try:
            self.makeCurrent()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：拿不到 OpenGL 上下文（{cuowu}）")
            return
        try:
            self._gl_qu = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
            )(_qu_gl_hanshu)
            can = _MpvOpenglInitParams(
                ctypes.cast(self._gl_qu, ctypes.c_void_p), None
            )
            can_shu = (_MpvRenderParam * 3)(
                _MpvRenderParam(
                    MPV_RENDER_PARAM_API_TYPE,
                    ctypes.cast(_API_TYPE_OPENGL, ctypes.c_void_p),
                ),
                _MpvRenderParam(
                    MPV_RENDER_PARAM_OPENGL_INIT_PARAMS,
                    ctypes.cast(ctypes.byref(can), ctypes.c_void_p),
                ),
                _MpvRenderParam(MPV_RENDER_PARAM_INVALID, None),
            )
            zhi = ctypes.c_void_p()
            hao = d.mpv_render_context_create(
                ctypes.byref(zhi), handle, can_shu
            )
            if hao < 0:
                logger.error(
                    f"视频工作台：mpv 渲染上下文建不起来（错误码 {hao}）"
                )
                return
            self._render = zhi
            # 画面控件搬过窗口（拆分视频）时会重新建上下文，这儿把"别理 mpv"
            # 那道闸门放回去，不然搬回来之后 mpv 再叫重画全被挡掉
            self._guan_le = False
            # mpv 那边说有新画面就回主线程重画（回调是它自己的线程调的）
            self._hui_c = ctypes.CFUNCTYPE(
                None, ctypes.c_void_p
            )(self._mpv_shuo_hua)
            d.mpv_render_context_set_update_callback(
                self._render, ctypes.cast(self._hui_c, ctypes.c_void_p), None
            )
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：建 mpv 渲染上下文出错（{cuowu}）")
        finally:
            self.doneCurrent()

    def _mpv_shuo_hua(self, *_a):
        """mpv 说"该重画了"（这是它自己的线程）

        顺手问一句"是不是真新出了一帧视频"：定位（seek）还没走完的时候 mpv
        也会叫我们重画，可画面上还是老那一帧。那种不算新帧 —— 字幕得等真出
        新帧才换，这样画面和字幕永远对在同一个时刻上。
        """
        if self._guan_le:
            return
        xin_zhen = False
        try:
            d = jiazai_mpv()
            if d is not None and self._render:
                xin_zhen = bool(
                    d.mpv_render_context_update(self._render)
                    & MPV_RENDER_UPDATE_FRAME
                )
        except Exception:  # noqa
            pass
        try:
            self.xin_zhen_dao.emit(xin_zhen)
        except Exception:  # noqa
            pass

    def shezhi_huan_zhen_hui(self, hui):
        """外面接这个回调：mpv 每出一帧、重画之前先叫一声（在主线程里叫）"""
        self._huan_zhen_hui = hui

    def _shuo_hua(self):
        """mpv 那边该重画了（已经回到主线程）

        这儿只管叫重画。画面上那层字幕该不该换，挪到 paintGL 里判：那儿能
        先问清楚"这一帧到底是不是真新解出来的视频帧"（见 _zhe_yi_zhen_shi_xin_zhen），
        问准了才重算 —— 而且和画面是同一笔画出去的，一起出来。
        """
        self.update()

    def _rang_mpv_hua(self):
        """让 mpv 把当前这一帧渲染到这块画布上（没有视频就什么都不做）"""
        if self._render is None:
            return
        d = jiazai_mpv()
        if d is None:
            return
        bei = self.devicePixelRatioF()
        kuan = max(1, int(round(self.width() * bei)))
        gao = max(1, int(round(self.height() * bei)))
        fbo = _MpvOpenglFbo(
            int(self.defaultFramebufferObject()), kuan, gao, 0
        )
        fan = ctypes.c_int(1)
        can_shu = (_MpvRenderParam * 3)(
            _MpvRenderParam(
                MPV_RENDER_PARAM_OPENGL_FBO,
                ctypes.cast(ctypes.byref(fbo), ctypes.c_void_p),
            ),
            _MpvRenderParam(
                MPV_RENDER_PARAM_FLIP_Y,
                ctypes.cast(ctypes.byref(fan), ctypes.c_void_p),
            ),
            _MpvRenderParam(MPV_RENDER_PARAM_INVALID, None),
        )
        d.mpv_render_context_render(self._render, can_shu)
        try:
            d.mpv_render_context_report_swap(self._render)
        except Exception:  # noqa
            pass

    def shifang(self, yongjiu=True):
        """松开 mpv 的渲染上下文（得先让 GL 上下文当前）

        yongjiu=True  真关窗口：松完就不再挂回来了
        yongjiu=False 只是画面控件搬个窗口（拆分视频）：控件换了 GL 上下文，
                      老句柄跟着作废，等搬完再挂一个新的上去
        """
        if self._render is None:
            return
        self._guan_le = bool(yongjiu)
        d = jiazai_mpv()
        self.makeCurrent()
        try:
            if d is not None:
                d.mpv_render_context_free(self._render)
        except Exception:  # noqa
            pass
        finally:
            self._render = None
            self._hui_c = None
            self.doneCurrent()

    def _hei_di(self):
        """先把画布刷黑（letterbox 那两条黑边）"""
        global _OPENGL32
        if _OPENGL32 is None:
            _qu_gl_hanshu(None, b"glClearColor")     # 顺手把它载进来
        if not _OPENGL32:
            return
        try:
            _OPENGL32.glClearColor(0.0, 0.0, 0.0, 1.0)
            _OPENGL32.glClear(GL_COLOR_BUFFER_BIT)
        except Exception:  # noqa
            pass

    def _zhe_yi_zhen_shi_xin_zhen(self):
        """接下来要画的这一帧，是不是真解出来的新视频帧

        问 mpv 的渲染接口（get_info + 帧信息里的标记位）。它要是说"重画"或
        "重复上一帧"，那就不是新帧 —— 那会儿画面上还是老那一帧，字幕跟着换
        就跑到画面前头去了。问不出来（老版本 mpv）就一律当新帧，退回老样子，
        宁可字幕跟着时间走，也别卡着不换。
        """
        if self._render is None:
            return False
        d = jiazai_mpv()
        if d is None or not hasattr(d, "mpv_render_context_get_info"):
            return True
        xinxi = _MpvZhenXinxi()
        can = _MpvRenderParam(
            MPV_RENDER_PARAM_NEXT_FRAME_INFO,
            ctypes.cast(ctypes.byref(xinxi), ctypes.c_void_p),
        )
        try:
            hao = d.mpv_render_context_get_info(self._render, can)
        except Exception:  # noqa
            return True
        if hao < 0:
            return True
        if not (xinxi.biaozhi & ZHEN_PRESENT):
            return False
        return not (xinxi.biaozhi & (ZHEN_REDRAW | ZHEN_REPEAT))

    def paintGL(self):
        self._jian_render()          # 头一回画的时候把渲染上下文建上
        tupian = self._tupian
        if tupian is not None and tupian.isNull():
            tupian = None
        if tupian is None:
            # 视频走 mpv，我们只把底刷黑 + 叠自己的东西。
            # 先问清楚这一帧是不是真新帧（得赶在画之前问：它说的是"接下来要
            # 画的这一帧"），画完再按 mpv 现在的位置重算画面上那层字幕 ——
            # 同一笔画出去，字幕和画面就是同一刻出来的，不会字幕先跑。
            shi_xin = self._zhe_yi_zhen_shi_xin_zhen()
            self._hei_di()
            self._rang_mpv_hua()
        else:
            # 整张图塞进来的老路（全片扫描）：每来一张都当新的一帧
            shi_xin = True
        if shi_xin:
            hui = self._huan_zhen_hui
            if hui is not None:
                try:
                    hui()
                except Exception:  # noqa
                    pass
        huabi = QtGui.QPainter(self)
        mubiao = self.mubiao_qu()
        if tupian is not None:
            # 整张图塞进来的老路（全片扫描）：自己贴图
            if (
                tupian.width() == mubiao.width()
                and tupian.height() == mubiao.height()
            ):
                huabi.drawImage(mubiao.topLeft(), tupian)
            else:
                huabi.setRenderHint(
                    QtGui.QPainter.SmoothPixmapTransform, True
                )
                huabi.drawImage(mubiao, tupian)
        # 先画检测区域（框外压暗），再把检测框压在上面，最后叠字幕
        self._hua_quyu(huabi, mubiao)
        self._hua_kuang(huabi, mubiao)
        tu = self._zimu_ceng(mubiao)
        if tu is not None:
            huabi.drawImage(mubiao.topLeft(), tu)
        self._hua_dingwei_kuai(huabi)
        self._hua_shiliang_kuang(huabi)
        self._hua_tishi(huabi)
        huabi.end()

    def _hua_dingwei_kuai(self, huabi):
        """拖放模式：画面上每一行字幕的锚点都画一个可拖的小方块

        照 AEG 的拖放工具（src/visual_tool_drag.cpp 的 OnFileChanged /
        OnFrameChanged 对每一行 IsDisplayed 的都 MakeFeatures，
        Draw 里 DrawAllFeatures 全画出来）：选中的那条用黄色（拖着的时候
        跟鼠标走），别的行用深红（AEG 的 Lines Primary）。
        """
        if self._shu_biao_mo != "tuofang":
            return
        b = float(DINGWEI_KUAI_BAN)
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
        for xu, jd in self._maodian_ji.items():
            dian = self.kongjian_zuobiao(jd[0], jd[1])
            if dian is None:
                continue
            if xu == self._dingwei_kuai_xu:
                continue    # 选中的那条单独画（拖着的时候它跟鼠标走）
            huabi.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1))
            huabi.setBrush(QtGui.QColor(YANSE_DINGWEI_TA))
            huabi.drawRect(QtCore.QRectF(dian.x() - b, dian.y() - b, b * 2.0, b * 2.0))
        if self._dingwei_kuai is not None:
            c = self._dingwei_kuai
            huabi.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1))
            huabi.setBrush(QtGui.QColor(YANSE_DINGWEI))
            huabi.drawRect(QtCore.QRectF(c.x() - b, c.y() - b, b * 2.0, b * 2.0))
        huabi.restore()

    def _hua_shiliang_kuang(self, huabi):
        """拖放模式：选中的那条遮盖矢量图画成一圈框 + 8 个手柄

        AEG 里这种方块只能回样式编辑器拖 \fscx / \fscy 两颗滑块（还是整行一起
        缩放，跟画面看不见关系）；这儿直接在画面上拖角改长宽、拖里面挪位置 ——
        手柄摆在哪用的是这条真画出来的框（_kuang_ji），跟画面必然重合。
        """
        if self._shu_biao_mo != "tuofang" or self._shiliang_kuang is None:
            return
        r = self._shiliang_kuang
        b = float(SHILIANG_SHOU_BAN)
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, False)
        bi_hu = QtGui.QPen(QtGui.QColor(YANSE_SHILIANG), 1)
        bi_hu.setStyle(Qt.DashLine)
        huabi.setPen(bi_hu)
        huabi.setBrush(Qt.NoBrush)
        huabi.drawRect(r)
        huabi.setPen(QtGui.QPen(QtGui.QColor("#202020"), 1))
        huabi.setBrush(QtGui.QColor(YANSE_SHILIANG))
        for _shou, (x, y) in self._shou_wei_zhi().items():
            huabi.drawRect(QtCore.QRectF(x - b, y - b, b * 2.0, b * 2.0))
        huabi.restore()

    def _zimu_ceng(self, mubiao):
        """画面上那层字幕：整层合成一张图缓存着，每帧只贴这张图

        指纹里用的是算好的透明度倍数，不是毫秒 —— 这样 \\fad 渐入渐出的
        时候该重画还得重画，不给它加 fad 的时候一动不动。
        """
        if not self._zimu or mubiao.width() <= 8 or mubiao.height() <= 8:
            return None
        # 画字幕的基准矩形 qu：平时就是整块画面；只看框选区域时，把 qu 放大成
        # "整幅视频按框的倍率放大、原点挪到框左上角"，框外的部分自然落到画面外
        qu = QtCore.QRect(0, 0, mubiao.width(), mubiao.height())
        if self._kan_qu:
            qx, qy, kw, kh = self._kan_chi()
            bi_kan = mubiao.width() / float(max(1.0, kw))
            vw = self._shipin_kuan or kw
            vh = self._shipin_gao or kh
            qu = QtCore.QRect(
                int(round(-qx * bi_kan)),
                int(round(-qy * bi_kan)),
                max(1, int(round(vw * bi_kan))),
                max(1, int(round(vh * bi_kan))),
            )
        qian = _zimu_qian(self._zimu, qu, self._zimu_jizhun)
        jiu = self._zimu_tu
        if jiu is not None and jiu[0] == qian:
            return jiu[1]
        bi = self.devicePixelRatioF() or 1.0
        tu = QtGui.QImage(
            max(1, int(round(mubiao.width() * bi))),
            max(1, int(round(mubiao.height() * bi))),
            QtGui.QImage.Format_ARGB32_Premultiplied,
        )
        tu.setDevicePixelRatio(bi)
        tu.fill(Qt.transparent)
        huabi = QtGui.QPainter(tu)
        # 锚点底账以 shezhi_zimu 算的那份打底（这一笔没画到的行——比如
        # 渐隐到全透明的——账也留着），真画出来的再盖一遍，两边一个算法
        maodian = dict(self._maodian_ji)
        kuang_ji = {}
        for tiao in self._zimu:
            _hua_ass_tiao(huabi, qu, tiao, self._zimu_jizhun)
            # 画的时候顺手记下的锚点挪到控件自己身上存着，并把它从这条上摘掉：
            # 留在 tiao 上会进字幕层的指纹，每帧都变，那层就得每帧重画一遍
            ax = tiao.pop("_ax", None)
            ay = tiao.pop("_ay", None)
            if ax is not None and ay is not None:
                maodian[int(tiao.get("xu", -1))] = (ax, ay)
            # 遮盖矢量图那一笔画出来的框也一样挪走：拖角/拖边算的就是它
            kuang = tiao.pop("_kuang", None)
            kuang_an = tiao.pop("_kuang_an", 2)
            kuang_p = tiao.pop("_kuang_p", 1)
            kuang_frz = tiao.pop("_kuang_frz", 0.0)
            if kuang is not None:
                kuang_ji[int(tiao.get("xu", -1))] = tuple(kuang) + (
                    int(kuang_an), int(kuang_p), float(kuang_frz),
                )
        huabi.end()
        self._maodian_ji = maodian
        self._kuang_ji = kuang_ji
        self._zimu_tu = (qian, tu)
        # 这一笔刚把各条的锚点记好（_hua_ass_tiao 写的），叫外面把拖放方块校准
        self.zimu_chong_hua.emit()
        return tu

    def _hua_quyu(self, huabi, mubiao):
        """画检测区域：区域以外涂黑，只留检测区域那一块（跟 VideoSubFinder 一样）

        没设检测区域（也没在拖）的时候整幅照旧显示，什么都不遮。
        正在拖的时候显示拖出来的框，遮罩跟着一起动，所见即所得。
        """
        qu = self._quyu
        se = YANSE_QUYU
        if self._kan_qu:
            # 只看框选的这一块：整幅画面就是这块，没有"框外"要压暗
            return
        if self._zai_kuang_xuan and self._tuo_qi is not None:
            qu = self._tuo_chu_de_qu()
            if self._kuang_xuan_yong == "zhemo":
                se = YANSE_ZHEMO     # 画字幕遮罩时用橙框，跟检测区域分得清
            elif self._kuang_xuan_yong == "shiliang":
                se = YANSE_SHILIANG  # 画遮盖矢量图时用青框
        if not qu or mubiao.width() <= 0:
            return
        iw = self._shipin_kuan
        if iw <= 0 and self._tupian is not None and not self._tupian.isNull():
            iw = self._tupian.width()
        if iw <= 0:
            return
        bi = mubiao.width() / float(iw)
        # 夹在画面里：拖出界也不让遮罩翻边
        bian_you = float(mubiao.left() + mubiao.width())
        bian_xia = float(mubiao.top() + mubiao.height())
        x1 = max(float(mubiao.left()), min(bian_you, mubiao.left() + qu[0] * bi))
        y1 = max(float(mubiao.top()), min(bian_xia, mubiao.top() + qu[1] * bi))
        x2 = max(x1, min(bian_you, x1 + qu[2] * bi))
        y2 = max(y1, min(bian_xia, y1 + qu[3] * bi))
        w = x2 - x1
        h = y2 - y1

        # 检测区域以外涂黑：只留这一块画面看得见
        # （② 勾了「不使用遮罩」就不涂，整幅都看得见，只留一圈虚线标着区域在哪）
        if self._quyu_zhemo:
            huabi.setPen(Qt.NoPen)
            huabi.setBrush(QtGui.QColor(0, 0, 0))
            for kuai in (
                QtCore.QRectF(
                    mubiao.left(), mubiao.top(),
                    mubiao.width(), y1 - mubiao.top()
                ),
                QtCore.QRectF(
                    mubiao.left(), y2, mubiao.width(), bian_xia - y2
                ),
                QtCore.QRectF(mubiao.left(), y1, x1 - mubiao.left(), h),
                QtCore.QRectF(x2, y1, bian_you - x2, h),
            ):
                if kuai.width() > 0 and kuai.height() > 0:
                    huabi.drawRect(kuai)
            huabi.setBrush(Qt.NoBrush)

        # 再框一圈虚线（视频右键「隐藏选区框」关掉时就不画；正拖着画框时始终画）
        if not self._quyu_kuang_xian and not (
            self._zai_kuang_xuan and self._tuo_qi is not None
        ):
            return
        bi_hu = QtGui.QPen(QtGui.QColor(se), 2)
        bi_hu.setStyle(Qt.DashLine)
        huabi.setPen(bi_hu)
        huabi.drawRect(QtCore.QRectF(x1, y1, w, h))

    def _hua_kuang(self, huabi, mubiao):
        """按视频原始像素 -> 屏幕像素的比例，把检测框画上去"""
        if not self._kuang:
            return
        qx, qy, iw, _ih = self._kan_chi()
        if iw <= 0 or mubiao.width() <= 0:
            return
        bi = mubiao.width() / float(iw)
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
        ziti = QtGui.QFont("Microsoft YaHei", 9)
        huabi.setFont(ziti)
        zhun = huabi.fontMetrics()
        for mingzi, fenshu, kuang in self._kuang:
            x1 = mubiao.left() + (kuang[0] - qx) * bi
            y1 = mubiao.top() + (kuang[1] - qy) * bi
            x2 = mubiao.left() + (kuang[2] - qx) * bi
            y2 = mubiao.top() + (kuang[3] - qy) * bi
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            huabi.setPen(QtGui.QPen(QtGui.QColor(YANSE_KUANG), 2))
            huabi.drawRect(QtCore.QRectF(x1, y1, x2 - x1, y2 - y1))

            if not mingzi:
                continue
            wenben = (
                f"{mingzi} {fenshu:.2f}" if fenshu is not None else str(mingzi)
            )
            kuan_t = zhun.horizontalAdvance(wenben) + 8
            gao_t = zhun.height()
            zuo = min(max(x1, mubiao.left()), mubiao.right() - kuan_t)
            shang = max(mubiao.top(), y1 - gao_t)
            bei = QtCore.QRectF(zuo, shang, kuan_t, gao_t)
            huabi.fillRect(bei, QtGui.QColor(0, 0, 0, 165))
            huabi.setPen(QtGui.QColor(YANSE_KUANG_ZI))
            huabi.drawText(bei, Qt.AlignCenter, wenben)


# ---------------------------------------------------------------------
# 独立画面窗口（照 Aegisub 的 Detach Video）
# ---------------------------------------------------------------------
def _xiao_shu_liang_wei(zhi):
    """两位小数，末尾多余的 0 和小数点去掉（照 AEG 的 float_to_string）

    Aegisub 那边是 src/utils.cpp:115 的 float_to_string + src/vector2d.cpp:90
    的 Vector2D::Str(',', 2)：先 "%.2f"，再把尾巴上的 0 抹掉（1429.50 ->
    1429.5、1429.00 -> 1429）。拷出去的东西得跟 AEG 一模一样。
    """
    t = "%.2f" % float(zhi)
    t = t.rstrip("0")
    if t.endswith("."):
        t = t[:-1]
    return t or "0"


def zuobiao_wenben(x, y):
    """脚本坐标 -> 拷进剪贴板的字符串，照 AEG 的 Vector2D::Str：x,y"""
    return "{},{}".format(_xiao_shu_liang_wei(x), _xiao_shu_liang_wei(y))


class DuliHuamianChuang(QtWidgets.QDialog):
    """画面单独弹出来的那个窗口（照 Aegisub 的 Detach Video）

    搬的是主窗口那一整块「画面栏」：画面 + 底下那条独立字幕 + 进度条和控制条，
    整块搬过来 —— 照 AEG 的 Detach Video 搬的是整个 VideoBox（画面 + 滑条 +
    底下那排按钮），不是光搬画面那一格。搬走之后主窗口那块地方让出来，剩下
    的界面自己重新铺满整个窗口。搬的是同一批控件，叠在上头的字幕、检测框、
    框选、坐标换算全都跟着走，不用两边各画一份，也不会两处对不上。

    关掉这个窗口（或者再点一次「拆分视频」）整块自动搬回主窗口原位。
    """

    def __init__(self, zhu, parent=None, biaoti="视频"):
        super().__init__(parent)
        self.setObjectName("YsgDuliHuamian")
        self._zhu = zhu
        self.setWindowTitle(biaoti)
        # 照 AEG 的 wxDEFAULT_DIALOG_STYLE | wxRESIZE_BORDER | wxMAXIMIZE_BOX
        # | wxMINIMIZE_BOX：标题栏 + 系统菜单 + 最小化 / 最大化 / 关闭。
        # Qt 的 QDialog 默认带个「?」（上下文帮助按钮），AEG 那个窗口上没有 ——
        # 把这一个标志摘掉，再把最小化 / 最大化加上。
        self.setWindowFlags(
            (self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
            | Qt.WindowMinMaxButtonsHint
        )
        # 控件搬到这个窗口里就不在主窗口那套样式底下了，样式得原样跟过来，
        # 不然底下的按钮 / 输入框全变成系统默认长相
        self.setStyleSheet(
            _yangshi_quanju().replace(
                "QDialog#YsgVideoWork", "QDialog#YsgDuliHuamian"
            )
        )
        self.resize(900, 560)
        bu = QtWidgets.QVBoxLayout(self)
        bu.setContentsMargins(0, 0, 0, 0)
        bu.setSpacing(0)
        self._bu = bu

    def zhuang_mianban(self, kuang):
        """把整块画面栏收进来"""
        self._bu.addWidget(kuang, 1)

    def na_mianban(self):
        """把整块画面栏交出去（交完这个窗口就空了）"""
        if self._bu.count() <= 0:
            return None
        dong = self._bu.takeAt(0)
        return dong.widget()

    def keyPressEvent(self, event):
        """按键转给主窗口那一套：空格播放、←→ 挪播放头、E/R 打轴照旧好使

        画面拆出来之后焦点在这个窗口上，主窗口收不到按键了。这儿原样转过去，
        用的还是同一个处理函数，两个界面的快捷键各归各的，不会串。
        """
        zhu = self._zhu
        if zhu is None:
            super().keyPressEvent(event)
            return
        zhu.keyPressEvent(event)
        if not event.isAccepted():
            super().keyPressEvent(event)

    def closeEvent(self, event):
        zhu = self._zhu
        self._zhu = None
        if zhu is not None:
            zhu._shou_hui_huamian()      # 先把画面搬回主窗口，再关这个窗口
        super().closeEvent(event)


# ---------------------------------------------------------------------
# 读 / 写字幕文件（SRT、ASS）
# ---------------------------------------------------------------------
_SRT_SHIJIAN = re.compile(
    r"(\d{1,2}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})\s*-->\s*"
    r"(\d{1,2}):(\d{1,2}):(\d{1,2})[,.](\d{1,3})"
)
_ASS_SHIJIAN = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})[.:](\d{1,2})")


def _du_wenben(lu):
    """读文本文件，尽量猜对编码：带 BOM 的 UTF-16 -> UTF-8 -> GBK"""
    with open(lu, "rb") as f:
        shuju = f.read()
    if shuju[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return shuju.decode("utf-16")
    try:
        return shuju.decode("utf-8-sig")
    except UnicodeDecodeError:
        return shuju.decode("gb18030", errors="replace")


def _shi_fen_miao_hao_ms(sh, fen, miao, hao):
    """时:分:秒,毫秒 -> 毫秒（毫秒不足 3 位按 3 位补）"""
    hao = (str(hao) + "000")[:3]
    return (int(sh) * 3600 + int(fen) * 60 + int(miao)) * 1000 + int(hao)


def _jiexi_srt(wenben):
    """SRT 文本 -> [(起ms, 止ms, 文字), ...]"""
    zimu = []
    for kuai in re.split(r"\r?\n\s*\r?\n", (wenben or "").strip()):
        hang = [h for h in kuai.splitlines() if h.strip()]
        if not hang:
            continue
        if hang[0].strip().isdigit():       # 序号行，丢掉
            hang = hang[1:]
        if not hang:
            continue
        pi = _SRT_SHIJIAN.search(hang[0])
        if not pi:
            continue
        qi = _shi_fen_miao_hao_ms(pi.group(1), pi.group(2),
                                  pi.group(3), pi.group(4))
        zhi = _shi_fen_miao_hao_ms(pi.group(5), pi.group(6),
                                   pi.group(7), pi.group(8))
        zimu.append((qi, zhi, "\n".join(hang[1:]).strip()))
    return zimu


def _jiexi_ass(wenben):
    """ASS / SSA 文本 -> [(起ms, 止ms, 文字), ...]（注释行也算进来）"""
    zimu = []
    for hang in (wenben or "").splitlines():
        hang = hang.strip()
        if not hang.lower().startswith(("dialogue:", "comment:")):
            continue
        # Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
        bu = hang.split(":", 1)[1].split(",", 9)
        if len(bu) < 10:
            continue
        m1 = _ASS_SHIJIAN.search(bu[1])
        m2 = _ASS_SHIJIAN.search(bu[2])
        if not (m1 and m2):
            continue
        qi = (int(m1.group(1)) * 3600 + int(m1.group(2)) * 60
              + int(m1.group(3))) * 1000 + int(m1.group(4)) * 10
        zhi = (int(m2.group(1)) * 3600 + int(m2.group(2)) * 60
               + int(m2.group(3))) * 1000 + int(m2.group(4)) * 10
        wen = bu[9].replace("\\N", "\n").replace("\\n", "\n")
        # 带 \1fg(hui) 的是发光线 —— 现在它是**真的一条字幕**（设渐变发光时就
        # 生成好了，见 _faguang_wenben），照样列进列表，不再像以前那样跳过。
        # 原样留着 {\pos(75,705)} 这些行内标签：编辑区要照着 ASS 显示全代码，
        # 画面里叠字幕也直接拿这一串去认（要去干净文字用 _ass_chun_wen）
        zimu.append((qi, zhi, wen.strip()))
    return zimu


def _du_kuai_jiange():
    """读「块间隔帧」三档（A / D / T 各一个）；没配 / 读坏了都给 0

    存在 gongzuotai.ini 的 [dazhou] 段（键见 JIEMIAN_JIANGE_*）。
    正数 = 往左（时间更早），负数 = 往右（更晚），0 = 可丁可卯贴上去。
    """
    ji = {"a": 0, "d": 0, "t": 0}
    try:
        pei = buju_qsettings()
        for ming, jian in (
            ("a", JIEMIAN_JIANGE_A),
            ("d", JIEMIAN_JIANGE_D),
            ("t", JIEMIAN_JIANGE_T),
        ):
            zhi = pei.value(jian, None)
            if zhi is None or str(zhi).strip() == "":
                continue
            try:
                ji[ming] = int(zhi)
            except (TypeError, ValueError):
                pass
    except Exception:  # noqa
        return {"a": 0, "d": 0, "t": 0}
    return ji


def _cun_kuai_jiange(ji):
    """存「块间隔帧」；哪一项是 0 就把那条键直接抹掉（ini 干净，不写废话）"""
    try:
        pei = buju_qsettings()
        for ming, jian in (
            ("a", JIEMIAN_JIANGE_A),
            ("d", JIEMIAN_JIANGE_D),
            ("t", JIEMIAN_JIANGE_T),
        ):
            try:
                zhi = int((ji or {}).get(ming) or 0)
            except (TypeError, ValueError):
                zhi = 0
            if zhi == 0:
                pei.remove(jian)
            else:
                pei.setValue(jian, zhi)
        pei.sync()
    except Exception as cuowu:  # noqa
        logger.error(f"块间隔帧存不进去：{cuowu}")


def _du_gao_ji():
    """读「字幕块每行高 / 波形放大倍数」（跟界面记忆一起存在 gongzuotai.ini 里）"""
    try:
        pei = buju_qsettings()
        ji = {}
        for ming, jian_ming in (
            ("meihang_gao", JIEMIAN_MEIHANG_GAO),
            ("bo_fangda", JIEMIAN_BO_FANGDA),
            ("suolvetu", JIEMIAN_SUOLVETU),
        ):
            zhi = pei.value(jian_ming, None)
            if zhi is not None:
                ji[ming] = zhi
        return ji
    except Exception:  # noqa
        return {}


def _cun_gao_ji(**xiang):
    """存「字幕块每行高 / 波形放大倍数」（某项传 None = 恢复默认，直接抹掉）"""
    try:
        pei = buju_qsettings()
        for ming, zhi in xiang.items():
            jian_ming = {
                "meihang_gao": JIEMIAN_MEIHANG_GAO,
                "bo_fangda": JIEMIAN_BO_FANGDA,
                "suolvetu": JIEMIAN_SUOLVETU,
            }.get(ming)
            if jian_ming is None:
                continue
            if zhi is None:
                pei.remove(jian_ming)
            else:
                pei.setValue(jian_ming, zhi)
        pei.sync()
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：记录高度失败 {cuowu}")


def _du_hebing_yuzhi():
    """读上次用的「合并阈值」（⑨ 分说话人时，颜色差多少以内算同一个人）

    没记录过就用出厂值；存坏了的也当出厂值，别让一个坏数字把分组搞得没法看。
    """
    try:
        zhi = buju_qsettings().value(JIEMIAN_HEBING_YUZHI, None)
        if zhi is None:
            return SHUOHUA_JULIE_MOREN
        return max(0, min(120, int(zhi)))
    except Exception:      # noqa
        return SHUOHUA_JULIE_MOREN


def _cun_hebing_yuzhi(zhi):
    """记下「合并阈值」（下次开⑨预览框照这个数分组）"""
    try:
        pei = buju_qsettings()
        pei.setValue(JIEMIAN_HEBING_YUZHI, int(zhi))
        pei.sync()
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：记录合并阈值失败 {cuowu}")


def _du_fenzu_guize():
    """读上次用的「分组规则」（⑨ 分说话人时按哪条规矩分）

    没记录过 / 存坏了的都按出厂那条「按旁白」走。
    """
    try:
        zhi = str(buju_qsettings().value(JIEMIAN_FENZU_GUIZE, "") or "").strip()
        return zhi if zhi in SHUOHUA_GUIZE else SHUOHUA_GUIZE_MOREN
    except Exception:      # noqa
        return SHUOHUA_GUIZE_MOREN


def _cun_fenzu_guize(zhi):
    """记下「分组规则」（下次开⑨预览框照这条来）"""
    zhi = str(zhi or "").strip()
    if zhi not in SHUOHUA_GUIZE:
        return
    try:
        pei = buju_qsettings()
        pei.setValue(JIEMIAN_FENZU_GUIZE, zhi)
        pei.sync()
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：记录分组规则失败 {cuowu}")


def _du_zimu_gao():
    """读上次调好的每行字幕块高度；没记录就返回 None（用默认高度）"""
    try:
        gao = int(_du_gao_ji().get("meihang_gao") or 0)
    except Exception:  # noqa
        return None
    return gao if gao > 0 else None


def _cun_zimu_gao(gao):
    """记下每行字幕块高度（传 None = 恢复默认，直接抹掉记录）"""
    _cun_gao_ji(meihang_gao=None if gao is None else int(gao))


def _du_bo_fangda():
    """读上次调好的波形放大倍数；没记录就返回 None（用默认倍数）"""
    try:
        fang = float(_du_gao_ji().get("bo_fangda") or 0)
    except Exception:  # noqa
        return None
    if fang <= 0:
        return None
    return max(BO_FANGDA_ZUI_XIAO, min(fang, BO_FANGDA_ZUIDA))


def _du_suolvetu():
    """读「时间轴显示缩略图」开没开；没记录过就默认开着（1 = 开，0 = 关）"""
    try:
        zhi = _du_gao_ji().get("suolvetu")
    except Exception:  # noqa
        return True
    if zhi is None or int(zhi) < 0:
        return True
    return bool(int(zhi))


def _cun_suolvetu(kai):
    """记下「时间轴显示缩略图」开没开"""
    _cun_gao_ji(suolvetu=1 if kai else 0)


def _du_zimu_wenjian(lu):
    """读一份字幕文件 -> [(起ms, 止ms, 文字), ...]

    照 AEG：**保持文件里的行顺序**，不按开始时间重排 —— 列表的顺序就是文件的
    顺序。这样 Alt+↑/↓ 挪过行的文件，再打开还是挪完的那个顺序。
    """
    wenben = _du_wenben(lu)
    if osp.splitext(lu)[1].lower() in (".ass", ".ssa"):
        zimu = _jiexi_ass(wenben) or _jiexi_srt(wenben)
    else:
        zimu = _jiexi_srt(wenben) or _jiexi_ass(wenben)
    return zimu


def zimu_yidong_hang(zimu, xuan, bu):
    """Alt+↑ / Alt+↓：选中的行整批往上 / 往下挪一格

    照 AEG 的 grid/move/up（src/command/grid.cpp 里的 move_one）：从上往下扫
    （下移就反过来从下往上扫），选中的行只要挨着的那条没被选中就跟它换一下
    —— 整批选中的行一起走，到顶 / 到底就不动。

    换的是「行里的东西」（文字 / 样式 / 说话人 / 注释…），开始结束时间钉在
    行上不动 —— 时间是从视频里认出来的，跟画面是一对，不能跟着文字跑。

    返回 (shun, zai)：
      shun[第几行] = 这一行现在装的是原来第几行的东西
      zai = 挪完还选中的行号
    一下都没挪动就是 shun = [0, 1, 2, …]、zai 空表。
    """
    n = len(zimu or [])
    shun = list(range(n))
    xuan = {int(i) for i in (xuan or []) if 0 <= int(i) < n}
    if not n or not xuan:
        return shun, []
    zai = set(xuan)
    for i in (range(n) if bu < 0 else range(n - 1, -1, -1)):
        if i not in zai:
            continue
        lin = i - 1 if bu < 0 else i + 1
        if 0 <= lin < n and lin not in zai:
            shun[i], shun[lin] = shun[lin], shun[i]
            zai.discard(i)
            zai.add(lin)
    return shun, sorted(zai)


def _xie_zimu_wenjian(lu, zimu):
    """把字幕写到指定文件：.ass 按 ASS 格式，其余按 SRT"""
    from anylabeling.views.labeling.utils.video import (
        ASS_TEMPLATE,
        format_ass_time,
        format_srt_time,
    )

    if osp.splitext(lu)[1].lower() in (".ass", ".ssa"):
        with open(lu, "w", encoding="utf-8-sig") as f:
            f.write(ASS_TEMPLATE)
            for qi, zhi, wenben in zimu:
                # ASS 的换行必须写成 \N，直接写换行会把一条拆成两条
                wenben = str(wenben or "").replace("\n", "\\N")
                f.write(
                    f"Dialogue: 0,{format_ass_time(qi)},"
                    f"{format_ass_time(zhi)},Default,,0,0,0,,{wenben}\n"
                )
    else:
        with open(lu, "w", encoding="utf-8") as f:
            for xu, (qi, zhi, wenben) in enumerate(zimu, 1):
                f.write(f"{xu}\n")
                f.write(f"{format_srt_time(qi)} --> {format_srt_time(zhi)}\n")
                # SRT 放不下 ASS 的行内标签，写出去之前先摘干净
                f.write(f"{_ass_chun_wen(wenben)}\n\n")


# ASS 事件行的标准字段（文件里写了 Format 行就按它自己的来）
_ASS_ZIDUAN = [
    "Layer", "Start", "End", "Style", "Name",
    "MarginL", "MarginR", "MarginV", "Effect", "Text",
]


def _ass_hao_ms(wenben):
    """ASS 的 0:00:00.00 -> 毫秒；认不出来给 None"""
    pi = _ASS_SHIJIAN.search(str(wenben or ""))
    if not pi:
        return None
    return (
        (int(pi.group(1)) * 3600 + int(pi.group(2)) * 60 + int(pi.group(3)))
        * 1000
        + int(pi.group(4)) * 10
    )


def _ass_chun_wen(wenben):
    """ASS 的 Text 归一（\\N 还原成换行、去掉 {\\...} 样式标签），跟读进来时一个规矩"""
    wen = str(wenben or "").replace("\\N", "\n").replace("\\n", "\n")
    return re.sub(r"\{[^}]*\}", "", wen).strip()


def _ass_hang_fu(hang):
    """一行 Dialogue / Comment 的字段 -> 编辑区上方那排要显示的东西

    层 / 左边距 / 右边距 / 垂直边距 / 特效 / 注释（True = 这行是 Comment，
    存回 ASS 还是 Comment，也不画在画面上）。
    """
    def _zheng(jian):
        pi = re.search(r"(-?\d+)", str((hang or {}).get(jian) or ""))
        return int(pi.group(1)) if pi else 0

    return {
        "ceng": _zheng("Layer"),
        "zuo": _zheng("MarginL"),
        "you": _zheng("MarginR"),
        "shu": _zheng("MarginV"),
        "texiao": str((hang or {}).get("Effect") or "").strip(),
        "zhushi": str((hang or {}).get("_lei") or "") == "Comment",
    }


# 行内标签的"抠掉"用正则在开头那对花括号里找：
#   b / i / u / s：后面不能跟字母，免得把 \bord \shad \fsp 这些认成 B / S
_BIAOQIAN_ZHENG = {
    "b": r"\\b(?![a-zA-Z])[^\\]*",
    "i": r"\\i(?![a-zA-Z])[^\\]*",
    "u": r"\\u(?![a-zA-Z])[^\\]*",
    "s": r"\\s(?![a-zA-Z])[^\\]*",
    "fn": r"\\fn[^\\]*",
    "c1": r"\\1?c(?![a-zA-Z0-9])[^\\]*",
    "c2": r"\\2c[^\\]*",
    "c3": r"\\3c[^\\]*",
    "c4": r"\\4c[^\\]*",
}


# 四个颜色对应的透明度标签（ASS 里 0 = 不透明，255 = 全透明）
_YANSE_TOUMING = {"c1": "1a", "c2": "2a", "c3": "3a", "c4": "4a"}


def _touming_biaoqian(wei, a):
    """颜色按钮挑完，无条件补一个 \\1a&HAA& 这种（照 AEG，拉到 0 也写）

    调色板里「透明」那栏跟 ASS 一个口径（0 = 不透明），所以直接写进去。
    """
    try:
        a = int(a or 0) & 255
    except (TypeError, ValueError):
        a = 0
    return "\\%s&H%02X&" % (_YANSE_TOUMING.get(str(wei), "1a"), a)


# 行首「重置样式」那一块的定位：{\r} 或 {\rStyleName}。加了 \r 的那一串块是
# 给人看的整体（{\fnX}「{\r}），不能拆开往里塞东西。
_ASS_HANGTOU_R = re.compile(r"\{[^{}]*\\r(?:[A-Za-z0-9_\- ]*)?[^{}]*\}")


def _hangtou_r_wei(s):
    """行首那一串块里 {\r} 的位置 (起点, 终点)；没有给 None

    行首常写成 {\fnX}「{\r}：{\r} 会把前面所有标签打回样式默认值，所以新加的
    标签必须落在它后面，否则等于没写（发光、渐变就是这么被清掉的）。

    只认真正在行首的那个 \r：它前面除了标签块，最多只允许一两个字（「 （ 这种
    包在正文外面的符号）。正文中间手写的 {\bord0}某几个字{\bord5} 不碰。
    """
    m = _ASS_HANGTOU_R.search(s)
    if m is None:
        return None
    if len(re.sub(r"\{[^{}]*\}", "", s[:m.start()])) > 2:
        return None
    return m.start(), m.end()


def _jia_biaoqian(wen, biao):
    """往行首加一段行内标签（没有就新建一块）

    行首要是写了 {\r}（{fnX}「{\r} 这种），新标签单独成块插在它**后面** ——
    塞进 \r 前面那一块里等于被重置掉。没有 \r 就照老样子塞进第一块。
    """
    wen = str(wen or "")
    r_wei = _hangtou_r_wei(wen)
    if r_wei is not None:
        return wen[:r_wei[1]] + "{" + biao + "}" + wen[r_wei[1]:]
    pi = re.match(r"^\{([^{}]*)\}", wen)
    if pi:
        return "{" + pi.group(1) + biao + "}" + wen[pi.end():]
    return "{" + biao + "}" + wen


def _qu_biaoqian_li(wen, *zhengs):
    """只从行首那一块里摘掉匹配的标签

    不能直接对整行做 re.sub：行里还有 {\bord0}某几个字{\bord5} 这种分段写法，
    全局替换会把人家自己写的描边一起抹了。要清的那块跟 _jia_biaoqian 加的是
    同一块：行首写了 {\r} 就是它后面那块，否则是行首第一块。
    """
    s = str(wen or "")
    r_wei = _hangtou_r_wei(s)
    if r_wei is not None:
        qi = r_wei[1]
        pi = re.match(r"\{[^{}]*\}", s[qi:])
        if not pi:
            return s
        zhi = qi + pi.end()
    else:
        pi = re.match(r"^\{[^{}]*\}", s)
        if not pi:
            return s
        qi, zhi = 0, pi.end()
    nei = s[qi:zhi]
    for zheng in zhengs:
        nei = re.sub(zheng, "", nei)
    nei = nei.strip()
    if nei in ("", "{}"):
        return s[:qi] + s[zhi:]      # 整块清空了就删掉，别留一对空花括号
    return s[:qi] + nei + s[zhi:]


def _wei_yiduan(wen, xuan, qian, hou):
    """在选中的那一段两头插标签：头上插 qian，尾巴插 hou

    AEG 就是这么干的：编辑框里选中「到底是哪一步」，点一下颜色，就只在那几个
    字前后加标签，不动整条。
    """
    wen = str(wen or "")
    n = len(wen)
    qi = max(0, min(n, int(xuan[0])))
    zhi = max(0, min(n, int(xuan[1])))
    if zhi < qi:
        qi, zhi = zhi, qi
    # 选区的口子正好落在 {…} 里面（{\u1} 中间那种）：把口子挪到块外面。
    # 直接在块中间插标签会把块劈成两半，标签当场作废。
    # 起点正好压在块的 } 上，说明这段文字是从块后面开始的 —— 挪到 } 后面，
    # 别插进块里把 {\r} 变成 {\r\c…}。
    kai = wen.rfind("{", 0, qi)
    if kai > wen.rfind("}", 0, qi):
        if wen[qi:qi + 1] == "}":
            qi = qi + 1
        else:
            qi = kai
    kai = wen.rfind("{", 0, zhi)
    if kai > wen.rfind("}", 0, zhi) and wen[zhi:zhi + 1] != "}":
        he = wen.find("}", kai + 1)
        if he >= 0:
            zhi = he + 1
    if zhi < qi:
        zhi = qi
    hou = str(hou or "")
    # 尾巴后面本来就接着 {\r}：这一处已经有截断了，别再叠一个（同一段连着
    # 换字体 / 换颜色，末尾会越攒越多的 {\r}{\r}{\r}）
    if hou == "{\\r}" and wen[zhi:].startswith("{\\r}"):
        hou = ""
    return wen[:qi] + str(qian) + wen[qi:zhi] + hou + wen[zhi:]


def _suo_zai_kuai(wen, xuan):
    """选区整段落在同一个 {…} 块里 -> (块的 { 下标, 块的 } 下标)；不在给 None

    这种时候往里插「{\\c…} + {\\r}」会把原来那个块劈成两半：
    {\\u1} 变成 {\\{\\c…}u1{\\r}}，标签就废了（编辑框里那个 u1 会被撕出来）。
    碰到这种情况调用方改成把标签并进块里（见 _jia_jin_kuai）。
    """
    wen = str(wen or "")
    n = len(wen)
    qi = max(0, min(n, int(xuan[0])))
    zhi = max(0, min(n, int(xuan[1])))
    if zhi < qi:
        qi, zhi = zhi, qi
    kai = wen.rfind("{", 0, qi + 1)
    if kai < 0:
        return None
    he = wen.find("}", kai + 1)
    if he < 0 or he < zhi - 1:
        return None
    if "{" in wen[kai + 1:he]:
        return None
    return (kai, he)


def _jia_jin_kuai(wen, kuai, biao):
    """把标签并进那个块里：{\\u1} + \\c&H…& -> {\\u1\\c&H…&}"""
    kai, he = kuai
    return wen[:he] + str(biao) + wen[he:]


def _qu_biaoqian(wen, jian):
    """把开头那对花括号里的某一类标签抠掉（\\b1、\\3c&H..& 这些）"""
    wen = str(wen or "")
    pi = re.match(r"^\{([^{}]*)\}", wen)
    if not pi:
        return wen
    zheng = _BIAOQIAN_ZHENG.get(str(jian or "").lower())
    if not zheng:
        return wen
    nei = re.sub(zheng, "", pi.group(1))
    # 颜色连它那份透明度一起抠（\c&H..& 旁边常跟着 \1a&H..&）
    for cai in ("c1", "c2", "c3", "c4"):
        if str(jian or "").lower() == cai:
            nei = re.sub(
                r"\\%s(?![a-zA-Z0-9])[^\\]*" % _YANSE_TOUMING[cai], "", nei
            )
            break
    hou = wen[pi.end():]
    if not nei.strip():
        return hou
    return "{" + nei + "}" + hou


def _ass_yuan_wen(wenben):
    """ASS 的 Text 归一，但 {\\pos(75,705)} 这些标签原样留着（比"改没改过"用）"""
    return str(wenben or "").replace("\\N", "\n").replace("\\n", "\n").strip()


def _zhemo_xie_ru(wenben, ju):
    """把 \\clip(左,上,右,下) 遮罩写进这一行文字

    已经有 \\clip / \\iclip 的就地换掉（画一次改一次，不会越描越多）；
    没有就塞进开头那对花括号里；连花括号都没有就在最前面开一个。
    """
    jia = "\\clip(%d,%d,%d,%d)" % (
        int(ju[0]), int(ju[1]), int(ju[2]), int(ju[3]),
    )
    wen = str(wenben or "")
    xin, ci = re.subn(r"\\i?clip\([^)]*\)", lambda m: jia, wen, count=1)
    if ci:
        return xin
    pi = re.match(r"^(\{[^}]*\})", wen)
    if pi:
        return "{" + pi.group(1)[1:-1] + jia + "}" + wen[pi.end():]
    return "{" + jia + "}" + wen


# ---- 遮盖矢量图（\p1 的白块盖住漫画气泡里的原文）-------------------------
#
# 这类行在原文件里都长一个样（照抄一条）：
#   Dialogue: 0,0:01:26.93,0:01:37.62,旁白-黑字白边垂直,,0,0,0,,
#   {\fad(300,400)\p1\blur4\c&HFFFFFF&\1a&H00&\fscx185\fscy120\pos(604,14.668)}m 0 0 l 100 0 100 100 0 100
#
# 规矩：绘图永远是那个 100×100 的单位方块，长宽交给 \fscx / \fscy，位置交给
# \pos 加样式的对齐（那套样式 an=7，\pos 就是方块的一个角）。这么写 AEG 打开
# 还是"两个滑块能拖"，我们额外让它能在画面上直接拖角 / 拖边 —— 拖完改的就是
# 这两个数，文件格式一个字没变。
# \fad（渐入渐出）不写：那个看情况手动加，模板里不带。
SHILIANG_KUAI = 100.0                      # 单位方块边长（\p1 下就是脚本像素）
SHILIANG_HUATU = "m 0 0 l 100 0 100 100 0 100"
SHILIANG_TOU = "\\p1\\blur4"               # 颜色标签照选的颜色拼（见 _shiliang_yanse_biao）


def _shiliang_yanse_biao(yanse=None):
    """遮块的颜色标签：\\c 管填充、\\3c 管描边

    样式里那支描边是白的（Outline=10 + \\blur4），光改 \\c 的话彩色块外圈会糊一圈
    白 —— 所以给颜色的时候连 \\3c / \\3a 一起写。没给颜色（老样子白块）就一个
    字都不多写，跟以前生成的一模一样。
    ASS 的颜色是 &HBBGGRR&（蓝绿红倒着排），alpha 是 &HAA&（00 = 不透明）。
    """
    if yanse is None:
        return "\\c&HFFFFFF&\\1a&H00&"
    try:
        hong, lv, lan = int(yanse.red()), int(yanse.green()), int(yanse.blue())
        tou = int(yanse.alpha())
    except (AttributeError, TypeError, ValueError):      # noqa
        return "\\c&HFFFFFF&\\1a&H00&"
    a = max(0, min(255, 255 - tou))
    biao = "\\c&H%02X%02X%02X&\\1a&H%02X&" % (lan, lv, hong, a)
    if (hong, lv, lan, tou) != (255, 255, 255, 255):
        biao += "\\3c&H%02X%02X%02X&\\3a&H%02X&" % (lan, lv, hong, a)
    return biao


def _shiliang_shuzi(wen, jian, moren=0.0):
    """从这一行里读某个标签的数（\fscx185 / \fscy120 / \p1 这种），读不出来给 moren"""
    m = re.search(r"\\%s\s*(-?\d+(?:\.\d+)?)" % re.escape(str(jian or "")), str(wen or ""))
    if not m:
        return moren
    try:
        return float(m.group(1))
    except (TypeError, ValueError):
        return moren


def _shiliang_p(wen):
    """这一行眼下开着的 \\pN（0 = 没开绘图）

    只认最后一个就够了 —— 我们自己写的是纯绘图行（一个 \p1 管到底），手工
    写的那些也是一样；真要一行里 \p1 关开关开好几回，那是矢量绘图的老写法，
    跟遮盖块不是一回事。
    """
    return int(_shiliang_shuzi(wen, "p", 0.0))


def _shi_chun_huitu_wen(wen):
    """这一行是不是"整行只有矢量绘图"（\\pN 开着、花括号外面只剩绘图命令）

    判法跟画面里那条路（_hua_ass_tiao 的 chun_huitu）一个意思：把 {...} 全抠掉，
    剩下的得是绘图命令（字母数字加逗号点号加减号），一个真字都不许有。
    """
    wen = str(wen or "")
    if _shiliang_p(wen) <= 0:
        return False
    chun = _ASS_HUA_KUO.sub("", wen).strip()
    if not chun:
        return False
    return re.fullmatch(r"[\s0-9A-Za-z.,+\-]*", chun) is not None


def _shiliang_wen(kuan, gao, x, y, yanse=None):
    """拼一整行遮盖矢量图

    \fscx / \fscy 给整数（跟 AEG 那两颗滑块一个脾气）。新建那条给 0 —— 用户那套
    写法新建就是 {\p1\blur4\c&HFFFFFF&\1a&H00&\fscx0\fscy0\pos(x,y)} 这么个占位，
    尺寸靠在画面上拖出来，拖完这两个数才变成实数（AEG 打开才有数，接得上）。
    yanse 给一个 QColor 就用那个颜色画（不给就是白的）。
    """
    return "{%s%s\\fscx%d\\fscy%d\\pos(%d,%d)}%s" % (
        SHILIANG_TOU,
        _shiliang_yanse_biao(yanse),
        max(0, int(round(float(kuan)))),
        max(0, int(round(float(gao)))),
        int(round(float(x))),
        int(round(float(y))),
        SHILIANG_HUATU,
    )


def _shiliang_huan_biao(wen, jian, xin_biao):
    """把 \\fscx185 这种标签换成新的（没有就补一个进开头那对花括号里）"""
    xin, ci = re.subn(
        r"\\%s\s*-?\d+(?:\.\d+)?" % re.escape(str(jian or "")),
        lambda m: xin_biao,
        str(wen or ""),
        count=1,
    )
    if ci:
        return xin
    return _jia_biaoqian(xin, xin_biao)


def _shiliang_xie_ru(wen, kuan=None, gao=None, x=None, y=None):
    """改这一行矢量图的长宽 / 位置：\\fscx \\fscy \\pos 就地换，别的标签一个字不动

    跟 _zhemo_xie_ru 一个套路：有就换、没有就补。给 None 的那个不动。
    长宽给的是拖出来的值，照 AEG 那样 (int) 截断（AEG 就是 (int)scale.X()）。
    """
    xin = str(wen or "")
    if kuan is not None:
        xin = _shiliang_huan_biao(xin, "fscx", "\\fscx%d" % max(0, int(kuan)))
    if gao is not None:
        xin = _shiliang_huan_biao(xin, "fscy", "\\fscy%d" % max(0, int(gao)))
    if x is not None and y is not None:
        xin = _pos_luo_dao(xin, x, y)
    return xin


def _shiliang_zhuan_huan(x, y, frz, ni=False):
    """绕 (x,y) 转那么一下（照 _hua_ass_tiao：translate(x,y); rotate(-frz); translate(-x,-y)）

    ni=True 给反着转的那一下（把画面上的框转回"没被整块转过"的那一版）。
    竖排样式 Angle=-90 就是这么来的：方块自己也跟着整块转 90°，用户画面上拖出来
    的那个长方形，在 ASS 里 \fscx 管的是**竖着**那一边。
    """
    z = QtGui.QTransform()
    z.translate(x, y)
    z.rotate(float(frz or 0.0) if ni else -float(frz or 0.0))
    z.translate(-x, -y)
    return z


def _shiliang_kuang_zhuan(kuang, x, y, frz, ni=False):
    """框绕 (x,y) 转一下之后占的外接框（四个角转完取外接）"""
    z = _shiliang_zhuan_huan(x, y, frz, ni)
    x0, y0, x1, y1 = [float(v) for v in kuang]
    dian = [
        z.map(QtCore.QPointF(px, py))
        for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    xs = [p.x() for p in dian]
    ys = [p.y() for p in dian]
    return (min(xs), min(ys), max(xs), max(ys))


def _shiliang_kuang_dao_zi(kuang, an, p_bi=1.0, frz=0.0):
    """画面上的框 + 对齐 + 整块角度 -> 这一行该写的 (\\fscx, \\fscy, x, y)

    跟画面里那条路是同一套：画笔先把画出来的框按 \\an 贴到锚点上
    （_bai_dao_maodian：7/8/9 拿框顶、4/5/6 拿框中、1/2/3 拿框底），再整块
    rotate(-frz) 绕锚点转。这儿就是把它反过来算：

      1. 先把画面上的框按 +frz 转回去 —— 转回来的那一版尺寸就是 \\fscx / \\fscy；
      2. 锚点在那一版里是"按 \\an 该落的那个点"，再转回来就是画面上的锚点。

    p_bi 是 \\pN 那个 2^(N-1)（我们自己写的都是 \\p1 = 1）。
    """
    x0, y0, x1, y1 = [float(v) for v in kuang]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    # 反过来转（绕原点就够：要的是形状和相对锚点的偏移）
    z_ni = QtGui.QTransform()
    z_ni.rotate(float(frz or 0.0))
    hui = [
        z_ni.map(QtCore.QPointF(px, py))
        for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ]
    xs = [p.x() for p in hui]
    ys = [p.y() for p in hui]
    kuan = max(1.0, max(xs) - min(xs))
    gao = max(1.0, max(ys) - min(ys))
    an = int(an or 7)
    an = an if 1 <= an <= 9 else 2
    lie = (an - 1) % 3               # 0 左 / 1 中 / 2 右
    pai = (an - 1) // 3              # 0 底 / 1 中 / 2 顶
    if lie == 0:
        ox = 0.0
    elif lie == 1:
        ox = kuan / 2.0
    else:
        ox = kuan
    if pai == 0:
        oy = gao
    elif pai == 1:
        oy = gao / 2.0
    else:
        oy = 0.0
    jiao = QtCore.QPointF(min(xs) + ox, min(ys) + oy)
    z = QtGui.QTransform()
    z.rotate(-float(frz or 0.0))
    hui_jiao = z.map(jiao)
    dan = SHILIANG_KUAI * max(1e-6, float(p_bi or 1.0))
    fscx = kuan / dan * 100.0
    fscy = gao / dan * 100.0
    return (fscx, fscy, hui_jiao.x(), hui_jiao.y())


# 拖手柄时每个手柄"朝外"的方向（画面坐标：x 向右、y 向下）—— 往外拖 = 变大
_SHILIANG_SHOU_FANG = {
    "nw": (-0.70711, -0.70711), "n": (0.0, -1.0), "ne": (0.70711, -0.70711),
    "w": (-1.0, 0.0), "e": (1.0, 0.0),
    "sw": (-0.70711, 0.70711), "s": (0.0, 1.0), "se": (0.70711, 0.70711),
}


def _shiliang_zhou_xiang(frz):
    """\\fscx / \\fscy 变大时，框往画面哪个方向长（两个单位方向）

    照 _hua_ass_tiao 的 rotate(-frz)：整块转过之后，画面上看到的宽高跟
    \\fscx / \\fscy 是对着来的（竖排 Angle=-90 正好 swap）。
    """
    z = QtGui.QTransform()
    z.rotate(-float(frz or 0.0))
    a = z.map(QtCore.QPointF(1.0, 0.0))
    b = z.map(QtCore.QPointF(0.0, 1.0))
    return ((a.x(), a.y()), (b.x(), b.y()))


def _shiliang_tuo_zhi(init_x, init_y, m, frz, shou, xiu=()):
    """拖手柄 -> 新的 (\\fscx, \\fscy)；数值这一套照 AEG 的缩放工具来

    AEG 那边是 src/visual_tool_scale.cpp 的 UpdateHold：

        scale = max(0, 鼠标位移 * 1.25 + 按下去时的 scale)   ← 1 像素 = 1.25 个点
        shift -> delta.SingleAxis()                        ← 只留变化大的那根轴
        alt   -> 按按下去时的长宽比把另一根轴推出来
        ctrl  -> 结果取 25 的整数倍（vector2d.cpp 的 Round：floor(x/25+.5)*25）
        写进字幕是 (int) 截断（AEG 也是 (int)scale.X()）

    方向跟着你抓的那个手柄走（往外拖 = 变大）。AEG 没有手柄，是拿屏幕的 x/y 直接
    加：竖排样式（Angle=-90）整块转了 90°，照它那样加就成了"鼠标横着走、块竖着
    长"，所以我们把位移投到"框真正伸长的方向"上去 —— 平排样式（Angle=0）算出来
    跟 AEG 一模一样。
    m 是画面像素（控件像素）的位移。
    """
    (rx, ry), (sx, sy) = _shiliang_zhou_xiang(frz)
    ux, uy = _SHILIANG_SHOU_FANG.get(str(shou or ""), (0.0, 0.0))
    tou_x = ux * rx + uy * ry
    tou_y = ux * sx + uy * sy
    biao_x = 1.0 if tou_x > 0.0 else (-1.0 if tou_x < 0.0 else 0.0)
    biao_y = 1.0 if tou_y > 0.0 else (-1.0 if tou_y < 0.0 else 0.0)
    dx, dy = float(m[0]), float(m[1])
    jia_x = 1.25 * biao_x * (dx * rx + dy * ry)
    jia_y = 1.25 * biao_y * (dx * sx + dy * sy)
    xiu = tuple(xiu or ())
    if "shift" in xiu:
        if abs(jia_x) < abs(jia_y):      # AEG 的 delta.SingleAxis()
            jia_x = 0.0
        else:
            jia_y = 0.0
    if "alt" in xiu and init_x > 0.0 and init_y > 0.0:
        if abs(jia_x) > abs(jia_y):
            jia_y = jia_x * (init_y / init_x)
        else:
            jia_x = jia_y * (init_x / init_y)
    xin_x = init_x + jia_x
    xin_y = init_y + jia_y
    if "ctrl" in xiu:
        xin_x = math.floor(xin_x / 25.0 + 0.5) * 25.0
        xin_y = math.floor(xin_y / 25.0 + 0.5) * 25.0
    return (max(0.0, xin_x), max(0.0, xin_y))


def _shiliang_kuang_zi_zhi(kuang, p_bi, frz, fscx, fscy, shou):
    """按新算出来的 \\fscx / \\fscy 把框重新摆一下

    你抓的那条边跟着走，对面那条边钉住（AEG 的缩放是整块绕 \\pos 转，那样手柄会
    跟鼠标脱节；我们顺手把 \\pos 一起挪，边跟手）。返回新的画面框（脚本坐标）。
    """
    x0, y0, x1, y1 = [float(v) for v in kuang]
    dan = SHILIANG_KUAI * max(1e-6, float(p_bi or 1.0))
    kuan_pre = max(0.0, float(fscx)) * dan / 100.0
    gao_pre = max(0.0, float(fscy)) * dan / 100.0
    zhuan = _shiliang_kuang_zhuan((0.0, 0.0, kuan_pre, gao_pre), 0.0, 0.0, frz)
    kuan = max(0.0, zhuan[2] - zhuan[0])
    gao = max(0.0, zhuan[3] - zhuan[1])
    shou = str(shou or "nei")
    if "w" in shou:
        x0 = x1 - kuan
    elif "e" in shou:
        x1 = x0 + kuan
    if "n" in shou:
        y0 = y1 - gao
    elif "s" in shou:
        y1 = y0 + gao
    return (x0, y0, x1, y1)


def _daziji(jiu, chi_xu, she):
    """一行文字 -> 加好逐字淡入标签（照 AEG 那个打字机 Lua 脚本）

    每个字前面插一个 {\\alphaFF\\t(N,N,1,\\alpha0}：这个字先全透明，播到第 N 毫秒
    才冒出来。N 怎么排看模式（she 就是样式编辑器那个参数窗给出的那份）：
      模式1 每个字固定隔多少毫秒
      模式2 全部字加起来占这行时长的百分之多少
      模式3 全部字加起来固定多少毫秒

    行里现成的 {...} 标签、\\N 换行原样留着，不占时间也不算字 —— 写好了
    \\pos \\clip 的行照样能加（Lua 那个脚本碰到这种行会做坏，我们不做坏）。
    没字 / 参数不对给空串，外面当作没加成。
    """
    wen = str(jiu or "")
    if not wen:
        return ""
    she = dict(she or {})
    suan_kong = bool(she.get("kongge", True))
    try:
        mo = int(she.get("moshi", 1))
    except (TypeError, ValueError):
        mo = 1
    # 要计时的字有几个（空格算不算看选项；标签和换行都不算字）
    chun = re.sub(r"\\[Nn]", "", _ASS_HUA_KUO.sub("", wen))
    shu = sum(1 for ch in chun if suan_kong or ch not in (" ", "　"))
    if shu <= 0:
        return ""
    if mo == 2:
        jian = (
            max(0.0, float(chi_xu or 0.0))
            * _ass_shuzi(she.get("m2"), 0.0) / 100.0 / shu
        )
    elif mo == 3:
        jian = _ass_shuzi(she.get("m3"), 0.0) / shu
    else:
        jian = _ass_shuzi(she.get("m1"), 0.0)
    jian = max(1.0, jian)

    chu = []
    acc = 0.0
    wei = 0
    for pi in list(_ASS_HUA_KUO.finditer(wen)) + [None]:
        pian = wen[wei:] if pi is None else wen[wei:pi.start()]
        for zi in re.split(r"(\\[Nn])", pian):
            if not zi:
                continue
            if re.fullmatch(r"\\[Nn]", zi):
                chu.append(zi)          # 换行原样留着，不占时间
                continue
            for ch in zi:
                if ch in (" ", "　") and not suan_kong:
                    chu.append(ch)      # 空格不算字：照原样贴在那儿
                    continue
                hao = int(acc) + 50
                chu.append("{\\alphaFF\\t(%d,%d,1,\\alpha0}" % (hao, hao) + ch)
                acc += jian
        if pi is None:
            break
        chu.append(pi.group(0))         # 现成的标签原样带过去
        wei = pi.end()
    return "".join(chu)


def _zhemo_chun_wen(wenben):
    """去掉所有 {...} 行内标签，只剩文字本身

    用来认"同一句话的那两层"：AEG 里双色是两条 Dialogue，文字一模一样，
    只有一层多了 \\clip 和颜色。
    """
    return _ASS_HUA_KUO.sub("", str(wenben or "")).strip()


def _zi_mu_kong(wenben):
    """是不是一个「空字幕块」：把标签代码、换行标记、空白都去掉，一个字不剩"""
    chun = _zhemo_chun_wen(wenben)
    for ji in ("\\N", "\\n", "\\h"):
        chun = chun.replace(ji, "")
    return not chun.strip()


def _suoding_chun_wen(wenben):
    """「锁定代码」开着时该显示的写法：行里的 {…} 标签块全部不画，只留台词

    以前是"第一个 { 到最后一个 }"整段不画。遇上
    {\\fnX}「{\\r}正文{\\fnX}」{\\r} 这种两头都有标签的写法，第一个 { 在最前、
    最后一个 } 在最后，整行就被当成代码了，台词一个字都不剩。
    现在改成逐块摘：每个花括号包起来的块都不画，块与块之间夹的字（引号、
    破折号这些）照常显示 —— 上面那行显示出来就是「正文」。
    数据一个字节都不动，纯粹是画的时候少画几段。
    """
    return re.sub(r"\{[^{}]*\}", "", str(wenben or ""))


def _zhemo_jia_yanse(wenben, se, bai_bian=False, bian_se=None, bian_kuan=5,
                     fu_gai=False):
    """给这一行加 \\c&HBBGGRR&（ASS 的颜色是蓝绿红倒着排的）

    行里已经写死过 \\c / \\1c 的就不动 —— 那是已经配好的变色层。
    bai_bian=True（⑨ 取色走这条）：连描边一起写死。原片那行就是「彩色字 +
    描边」，光给 \\c 的话描边还是照样式走，不像。描边用什么颜色、多透、多粗
    由 bian_se / bian_kuan 定（面板 ⑨ 上能改，默认白 + 不透 + 宽 5）。
    fu_gai=True（⑨ 重新提取）：不跳过，先把上一次写进去的 颜色 / 描边色 /
    描边透明度 / 描边宽 从行首那个 {…} 里摘掉，再按这次的设置重写一遍 ——
    改完描边色、描边宽重新提取就能盖掉上次的结果。
    """
    wen = str(wenben or "")
    if not fu_gai and re.search(r"\\[1-4]?c&", wen):
        return wen
    pi = re.match(r"^(\{[^}]*\})", wen)
    nei = pi.group(1)[1:-1] if pi else ""
    wei = wen[pi.end():] if pi else wen
    if fu_gai and re.search(r"\\[1-4]?c&", nei):
        # 覆盖：摘掉上次写的那几个标签（只动行首这个 {}，别处的一律不碰）
        nei = re.sub(r"\\[1-4]?c&H[0-9A-Fa-f]{6}&", "", nei)
        nei = re.sub(r"\\3a&H[0-9A-Fa-f]{2}&", "", nei)
        nei = re.sub(r"\\bord[0-9.]+", "", nei)
    jia = "\\c&H%02X%02X%02X&" % (se.blue(), se.green(), se.red())
    if bai_bian:
        if bian_se is None:
            bian_se = QtGui.QColor(255, 255, 255)
        try:
            kuan = max(0, int(bian_kuan or 0))
        except (TypeError, ValueError):
            kuan = 5
        # 3c = 描边色，3a = 描边透明度（字幕那套 0 = 不透明），bord = 描边粗细
        tou = max(0, min(255, 255 - bian_se.alpha()))
        jia += "\\3c&H%02X%02X%02X&\\3a&H%02X&\\bord%d" % (
            bian_se.blue(), bian_se.green(), bian_se.red(), tou, kuan
        )
    if pi:
        return "{" + nei + jia + "}" + wei
    return "{" + jia + "}" + wen


def _qing_tiqu_yanse(wenben):
    """把行首那块 ⑨ 写进去的颜色 / 描边代码摘掉

    说话人 + 样式都配好了以后，行首这段 \\c\\3c\\3a\\bord 就没用了（样式里
    已经带着同样的颜色 / 描边），留着只会跟样式打架。
    只认行首那一块，而且必须带 \\3c&H…& —— 这是 ⑨ 取色写死描边色才有的
    标签，原片自己的变色层（{\\c&H..&\\clip(..)}）不会写 \\3c，动不到它。
    别处的标签一个字都不碰；整个块摘空了就把 {} 一起去掉。
    """
    wen = str(wenben or "")
    pi = re.match(r"^\{([^}]*)\}", wen)
    if not pi:
        return wen
    nei = pi.group(1)
    if not re.search(r"\\3c&H[0-9A-Fa-f]{6}&", nei):
        return wen
    nei = re.sub(r"\\[1-4]?c&H[0-9A-Fa-f]{6}&", "", nei)
    nei = re.sub(r"\\3a&H[0-9A-Fa-f]{2}&", "", nei)
    nei = re.sub(r"\\bord[0-9.]*", "", nei)
    if nei.strip():
        return "{" + nei + "}" + wen[pi.end():]
    return wen[pi.end():]


# ---- ⑨ 按颜色分说话人：抠文字色 / 认括号 / 颜色聚类 --------------------------
# 对话怎么认：看台词第一个字符是不是括号 —— 全角 / 半角 / 中英文的都算
# （「」『』（）()【】〔〕［］[]、《》〈〉、还有 ⟨⟩〖〗〘〙｟｠ 这类少见的）。
# OCR 出来的括号五花八门，挨个列认不全，按 Unicode 归类认："Ps" 开括号 /
# "Pe" 闭括号 —— 凡是括号就落在这两类里。开头不是括号的算旁白。
SHUOHUA_PANGBAI = "旁白"             # 没带括号的，说话人一律叫这个
SHUOHUA_JULIE_MOREN = 50             # 颜色合并阈值（RGB 距离）：出厂 50
SHUOHUA_CAOWEI = 12                  # 说话人+样式槽位最多 12 个（F1~F12）
SHUOHUA_PANGBAI_MING = "F1" + SHUOHUA_PANGBAI   # 旁白那行的说话人名 = F1旁白
SHUOHUA_ZHANKAI_HANG = 5             # 预览框展开的行号格子最多露 5 行，再多自己滚
SHUOHUA_GE_ZI_GAO = 22               # 行号格子多高（宽 48 是在摆的时候定的）

# ⑨预览框那张表：最左边两列是拖动排序用的（手柄 / 上下箭头），后面才是内容。
# 列号写死容易改漏，统一在这儿定义，用到的地方都引名字。
TUBIAO_TUO_KUAN = 20                 # 拖动手柄那列多宽
TUBIAO_JIAN_KUAN = 22                # 上下箭头那列多宽
TUBIAO_LIE_TUO = 0                   # 拖动手柄
TUBIAO_LIE_JIAN = 1                  # 上移 / 下移箭头
TUBIAO_LIE_XU = 2                    # 序号
TUBIAO_LIE_SE = 3                    # 颜色
TUBIAO_LIE_SHU = 4                   # 条数
TUBIAO_LIE_MING = 5                  # 说话人
TUBIAO_LIE_YANG = 6                  # 样式

# ⑨分说话人的两条「分组规则」（下拉选单里选，存在 ini 里；两条都用「合并阈值」）
SHUOHUA_GUIZE_PANGBAI = "pangbai"    # 按旁白：整行没括号的全算一组「旁白」，只有对话按颜色分
SHUOHUA_GUIZE_YANSE = "yanse"        # 按颜色：旁白也按颜色拆（旁白1、旁白2…），对话照旧
SHUOHUA_GUIZE = (SHUOHUA_GUIZE_PANGBAI, SHUOHUA_GUIZE_YANSE)
SHUOHUA_GUIZE_MOREN = SHUOHUA_GUIZE_PANGBAI    # 出厂那条规则（跟老版本一个样）
SHUOHUA_GUIZE_MING = {
    SHUOHUA_GUIZE_PANGBAI: "按旁白（旁白就一组）",
    SHUOHUA_GUIZE_YANSE: "按颜色（旁白也拆）",
}

# ⑨「边距 / 对齐」：所有样式共用一套（在预览框右键菜单里设）。⑨点确定时建的
# 每个样式都照这套写 MarginL / MarginR / MarginV + Alignment；想给某一个样式
# 单独微调，事后进样式编辑器改。出厂值跟 AEG 新建样式一个样（对齐 2 = 底部
# 居中，三个边距 0）；实际打开预览框时先照基准样式的值来（不去动就是老样子）。
SHUOHUA_DUIQI_MOREN = {"an": 2, "ml": 0, "mr": 0, "mv": 0}
SHUOHUA_DUIQI_MING = {
    7: "左上", 8: "中上", 9: "右上",
    4: "左中", 5: "居中", 6: "右中",
    1: "左下", 2: "中下", 3: "右下",
}


def _duiqi_ming(zhi):
    """这套边距 / 对齐说成一句人话：「中下（左10 右10 垂138）」"""
    zhi = dict(zhi or {})
    an = int(zhi.get("an") or 2)
    return "{}（左{} 右{} 垂{}）".format(
        SHUOHUA_DUIQI_MING.get(an, str(an)),
        int(zhi.get("ml") or 0),
        int(zhi.get("mr") or 0),
        int(zhi.get("mv") or 0),
    )


def _shuohua_ming(k):
    """第 k 个颜色组的默认说话人名：带上槽位快捷键（旁白占 F1，这组从 F2 起）

    F2 说话人1、F3 说话人2 …… F12 说话人11。组数超过槽位的，后面那几个
    没键可给，就叫「说话人12」往后。
    """
    if k + 1 <= SHUOHUA_CAOWEI:
        return f"F{k + 1}说话人{k}"
    return f"说话人{k}"


def _shuohua_ming_hang(cao, lei, hao=None):
    """某一组的默认说话人名（「按颜色」那条规则用：槽位按表里行序发）

    cao = 这一组在表里第几行（1 起）→ 第 1 行 F1、第 2 行 F2 …… 超过 12 个的
    后面几组没键可给，就不带 F 号（见 SHUOHUA_CAOWEI）。
    lei = 「旁白」/「说话人」；hao = 这一类里的第几个 → 旁白1、说话人2 ……
    hao 给空串就是这一类只有一组、不带号（「F1旁白」那种）。
    """
    if hao is None:
        hao = cao
    if cao <= SHUOHUA_CAOWEI:
        return f"F{cao}{lei}{hao}"
    return f"{lei}{hao}"


SHUOHUA_MOREN_MING = re.compile(
    r"^(?:F[0-9]+)?(?:旁白|说话人)[0-9]*$"
)


def _shi_moren_shuohua_ming(ming):
    """这个名字是不是分组时系统给的默认名（F2说话人1 / 说话人3 这种）

    并入之后要按新顺序重编号，但只动这种默认名 —— 你自己改过的名字（写成
    "女主""黄毛"那种）不能被冲掉。
    """
    return bool(SHUOHUA_MOREN_MING.match(str(ming or "").strip()))


def _shuohua_chun_wen(wenben):
    """剥掉所有 {...} 标签，只剩台词（认括号 / 算颜色都用它）"""
    return re.sub(r"\{[^}]*\}", "", str(wenben or "")).strip()


# 圆括号里全是假名、还短（3~14 个字）—— 这是给名字注音用的（"七々瀬莉緒
# （ななせりお）"），不是台词；圆括号里写成句子、带汉字的，那是角色在说话
# （"平川（せっかく平穏な日々を…）"这种内心独白），照旧算对话。两类要分开，
# 不分开的话要么注音被当成对话（多蹦出一个说话人），要么独白被当成旁白。
SHUOHUA_DUYIN = re.compile(r"[（(]([ぁ-んァ-ヶー・]{3,14})[)）]")


def _shi_hanzi(z):
    """这一个字是不是汉字（认人名用）"""
    return "\u4e00" <= z <= "\u9fff" or "\u3400" <= z <= "\u4dbf"


def _qu_duyin_kuohao(chun):
    """把「人名（假名读音）」那对注音括号摘掉，返回剩下的台词

    只认括号里全是假名、且括号前一个字是汉字（人名）的；不是这种的一个字
    都不碰 —— 别处的括号（「」引号台词、（）包着的内心独白）都留着。
    """
    def huan(pi):
        qian = chun[:pi.start()]
        if qian and _shi_hanzi(qian[-1]):
            return ""
        return pi.group(0)

    return SHUOHUA_DUYIN.sub(huan, chun)


def _shi_duihua(wenben):
    """这条是不是"对话"

      · 台词**开头**就是括号 —— 对话（「やあ」/（やあ））
      · 台词**结尾**是闭括号 —— 对话。OCR 常写成"角色名「やあ」"、"平川
        （心里话）"这样，台词被括号包着摆在行尾
      · 引号只夹在句子中间、整句还是叙述 —— 旁白：
          "どうやら俺は三人の美女の『獲物』になってしまったようだ。"
          "ある日、梨子さんから「至急会社に来てほしい」と呼び出された。……"
        这是旁白在讲故事、顺嘴引了别人一句话，不是这行角色在说话

    括号按 Unicode 的 Ps / Pe 认（全角半角、中英文、犄角旮旯的都在内），不要求
    首尾配对 —— OCR 经常只出来半个。认之前先把「人名（假名读音）」那对注音
    括号摘掉（见 _qu_duyin_kuohao）；一句里带硬换行（\\N）的拆开逐段看，任一段
    像台词就算对话。空台词算旁白。
    """
    chun = _shuohua_chun_wen(wenben)
    if not chun:
        return False
    chun = _qu_duyin_kuohao(chun)
    if not chun:
        return False
    for duan in re.split(r"\\[Nnh]", chun):
        duan = duan.strip()
        if not duan:
            continue
        if unicodedata.category(duan[0]) in ("Ps", "Pe"):
            return True
        if unicodedata.category(duan[-1]) == "Pe":
            return True
    return False


def _shuohua_qu_se(wenben, qu_bian=False):
    """从这一行里抠颜色 -> (R, G, B)

    默认抠文字内部的色（\\c&HBBGGRR& / \\1c&HBBGGRR&）；qu_bian=True 时抠外圈
    描边的色（\\3c&HBBGGRR&）—— 面板 ⑨ 切到「提取描边颜色」那趟写进去的就是
    \\3c，分说话人得跟着按描边色分，不然每行文字色都是同一个，全挤成一组。
    没写过给 None。
    """
    wen = str(wenben or "")
    if qu_bian:
        m = re.search(r"\\3c&H([0-9A-Fa-f]{6})&", wen)
    else:
        m = re.search(r"\\1?c&H([0-9A-Fa-f]{6})&", wen)
    if not m:
        return None
    hao = m.group(1).upper()
    b, g, r = (int(hao[i:i + 2], 16) for i in (0, 2, 4))
    return (r, g, b)


def _se_ju(a, b):
    """两个颜色的 RGB 距离（欧氏）"""
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5


def _shuohua_ju_lei(se_ji, rong):
    """把颜色按 RGB 距离合成几组（一趟贪心）

    se_ji = [(色, 条数), ...]（条数多的排前面）
    rong = 允许的距离，<= 它算同一个人；越大合得越狠
    返回 [(代表色, 总条数, [色...]), ...]；代表色取这组里条数最多的那个。
    """
    zu = []
    for se, shu in se_ji or []:
        zhao = None
        for i, (dai, _n, _men) in enumerate(zu):
            if _se_ju(se, dai) <= rong:
                zhao = i
                break
        if zhao is None:
            zu.append((se, shu, [se]))
        else:
            dai, n, men = zu[zhao]
            zu[zhao] = (dai, n + shu, men + [se])
    return zu


def _pangbai_dai_se(tiao, xuan, rong):
    """旁白整批算一组时，这组的代表色

    跟对话同一套松紧聚一遍，取条数最多的那一簇，代表色用簇里的平均色。旁白那堆
    色是逐条采样出来的同一片黑，每条差一点点（#010000 / #020300 / #050402…），
    直接"取最多的那个"会撞上并列 —— 并列里再挑颜色值大的，撞上的就是白边的白
    （#FFFFFF），旁白就变成白字了。过一遍平均，一片黑的噪声平均下来还是黑。
    """
    tong = {}
    for i in xuan:
        se = tiao[i][0]
        if se is not None:
            tong[se] = tong.get(se, 0) + 1
    if not tong:
        return None
    zu = _shuohua_ju_lei(
        sorted(tong.items(), key=lambda x: (-x[1], x[0])),
        rong,
    )
    _dai, _n, men = max(zu, key=lambda x: x[1])
    if len(men) > 1:
        return tuple(
            int(round(sum(c[i] for c in men) / float(len(men))))
            for i in range(3)
        )
    return men[0]


def _ju_lei_hang(tiao, xuan, rong, pang):
    """把一批行（旁白那批 / 对话那批）按颜色聚类

    tiao = [(文字色 or None, 是不是对话), ...]（按字幕顺序）
    xuan = 这一批要分的是哪几条（下标）
    pang = 这一批是不是旁白（只有旁白的代表色要再平均一下，见 _pangbai_dai_se）
    返回 [(代表色, [下标...]), ...]：条数多的颜色先当种子（跟另一路同一个算法）；
    每组按"最早那条在第几位"排，谁先出现谁排前面；这一批里没抠到颜色的那些
    归最后一组（代表色 None）。
    """
    tong = {}           # 颜色 -> 这一批里是那几条
    wu = []             # 没抠到颜色的
    for i in xuan:
        se = tiao[i][0]
        if se is None:
            wu.append(i)
        else:
            tong.setdefault(se, []).append(i)
    se_ji = sorted(tong.items(), key=lambda x: (-len(x[1]), x[0]))
    # 聚类那步要的是"色 -> 条数"，这儿把列表长度当条数递进去（顺序不变）
    zu = _shuohua_ju_lei([(se, len(xu)) for se, xu in se_ji], rong)
    jie = []
    for dai, _n, men in zu:
        xu = []
        for se in men:
            xu += tong.get(se, [])
        xu.sort()
        if pang and len(men) > 1:
            dai = tuple(
                int(round(sum(c[i] for c in men) / float(len(men))))
                for i in range(3)
            )
        jie.append((dai, xu))
    jie.sort(key=lambda x: x[1][0] if x[1] else 10 ** 9)
    if wu:
        jie.append((None, sorted(wu)))
    return jie


def _shuohua_fen_zu(tiao, rong, guize=SHUOHUA_GUIZE_PANGBAI):
    """把整份字幕分好组（⑨ 预览框里那份表就是照这个建的）

    tiao = [(文字色 or None, 是不是对话), ...]（按字幕顺序）
    rong = 合并阈值（颜色差多少以内算同一组）
    guize = 「按旁白」/「按颜色」两条规则（见 SHUOHUA_GUIZE）
    返回 [{"se":代表色 or None, "shu":几条, "xu":[下标...],
           "pang":是不是旁白, "ming":说话人名, "yang":样式名}, ...]

    「按旁白」：整行没括号的全算一组「旁白」（摆最前），对话按颜色分 说话人1、2…
               槽位照老规矩：旁白占 F1，说话人从 F2 起。
    「按颜色」：旁白那批也按颜色拆成 旁白1、旁白2…，对话照旧分 说话人1、2…；
               旁白组全排前面，槽位（F1、F2……）按表里的行序往下发。
    两条规则里，同一批都按"这组最早那条在片子里第几位"排，谁先出现谁排前面。
    """
    guize = guize if guize in SHUOHUA_GUIZE else SHUOHUA_GUIZE_PANGBAI
    pang_xuan = [i for i, (_se, dui) in enumerate(tiao) if not dui]
    dui_xuan = [i for i, (_se, dui) in enumerate(tiao) if dui]

    hang_men = []
    if guize == SHUOHUA_GUIZE_YANSE:
        for se, xu in _ju_lei_hang(tiao, pang_xuan, rong, True):
            hang_men.append({
                "se": se, "shu": len(xu), "xu": xu,
                "pang": True, "ming": "", "yang": "",
            })
    elif pang_xuan:
        # 旁白整批一组；代表色还得按颜色聚一遍挑（见 _pangbai_dai_se）
        hang_men.append({
            "se": _pangbai_dai_se(tiao, pang_xuan, rong),
            "shu": len(pang_xuan), "xu": sorted(pang_xuan),
            "pang": True, "ming": "", "yang": "",
        })
    for se, xu in _ju_lei_hang(tiao, dui_xuan, rong, False):
        hang_men.append({
            "se": se, "shu": len(xu), "xu": xu,
            "pang": False, "ming": "", "yang": "",
        })

    if guize == SHUOHUA_GUIZE_YANSE:
        # 槽位按表里行序发：F1旁白1、F2旁白2…，轮到说话人接着往下
        for j, h in enumerate(hang_men):
            lei = SHUOHUA_PANGBAI if h["pang"] else "说话人"
            hao = sum(
                1 for x in hang_men[:j + 1] if bool(x["pang"]) == bool(h["pang"])
            )
            h["ming"] = _shuohua_ming_hang(j + 1, lei, hao)
            h["yang"] = f"{lei}{hao}"
    else:
        # 老规矩：旁白占 F1「旁白」，说话人从 F2 起 F2说话人1、F3说话人2……
        k = 0
        for h in hang_men:
            if h["pang"]:
                h["ming"] = SHUOHUA_PANGBAI_MING
                h["yang"] = SHUOHUA_PANGBAI
                continue
            k += 1
            h["ming"] = _shuohua_ming(k)
            h["yang"] = f"说话人{k}"
    return hang_men


def _se_hao(se):
    """(R, G, B) -> "#RRGGBB"（样式编辑器那套字段里颜色就这么写）"""
    r, g, b = (max(0, min(255, int(x))) for x in se)
    return "#%02X%02X%02X" % (r, g, b)


def _pos_du(wenben):
    """这一行现在锚在哪：\\pos(x,y) / \\move 的起点；都没有给 None

    锚点就是 Aegisub 的 GetLinePosition 那个意思（src/visual_tool.cpp:599）——
    双击定位 / 拖放都是拿它当基准算位移的。

    \\pos 和 \\move 谁写在前面认谁：Aegisub 实装的 xy-vsfilter 里这俩共用同一个
    槽位（RTS.cpp 的 CMD_pos / CMD_move 都带 !m_effects[EF_MOVE]），先出现的那
    个生效、后面的一律忽略。所以不能固定先找 \\move。
    """
    wen = str(wenben or "")
    hou = []
    for yang in (r"\\move\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)",
                 r"\\pos\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"):
        m = re.search(yang, wen)
        if m:
            hou.append((m.start(), float(m.group(1)), float(m.group(2))))
    if not hou:
        return None
    hou.sort(key=lambda t: t[0])
    return (hou[0][1], hou[0][2])


def _pos_xie_ru(wenben, x, y):
    """把 \\pos(x,y) 写进这一行：已经有 \\pos 的就地换，没有就交给 _jia_biaoqian

    没有的话不能再往开头第一个 {…} 里塞 —— 行首常是 {\fnX}「{\r}，塞进去就变成
    {\fnX\pos(..)}，跟后面的 {\r} 隔着，看着就是一坨；_jia_biaoqian 会插在 \r
    后面单独成块。
    """
    jia = "\\pos(%d,%d)" % (int(round(x)), int(round(y)))
    wen = str(wenben or "")
    xin, ci = re.subn(r"\\pos\([^)]*\)", lambda m: jia, wen, count=1)
    if ci:
        return xin
    return _jia_biaoqian(wen, jia)


def _pos_luo_dao(wenben, x, y):
    """让这一行的锚点挪到脚本坐标 (x,y)

    一行里只有**第一个** \\pos / \\move 是活的（VSFilter 先到先得，见 _pos_du），
    所以改的就是它：第一个是 \\move 就把那四个数整体平移（Aegisub 双击 / 拖放
    也是平移 move，src/visual_tool_cross.cpp:58）；第一个是 \\pos 就地换掉。
    """
    wen = str(wenben or "")
    hou = []
    m = re.search(r"\\move\(([^)]*)\)", wen)
    if m:
        hou.append((m.start(), "move", m))
    m = re.search(r"\\pos\([^)]*\)", wen)
    if m:
        hou.append((m.start(), "pos", m))
    hou.sort(key=lambda t: t[0])
    if hou and hou[0][1] == "move":
        m = hou[0][2]
        shu = re.findall(r"-?\d+(?:\.\d+)?", m.group(1))
        jiu = _pos_du(wen)
        if len(shu) >= 4 and jiu is not None:
            dx = float(x) - jiu[0]
            dy = float(y) - jiu[1]
            xin = (
                float(shu[0]) + dx, float(shu[1]) + dy,
                float(shu[2]) + dx, float(shu[3]) + dy,
            )
            jia = "\\move(%d,%d,%d,%d)" % tuple(int(round(v)) for v in xin)
            return wen[:m.start()] + jia + wen[m.end():]
    return _pos_xie_ru(wen, x, y)


# ---------------------------------------------------------------------
# 画面里叠字幕（照 ASS 的样式画）
# ---------------------------------------------------------------------
# 认不出来的标签直接扔掉，不影响文字：
#   \t 渐变动画 / \p 图形绘制 / \k \K \kf \ko 卡拉OK
#   （\clip \iclip 的矩形写法已经支持，矢量写法还不认）
_ASS_HUA_KUO = re.compile(r"\{[^}]*\}")

_ASS_MOREN_YANGSHI = {
    "font": "",                                     # 空 = 用界面默认字体
    "fs": HUA_ZIMU_ZIHAO,
    "c1": "#FFFFFF", "c2": "#FF0000", "c3": "#000000", "c4": "#000000",
    "a1": 255, "a2": 255, "a3": 255, "a4": 140,
    "b": False, "i": False, "u": False, "s": False,
    "fscx": 100.0, "fscy": 100.0, "fsp": 0.0, "frz": 0.0,
    "bord": 2.0, "shad": 1.0, "bs": 1, "an": 2,
    "fad": None,                                    # \fad(入ms, 出ms)：渐入渐出
    "ml": HUA_ZIMU_BEI_JIAO, "mr": HUA_ZIMU_BEI_JIAO,
    "mv": HUA_ZIMU_BEI_JIAO,
}


def _ass_yanse(wen, moren=None):
    """ASS 颜色 &HAABBGGRR / &HBBGGRR& -> ("#RRGGBB", 不透明度 0-255)

    ASS 是 BGR 倒着写、而且写的是"透明多少"：&H80FFFFFF 的 80 是半透明。
    认不出来给 moren。
    """
    s = str(wen or "").strip().strip("&").lower()
    if s.startswith("h"):
        s = s[1:]
    if not s or any(ch not in "0123456789abcdef" for ch in s):
        return moren
    try:
        v = int(s, 16)
    except ValueError:
        return moren
    r = v & 0xFF
    g = (v >> 8) & 0xFF
    b = (v >> 16) & 0xFF
    a = 255 if len(s) <= 6 else 255 - ((v >> 24) & 0xFF)
    return ("#%02X%02X%02X" % (r, g, b), max(0, min(255, a)))


def _ass_sijiao(wen):
    """\\1vc(左上,右上,左下,右下) 的四个颜色 -> ["#RRGGBB", ...]

    只认正好四个；有一个认不出来就返回 None（整条当没写，画纯色）。
    """
    s = str(wen or "").strip()
    if s.startswith("("):
        s = s[1:]
    if s.endswith(")"):
        s = s[:-1]
    chu = []
    for bu in s.split(","):
        y = _ass_yanse(bu)
        if not y:
            return None
        chu.append(y[0])
    return chu if len(chu) == 4 else None


def _ass_shuzi(wen, moren=0.0):
    try:
        return float(str(wen).strip())
    except (TypeError, ValueError):
        return moren


def _ass_touming(zhi, moren=None):
    """\\alpha / \\1a 里的值 -> 不透明度 0-255（它写的是"透明多少"，反着来）"""
    s = str(zhi or "").strip().strip("&").lower()
    if s.startswith("h"):
        s = s[1:]
    if not s or any(ch not in "0123456789abcdef" for ch in s):
        return moren
    try:
        return max(0, min(255, 255 - int(s, 16)))
    except ValueError:
        return moren


def _ass_geshi(hang):
    """ASS 样式表里的一行 -> 画字幕用的格式字典"""
    g = dict(_ASS_MOREN_YANGSHI)
    zi = str(hang.get("Fontname") or "").strip()
    if zi:
        g["font"] = zi
    g["fs"] = max(1.0, _ass_shuzi(hang.get("Fontsize"), g["fs"]))
    for jian, lie in (("c1", "PrimaryColour"), ("c2", "SecondaryColour"),
                      ("c3", "OutlineColour"), ("c4", "BackColour")):
        y = _ass_yanse(hang.get(lie))
        if y:
            g[jian], g["a" + jian[1]] = y
    g["b"] = _ass_shuzi(hang.get("Bold"), 0) != 0
    g["i"] = _ass_shuzi(hang.get("Italic"), 0) != 0
    g["u"] = _ass_shuzi(hang.get("Underline"), 0) != 0
    g["s"] = _ass_shuzi(hang.get("StrikeOut"), 0) != 0
    g["fscx"] = _ass_shuzi(hang.get("ScaleX"), 100) or 100
    g["fscy"] = _ass_shuzi(hang.get("ScaleY"), 100) or 100
    g["fsp"] = _ass_shuzi(hang.get("Spacing"), 0)
    g["frz"] = _ass_shuzi(hang.get("Angle"), 0)
    g["bs"] = int(_ass_shuzi(hang.get("BorderStyle"), 1) or 1)
    g["bord"] = max(0.0, _ass_shuzi(hang.get("Outline"), g["bord"]))
    g["shad"] = max(0.0, _ass_shuzi(hang.get("Shadow"), g["shad"]))
    an = int(_ass_shuzi(hang.get("Alignment"), g["an"]) or g["an"])
    g["an"] = an if 1 <= an <= 9 else g["an"]
    for jian, lie in (("ml", "MarginL"), ("mr", "MarginR"),
                      ("mv", "MarginV")):
        g[jian] = _ass_shuzi(hang.get(lie), g[jian])
    return g


def _du_ass_yangshi(tou_hang):
    """从 ASS 骨架里读基准分辨率和样式表

    返回 ((PlayResX, PlayResY), {样式名小写: 格式字典})；
    没写基准分辨率就给 None（用默认的）。
    """
    play = None
    biao = {}
    zai_yangshi = False
    ming = None
    for yuan in tou_hang or []:
        tiao = str(yuan).strip()
        if not tiao:
            continue
        if tiao.startswith("[") and tiao.endswith("]"):
            zai_yangshi = tiao.lower() in ("[v4+ styles]", "[v4 styles]")
            ming = None
            continue
        if tiao.lower().startswith("playresx"):
            play = (_ass_zheng(tiao), play[1] if play else None)
            continue
        if tiao.lower().startswith("playresy"):
            play = (play[0] if play else None, _ass_zheng(tiao))
            continue
        if not zai_yangshi:
            continue
        if tiao.lower().startswith("format:"):
            ming = [x.strip() for x in tiao.split(":", 1)[1].split(",")]
            continue
        if tiao.lower().startswith("style:") and ming:
            bu = tiao.split(":", 1)[1].split(",", len(ming) - 1)
            bu += [""] * (len(ming) - len(bu))
            hang = dict(zip(ming, bu))
            biao[str(hang.get("Name") or "").strip().lower()] = _ass_geshi(hang)
    if play and (not play[0] or not play[1]):
        play = None
    return play, biao


# 样式表那一行的列名 -> 格式字典里的名字（样式编辑器写回时按这个对）
_YANGSHI_LIE_MING = {
    "Fontname": "font",
    "Fontsize": "fs",
    "Bold": "b",
    "Italic": "i",
    "Underline": "u",
    "StrikeOut": "s",
    "ScaleX": "fscx",
    "ScaleY": "fscy",
    "Spacing": "fsp",
    "Angle": "frz",
    "BorderStyle": "bs",
    "Outline": "bord",
    "Shadow": "shad",
    "Alignment": "an",
    "MarginL": "ml",
    "MarginR": "mr",
    "MarginV": "mv",
}

# 四个颜色列 -> (格式字典里的颜色名, 不透明度名)
_YANGSHI_LIE_YANSE = {
    "PrimaryColour": ("c1", "a1"),
    "SecondaryColour": ("c2", "a2"),
    "OutlineColour": ("c3", "a3"),
    "BackColour": ("c4", "a4"),
}


def _shu_wen(v):
    """数字写回 ASS 什么样：整数就不带小数点（40.0 -> 40，40.5 -> 40.5）"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "0"
    if abs(v - round(v)) < 0.001:
        return str(int(round(v)))
    return f"{v:.2f}".rstrip("0").rstrip(".")


# 新建样式时按这个摆（ASS 标准的 V4+ 样式列）+ 各列的默认值。
# 默认值照 AEG 的 AssStyle：Arial / 48 / 白字红次色 / 黑边黑影 / 边距 0。
_ASS_YANGSHI_LIE = [
    "Name", "Fontname", "Fontsize",
    "PrimaryColour", "SecondaryColour", "OutlineColour", "BackColour",
    "Bold", "Italic", "Underline", "StrikeOut",
    "ScaleX", "ScaleY", "Spacing", "Angle",
    "BorderStyle", "Outline", "Shadow", "Alignment",
    "MarginL", "MarginR", "MarginV", "Encoding",
]

_ASS_YANGSHI_MOREN_LIE = {
    "Name": "Default",
    "Fontname": "Arial",
    "Fontsize": "48",
    "PrimaryColour": "&H00FFFFFF",
    "SecondaryColour": "&H000000FF",
    "OutlineColour": "&H00000000",
    "BackColour": "&H00000000",
    "Bold": "0", "Italic": "0", "Underline": "0", "StrikeOut": "0",
    "ScaleX": "100", "ScaleY": "100", "Spacing": "0", "Angle": "0",
    "BorderStyle": "1", "Outline": "2", "Shadow": "2", "Alignment": "2",
    "MarginL": "0010", "MarginR": "0010", "MarginV": "0010",
    "Encoding": "1",
}


def _hui_yangshi_tou(tou, yang_ming, zi, ke_jian=False):
    """把样式编辑器改出来的字段写回骨架里 [V4+ Styles] 那一行

    只动这一个样式那一行：按 Format 那行的列名一个个对，其余列原样留着。
    这份字幕里本来没这个样式，ke_jian=True 时就照 AEG 的 DialogStyleEditor::Apply
    当新建：在样式段里加一行；连 [V4+ Styles] 段都没有，就补一整段（摆在
    [Events] 前头）。ke_jian=False（实时预览那一次）找不到就一个字都不改。
    """
    yang_ming = str(yang_ming or "").strip()
    if not yang_ming:
        return False
    zai = False
    ming = None
    zhao = -1
    duan = -1           # [V4+ Styles] 段里下一行该插的位置
    you_duan = False
    for i, yuan in enumerate(tou):
        tiao = str(yuan).strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai = tiao.lower() in ("[v4+ styles]", "[v4 styles]")
            ming = None
            if zai:
                you_duan = True
                duan = i + 1
            continue
        if not zai:
            continue
        if tiao.lower().startswith("format:"):
            ming = [x.strip() for x in tiao.split(":", 1)[1].split(",")]
            duan = i + 1
            continue
        if tiao.lower().startswith("style:"):
            if ming:
                bu = tiao.split(":", 1)[1].split(",", len(ming) - 1)
                if str(bu[0] if bu else "").strip().lower() == yang_ming.lower():
                    zhao = i
                    break
        duan = i + 1

    if zhao >= 0:                                   # 改已有的那一条
        ju = list(ming)
        bu = str(tou[zhao]).split(":", 1)[1].split(",", len(ming) - 1)
        bu += [""] * (len(ju) - len(bu))
    elif ke_jian:                                   # 新建一条
        ju = list(ming) if (you_duan and ming) else list(_ASS_YANGSHI_LIE)
        bu = [_ASS_YANGSHI_MOREN_LIE.get(x, "") for x in ju]
    else:
        return False

    for k, lie in enumerate(ju):
        if lie in _YANGSHI_LIE_YANSE:
            wei, tou_jian = _YANGSHI_LIE_YANSE[lie]
            se = str(zi.get(wei) or "").strip().lstrip("#")
            if len(se) != 6:
                continue
            try:
                r = int(se[0:2], 16)
                g = int(se[2:4], 16)
                b = int(se[4:6], 16)
            except ValueError:
                continue
            # 不透明度：0（全透）也得原样写出去 —— 别写 `or 255`，那样 0 会被
            # 当成"没填"顶成 255，全透的样式色一存就变不透明
            zhi_tou = zi.get(tou_jian)
            try:
                a = 255 if zhi_tou is None or str(zhi_tou).strip() == "" else int(zhi_tou)
            except (TypeError, ValueError):
                a = 255
            a = max(0, min(255, a))
            bu[k] = f"&H{255 - a:02X}{b:02X}{g:02X}{r:02X}"
            continue
        jian = _YANGSHI_LIE_MING.get(lie)
        if not jian or jian not in zi:
            continue
        if jian == "font":
            bu[k] = str(zi.get("font") or "").strip() or "Arial"
        elif jian in ("b", "i", "u", "s"):
            bu[k] = "-1" if zi.get(jian) else "0"
        elif jian in ("ml", "mr", "mv"):
            bu[k] = f"{max(0, int(_ass_shuzi(zi.get(jian), 0))):04d}"
        elif jian in ("bs", "an"):
            bu[k] = str(int(_ass_shuzi(zi.get(jian), 1)))
        else:
            bu[k] = _shu_wen(zi.get(jian))
    if bu:
        bu[0] = yang_ming                # 样式名两边的空格不带出去
    hang = "Style: " + ",".join(str(x) for x in bu)
    if zhao >= 0:
        tou[zhao] = hang
    elif you_duan and duan >= 0:
        tou.insert(duan, hang)
    else:
        if tou and str(tou[-1]).strip():
            tou.append("")               # 跟上面隔一个空行
        tou.append("[V4+ Styles]")
        tou.append("Format: " + ",".join(_ASS_YANGSHI_LIE))
        tou.append(hang)
    return True


def _bing_yangshi_hang(jiu_tou, xin_tou):
    """把新一份字幕的样式行整行并进当前这份的样式段（重名的不要）

    拖进来的第二份字幕要是用了自己的样式，不并过来写回去就找不到那个样式、
    整条会退回 Default。整行照抄（颜色精度、多余的列都不动），插在当前样式段
    里最后一个 Style: 行后面，保证还在样式段里头。
    """
    jiu_ming = {x.strip().lower() for x in _ass_yangshi_ming(jiu_tou)}
    jia, xin_geshi = [], None
    for yuan in xin_tou or []:
        tiao = str(yuan).strip()
        if xin_geshi is None and tiao.lower().startswith("format:"):
            xin_geshi = yuan          # 新那份样式段的 Format 行（写新段时要用）
            continue
        if not tiao.lower().startswith("style:"):
            continue
        ming = tiao.split(":", 1)[1].split(",")[0].strip().lower()
        if not ming or ming in jiu_ming:
            continue
        jiu_ming.add(ming)
        jia.append(yuan)
    if not jia:
        return list(jiu_tou)
    tou = list(jiu_tou)
    zai, wei, geshi_wei = False, -1, -1
    for i, yuan in enumerate(tou):
        tiao = str(yuan).strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai = tiao.lower() in ("[v4+ styles]", "[v4 styles]")
            continue
        if not zai:
            continue
        if tiao.lower().startswith("style:"):
            wei = i               # 样式段里最后一个 Style: 行
        elif geshi_wei < 0 and tiao.lower().startswith("format:"):
            geshi_wei = i         # 一条 Style 都没有时的落点（Format 行后面）
    if wei >= 0:
        return tou[:wei + 1] + jia + tou[wei + 1:]
    if geshi_wei >= 0:
        return tou[:geshi_wei + 1] + jia + tou[geshi_wei + 1:]
    # 当前这份连样式段都没有：整段补在后面
    tou.append("[V4+ Styles]")
    tou.append(xin_geshi or ("Format: " + ",".join(_ASS_YANGSHI_LIE)))
    tou.extend(jia)
    return tou


def _ass_yangshi_ming(tou_hang):
    """骨架里 [V4+ Styles] 那些样式名，按原样（大小写别动，要写回去的）"""
    ming = []
    zai_yangshi = False
    for yuan in tou_hang or []:
        tiao = str(yuan).strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai_yangshi = tiao.lower() in ("[v4+ styles]", "[v4 styles]")
            continue
        if not zai_yangshi or not tiao.lower().startswith("style:"):
            continue
        ge = tiao.split(":", 1)[1].split(",", 1)
        name = str(ge[0]).strip() if ge else ""
        if name and name not in ming:
            ming.append(name)
    return ming


def _ass_zheng(tiao):
    """从 "PlayResX: 1280" 里抠出那个整数；抠不出来给 None"""
    pi = re.search(r"(-?\d+)", str(tiao))
    return int(pi.group(1)) if pi else None


def _yangshi_hang_wei(tou):
    """骨架里 [V4+ Styles] 里样式行的位置：[(下标, 名字), ...]"""
    wei = []
    zai = False
    for i, yuan in enumerate(tou or []):
        tiao = str(yuan).strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai = tiao.lower() in ("[v4+ styles]", "[v4 styles]")
            continue
        if not zai or not tiao.lower().startswith("style:"):
            continue
        ge = tiao.split(":", 1)[1].split(",", 1)
        wei.append((i, str(ge[0]).strip() if ge else ""))
    return wei


def _shan_yangshi_hang(tou, ming):
    """把某个样式那一整行从骨架里删掉（照 AEG 的 OnCurrentDelete）"""
    ming = str(ming or "").strip().lower()
    for i, x in _yangshi_hang_wei(tou):
        if x.lower() == ming:
            del tou[i]
            return True
    return False


def _pai_yangshi_hang(tou, ming_men):
    """按给定的名字顺序把样式行重排（没提到的照原样排在后面）"""
    wei = _yangshi_hang_wei(tou)
    if len(wei) < 2:
        return False
    hang = {x.strip().lower(): str(tou[i]).strip() for i, x in wei}
    shun = []
    for x in ming_men or []:
        x = str(x).strip().lower()
        if x in hang and x not in shun:
            shun.append(x)
    for _i, x in wei:
        if x.strip().lower() not in shun:
            shun.append(x.strip().lower())
    qi = wei[0][0]
    for i, _x in reversed(wei):
        del tou[i]
    for k, x in enumerate(shun):
        tou.insert(qi + k, hang[x])
    return True


def _ass_yangshi_tiao(tiao):
    """一条 Style: 原文 -> {列名: 值}（按 ASS 标准列序拆）；认不出来给 None"""
    tiao = str(tiao or "").strip()
    if not tiao.lower().startswith("style:"):
        return None
    bu = tiao.split(":", 1)[1].split(",", len(_ASS_YANGSHI_LIE) - 1)
    if not str(bu[0] if bu else "").strip():
        return None
    bu += [""] * (len(_ASS_YANGSHI_LIE) - len(bu))
    return dict(zip(_ASS_YANGSHI_LIE, bu))


def _ku_du_hang(hang_men):
    """样式库里的样式原文行 -> [(样式名, 字段)]（顺序照文件里的顺序）"""
    men = []
    for yuan in hang_men or []:
        hang = _ass_yangshi_tiao(yuan)
        if not hang:
            continue
        ming = str(hang.get("Name") or "").strip()
        zi = _ass_geshi(hang)
        # 名字也塞进字段里 —— 外面（样式管理器 / 样式编辑器）拿一份字段就
        # 能自己认出是哪条样式，不用再单独配个名字；写回时照样以传进去的
        # 名字为准（_ku_zuo_hang(ming, zi) 那个 ming）
        zi["name"] = ming
        men.append((ming, zi))
    return men


def _ku_zuo_hang(ming, zi):
    """一份样式字段 -> Style: 原文（样式库里一行就是一条）"""
    tou = []
    if not _hui_yangshi_tou(tou, str(ming or "").strip(), zi, ke_jian=True):
        return ""
    for x in tou:
        if str(x).strip().lower().startswith("style:"):
            return str(x).strip()
    return ""


def _qie_biaoqian(biao):
    """把 {\\pos(1,2)\\fs30} 里那串切成一个个标签

    括号里还有反斜杠的（\\t(0,500,\\fs30)）不当成分隔，整块留着。
    """
    jieguo = []
    dangqian = ""
    shen = 0
    for ch in biao:
        if ch == "(":
            shen += 1
        elif ch == ")":
            shen = max(0, shen - 1)
        if ch == "\\" and shen == 0:
            if dangqian.strip():
                jieguo.append(dangqian)
            dangqian = ""
            continue
        dangqian += ch
    if dangqian.strip():
        jieguo.append(dangqian)
    return jieguo


def _jia_wenben(hang, wen, geshi):
    """普通文字接到当前行上；\\N \\n 换行，\\h 当空格

    每段文字都记下"这一刻的格式"（复制一份），这样 {\n1c&H..&}某几个字{\n r}
    这种只改一段的写法，那几个字和后面的字各画各的颜色（照 libass）。
    """
    if not wen:
        return
    gs = dict(geshi or {})
    if int(_ass_shuzi(gs.get("p"), 0) or 0) > 0:
        # \p1 之后这段是"矢量绘图命令"（m 0 0 l 100 0 …），整段原样留着 ——
        # 里面的空格、\N 都不是文字，不能拆（拆了就画不出东西）
        hang[-1].append((str(wen), gs))
        return
    # \N / \n 拆行；列表和编辑框里存的是真实换行（读进来时 \N 就转好了，
    # 见 _du_ass_hang），拖拽改完 \pos 后画的就是列表这份 —— 所以真实换行
    # 也得当成换行拆，不然一拖就整条挤成一竖行
    bu = re.split(r"\\[Nn]|\r?\n", wen)
    zhi = bu[0].replace("\\h", " ")
    if zhi:
        hang[-1].append((zhi, gs))
    for x in bu[1:]:
        x = x.replace("\\h", " ")
        hang.append([(x, dict(gs))] if x else [])


# 老 SSA 的 \a 对齐写法 -> 现在的 \an
_ASS_JIU_DUIQI = {1: 1, 2: 2, 3: 3, 5: 7, 6: 8, 7: 9, 9: 4, 10: 5, 11: 6}


def _chai_biaoqian_ming(m, zhi):
    """把标签名和值拆开：\\alphaFF / \\1aFF 这种"值直接黏在名字后面"的简写

    名字全是字母，正则会把值一起吞进名字里去（alphabet 里的 FF 也是字母），
    拆回来才认得出来。打字机脚本生成的就是这个写法（没有 & 也没括号），不拆
    的话整条动画都不生效。
    """
    for qian in ("alpha", "1a", "2a", "3a", "4a"):
        if m.startswith(qian) and len(m) > len(qian):
            return qian, m[len(qian):] + zhi
    return m, zhi


def _jia_t_dong(g, zhi):
    """\\t(t1,t2,加速,标签) -> 记成"会随时间变的项"

    打字机效果就靠这个：{\\alphaFF\\t(50,50,1,\\alpha0}字 —— 这个字先全透明，
    播到第 50 毫秒一下子变成不透明（t1 == t2 就是到点突变）；t1 != t2 则是在这
    段时间里慢慢变过去。

    记下来的是"从多少变到多少"，这一刻到底是多少等画的时候按画面时刻现算
    （见 _dong_jia）—— 跟 \\fad 一个路子，不然画面上看不出动。
    """
    nei = str(zhi or "").strip()
    # 括号可能只写了左半边：{\alphaFF\t(50,50,1,\alpha0} 这种（打字机脚本
    # 生成的就是这样，靠 } 收尾），libass 认，我们也得认
    if nei.startswith("("):
        nei = nei[1:]
    if nei.endswith(")"):
        nei = nei[:-1]
    bu = nei.split(",", 3)
    if len(bu) < 4:
        return                      # 至少要 t1,t2,加速 加一个标签
    try:
        t1 = max(0, int(float(bu[0].strip() or 0)))
        t2 = max(t1, int(float(bu[1].strip() or 0)))
        jia = float(bu[2].strip() or 1)
    except ValueError:
        return
    if jia <= 0:
        jia = 1.0
    # 这里的列表要自己拷一份：每段的格式是浅拷贝来的，往别人的列表上追加，
    # 前面那些段会跟着一起多出这条动画
    dong = list(g.get("dong") or [])
    for pian in _qie_biaoqian(bu[3]):
        pi = re.match(r"^\s*(\d?[a-zA-Z]+)\s*(.*)$", pian)
        if not pi:
            continue
        m, zhi_d = _chai_biaoqian_ming(
            pi.group(1).lower(), pi.group(2).strip()
        )
        dao = _ass_touming(zhi_d)
        if dao is None:
            continue
        if m == "alpha":
            # \alpha 一次管主色 / 描边 / 阴影三样（跟上面 \alpha 那个分支一致）
            for jian in ("a1", "a3", "a4"):
                dong.append((t1, t2, jia, jian, int(g.get(jian, 255)), dao))
        elif m in ("1a", "2a", "3a", "4a"):
            jian = "a" + m[0]
            dong.append((t1, t2, jia, jian, int(g.get(jian, 255)), dao))
    if dong:
        g["dong"] = dong


def _dong_zhi(cong, dao, t1, t2, jia, hao_miao):
    """一个 \\t 动画、播到第 hao_miao 毫秒时该是多少"""
    if hao_miao <= t1:
        return cong
    if t2 <= t1 or hao_miao >= t2:
        return dao
    jin = (hao_miao - t1) / float(t2 - t1)
    if abs(jia - 1.0) > 0.001:
        jin = jin ** jia            # 加速档（照 libass：进度取幂次）
    return int(round(cong + (dao - cong) * jin))


def _dong_jia(gs, hao_miao):
    """按"这一行播到第几毫秒"把 \\t 的动画算到格式上

    只动透明度那三个键（打字机就是透明度），字号 / 位置 / 颜色这些 \\t 里没写
    的键原样不动 —— 量字宽那一步还用原来那份格式，不用重算。
    """
    dong = (gs or {}).get("dong")
    if not dong:
        return gs
    gs = dict(gs)
    for t1, t2, jia, jian, cong, dao in dong:
        gs[jian] = _dong_zhi(cong, dao, t1, t2, jia, hao_miao)
    return gs


def _yi_ge_biaoqian(pian, g, jichu, yangshi_biao):
    """一个行内标签（\\pos(75,705) / \\an5 / \\fs30 …）改到格式上"""
    # \r 后面紧跟样式名、中间没有空格（\rSign），单独认，不能被当成长标签名
    if pian[:1] in ("r", "R"):
        jiu = dict(jichu)
        zhao = (yangshi_biao or {}).get(pian[1:].strip().lower())
        if zhao:
            jiu = dict(zhao)
        # \pos \an \fad 管的是"这一行摆哪儿 / 什么时候出现"，\r 只该把字体颜色
        # 这些还原成样式，不该把定位也一起抹了（libass 就是这么处理的）。不然
        # 在行中间写 {\r} 截断颜色，后面的字会跑到默认位置上去。
        for k in ("pos", "an", "fad"):
            if g.get(k) is not None:
                jiu[k] = g[k]
        g.clear()
        g.update(jiu)
        return
    s = str(pian or "").strip()
    pi = re.match(r"^(\d?[a-zA-Z]+)(.*)$", s)
    if not pi:
        return
    ming_yuan = pi.group(1)         # 原始写法：字体名大小写敏感，得留原样
    sheng = pi.group(2)             # 后面的原文（空格、连字符都还在）
    m = ming_yuan.lower()
    zhi = sheng.strip()
    # \fn 后面既没括号也没空格，字体名直接黏在标签名上（\fnGen Jyuu Gothic Bold）。
    # 正则会把名字开头那串字母一起吞进标签名（fnGen -> fngen），于是整条被当
    # 成不认识的标签丢掉 —— 画面就永远只有样式字体。这儿按原始大小写拆回来。
    # 拼回去用没 strip 的 sheng，字体名里带 - 的（DFHSMincho-W9）才不会被塞空格。
    if m.startswith("fontname") and len(ming_yuan) > 8:
        m = "fontname"
        zhi = (ming_yuan[8:] + sheng).strip()
    elif m.startswith("fn") and len(ming_yuan) > 2:
        m = "fn"
        zhi = (ming_yuan[2:] + sheng).strip()
    else:
        m, zhi = _chai_biaoqian_ming(m, zhi)
    if m == "pos" or m == "move":
        # 一行里只认**第一个** \pos / \move，后面的全当没写 —— Aegisub 实装的
        # xy-vsfilter 就是这样：\pos 和 \move 共用同一个槽位 m_effects[EF_MOVE]，
        # 解析时带 !m_effects[EF_MOVE] 判断，先到先得（RTS.cpp 的 CMD_pos /
        # CMD_move）。水印那种 {\\pos(20,155)}…{\\r…\\pos(50,154)} 两条 \pos 的
        # 写法，AEG 里落在 20，过去我们取后面那条，于是整体偏了 30 像素。
        shu = re.findall(r"-?\d+(?:\.\d+)?", zhi)
        if len(shu) >= 2 and g.get("pos") is None:
            g["pos"] = (float(shu[0]), float(shu[1]))
    elif m in ("clip", "iclip"):
        # \clip(左,上,右,下) / \iclip(...)：矩形裁剪，坐标就是脚本坐标，
        # 跟 \pos 没关系（Aegisub 里 AssParameterClass 就是 ABSOLUTE_POS）。
        # 矢量写法 \clip(1,m 0 0 l ...) 带字母，这里先不认，照旧当没写。
        if not re.search(r"[A-Za-z]", zhi):
            shu = re.findall(r"-?\d+(?:\.\d+)?", zhi)
            if len(shu) == 4:
                ju = tuple(float(x) for x in shu)
                if m == "clip":
                    g["clip"] = ju
                    g.pop("iclip", None)
                else:
                    g["iclip"] = ju
                    g.pop("clip", None)
    elif m == "an":
        shu = re.search(r"\d+", zhi)
        if shu:
            an = int(shu.group(0))
            if 1 <= an <= 9:
                g["an"] = an
    elif m == "a":
        # 老 SSA 的对齐写法
        shu = re.search(r"\d+", zhi)
        if shu:
            an = _ASS_JIU_DUIQI.get(int(shu.group(0)))
            if an:
                g["an"] = an
    elif m == "fs":
        if zhi:
            g["fs"] = max(1.0, _ass_shuzi(zhi, g["fs"]))
    elif m in ("frz", "fr"):
        if zhi:
            g["frz"] = _ass_shuzi(zhi, 0.0)
    elif m == "fscx":
        if zhi:
            g["fscx"] = _ass_shuzi(zhi, 100) or 100
    elif m == "fscy":
        if zhi:
            g["fscy"] = _ass_shuzi(zhi, 100) or 100
    elif m == "fsp":
        g["fsp"] = _ass_shuzi(zhi, 0.0)
    elif m in ("fn", "fontname"):
        if zhi:
            g["font"] = zhi
        else:
            # \fn 不带名字 = 回到样式里定的那个字体（照 libass）
            g["font"] = (jichu or {}).get("font")
    elif m in ("c", "1c"):
        y = _ass_yanse(zhi)
        if y:
            g["c1"], g["a1"] = y
    elif m == "2c":
        y = _ass_yanse(zhi)
        if y:
            g["c2"], g["a2"] = y
    elif m == "3c":
        y = _ass_yanse(zhi)
        if y:
            g["c3"], g["a3"] = y
    elif m == "4c":
        y = _ass_yanse(zhi)
        if y:
            g["c4"], g["a4"] = y
    elif m in ("vc", "1vc", "2vc", "3vc", "4vc"):
        # \1vc(左上,右上,左下,右下)：VSFilterMod 的四角渐变色。
        # 1/2/3/4 分别管主填充 / 次填充 / 边框 / 阴影，跟 \1c \2c \3c \4c 一样
        se_men = _ass_sijiao(zhi)
        if se_men:
            g[{"vc": "vc1", "1vc": "vc1", "2vc": "vc2",
               "3vc": "vc3", "4vc": "vc4"}.get(m, "vc1")] = se_men
    elif m == "1fg":
        # \1fg(宽, 模糊, 浓度)：视频工作台自己的外发光（Aegisub 不认识，会忽略）。
        # 浓度 0-255，越小越淡。画的时候据此在字底下先糊一层白边；
        # 存 ASS 时拆成两条标准 Dialogue，Aegisub 那边也能看到。
        shu = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(zhi or ""))]
        if len(shu) >= 3:
            g["fg"] = (
                max(0.0, shu[0]),
                max(0.0, shu[1]),
                max(0, min(255, int(shu[2]))),
            )
    elif m == "alpha":
        t = _ass_touming(zhi)
        if t is not None:
            for jian in ("a1", "a3", "a4"):
                g[jian] = t
    elif m in ("1a", "2a", "3a", "4a"):
        t = _ass_touming(zhi)
        if t is not None:
            g["a" + m[0]] = t
    elif m == "b":
        g["b"] = _ass_shuzi(zhi, 0) != 0 if zhi else True
    elif m == "i":
        g["i"] = _ass_shuzi(zhi, 0) != 0 if zhi else True
    elif m == "u":
        g["u"] = _ass_shuzi(zhi, 0) != 0 if zhi else True
    elif m == "s":
        g["s"] = _ass_shuzi(zhi, 0) != 0 if zhi else True
    elif m in ("bord", "xbord", "ybord"):
        if zhi:
            g["bord"] = max(0.0, _ass_shuzi(zhi, g["bord"]))
    elif m in ("shad", "xshad", "yshad"):
        if zhi:
            g["shad"] = max(0.0, _ass_shuzi(zhi, g["shad"]))
    elif m == "p":
        # \pN：N>=1 时后面那段文字是"矢量绘图命令"不是文字（N 决定坐标倍数，
        # 尺度 = 2^(N-1)，跟 libass 一样）；\p0 关掉，后面又当普通文字。
        shu = re.search(r"\d+", zhi)
        g["p"] = int(shu.group(0)) if shu else 1
    elif m == "blur":
        if zhi:
            g["blur"] = max(0.0, _ass_shuzi(zhi, 0.0))
    elif m == "fad":
        # \fad(渐入ms, 渐出ms)：两个数就是起 / 收各花多少毫秒
        shu = re.findall(r"-?\d+(?:\.\d+)?", zhi)
        if len(shu) >= 2:
            g["fad"] = (
                max(0, int(float(shu[0]))), max(0, int(float(shu[1])))
            )
    elif m == "fade":
        # \fade(a1,a2,a3,t1,t2,t3,t4)：起 = t1，收 = t4 - t3
        shu = re.findall(r"-?\d+(?:\.\d+)?", zhi)
        if len(shu) >= 7:
            g["fad"] = (
                max(0, int(float(shu[3]))),
                max(0, int(float(shu[6]) - float(shu[5]))),
            )
    elif m == "t":
        _jia_t_dong(g, zhi)


def _jie_ass_tiao(yuan_wen, yangshi, yangshi_biao=None):
    """一行的 ASS 原文 -> (文字行列表, 格式字典)

    文字行列表里每一行是若干段：[(文字, 格式), ...]——一段一段各带各的格式，
    {\n1c&H..&}某几个字{\n r}后面的字 这种只改一段的写法才能画出来。
    返回的格式字典是这一行最后生效的那份（\\an \\pos \\fs 这些行级的用它）。
    """
    g = dict(yangshi)
    jichu = dict(yangshi)
    hang = [[]]
    wen = str(yuan_wen or "")
    wei = 0
    for pi in _ASS_HUA_KUO.finditer(wen):
        _jia_wenben(hang, wen[wei:pi.start()], g)
        gs_kuo = pi.group(0)[1:-1]
        if re.search(r"\\t\s*\(", gs_kuo):
            # 这一块自己写了 \t：上一块留下的动画作废，只认这一块的
            # （打字机每字一个块，靠的就是这个 —— 不然第 2 个字会连第 1 个字
            #  那条动画一起继承，两个字会同时冒出来）
            g.pop("dong", None)
        for pian in _qie_biaoqian(gs_kuo):
            _yi_ge_biaoqian(pian, g, jichu, yangshi_biao)
        wei = pi.end()
    _jia_wenben(hang, wen[wei:], g)
    # 空行（连着好几个 \N 中间那些）必须留着：libass 里一个 \N 就占一行高，
    # 丢了空行就变成"打一堆 \N 只换一次行"。
    return hang, g


_ZITI_CHIDU = {}        # (字体名, 走不走粗档) -> 字身倍率（算一次存着，见 _ziti_chidu）
_ZITI_ZI_ZHONG = {}     # 字体名 -> 系统里的字重（问一次存着，见 _ziti_xi_tong_zi_zhong）


class _ZITI_LOGFONTW(ctypes.Structure):
    """Windows 的 LOGFONTW：问系统字体重的时候填名字用"""

    _fields_ = [
        ("lfHeight", ctypes.c_long),
        ("lfWidth", ctypes.c_long),
        ("lfEscapement", ctypes.c_long),
        ("lfOrientation", ctypes.c_long),
        ("lfWeight", ctypes.c_long),
        ("lfItalic", ctypes.c_ubyte),
        ("lfUnderline", ctypes.c_ubyte),
        ("lfStrikeOut", ctypes.c_ubyte),
        ("lfCharSet", ctypes.c_ubyte),
        ("lfOutPrecision", ctypes.c_ubyte),
        ("lfClipPrecision", ctypes.c_ubyte),
        ("lfQuality", ctypes.c_ubyte),
        ("lfPitchAndFamily", ctypes.c_ubyte),
        ("lfFaceName", ctypes.c_wchar * 32),
    ]


class _ZITI_MEIJU(ctypes.Structure):
    """Windows 的 ENUMLOGFONTEXW：枚举字体时回调收到的东西"""

    _fields_ = [
        ("elfLogFont", _ZITI_LOGFONTW),
        ("elfFullName", ctypes.c_wchar * 64),
        ("elfStyle", ctypes.c_wchar * 32),
        ("elfScript", ctypes.c_wchar * 32),
    ]


def _ziti_xi_tong_zi_zhong(ming):
    """问 Windows：这个名字的字体本身是多重（400 常规、700 粗）

    Aegisub 是按"字体名"问系统的，拿到哪支就是哪支。Qt 走的是 DirectWrite，
    Windows 会把 新兰圆-B / -M / -R 这种按内部家族名并成一个家族，常规那一档
    反而是细的字形——所以字看着细、描边比字粗。这里直接问系统要真实字重，
    字重 >= 600 就让 Qt 走粗那一档，跟 Aegisub 一样。
    问不出来（不是 Windows 之类）就按 400 走。
    """
    ming = str(ming or "").strip()
    if not ming:
        return 400
    if ming in _ZITI_ZI_ZHONG:
        return _ZITI_ZI_ZHONG[ming]
    zhong = 400
    try:
        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        huifu = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(_ZITI_MEIJU),
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_long,
        )
        gdi32.EnumFontFamiliesExW.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZITI_LOGFONTW),
            huifu,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        gdi32.EnumFontFamiliesExW.restype = ctypes.c_int
        user32.GetDC.argtypes = [ctypes.c_void_p]
        user32.GetDC.restype = ctypes.c_void_p
        user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        zhong_men = []

        def _kan(zhizhen, zi_mei, lei, can):
            zhong_men.append(int(zhizhen.contents.elfLogFont.lfWeight))
            return 1

        huiti = user32.GetDC(None)
        try:
            wen = _ZITI_LOGFONTW()
            wen.lfCharSet = 1                      # DEFAULT_CHARSET
            wen.lfFaceName = ming
            gdi32.EnumFontFamiliesExW(
                huiti, ctypes.byref(wen), huifu(_kan), None, 0
            )
        finally:
            user32.ReleaseDC(None, huiti)
        if zhong_men:
            zhong = min(zhong_men)
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：读系统字体字重失败 {cuowu}")
    _ZITI_ZI_ZHONG[ming] = zhong
    return zhong


def _ziti_ming_cu(ming):
    """这个名字的字体本身就粗（字重 >= 600）-> True"""
    return _ziti_xi_tong_zi_zhong(ming) >= 600


_ZITI_MING_MEN = None   # 系统字体名清单（枚举一次存着，见 _ziti_ming_men）


def _ziti_ming_men():
    """系统里所有的字体名（AEG 那个字体下拉列的就是这些）

    Aegisub 走 Windows 的字体枚举，拿到的是"字体名"——整支字体算一个名字
    （新兰圆-B / 新兰圆-M / 新兰圆-R 各算一个），名字前面带 @ 的是竖排那一支。
    Qt 走 DirectWrite，会把它们按内部家族名并成一个，也看不到 @ 的竖排支，
    所以这里直接问 Windows 要；问不出来（不是 Windows）才退回 Qt 的家族表。

    排序：不带 @ 的排前面，各自按名字排（@ 的那些要是排前面就一大堆，不好挑）。
    """
    global _ZITI_MING_MEN
    if _ZITI_MING_MEN is not None:
        return _ZITI_MING_MEN
    ming_men = []
    try:
        gdi32 = ctypes.windll.gdi32
        user32 = ctypes.windll.user32
        huifu = ctypes.WINFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(_ZITI_MEIJU),
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_long,
        )
        gdi32.EnumFontFamiliesExW.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZITI_LOGFONTW),
            huifu,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        gdi32.EnumFontFamiliesExW.restype = ctypes.c_int
        user32.GetDC.argtypes = [ctypes.c_void_p]
        user32.GetDC.restype = ctypes.c_void_p
        user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        def _kan(zhizhen, zi_mei, lei, can):
            ming = str(zhizhen.contents.elfLogFont.lfFaceName or "").strip()
            if ming and ming not in ming_men:
                ming_men.append(ming)
            return 1

        huiti = user32.GetDC(None)
        try:
            wen = _ZITI_LOGFONTW()
            wen.lfCharSet = 1                      # DEFAULT_CHARSET
            wen.lfFaceName = ""                    # 空 = 全家都列出来
            gdi32.EnumFontFamiliesExW(
                huiti, ctypes.byref(wen), huifu(_kan), None, 0
            )
        finally:
            user32.ReleaseDC(None, huiti)
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：枚举系统字体失败 {cuowu}")
    if not ming_men:
        try:
            ming_men = [str(x) for x in QtGui.QFontDatabase().families()]
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：读 Qt 字体家族失败 {cuowu}")
            ming_men = []
    ming_men.sort(key=lambda m: (m.startswith("@"), m.casefold()))
    _ZITI_MING_MEN = ming_men
    return ming_men


# ---- 竖排字体（字体名带 @ 的那一支，如 @新兰圆-B） --------------------------
#
# Windows 的规矩：字体名前面加 @ 就是那一支"躺倒"的字体（Aegisub 的下拉里
# 列的和 ASS 里存的就是这个名字）。Qt 走 DirectWrite，压根没有 @ 这支（@新宋体
# 会被它当成宋体），所以字体照不带 @ 的名字去要、躺倒我们自己转 —— 转法是抄
# libass 的（ass_font.c 里 ass_get_glyph_outline，它就是照 GDI / VSFilter 抄的）：
#
#     横坐标 = 竖排前进量 + 字身下伸 + 字形原来的纵坐标
#     纵坐标 = -字身下伸 - 字形原来的横坐标
#
# 也就是把字形原地转 90°；排的时候一个字往前推"竖排前进量"（汉字就是 1 个 em），
# 所以看着还是横着排、但每个字都躺倒了 —— 跟 Aegisub 画面里一模一样。
#
# "哪些字躺倒"这一步，Aegisub（实际用的渲染器是 xy-vsfilter，走 GDI 那一套）
# 有两层：
#
#   1) 这一段字体名带不带 @（样式里写的 @字体，或者行内 {\fn@字体} 切过来的）。
#      不带 @ 的段压根不走这条路径，正着排。
#   2) 带 @ 了，里面的字符躺不躺还是 GDI 按字体自己定的 —— 同一个省略号在
#      @DFPLiHei-Bd 里躺、在 @新兰圆-B 里就不躺。没规律可套，直接问 GDI，
#      见 _yao_tang_dao。
#
# 结果：汉字躺 90° 再被竖排样式的整块角度转回来 = 看着正立；省略号本来横排，
# 该躺的那支躺完也正好是 Aegisub 里那个朝向。
_SHENG_SHU = 0x0000     # 所有字符都进躺倒判定（0 = 不按码点先筛掉拉丁字母）

_SHU_DULIANG = {}       # 字体名 -> (em 方框, 字身下伸, vmtx 表, 竖排度量条数, QRawFont)
_SHU_ADV = {}           # (字体名, 字) -> 竖排前进量（字体单位）
_SHU_LIUBAI = {}        # (字体名, 字) -> 顶边留白（字体单位；vmtx 的 tsb，没 vmtx 是横排 lsb）
_SHU_YIBIAO = {}        # 字体名 -> {原字形号: 竖排专用字形号}（GSUB 的 vert / vkna）
_SHU_RAW = {}           # (字体名, 字号) -> QRawFont（按真字号取，用来取字形轮廓）
_SHU_ZIXING = {}        # (字体名, 字号, 字) -> 竖排专用字形轮廓（没这字形就是 None）


def _shi_shu(ming):
    """字体名是不是竖排那一支（@ 开头）"""
    return str(ming or "").strip().startswith("@")


def _qu_shu(ming):
    """竖排名字去掉 @ 才是系统里那支字体（Qt 只认不带 @ 的）"""
    return str(ming or "").strip().lstrip("@")


# Aegisub 底下是 GDI（xy-vsfilter），"哪些字躺倒"这一下是 GDI 自己定的，
# 而且跟字符本身没关系 —— 是看这个字形在字体里怎么来的。同一个省略号：
#
#     @DFPLiHei-Bd 里躺着（画出来是竖三点）    → AEG 里就是竖的
#     @新兰圆-B   里不躺（画出来还是横三点）  → AEG 里就是横的
#     A（拉丁字母）两个字体里都不躺
#
# 没规律可套（东亚宽度、代码页、区块都对不上），所以直接问 GDI：拿 @字体
# 和不带 @ 的同一支各量一次字形黑框，宽高互换了就是躺倒。结果按 (字体, 字)
# 存着，每个字只问一次。


class _GDI_MAT2(ctypes.Structure):
    """GDI 的 MAT2（字形变换矩阵）"""

    _fields_ = [
        ("eM11", ctypes.c_byte * 4), ("eM12", ctypes.c_byte * 4),
        ("eM21", ctypes.c_byte * 4), ("eM22", ctypes.c_byte * 4),
    ]


class _GDI_ZIXING(ctypes.Structure):
    """GDI 的 GLYPHMETRICS（一个字形的度量）"""

    _fields_ = [
        ("gmBlackBoxX", ctypes.c_uint), ("gmBlackBoxY", ctypes.c_uint),
        ("gmptGlyphOrigin", ctypes.c_long * 2),
        ("gmCellIncX", ctypes.c_short), ("gmCellIncY", ctypes.c_short),
    ]


_GDI_TANGDAO = {}       # (字体名, 字) -> 躺不躺（问一次存着）
_GDI_DC = None          # 复用的内存 DC
_GDI_ZHUNBEI = None     # GDI 那几个调用有没有设过参数类型


def _gdi_zhunbei(gdi32):
    """给 GDI 这几个调用设好参数类型（64 位下不设会把句柄截断）"""
    global _GDI_ZHUNBEI
    if _GDI_ZHUNBEI is gdi32:
        return
    gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
    gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
    gdi32.CreateFontW.restype = ctypes.c_void_p
    gdi32.CreateFontW.argtypes = (
        [ctypes.c_int] * 5 + [ctypes.c_uint] * 8 + [ctypes.c_wchar_p]
    )
    gdi32.SelectObject.restype = ctypes.c_void_p
    gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
    gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
    gdi32.GetGlyphOutlineW.restype = ctypes.c_uint
    gdi32.GetGlyphOutlineW.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
        ctypes.POINTER(_GDI_ZIXING), ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(_GDI_MAT2),
    ]
    _GDI_ZHUNBEI = gdi32


def _gdi_heiku(ming, zi):
    """问 GDI 要这个字的字形黑框（宽, 高）；问不出来给 None"""
    global _GDI_DC
    try:
        gdi32 = ctypes.windll.gdi32
    except Exception:       # noqa
        return None
    try:
        _gdi_zhunbei(gdi32)
        if _GDI_DC is None:
            _GDI_DC = gdi32.CreateCompatibleDC(None)
        if not _GDI_DC:
            return None
        ziti = gdi32.CreateFontW(
            -96, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 0, 0, str(ming),
        )
        if not ziti:
            return None
        jiu = gdi32.SelectObject(_GDI_DC, ziti)
        try:
            # MAT2 得给单位矩阵；给全 0 的 GDI 会甩 GDI_ERROR 回来
            ju = _GDI_MAT2(
                (ctypes.c_byte * 4)(0, 0, 1, 0), (ctypes.c_byte * 4)(0, 0, 0, 0),
                (ctypes.c_byte * 4)(0, 0, 0, 0), (ctypes.c_byte * 4)(0, 0, 1, 0),
            )
            gm = _GDI_ZIXING()
            n = gdi32.GetGlyphOutlineW(
                _GDI_DC, ord(zi), 0, ctypes.byref(gm), 0, None, ctypes.byref(ju)
            )
        finally:
            gdi32.SelectObject(_GDI_DC, jiu)
            gdi32.DeleteObject(ziti)
    except Exception:       # noqa
        return None
    if n == 0xFFFFFFFF or not gm.gmBlackBoxX or not gm.gmBlackBoxY:
        return None
    return (int(gm.gmBlackBoxX), int(gm.gmBlackBoxY))


def _yao_tang_dao(ming, zi):
    """这个字在竖排的 @ 字体里要不要躺倒 90°

    Aegisub（xy-vsfilter / GDI 那一套）里躺不躺是 GDI 按字体定的：@字体 和
    不带 @ 的同一支各量一次字形黑框，宽高互换了就是躺倒。方方正正的字
    （汉字那种）互换看不出 —— 那按"东亚字躺、拉丁单字节不躺"补一下。
    """
    ming = str(ming or "").strip()
    if not _shi_shu(ming):
        return False
    jian = (ming, zi)
    if jian in _GDI_TANGDAO:
        return _GDI_TANGDAO[jian]
    jieguo = None
    a = _gdi_heiku(ming, zi)                # 躺着的那一支
    b = _gdi_heiku(_qu_shu(ming), zi)       # 同一支不带 @
    if a and b:
        aw, ah = a
        bw, bh = b
        if abs(aw - ah) <= 6 and abs(bw - bh) <= 6:
            # 方字：拉丁单字节（A / © 这种）不躺，其余（汉字、假名、标点）躺
            jieguo = not ord(zi) < 0x0250
        else:
            jieguo = abs(aw - bh) <= 6 and abs(ah - bw) <= 6
    if jieguo is None:
        # 问不到（不是 Windows、字体取不出来）：照全角就躺的老规矩
        try:
            jieguo = _shu_adv(ming, zi) >= _shu_duliang(ming)[0] * 0.9
        except Exception:       # noqa
            jieguo = True
    _GDI_TANGDAO[jian] = jieguo
    return jieguo


def _ziti_xiangsu(ziti):
    """字体实际画出来多少像素高（点数值的字体也能问出来）"""
    try:
        px = float(QtGui.QFontInfo(ziti).pixelSize())
    except Exception:  # noqa
        px = float(ziti.pixelSize())
    return max(1.0, px)


def _shu_duliang(ming):
    """竖排那一支的度量：em 方框大小、字身下伸、每个字的竖排前进量

    都是字体单位（跟字号无关），读一次存着。读不出来（不是 Windows、字体没这
    几张表）就按"一个字一个 em"算 —— 汉字字体本来就是这么设计的。
    """
    ming = _qu_shu(ming)
    if ming in _SHU_DULIANG:
        return _SHU_DULIANG[ming]
    em, xia, vmtx, tiao, yuan = 1000, 0, b"", 0, None
    try:
        ziti = QtGui.QFont()
        ziti.setFamily(ming)
        yuan = QtGui.QRawFont.fromFont(ziti)
        if yuan.isValid():
            tou = bytes(yuan.fontTable("head"))
            if len(tou) >= 20:
                em = struct.unpack_from(">H", tou, 18)[0]
            o2 = bytes(yuan.fontTable("OS/2"))
            if len(o2) >= 72:
                xia = struct.unpack_from(">h", o2, 70)[0]
            vh = bytes(yuan.fontTable("vhea"))
            vmtx = bytes(yuan.fontTable("vmtx"))
            if len(vh) >= 36:
                tiao = struct.unpack_from(">H", vh, 34)[0]
        else:
            yuan = None
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：读竖排字体度量失败 {cuowu}")
    if em <= 0:
        em = 1000
    jieguo = (em, xia, vmtx, tiao, yuan)
    _SHU_DULIANG[ming] = jieguo
    return jieguo


def _du_u16(shu, wei):
    """从字节串里读一个 2 字节大端无符号数（越界给 0，省得到处判断）"""
    if wei < 0 or wei + 2 > len(shu):
        return 0
    return struct.unpack_from(">H", shu, wei)[0]


def _du_i16(shu, wei):
    """2 字节大端有符号数"""
    if wei < 0 or wei + 2 > len(shu):
        return 0
    return struct.unpack_from(">h", shu, wei)[0]


def _fu_gai_biao(shu, wei):
    """GSUB 的覆盖表 -> 字形号列表（次序就是覆盖索引）"""
    ge = []
    xing = _du_u16(shu, wei)
    n = _du_u16(shu, wei + 2)
    if xing == 1:
        for i in range(n):
            ge.append(_du_u16(shu, wei + 4 + i * 2))
    elif xing == 2:
        for i in range(n):
            qi = _du_u16(shu, wei + 4 + i * 6)
            mo = _du_u16(shu, wei + 6 + i * 6)
            if mo >= qi:
                ge.extend(range(qi, mo + 1))
    return ge


def _chai_zihuan(shu, wei, lei):
    """一张替换子表 -> {原字形号: 换成的字形号}

    lei=1 是单字形替换（vert / vkna 基本都是这种），lei=3 是备用字形、取第一个。
    """
    biao = {}
    ge = _du_u16(shu, wei)
    if lei == 1:
        fu = wei + _du_u16(shu, wei + 2)
        if ge == 1:
            pian = _du_i16(shu, wei + 4)
            for g in _fu_gai_biao(shu, fu):
                biao[g] = max(0, min(65535, g + pian))
        elif ge == 2:
            n = _du_u16(shu, wei + 4)
            for i, g in enumerate(_fu_gai_biao(shu, fu)):
                if i < n:
                    biao[g] = _du_u16(shu, wei + 6 + i * 2)
    elif lei == 3 and ge == 1:
        n = _du_u16(shu, wei + 4)
        for i, g in enumerate(_fu_gai_biao(shu, wei + _du_u16(shu, wei + 2))):
            if i >= n:
                break
            ge_biao = wei + _du_u16(shu, wei + 6 + i * 2)
            if _du_u16(shu, ge_biao) > 0:
                biao[g] = _du_u16(shu, ge_biao + 2)
    return biao


def _chai_gsub(shu, texing=("vert", "vkna")):
    """从 GSUB 里抠出指定特性的单字形替换表

    libass 对 @ 竖排字体开了 HarfBuzz 的 vert / vkna，标点（…、—、（）这些）
    会被换成竖排专用的那一版，画出来才是竖着的。这儿把那两条特性的查表抄出来。
    """
    biao = {}
    if len(shu) < 10:
        return biao
    fu_lie = _du_u16(shu, 6)        # 特性表（FeatureList）
    deng_lie = _du_u16(shu, 8)      # 查表列表（LookupList）
    if not fu_lie or not deng_lie:
        return biao
    hao = []
    for i in range(_du_u16(shu, fu_lie)):
        ji = fu_lie + 2 + i * 6
        if ji + 6 > len(shu):
            break
        if shu[ji:ji + 4].decode("latin-1", "replace") not in texing:
            continue
        ce = fu_lie + _du_u16(shu, ji + 4)
        for j in range(_du_u16(shu, ce + 2)):
            p = ce + 4 + j * 2
            if p + 2 > len(shu):
                break
            hao.append(_du_u16(shu, p))
    zong = _du_u16(shu, deng_lie)
    for h in hao:
        if h >= zong:
            continue
        z = deng_lie + _du_u16(shu, deng_lie + 2 + h * 2)
        lei = _du_u16(shu, z)
        if lei not in (1, 3):
            continue        # 别的类型（连字、上下文）跟竖排标点无关，不认
        for k in range(_du_u16(shu, z + 4)):
            biao.update(_chai_zihuan(shu, z + _du_u16(shu, z + 6 + k * 2), lei))
    return biao


def _shu_yibiao(ming):
    """这个字体里带竖排专用字形的那些字：{原字形号: 竖排字形号}"""
    ming = _qu_shu(ming)
    if ming in _SHU_YIBIAO:
        return _SHU_YIBIAO[ming]
    biao = {}
    try:
        yuan = _shu_duliang(ming)[4]
        if yuan is not None:
            biao = _chai_gsub(bytes(yuan.fontTable("GSUB")))
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：读竖排字形替换表失败 {cuowu}")
    _SHU_YIBIAO[ming] = biao
    return biao


def _shu_raw(ziti, ming):
    """按这一段的真字号取一支 QRawFont（要取竖排专用字形轮廓得用它）"""
    jian = (_qu_shu(ming), int(round(_ziti_xiangsu(ziti))))
    if jian in _SHU_RAW:
        return _SHU_RAW[jian]
    yuan = None
    try:
        z = QtGui.QFont(ziti)
        z.setFamily(_qu_shu(ming))
        z.setPixelSize(jian[1])
        yuan = QtGui.QRawFont.fromFont(z)
        if not yuan.isValid():
            yuan = None
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：取竖排字形轮廓的字体失败 {cuowu}")
    _SHU_RAW[jian] = yuan
    return yuan


def _shu_zixing(ming, ziti, yuan, biao, zi):
    """这个字有竖排专用字形就取它的轮廓（像素单位），没有就给 None

    Qt 画字只能按字符画，画不出"换成另一个字形"这回事，只能自己取轮廓再拼。
    """
    if yuan is None or not biao:
        return None
    jian = (_qu_shu(ming), int(round(_ziti_xiangsu(ziti))), zi)
    if jian in _SHU_ZIXING:
        return _SHU_ZIXING[jian]
    lu = None
    try:
        hao = yuan.glyphIndexesForString(zi)
        huan = biao.get(int(hao[0])) if hao else None
        if huan is not None:
            lu = yuan.pathForGlyph(huan)
            if lu.isEmpty():
                lu = None
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：取竖排专用字形失败 {cuowu}")
    _SHU_ZIXING[jian] = lu
    return lu


def _shu_adv(ming, zi):
    """一个字躺倒后往前推多少（字体单位）

    字体里有 vmtx（竖排度量表）就按它的前进量来（GDI 的 @ 竖排就是这么干的，
    标点在竖排里占的格子跟横排不一样）；没有 vmtx 就退回横排前进量 —— GDI 对
    没有竖排度量的字体也是拿横排的前进量当竖排用的，不是死按一个 em。
    """
    jian = (_qu_shu(ming), zi)
    if jian in _SHU_ADV:
        return _SHU_ADV[jian]
    em, _xia, vmtx, tiao, yuan = _shu_duliang(ming)
    adv = 0.0
    try:
        if yuan is not None and tiao > 0:
            zong = yuan.glyphIndexesForString(zi)
            if zong:
                # 标点会被换成竖排字形，libass 是拿换过之后那个字形去 load 的，
                # 前进量自然也是它那一格，所以这儿也得按换过之后的查
                hao = _shu_yibiao(ming).get(int(zong[0]), int(zong[0]))
                hao = min(hao, tiao - 1)
                if (hao + 1) * 4 <= len(vmtx):
                    adv = float(struct.unpack_from(">H", vmtx, hao * 4)[0])
        if adv <= 0 and yuan is not None:
            # 没有 vmtx（或者这字不在表里）：拿横排前进量换算成字体单位
            zong = yuan.glyphIndexesForString(zi)
            if zong:
                px = float(yuan.advancesForGlyphIndexes(zong[:1])[0].x())
                yuan_px = float(yuan.pixelSize())
                if px > 0 and yuan_px > 0:
                    adv = px * em / yuan_px
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：读竖排前进量失败 {cuowu}")
    if adv <= 0:
        adv = em
    _SHU_ADV[jian] = adv
    return adv


def _shu_liubai(ming, zi):
    """躺倒的字离格口顶上留多少（字体单位）

    GDI 的 @ 竖排：有 vmtx 用它的 tsb（顶边距），没有 vmtx 用横排的 lsb
    （左边距）—— 跟它合成的竖排度量一个算法。读不出来给 None。
    """
    jian = (_qu_shu(ming), zi)
    if jian in _SHU_LIUBAI:
        return _SHU_LIUBAI[jian]
    _em, _xia, vmtx, tiao, yuan = _shu_duliang(ming)
    zhi = None
    try:
        if yuan is not None:
            zong = yuan.glyphIndexesForString(zi)
            if zong:
                hao = _shu_yibiao(ming).get(int(zong[0]), int(zong[0]))
                if tiao > 0 and (hao + 1) * 4 <= len(vmtx):
                    # vmtx 每条是（前进量, 顶边距）一对，顶边距是带符号的
                    zhi = struct.unpack_from(">h", vmtx, hao * 4 + 2)[0]
                else:
                    # 横排 lsb：hmtx 每条也是（前进量, 左边距）一对
                    hh = bytes(yuan.fontTable("hhea"))
                    hm = bytes(yuan.fontTable("hmtx"))
                    duo = struct.unpack_from(">H", hh, 34)[0] if len(hh) >= 36 else 0
                    if duo > 0 and (hao + 1) * 4 <= len(hm):
                        zhi = struct.unpack_from(">h", hm, hao * 4 + 2)[0]
    except Exception as cuowu:      # noqa
        logger.error(f"视频工作台：读竖排顶边留白失败 {cuowu}")
    _SHU_LIUBAI[jian] = zhi
    return zhi


def _shu_kuan(ziti, ming, wen):
    """竖排文字排出来总共多宽（当前坐标像素）"""
    em = float(_shu_duliang(ming)[0])
    bi = _ziti_xiangsu(ziti) / em
    fm = QtGui.QFontMetricsF(ziti)
    kuan = 0.0
    for zi in str(wen):
        if ord(zi) >= _SHENG_SHU:
            kuan += _shu_adv(ming, zi) * bi
        else:
            kuan += fm.horizontalAdvance(zi)     # 拉丁字母不躺倒，照旧
    return kuan


def _shu_lu(ziti, ming, wen, x, di):
    """竖排文字 -> 路径：宽字躺倒、横向一个个排（算法跟 libass 一样）

    x / di 是这一段的起笔位置和基线（当前坐标）；返回拼好的路径。
    不躺倒的字（省略号 / 破折号这类）照原样摆在这一格正中，靠样式角度转。
    """
    em, xia_zi, _v, _t, _r = _shu_duliang(ming)
    bi = _ziti_xiangsu(ziti) / float(em)
    xia = xia_zi * bi                     # 字身下伸（像素，负的）
    fm = QtGui.QFontMetricsF(ziti)
    # 标点这些字体里备了竖排专用字形（libass 的 vert / vkna 换的那一套）
    biao = _shu_yibiao(ming)
    yuan = _shu_raw(ziti, ming) if biao else None
    lu = QtGui.QPainterPath()
    x_dang = float(x)
    for zi in str(wen):
        if ord(zi) >= _SHENG_SHU:
            adv = _shu_adv(ming, zi) * bi
            if _yao_tang_dao(ming, zi):
                yi = _shu_zixing(ming, ziti, yuan, biao, zi)
                if yi is None:
                    yi = QtGui.QPainterPath()
                    yi.addText(0.0, 0.0, ziti, zi)
                # 横坐标 = 前进量 + 下伸 + 字形纵坐标；纵坐标 = -下伸 - 字形横坐标
                yi = QtGui.QTransform(
                    0.0, -1.0, 1.0, 0.0, adv + xia, -xia
                ).map(yi)
                yi.translate(x_dang, di)
                # 躺倒的字离格口顶上留多少，GDI 的 @ 竖排是按字体的顶边距来
                # 的（vmtx 的 tsb，没 vmtx 用横排 lsb）—— ！、。这类标点的墨
                # 顶格贴着前字，靠的就是这个；按基线对齐的话标点会多空一截。
                liu = _shu_liubai(ming, zi)
                if liu is not None:
                    kuang = yi.boundingRect()
                    yi.translate(x_dang + liu * bi - kuang.left(), 0.0)
            else:
                # 不躺倒的那种（省略号、破折号）：字形照原样，摆在这一格的
                # 正中 —— 之后整块按样式角度一转，它就顺着文字方向了
                # （竖排里省略号就是竖着的三点）。这儿不取竖排专用字形：
                # 那套字形本身已经是竖的了，再被整块转一次又变成横的。
                yi = QtGui.QPainterPath()
                yi.addText(0.0, 0.0, ziti, zi)
                kuang = yi.boundingRect()
                yi.translate(
                    x_dang + adv / 2.0 - kuang.center().x(),
                    di - fm.ascent() + _ziti_xiangsu(ziti) / 2.0
                    - kuang.center().y(),
                )
            lu.addPath(yi)
            x_dang += adv
        else:
            # 拉丁字母不躺倒；字体要是连它也备了竖排形，就用那一个
            yi = _shu_zixing(ming, ziti, yuan, biao, zi)
            if yi is not None:
                lu.addPath(yi.translated(x_dang, di))
            else:
                lu.addText(x_dang, di, ziti, zi)
            x_dang += fm.horizontalAdvance(zi)
    return lu


def _huitu_ci(wen):
    """矢量绘图命令切成记号：命令字母一个、数字一个（空格 / 逗号都算分隔）"""
    ci = []
    for pi in re.finditer(r"[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)", str(wen or "")):
        t = pi.group(0)
        ci.append(t.lower() if t.isalpha() else float(t))
    return ci


def _huitu_lu(zhi, bei=1.0):
    """ASS 的矢量绘图（\\p 后面那段）-> QPainterPath

    命令照 libass：m / n 起新子路径、l 连线、b 三次贝塞尔、c 闭合；s / p 这两
    种样条少见，按折线近似。坐标 y 向下（跟 ASS 一样），bei 是 \\pN 的坐标倍数
    （2^(N-1)）再乘上 \\fscx / \\fscy。
    """
    dian = []
    for t in _huitu_ci(zhi):
        if isinstance(t, str):
            dian.append((t, []))
        elif dian:
            dian[-1][1].append(t)
        else:
            dian.append(("m", [t]))
    lu = QtGui.QPainterPath()
    lu.setFillRule(Qt.WindingFill)   # libass 也是非零环绕（回形的洞才挖得对）
    for ming, shu in dian:
        if ming in ("m", "n"):
            for i in range(0, len(shu) - 1, 2):
                lu.moveTo(shu[i] * bei, shu[i + 1] * bei)
        elif ming == "l":
            for i in range(0, len(shu) - 1, 2):
                lu.lineTo(shu[i] * bei, shu[i + 1] * bei)
        elif ming == "b":
            for i in range(0, len(shu) - 5, 6):
                lu.cubicTo(
                    shu[i] * bei, shu[i + 1] * bei,
                    shu[i + 2] * bei, shu[i + 3] * bei,
                    shu[i + 4] * bei, shu[i + 5] * bei,
                )
        elif ming in ("s", "p"):
            # 样条（B 样条 / 扩展 B 样条）：AEG 很少生成，按折线近似
            for i in range(0, len(shu) - 1, 2):
                lu.lineTo(shu[i] * bei, shu[i + 1] * bei)
        elif ming == "c":
            lu.closeSubpath()
    return lu


def _tian_huitu(huabi, lu, gs, bei=1.0):
    """把矢量绘图填上主色（\\c / \\1c），\\blur 用柔边近似"""
    yan = _gs_yanse(gs, "c1", "a1", bei)
    if yan.alpha() <= 0 or lu.isEmpty():
        return
    huabi.save()
    huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
    mo = max(0.0, _ass_shuzi(gs.get("blur"), 0.0))
    if mo > 0.4:
        # \blur：libass 是真高斯模糊；这儿拿几层往外扩的半透明描边糊出柔边，
        # 肉眼看差不多
        for ceng in (3, 2, 1):
            bi = QtGui.QPainterPathStroker()
            bi.setWidth(mo * 2.0 * ceng / 3.0)
            ruan = QtGui.QColor(yan)
            ruan.setAlpha(max(0, int(round(yan.alpha() * 0.22))))
            huabi.fillPath(bi.createStroke(lu), ruan)
    huabi.fillPath(lu, yan)
    huabi.restore()


def _chun_huitu_lu(xing, fscx, fscy):
    """一行只有矢量绘图时：几段绘图拼成一条路径（行内 x 依次排开，已按 \\fscx / \\fscy 缩放）"""
    lu = QtGui.QPainterPath()
    x_dang = 0.0
    for yi in xing:
        for wen_d, gs_d in yi:
            p = max(1, min(20, int(_ass_shuzi(gs_d.get("p"), 1) or 1)))
            yi_lu = _huitu_lu(wen_d, float(1 << (p - 1)))
            if yi_lu.isEmpty():
                continue
            kuang = yi_lu.boundingRect()
            yi_lu.translate(x_dang - kuang.left(), -kuang.top())
            x_dang += kuang.width()
            lu.addPath(yi_lu)
    if lu.isEmpty():
        return lu
    zhuan = QtGui.QTransform()
    zhuan.scale(max(0.01, fscx), max(0.01, fscy))
    return zhuan.map(lu)


def _bai_dao_maodian(lu, ax, ay, an):
    """把画出来的框按 \\an 摆到锚点 (ax, ay) 上（7/8/9 顶、4/5/6 中、1/2/3 底）"""
    kuang = lu.boundingRect()
    lie = (an - 1) % 3          # 0 左 / 1 中 / 2 右
    pai = (an - 1) // 3         # 0 下 / 1 中 / 2 上
    if lie == 0:
        dx = ax - kuang.left()
    elif lie == 1:
        dx = ax - kuang.center().x()
    else:
        dx = ax - kuang.right()
    if pai == 0:
        dy = ay - kuang.bottom()
    elif pai == 1:
        dy = ay - kuang.center().y()
    else:
        dy = ay - kuang.top()
    lu.translate(dx, dy)
    return lu


_KUAN_JI = {}       # 同一段文字 + 同一份格式 -> 每个字的宽度（逐字量很贵，量一次存着）


def _ziti_kuan_biao(fangda, yi_hang):
    """一段文字 -> [(字, 格式, 宽度), ...]（宽度是当前坐标的像素，竖排按竖排算）"""
    jian = tuple(
        (
            str(wen), str(gs.get("font") or ""), str(gs.get("fs")),
            bool(gs.get("b")), bool(gs.get("i")), bool(gs.get("u")),
            bool(gs.get("s")), str(gs.get("fscx")), str(gs.get("fsp")),
            str(gs.get("fscy")), str(gs.get("p")), round(float(fangda), 4),
        )
        for wen, gs in yi_hang
    )
    piao = _KUAN_JI.get(jian)
    if piao is None:
        piao = []
        for wen, gs in yi_hang:
            if int(_ass_shuzi(gs.get("p"), 0) or 0) > 0:
                # 矢量绘图：整段当一个物件，宽度按画出来的框算（同行文字要靠它排）
                p = max(1, min(20, int(_ass_shuzi(gs.get("p"), 1) or 1)))
                kuang = _huitu_lu(wen, float(1 << (p - 1))).boundingRect()
                piao.append(max(0.0, kuang.width()))
                continue
            ziti = _hua_ziti(gs, fangda)
            fm = QtGui.QFontMetricsF(ziti)
            ming = str(gs.get("font") or "").strip()
            shu = _shi_shu(ming)
            bi = (_ziti_xiangsu(ziti) / float(_shu_duliang(ming)[0])) if shu else 1.0
            for ch in str(wen):
                if shu and ord(ch) >= _SHENG_SHU:
                    piao.append(float(_shu_adv(ming, ch)) * bi)
                else:
                    piao.append(float(fm.width(ch)))
        if len(_KUAN_JI) > 400:
            _KUAN_JI.clear()
        _KUAN_JI[jian] = piao
    jieguo = []
    k = 0
    for wen, gs in yi_hang:
        if int(_ass_shuzi(gs.get("p"), 0) or 0) > 0:
            jieguo.append((str(wen), gs, piao[k]))
            k += 1
            continue
        for ch in str(wen):
            w = piao[k] if k < len(piao) else 0.0
            jieguo.append((ch, gs, w))
            k += 1
    return jieguo


def _ziti_chidu(ming, cu=False):
    """(字体名, 走不走粗档) -> 字身倍率：ASS 里的 Fontsize 要乘这个才是真正的字身大小

    Aegisub（libass）把 Fontsize 当成"上伸 + 下伸"这么高，不是当成一个字身方框，
    所以真正画出来的字身 = Fontsize × 字身 ÷ (上伸 + 下伸)。这里在 1000 号字下量
    一次上伸下伸，把倍率除出来，跟 Aegisub 一模一样。
    粗档和细档的上伸下伸不一样，所以 cu 也得算进键里。
    """
    jian = (_qu_shu(ming), bool(cu))    # 竖排那一支（@xxx）跟 xxx 是同一份字体
    if jian in _ZITI_CHIDU:
        return _ZITI_CHIDU[jian]
    bili = 1.0
    try:
        ziti = QtGui.QFont()
        if jian[0]:
            ziti.setFamily(jian[0])
        ziti.setPixelSize(1000)
        ziti.setBold(bool(cu))
        fm = QtGui.QFontMetricsF(ziti)
        gao = fm.ascent() + fm.descent()
        if gao > 1.0:
            bili = 1000.0 / gao
    except Exception as cuowu:  # noqa
        logger.error(f"视频工作台：算字身倍率失败 {cuowu}")
    _ZITI_CHIDU[jian] = bili
    return bili


_ZITI_JI = {}       # 同一份格式 -> 建好的 QFont（播一帧要建几十个，建一次就够了）


def _hua_ziti(gs, bi):
    """格式字典 + 画面缩放比 -> 字体（字号 / 粗斜体 / 字距都按比例算好）"""
    jian = (
        str(gs.get("font") or ""), str(gs.get("fs")), str(gs.get("fscy")),
        str(gs.get("fsp")), bool(gs.get("b")), bool(gs.get("i")),
        bool(gs.get("u")), bool(gs.get("s")), round(float(bi), 4),
    )
    jiu = _ZITI_JI.get(jian)
    if jiu is not None:
        return jiu
    ziti = QtGui.QFont()
    ming = str(gs.get("font") or "").strip()
    if ming:
        # 直接用 ASS 里写的名字，让 Qt 去系统字体库里找（不写死任何路径）。
        # 竖排那一支（@xxx）Qt 没有，得去掉 @ 去要字体，躺倒由 _shu_lu 自己转。
        ziti.setFamily(_qu_shu(ming))
    # 走不走粗档：ASS 里写了 Bold，或者这个名字在系统里本身是粗体（新兰圆-B）
    cu = bool(gs.get("b")) or _ziti_ming_cu(ming)
    px = max(1.0, _ass_shuzi(gs.get("fs"), 1.0) * bi
             * (_ass_shuzi(gs.get("fscy"), 100) / 100.0)
             * _ziti_chidu(ming, cu))
    ziti.setPixelSize(max(1, int(round(px))))
    ziti.setBold(cu)
    ziti.setItalic(bool(gs.get("i")))
    ziti.setUnderline(bool(gs.get("u")))
    ziti.setStrikeOut(bool(gs.get("s")))
    if abs(_ass_shuzi(gs.get("fsp"), 0.0)) > 0.01:
        ziti.setLetterSpacing(
            QtGui.QFont.AbsoluteSpacing, _ass_shuzi(gs["fsp"], 0.0) * bi
        )
    if len(_ZITI_JI) > 256:
        _ZITI_JI.clear()        # 攒太多就清空重来（样式改来改去会攒）
    _ZITI_JI[jian] = ziti
    return ziti


_ZI_LU_JI = {}      # 一段字在原点画出来的路径（同样的字 / 字体 / 倍数只建一次）


def _lu_jian(ziti, wen, ming, fangda):
    """一段字「画出来长什么样」的指纹：字 + 字体 + 放大倍数

    只说字本身、不含位置 —— 字幕上下挪一下、时间轴拖来拖去，缓存照样命中。
    下标 8 是竖排标志，_ziyuan_lu 里要看它决定走哪条路。
    """
    return (
        str(wen), ziti.family(), ziti.pixelSize(), ziti.bold(), ziti.italic(),
        ziti.underline(), ziti.strikeOut(), round(ziti.letterSpacing(), 3),
        _shi_shu(str(ming or "").strip()), round(float(fangda), 4),
    )


def _ziyuan_lu(ziti, wen, ming, fangda):
    """一段字在原点画出来的路径

    画面上每帧都要把每段字重新 addText 一遍（一拍三十次），字没变就是白算。
    这儿按「字 + 字体 + 放大倍数」缓存路径，用的时候再 translate 到位置上。
    竖排（@字体那种）也走同一条路，只是 0,0 起排。
    """
    jian = _lu_jian(ziti, wen, ming, fangda)
    jiu = _ZI_LU_JI.get(jian)
    if jiu is not None:
        return jiu
    if jian[8]:
        # 竖排那一支：字一个躺倒横着排（照 libass 的算法）
        lu = _shu_lu(ziti, str(ming or "").strip(), str(wen), 0.0, 0.0)
    else:
        lu = QtGui.QPainterPath()
        lu.addText(0.0, 0.0, ziti, str(wen))
    if len(_ZI_LU_JI) > 600:
        _ZI_LU_JI.clear()
    _ZI_LU_JI[jian] = lu
    return lu


_WAI_LU_JI = {}     # 一段字的「只在外侧」描边路径（键同字形路径 + 描边宽度）


def _wai_lu(ziti, wen, ming, fangda, bord):
    """一段字在原点画的「外圈」描边路径（缓存）

    fill 的这块就是 libass 的 \\bord 该有的样子：字形往外扩 bord 像素，字肚子里
    一点都不占。路径布尔运算很贵，所以按「字 + 字体 + 放大倍数 + 描边宽度」存一份。
    """
    jian = _lu_jian(ziti, wen, ming, fangda) + (round(float(bord), 2),)
    jiu = _WAI_LU_JI.get(jian)
    if jiu is not None:
        return jiu
    cuo = QtGui.QPainterPathStroker()
    cuo.setWidth(float(bord) * 2.0 * float(fangda))
    cuo.setJoinStyle(Qt.RoundJoin)
    cuo.setCapStyle(Qt.RoundCap)
    lu = _ziyuan_lu(ziti, wen, ming, fangda)
    if len(str(wen)) > 6:
        # 一大串字整行做 subtracted，顶点数一多就是指数级往上翻。退一步只描边
        # 不掏空：字身半透明时内圈会白一点，但绝不会把界面挂死
        wai = cuo.createStroke(lu)
    else:
        wai = cuo.createStroke(lu).subtracted(lu)
    if len(_WAI_LU_JI) > 600:
        _WAI_LU_JI.clear()
    _WAI_LU_JI[jian] = wai
    return wai


# ---- 外发光（\1fg(宽, 模糊, 浓度)）---------------------------------------------
#
# 以前的画法：在 _hua_ass_tiao 里把这一段复制一份「\bord 宽 + \blur 大 + 填充
# 全透明」塞回绘制队列，让它跟普通 \blur 段一起走位图那条路。可是填充全透明
# 正好会掉进 _wai_lu 分支 —— 那是对**整行**字形路径做
#     QPainterPathStroker(宽度 = bord × 2 × 16).createStroke().subtracted(原路径)
# 字数一多，顶点数一涨，布尔运算是指数级往上翻的：一个字（标点）几毫秒，
# 一整行二十几个字能跑几十秒，主线程卡在那儿，外面看到的就是「画面卡死、
# Python 假死」。再加上数据里还另插了一条光晕 Dialogue，同一份发光被算两遍。
#
# 现在独立的画法：
#   1. 发光只要字**外面**那圈白。里面那半圈反正会被本体（后画）盖住，
#      所以完全不需要 subtracted()，直接 strokePath 描一圈就够 —— 最贵的那
#      一步整个去掉；
#   2. 照 Aegisub 的量级，一块字建一张独立小位图，按 1/k 降采样再糊
#      （k 跟着 sigma 走），计算量按 k² 往下掉；
#   3. 只糊 alpha 一个通道（发光是纯白，预乘 ARGB 里就是 (a,a,a,a)），
#      内存和运算再降 4 倍；
#   4. 缓存键只说「这段字长什么样 + 发光参数」，不含坐标 —— 拖动、跳帧、
#      播放每帧透明度变化全都命中，不会像以前那样一帧糊一次。

_FG_TU_JI = {}          # 键 -> (位图, 相对包围盒, 降采样倍数, 宽, 高)
_FG_TU_ZIJIE = [0]
FG_JIANGCAI_ZUIDA = 4   # 糊发光时位图最多缩到 1/4 再糊


def _fg_jiangcai(sigma):
    """模糊降采样倍数：sigma 越大，糊在小图上肉眼完全看不出来"""
    if sigma <= 1.2:
        return 1
    return max(1, min(FG_JIANGCAI_ZUIDA, int(round(sigma / 3.0))))


def _fang_kuang_kua(a, ban):
    """方框模糊一遍（OpenCV 的），float32 单通道 / 多通道都能吃

    以前 _fang_kuang 拿 numpy 的累加和沿 axis=0 走，一步跳一行、缓存全废：
    700k 像素一次 16 ms，六次就 100 ms —— 一条字幕一张图，整屏就是几百毫秒。
    同样是一遍方框模糊，OpenCV 的 7×7 只要 3.9 ms，快四倍还多。
    """
    k = 2 * int(ban) + 1
    return cv2.blur(
        np.ascontiguousarray(a), (k, k), borderType=cv2.BORDER_REPLICATE
    )


def _fg_hu_tu(tu, sigma):
    """把发光位图糊一遍：只动 alpha 通道

    预乘 ARGB 里「白色、不透明度 a」就是 (a,a,a,a)，所以三个颜色通道跟着
    alpha 一起写回去就行，不用各自糊一遍 —— 计算量直接剩 1/4。
    """
    W, H = tu.width(), tu.height()
    if W < 2 or H < 2 or sigma <= 0.15:
        return
    ban = max(1, int(round(sigma * 0.85)))
    ptr = tu.bits()
    ptr.setsize(tu.bytesPerLine() * H)
    quan = np.frombuffer(ptr, dtype=np.uint8).reshape(
        H, tu.bytesPerLine() // 4, 4
    )[:, :W, :]
    a = np.ascontiguousarray(quan[:, :, 3]).astype(np.float32)
    for _ in range(3):
        a = _fang_kuang_kua(a, ban)
    a = np.clip(a, 0.0, 255.0).astype(np.uint8)
    quan[:, :, :] = np.dstack([a, a, a, a])


def _fg_tu(lu, kuan, mo):
    """拿一段字的路径做一张发光位图，原点记成「相对路径包围盒左上角」

    存相对位置是为了让缓存跟坐标无关：同一段字挪到画面别处，位图照样能用。
    """
    kb = lu.boundingRect()
    sigma = max(0.3, float(mo) * 0.7)
    bian = max(0.0, float(kuan)) + sigma * 3.0 + 2.0
    kuan_w = max(1.0, kb.width() + bian * 2.0)
    kuan_h = max(1.0, kb.height() + bian * 2.0)
    k = _fg_jiangcai(sigma)
    W = max(1, int(kuan_w / k) + 1)
    H = max(1, int(kuan_h / k) + 1)
    tu = QtGui.QImage(W, H, QtGui.QImage.Format_ARGB32_Premultiplied)
    tu.fill(Qt.transparent)
    tb = QtGui.QPainter(tu)
    tb.setRenderHint(QtGui.QPainter.Antialiasing, True)
    tb.scale(1.0 / k, 1.0 / k)
    tb.translate(-(kb.left() - bian), -(kb.top() - bian))
    bi_bi = QtGui.QPen(QtGui.QColor("#FFFFFF"))
    bi_bi.setWidthF(max(0.01, float(kuan)) * 2.0)
    bi_bi.setJoinStyle(Qt.RoundJoin)
    bi_bi.setCapStyle(Qt.RoundCap)
    tb.strokePath(lu, bi_bi)
    tb.end()
    _fg_hu_tu(tu, sigma / k)
    return tu, (-bian, -bian, kuan_w, kuan_h), k, W, H


def _hua_faguang(huabi, lu, lu_jian, kuan, mo, nong, bei=1.0):
    """铺一层外发光：有缓存就贴，没有才现做一张

    nong（浓度）跟原来的算法一致：ASS 的 alpha 是「透明多少」，所以不透明度
    = (255 - 浓度) / 255。bei 是这一刻 \\fad 压下来的倍数。
    """
    tou = (255 - max(0, min(255, int(nong)))) / 255.0
    tou *= max(0.0, min(1.0, float(bei)))
    if tou <= 0.004:
        return
    jian = (lu_jian, round(float(kuan), 2), round(float(mo), 2))
    dong = _FG_TU_JI.get(jian)
    if dong is None:
        dong = _fg_tu(lu, kuan, mo)
        if len(_FG_TU_JI) > 400 or _FG_TU_ZIJIE[0] > 96 * 1024 * 1024:
            _FG_TU_JI.clear()
            _FG_TU_ZIJIE[0] = 0
        _FG_TU_JI[jian] = dong
        try:
            _FG_TU_ZIJIE[0] += dong[0].sizeInBytes()
        except AttributeError:
            _FG_TU_ZIJIE[0] += dong[0].width() * dong[0].height() * 4
    tu, xiang, _k, W, H = dong
    kb = lu.boundingRect()
    mubiao = QtCore.QRectF(
        kb.left() + xiang[0], kb.top() + xiang[1], xiang[2], xiang[3]
    )
    baoqian = huabi.opacity()
    huabi.setOpacity(baoqian * tou)
    huabi.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    huabi.drawImage(mubiao, tu, QtCore.QRectF(0.0, 0.0, float(W), float(H)))
    huabi.setOpacity(baoqian)


def _zhe_hang(fm, wen, kuan):
    """一行太长就按宽度折成几行（ASS 默认也会折）"""
    if kuan <= 0 or fm.width(wen) <= kuan:
        return [wen]
    jieguo = []
    dangqian = ""
    for ch in wen:
        if dangqian and fm.width(dangqian + ch) > kuan:
            jieguo.append(dangqian)
            dangqian = ch
        else:
            dangqian += ch
    if dangqian:
        jieguo.append(dangqian)
    return jieguo or [wen]


def _zhe_duan(fangda, yi_hang, kuan):
    """分段折行：[(文字, 格式), ...] -> [[(文字, 格式), ...], ...]

    一行里的字可能一段一个格式（{\\1c&H..&}某几个字{\\r}后面的字），所以宽度
    得一段一段量、折行只能折在字与字之间；折完把挨着同格式的字并回一段。
    """
    zifu = _ziti_kuan_biao(fangda, yi_hang)
    xing = [[]]
    kuan_hang = 0.0
    for ch, gs, w in zifu:
        if xing[-1] and kuan_hang + w > kuan:
            xing.append([])
            kuan_hang = 0.0
        xing[-1].append((ch, gs))
        kuan_hang += w
    jieguo = []
    for hang_zf in xing:
        duan = []
        for ch, gs in hang_zf:
            if duan and duan[-1][1] == gs:
                duan[-1][0] += ch
            else:
                duan.append([ch, gs])
        if duan:
            jieguo.append([(a, b) for a, b in duan])
    return jieguo or [[]]


def _gs_yanse(gs, jian, a_jian, bei=1.0):
    y = QtGui.QColor(str(gs.get(jian) or "#FFFFFF"))
    tou = _ass_shuzi(gs.get(a_jian), 255) * max(0.0, min(1.0, bei))
    y.setAlpha(max(0, min(255, int(round(tou)))))
    return y


def _vc_bijiao(gs, kuang, bei=1.0):
    """\\1vc 的四角色 -> 一支渐变画笔；没写或框不成立就给 None

    上下渐变：左上=右上、左下=右下（颜色沿竖着走）
    左右渐变：左上=左下、右上=右下（颜色沿横着走）
    四个角都不一样：按左上 -> 右下做一条对角渐变（中间取两色平均，近似）
    kuang 是整条文字的包围盒 —— 渐变按整块算，不是每个字各渐变一遍，
    跟 VSFilterMod 一个意思。
    """
    se = gs.get("vc1")
    if not se or len(se) != 4 or kuang is None or kuang.isEmpty():
        return None
    tou = _ass_shuzi(gs.get("a1"), 255) * max(0.0, min(1.0, bei))
    tou = max(0, min(255, int(round(tou))))
    zuo_shang = QtGui.QColor(str(se[0]))
    you_shang = QtGui.QColor(str(se[1]))
    zuo_xia = QtGui.QColor(str(se[2]))
    you_xia = QtGui.QColor(str(se[3]))
    for y in (zuo_shang, you_shang, zuo_xia, you_xia):
        y.setAlpha(tou)

    def _san(c):
        return (c.red(), c.green(), c.blue())

    x1 = float(kuang.left())
    y1 = float(kuang.top())
    x2 = float(kuang.right() + 1)
    y2 = float(kuang.bottom() + 1)
    if _san(zuo_shang) == _san(you_shang) and _san(zuo_xia) == _san(you_xia):
        jian = QtGui.QLinearGradient(x1, y1, x1, y2)
        jian.setColorAt(0.0, zuo_shang)
        jian.setColorAt(1.0, zuo_xia)
    elif _san(zuo_shang) == _san(zuo_xia) and _san(you_shang) == _san(you_xia):
        jian = QtGui.QLinearGradient(x1, y1, x2, y1)
        jian.setColorAt(0.0, zuo_shang)
        jian.setColorAt(1.0, you_shang)
    elif _san(you_shang) == _san(zuo_xia):
        # 右上 = 左下（另外两角是头尾）：走 左上 -> 右下 这条对角线
        jian = QtGui.QLinearGradient(x1, y1, x2, y2)
        jian.setColorAt(0.0, zuo_shang)
        jian.setColorAt(1.0, you_xia)
    elif _san(zuo_shang) == _san(you_xia):
        # 左上 = 右下：走 右上 -> 左下 那条对角线
        jian = QtGui.QLinearGradient(x2, y1, x1, y2)
        jian.setColorAt(0.0, you_shang)
        jian.setColorAt(1.0, zuo_xia)
    else:
        jian = QtGui.QLinearGradient(x1, y1, x2, y2)
        zhong = QtGui.QColor(
            (zuo_shang.red() + you_xia.red()) // 2,
            (zuo_shang.green() + you_xia.green()) // 2,
            (zuo_shang.blue() + you_xia.blue()) // 2,
            tou,
        )
        jian.setColorAt(0.0, zuo_shang)
        jian.setColorAt(0.5, zhong)
        jian.setColorAt(1.0, you_xia)
    return QtGui.QBrush(jian)


def _hua_yi_hang_nei(huabi, lu, gs, bi, fscx, zhong_x, bei=1.0, ceng="quan",
                     vc_kuang=None):
    """画一段：先阴影、再描边、最后填字（跟 ASS 的层次一样）

    ceng="quan" 全画；"kuang" 只画阴影+描边；"zi" 只画填充 —— xy-VSFilter 把
    整行的描边光栅化成一整层、填充另成一整层（RTS.cpp 的两个 overlay），填充
    永远压在**所有**描边上面。这里也得拆成两遍画，不然竖排里 \fn 换字体的那
    段（比如省略号）的白描边会把上一段字的黑色底部糊掉（用户看到的"省略号
    把奈盖住"就是这个）。
    bei 是这一刻的不透明度倍数（\\fad 渐入渐出用），1 = 原样。
    """
    huabi.save()
    if abs(fscx - 1.0) > 0.001:
        # \fscx：横着拉伸，锚点（中点）不动
        huabi.translate(zhong_x, 0.0)
        huabi.scale(fscx, 1.0)
        huabi.translate(-zhong_x, 0.0)
    if ceng in ("quan", "kuang"):
        shad = max(0.0, _ass_shuzi(gs.get("shad"), 0.0)) * bi
        if shad > 0.05:
            yin = QtGui.QPainterPath(lu)
            yin.translate(shad, shad)
            huabi.fillPath(yin, _gs_yanse(gs, "c4", "a4", bei))
        bord = max(0.0, _ass_shuzi(gs.get("bord"), 0.0)) * bi
        if bord > 0.05:
            se_bian = _gs_yanse(gs, "c3", "a3", bei)
            if se_bian.alpha() > 0:
                jie = gs.get("_lu_bian")
                if jie is not None and abs(float(jie[0]) - bord) < 0.01:
                    # 字身是透明的（要镂空）：描边只画字形外面那一圈，一点不进
                    # 字肚子里。路径在 _hua_ass_tiao 那边按字缓存好了。
                    huabi.fillPath(jie[1], se_bian)
                else:
                    # 字身不透明：描边那半圈压在字里会被字身盖住，直接描最快
                    bi_bi = QtGui.QPen(se_bian)
                    bi_bi.setWidthF(bord * 2.0)
                    bi_bi.setJoinStyle(Qt.RoundJoin)
                    bi_bi.setCapStyle(Qt.RoundCap)
                    huabi.strokePath(lu, bi_bi)
    if ceng in ("quan", "zi"):
        bian = _vc_bijiao(gs, vc_kuang, bei) if vc_kuang is not None else None
        if bian is not None:
            huabi.fillPath(lu, bian)      # 写了 \1vc：整块四角渐变
        else:
            huabi.fillPath(lu, _gs_yanse(gs, "c1", "a1", bei))
    huabi.restore()


def _fang_kuang(tu, ban, shu):
    """方框模糊一遍（沿一轴）。cuSum 前后各减一次，跟像素数无关，快。

    tu 是 (高, 宽, 4) 的 float32，shu=1 表示横着糊。
    """
    if ban < 1:
        return tu
    if shu:
        tu = np.swapaxes(tu, 0, 1)
    k = 2 * ban + 1
    pad = np.concatenate(
        [np.repeat(tu[:1], ban, 0), tu, np.repeat(tu[-1:], ban, 0)], 0
    )
    ji = np.cumsum(pad, axis=0, dtype=np.float32)
    ji = np.concatenate([np.zeros((1,) + tu.shape[1:], np.float32), ji], 0)
    chu = (ji[k:] - ji[:-k]) / k
    if shu:
        chu = np.swapaxes(chu, 0, 1)
    return chu


def _mo_tu(tu, sigma):
    """把整张位图糊一遍：三次方框模糊 ≈ 高斯（跟 VSFilter 的 Rasterizer::Blur
    一个路子，它也是拿高斯核糊一张覆盖度位图）。

    图上存的是预乘 ARGB，直接糊没问题；糊完把颜色夹回不超过不透明度，免得预乘
    的关系被糊坏、贴上去发白。
    """
    W, H = tu.width(), tu.height()
    if W < 2 or H < 2 or sigma <= 0.1:
        return
    ban = max(1, int(round(sigma * 0.85)))
    ptr = tu.bits()
    ptr.setsize(tu.bytesPerLine() * H)
    quan = np.frombuffer(ptr, dtype=np.uint8)
    # 这块就是图自己的内存，最后要往它上面写回去（不能只改副本）
    shi = quan.reshape(H, tu.bytesPerLine() // 4, 4)[:, :W, :]
    b = np.ascontiguousarray(shi).astype(np.float32)
    for _ in range(3):
        b = _fang_kuang_kua(b, ban)
    # BGRA：前三个是颜色，第四个是不透明度；预乘的规矩是颜色不能超过不透明度
    b[:, :, :3] = np.minimum(b[:, :, :3], b[:, :, 3:4])
    shi[:, :, :] = np.clip(b, 0.0, 255.0).astype(np.uint8)


# 发光条模糊位图缓存。同一条发光播放中每帧都要重画（写了 \fad 渐变的母字幕
# 每帧透明度都变，整层每帧重画），而建 QImage + 三次方框模糊一次就要几十
# 毫秒：几百条发光轮着糊，界面追不上帧率，表现就是"播放卡死、Python 无响应"。
# 键 = 这一组的内容 + 糊多少 + 位图多大。位图里存的是**全不透明版**，渐变
# 透明度在贴回画面时才乘（存进去了每帧 bei 都变，缓存永远命不中）。
# 位图都不小（几百 KB 一张），按张数 + 总字节双上限，超了整体清一回。
_MO_TU_HUANCUN = {}
_MO_TU_ZIJIE = [0]


def _duan_jian(wen, gs, x_dang, di, zhong_x, ju, lu_huamian):
    """一段文字内容的稳定指纹（模糊位图缓存靠它认"这段跟上帧一模一样"）

    路径对象每帧都是新 translate 出来的，不能拿它当键；格式 dict 里可能挂着
    路径（_lu_bian 外框），也得摘掉。文字 + 位置 + 格式就够了：同一段字、同
    一个地方、同一份格式，画出来一个像素都不差。\t 动画按时刻算出来的格式
    每帧都变，指纹跟着变，缓存自然命不中（内容确实在变）。
    """
    return (
        str(wen),
        round(float(x_dang), 3),
        round(float(di), 3),
        round(float(zhong_x), 3),
        repr({k: v for k, v in (gs or {}).items() if k != "_lu_bian"}),
        ju is lu_huamian,
    )


def _yi_hang_kuang(lu, gs, bi, fscx, zhong_x, mo=0.0):
    """这一段会占多大地方：字 + 描边 + 阴影，写 \\blur 时再加糊出去的那圈"""
    kb = lu.boundingRect()
    bord = max(0.0, _ass_shuzi(gs.get("bord"), 0.0)) * bi
    if bord > 0.05:
        kb = kb.adjusted(-bord, -bord, bord, bord)
    shad = max(0.0, _ass_shuzi(gs.get("shad"), 0.0)) * bi
    if shad > 0.05:
        kb = kb.united(kb.translated(shad, shad))
    if abs(fscx - 1.0) > 0.001:
        kb = QtCore.QRectF(
            zhong_x + (kb.left() - zhong_x) * fscx, kb.top(),
            kb.width() * fscx, kb.height(),
        )
    if mo > 0.05:
        bian = max(0.3, mo * 0.7) * 3.0 + 2.0
        kb = kb.adjusted(-bian, -bian, bian, bian)
    return kb


def _fad_bei(tiao):
    """\\fad(入ms, 出ms) -> 播到这一刻该压多少不透明度（0~1；没写就给 1）"""
    fad = (tiao.get("gs") or {}).get("fad")
    if not fad:
        return 1.0
    qi = int(tiao.get("qi") or 0)
    zhi = int(tiao.get("zhi") or 0)
    ms = int(tiao.get("ms") or 0)
    jin, chu = int(fad[0]), int(fad[1])
    bei = 1.0
    if jin > 0 and ms < qi + jin:
        bei = min(bei, (ms - qi) / float(jin))
    if chu > 0 and ms > zhi - chu:
        bei = min(bei, (zhi - ms) / float(chu))
    return max(0.0, min(1.0, bei))


def _dong_qian(tiao):
    """这一刻 \\t 动画的进度（进画面指纹用）

    动画一动指纹就得跟着变，画面才会重画；没写 \\t 的行这条是空的，正常播放时
    每一帧指纹照样一样、图直接复用。
    """
    bu = []
    hao = None
    for xing in tiao.get("hang") or []:
        for wen_d, gs_d in xing:
            if not (gs_d or {}).get("dong"):
                continue
            if hao is None:
                hao = max(
                    0, int(tiao.get("ms") or 0) - int(tiao.get("qi") or 0)
                )
            g2 = _dong_jia(gs_d, hao)
            bu.append((wen_d, g2.get("a1"), g2.get("a3"), g2.get("a4")))
    return tuple(bu)


def _zimu_maodian_zhi(gs, jizhun):
    """一条字幕的锚点（脚本坐标，jizhun = PlayRes）：\\pos 说了算，没写就按
    \\an + 边距算（居中是在左右边距之间居中，libass / VSFilter 就这样）。

    锚点光看格式就定，跟字体排版没关系 —— 画面真画那一笔（_hua_ass_tiao 记
    锚点）、拖放方块的底账（HuamianQu.shezhi_zimu）都用这一份，不会两套算法
    对不上。
    """
    kuan_jz = float(max(1, int(jizhun[0])))
    gao_jz = float(max(1, int(jizhun[1])))
    an = int(_ass_shuzi(gs.get("an"), 2))
    an = an if 1 <= an <= 9 else 2
    lie = (an - 1) % 3               # 0 左 / 1 中 / 2 右
    pai = (an - 1) // 3              # 0 下 / 1 中 / 2 上
    pos = gs.get("pos")
    if pos:
        return (float(pos[0]), float(pos[1]))
    ml = max(0.0, _ass_shuzi(gs.get("ml"), 0.0))
    mr = max(0.0, _ass_shuzi(gs.get("mr"), 0.0))
    mv = max(0.0, _ass_shuzi(gs.get("mv"), 0.0))
    if lie == 0:
        ax = ml
    elif lie == 1:
        ax = (kuan_jz + ml - mr) / 2.0
    else:
        ax = kuan_jz - mr
    if pai == 0:
        ay = gao_jz - mv
    elif pai == 1:
        ay = gao_jz / 2.0
    else:
        ay = mv
    return (ax, ay)


def _hua_ass_tiao(huabi, qu, tiao, jizhun):
    """把一条字幕画进画面矩形 qu 里

    全程按 ASS 自己的坐标系（jizhun = PlayResX/PlayResY）算：字号就是样式/标签里
    写的那个数（一个字多少像素就是多少），位置就是 \\pos / 边距里写的那个数，行高
    按字体的上伸下伸算，最后整块等比缩到画面上，出了画面的切掉 —— 跟 Aegisub 一致。
    """
    if qu.width() <= 8 or qu.height() <= 8:
        return
    gs = tiao.get("gs") or dict(_ASS_MOREN_YANGSHI)
    # 空行（[]）也要留着：它占一行高，连着几个 \N 才是连着几行空
    hang = list(tiao.get("hang") or [])
    if not any(hang):
        return
    bei = _fad_bei(tiao)
    if bei <= 0.004:
        return          # 渐入渐出到全透明了，这一帧干脆不画
    # 这一行播到第几毫秒（\\t 的时间是相对这一行开头算的，不是画面绝对时刻）
    hao = max(0, int(tiao.get("ms") or 0) - int(tiao.get("qi") or 0))
    kuan_jz = float(max(1, int(jizhun[0])))      # 基准宽（PlayResX）
    gao_jz = float(max(1, int(jizhun[1])))       # 基准高（PlayResY）
    bi_x = qu.width() / kuan_jz                  # 基准 -> 画面，横竖各一个比例
    bi_y = qu.height() / gao_jz
    # 字号：按 ASS 里写的大小算（40 就是 40 个基准像素的"上伸+下伸"高，
    # 真正的字身再乘字体的倍率），跟 Aegisub 一致。
    # Qt 的字号只能填整数，直接按 32 号画会比 Aegisub 宽出 1% 还多（长行还可能
    # 凭空多折一行），所以先把字放大 FANGDA 倍画、再整条缩回来，宽度就准了。
    fangda = float(HUA_ZIMU_FANGDA)
    ziti = _hua_ziti(gs, fangda)
    fm = QtGui.QFontMetricsF(ziti)
    fscx = max(0.01, _ass_shuzi(gs.get("fscx"), 100) / 100.0)
    ml = max(0.0, _ass_shuzi(gs.get("ml"), 0.0))
    mr = max(0.0, _ass_shuzi(gs.get("mr"), 0.0))
    mv = max(0.0, _ass_shuzi(gs.get("mv"), 0.0))
    # 折行宽度：写了 \pos 的行按"整个画面宽"折——Aegisub（libass）就是这样，
    # 长出来的部分直接溢到画面外，不会缩回边距里折成两行；没写 \pos 的才扣
    # 掉左右边距再折。
    if gs.get("pos"):
        kuan = max(10.0, kuan_jz / fscx)
    else:
        kuan = max(10.0, (kuan_jz - ml - mr) / fscx)
    xing = []
    for x in hang:
        xing.extend(_zhe_duan(fangda, x, kuan * fangda))
    # 行高 = 上伸 + 下伸（不算 Qt 的 leading），跟 ASS 的行距一致。
    # 而且按**每一行自己最大的字号**算 —— xy-VSFilter 就是这么干的：样式 fs40、
    # 行里写 {\fs25} 时，它两行的行距正好 25 不是 40（拿 VSFilter.dll 实测）。
    # 竖排里这个行高就是列距，按样式字号算的话每列就多让开一截、整块铺太开。
    hang_lh = []
    hang_shang = []
    for duan in xing:
        gs_h = None
        da = -1.0
        for _wen_d, gs_d in duan:
            if int(_ass_shuzi(gs_d.get("p"), 0) or 0) > 0:
                continue          # 矢量绘图段不占字号
            fs_d = _ass_shuzi(gs_d.get("fs"), 0.0)
            if fs_d > da:
                da = fs_d
                gs_h = gs_d
        if gs_h is None:
            hang_lh.append(max(1.0, (fm.ascent() + fm.descent()) / fangda))
            hang_shang.append(fm.ascent() / fangda)
            continue
        fm_h = QtGui.QFontMetricsF(_hua_ziti(gs_h, fangda))
        hang_lh.append(max(1.0, (fm_h.ascent() + fm_h.descent()) / fangda))
        hang_shang.append(fm_h.ascent() / fangda)
    zong_gao = sum(hang_lh)
    an = int(_ass_shuzi(gs.get("an"), 2))
    an = an if 1 <= an <= 9 else 2
    lie = (an - 1) % 3               # 0 左 / 1 中 / 2 右
    pai = (an - 1) // 3              # 0 下 / 1 中 / 2 上
    ax, ay = _zimu_maodian_zhi(gs, jizhun)
    # 这一笔算出来的锚点记回这条上：拖放模式的方块要跟画面显示得一模一样，
    # 就不能在外面另算一遍（两份实现，早晚对不上）
    tiao["_ax"] = ax
    tiao["_ay"] = ay
    if pai == 0:
        ding = ay - zong_gao
    elif pai == 1:
        ding = ay - zong_gao / 2.0
    else:
        ding = ay
    # 每行的基线：从块顶往下按**各行自己**的行高累出来（不是统一行距）
    di_men = []
    _y = ding
    for _i in range(len(xing)):
        di_men.append(_y + hang_shang[_i])
        _y += hang_lh[_i]
    huabi.save()
    huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
    # 基准坐标 -> 画面：挪到画面左上角、按两个方向的比例缩过去；画面外的切掉
    huabi.translate(qu.left(), qu.top())
    huabi.scale(bi_x, bi_y)
    # 画面这一层裁剪（整块脚本坐标系）。每段再按自己的 \clip 在这上面切一刀。
    # 双色字幕就是这么来的：两条文字完全一样、位置也一样，其中一条写
    # {\c&H..&\clip(左,上,右,下)}，只有框里那部分字换成另一个颜色。
    lu_huamian = QtGui.QPainterPath()
    lu_huamian.addRect(QtCore.QRectF(0.0, 0.0, kuan_jz, gao_jz))
    huabi.setClipPath(lu_huamian)
    # \frz（样式表里的 Angle 就是它）：libass 转的是**整块**文字、绕 \pos 那个
    # 锚点转，不是一行一行各转各的。方向也得照 Aegisub：Angle 写负数是顺时针
    # （AEG 里 -90° 的竖排样式，整块往锚点左下方铺）。这一下决定列的顺序和字
    # 头朝哪边，方向写反整块就倒 180°。
    frz = _ass_shuzi(gs.get("frz"), 0.0)
    if abs(frz) > 0.01:
        huabi.translate(ax, ay)
        huabi.rotate(-frz)
        huabi.translate(-ax, -ay)
    # 整行只有矢量绘图（{\p1}m 0 0 l 100 0 …{\p0} 画分割线那种）：照 libass
    # 走另一条 —— 不看字体、不排行高，把画出来的框按 \an 直接贴到锚点上
    chun_huitu = any(yi for yi in xing) and all(
        int(_ass_shuzi((gd or {}).get("p"), 0) or 0) > 0
        for yi in xing for _w, gd in yi
    )
    if chun_huitu:
        lu_h = _chun_huitu_lu(
            xing, fscx, max(0.01, _ass_shuzi(gs.get("fscy"), 100) / 100.0)
        )
        lu_h = _bai_dao_maodian(lu_h, ax, ay, an)
        _tian_huitu(huabi, lu_h, gs, bei)
        # 遮盖矢量图：把这一笔画出来的框（脚本坐标）记回这条上 —— 画面上的
        # 拖角方块照它摆，拖完也算回 \fscx/\fscy/\pos，跟显示必然一致（一个算法）。
        # 记的是**整块转过之后**的框：竖排样式 Angle=-90，方块自己也转了 90°，
        # 画面上看到的长方形跟 \fscx/\fscy 是拧着的，手柄得照看到的来。
        # 跟 _ax/_ay 一样，画完就被 _zimu_ceng 摘走存进控件，别进指纹。
        kuang_h = lu_h.boundingRect()
        tiao["_kuang"] = _shiliang_kuang_zhuan(
            (kuang_h.left(), kuang_h.top(), kuang_h.right(), kuang_h.bottom()),
            ax, ay, frz,
        )
        tiao["_kuang_an"] = int(an)
        tiao["_kuang_p"] = max(1, int(_ass_shuzi(gs.get("p"), 1) or 1))
        tiao["_kuang_frz"] = float(frz)
        huabi.restore()
        return
    if int(_ass_shuzi(gs.get("bs"), 1)) == 3:
        # 实底框：左右边距之间铺一条（ASS 的"不透明框"）
        kuang = QtCore.QRectF(
            ml, ding, max(1.0, kuan_jz - ml - mr), zong_gao,
        )
        huabi.fillRect(kuang, _gs_yanse(gs, "c3", "a3"))
    # 先把所有段的排版算出来，不急着画 —— xy-VSFilter 是把整行的"阴影+描边"
    # 光栅化成一整层、所有段的"填充"另成一整层（RTS.cpp 的两个 overlay），
    # 填充永远压在**所有**描边上面。也照这样分遍画：一段一段各画各的话，
    # 后一段的白描边会把前一段字的黑色底部糊掉（竖排里 \fn 换字体的省略号
    # 把"奈"盖住就是这个病）。
    hui_duan = []      # 矢量绘图段：(路径, 格式, 裁剪)
    wen_duan = []      # 文字段：(路径, 格式, 裁剪, fscx 锚点, 内容键)
    guang_duan = []    # 外发光段：(路径, 字形指纹, (宽, 模糊, 浓度), 裁剪)
    for i, duan in enumerate(xing):
        # 行宽 = 各段宽度之和；对齐照这一行的总宽算
        kuan_duan = []
        kuan_x = 0.0
        for wen_d, gs_d in duan:
            if int(_ass_shuzi(gs_d.get("p"), 0) or 0) > 0:
                # 矢量绘图：量出来的就是脚本坐标，不用再除 FANGDA
                kuan_duan.append(
                    sum(
                        w for _c, _g, w in _ziti_kuan_biao(fangda, [(wen_d, gs_d)])
                    ) * fscx
                )
            else:
                kuan_duan.append(
                    sum(
                        w for _c, _g, w in _ziti_kuan_biao(fangda, [(wen_d, gs_d)])
                    ) / fangda * fscx
                )
            kuan_x += kuan_duan[-1]
        if lie == 0:
            x0 = ax
        elif lie == 1:
            x0 = ax - kuan_x / 2.0
        else:
            x0 = ax - kuan_x
        di = di_men[i]
        x_dang = x0
        zhong_x = x0 + kuan_x / 2.0
        ju_dang = lu_huamian           # 这一段眼下待的裁剪（没写 \clip 就是整块画面）
        for (wen_d, gs_d), kuan_d in zip(duan, kuan_duan):
            # 这一段自己那份 \clip（框里留下）/ \iclip（框外留下，框里挖空）
            ju_jian = gs_d.get("clip")
            ju_kong = gs_d.get("iclip")
            if ju_jian or ju_kong:
                ju = ju_jian or ju_kong
                lu_ju = QtGui.QPainterPath()
                lu_ju.addRect(
                    QtCore.QRectF(
                        float(ju[0]), float(ju[1]),
                        float(ju[2]) - float(ju[0]),
                        float(ju[3]) - float(ju[1]),
                    ).normalized()
                )
                ju_dang = (
                    lu_huamian.intersected(lu_ju) if ju_jian
                    else lu_huamian.subtracted(lu_ju)
                )
            # \t 这类动画按这一刻的画面时刻算（打字机逐字冒出来就是它）
            gs_hua = _dong_jia(gs_d, hao)
            if not (
                _gs_yanse(gs_hua, "c1", "a1", bei).alpha()
                or _gs_yanse(gs_hua, "c3", "a3", bei).alpha()
                or _gs_yanse(gs_hua, "c4", "a4", bei).alpha()
            ):
                # 全是透明的（打字机还没轮到冒出来的那些字）这一帧不画
                x_dang += kuan_d
                continue
            p_zhi = int(_ass_shuzi(gs_hua.get("p"), 0) or 0)
            if p_zhi > 0:
                # 一行里既有文字又有绘图的写法：绘图接着前面那段排，y = 0 落
                # 在基线上（跟 libass 一样，绘图是当字形摆的）
                lu_h = _huitu_lu(
                    wen_d, float(1 << (max(1, min(20, p_zhi)) - 1))
                )
                lu_h.translate(x_dang, di)
                hui_duan.append((lu_h, gs_hua, ju_dang))
                x_dang += kuan_d
                continue
            ziti_d = _hua_ziti(gs_d, fangda)
            ming_d = str(gs_d.get("font") or "").strip()
            # 字在原点画好一份路径存着，用的时候平移过去（每帧重新 addText 太贵）
            lu_da = _ziyuan_lu(ziti_d, wen_d, ming_d, fangda).translated(
                x_dang * fangda, di * fangda
            )
            lu = QtGui.QTransform().scale(1.0 / fangda, 1.0 / fangda).map(lu_da)
            # 字身不是全不透明（\1a 拉到半透、或全透要镂空）的段，描边都只能画
            # 在字形外面那圈 —— 不然内侧那半圈白边会垫在半透明的字身底下，越
            # 拖越白，到底才突然变镂空，中间没有过渡。字身全不透明的段直接描，
            # 那半圈会被字身盖住，快。路径按字缓存，不是每帧现算。
            bd = max(0.0, _ass_shuzi(gs_hua.get("bord"), 0.0))
            # 填充全透明的那一段（外发光条 \1a&HFF& 就是）内圈根本看不见，描边
            # 直接描进字肚子里也无所谓 —— 本体后画一定盖住。这种段就别去碰
            # _wai_lu 的布尔运算了，那才是整条字幕卡死的根源
            a1_dang = int(_ass_shuzi(gs_hua.get("a1"), 255))
            if bd > 0.05 and 0 < a1_dang < 255:
                wai = _wai_lu(ziti_d, wen_d, ming_d, fangda, bd).translated(
                    x_dang * fangda, di * fangda
                )
                gs_hua = dict(gs_hua)
                gs_hua["_lu_bian"] = (
                    bd,
                    QtGui.QTransform().scale(
                        1.0 / fangda, 1.0 / fangda
                    ).map(wai),
                )
            fg = gs_hua.get("fg")
            if fg:
                # 外发光单独走一条快路（_hua_faguang），不再往 wen_duan 里塞副本。
                # 以前那份副本填充全透明，会掉进上面 _wai_lu 那个分支 —— 对整行
                # 字形做 stroker + subtracted 的布尔运算，字数越多越爆炸，一整条
                # 字幕就是"画面卡死、Python 假死"的元凶。
                guang_duan.append(
                    (
                        lu,
                        _lu_jian(ziti_d, wen_d, ming_d, fangda),
                        fg,
                        ju_dang,
                    )
                )
            wen_duan.append(
                (lu, gs_hua, ju_dang, zhong_x, _duan_jian(wen_d, gs_hua, x_dang, di, zhong_x, ju_dang, lu_huamian))
            )
            x_dang += kuan_d

    # 整条文字的包围盒：\1vc 四角渐变按它算（整块一块渐变，不是每个字各来一遍）
    vc_kuang = None
    if any((g.get("vc1") for _l, g, _j, _z, _dj in wen_duan)):
        for lu_k, _g, _j, _z, _dj in wen_duan:
            k_k = lu_k.boundingRect()
            vc_kuang = k_k if vc_kuang is None else vc_kuang.united(k_k)

    # 第零遍：外发光铺最底下。一段一张小位图（位置无关、只糊 alpha），
    # 跟字数无关，所以一条字幕多长都是同一份开销
    for lu_g, jian_g, fg, ju_lu in guang_duan:
        if ju_lu is lu_huamian:
            huabi.setClipPath(lu_huamian)
        else:
            huabi.setClipPath(ju_lu)
        _hua_faguang(huabi, lu_g, jian_g, fg[0], fg[1], fg[2], bei)
    # 第一遍：写了 \blur 的段，按糊的量分组，每组的"阴影+描边"合进一张位图
    # 糊一次再贴回（VSFilter 的 PaintFromBluredOverlay 就是整层糊一次；
    # 一段一段各糊各的话，光晕会互相叠、整块比它黑一大截）
    mo_qun = {}
    for lu, gs_hua, ju_lu, zhong_x, duan_jian in wen_duan:
        mo = max(0.0, _ass_shuzi(gs_hua.get("blur"), 0.0))
        if mo > 0.05:
            mo_qun.setdefault(round(mo, 2), []).append(
                (lu, gs_hua, ju_lu, zhong_x, duan_jian)
            )
    for mo, zu in mo_qun.items():
        sigma = max(0.3, mo * 0.7)
        kb = None
        for lu, gs_hua, ju_lu, zhong_x, _dj in zu:
            k = _yi_hang_kuang(lu, gs_hua, 1.0, fscx, zhong_x, mo)
            kb = k if kb is None else kb.united(k)
        bian = sigma * 3.0 + 2.0
        kb = kb.adjusted(-bian, -bian, bian, bian)
        # 降采样再糊：糊出去的东西本来就是低频的，缩到 1/k 糊完再放大，肉眼看
        # 不出差别，而建图和三次方框模糊的成本按 k² 往下掉（整屏字幕才不卡）
        jc = _fg_jiangcai(sigma)
        W = max(1, int(kb.width() / jc) + 1)
        H = max(1, int(kb.height() / jc) + 1)
        # 整块裁剪（没写 \clip）的组才走缓存：写了 \clip 的路径内容进不了键，
        # 不缓存，照老路现画现糊
        ke_huancun = all(ju_lu is lu_huamian for _l, _g, ju_lu, _z, _dj in zu)
        jian = None
        tu = None
        if ke_huancun:
            jian = (
                tuple(sorted(_dj for _l, _g, _j, _z, _dj in zu)),
                sigma,
                jc,
                W,
                H,
            )
            tu = _MO_TU_HUANCUN.get(jian)
        if tu is None:
            tu = QtGui.QImage(W, H, QtGui.QImage.Format_ARGB32_Premultiplied)
            tu.fill(QtCore.Qt.transparent)
            tb = QtGui.QPainter(tu)
            tb.setRenderHint(QtGui.QPainter.Antialiasing, True)
            tb.scale(1.0 / jc, 1.0 / jc)
            tb.translate(-kb.left(), -kb.top())
            for lu, gs_hua, ju_lu, zhong_x, _dj in zu:
                you_bian = (
                    max(0.0, _ass_shuzi(gs_hua.get("bord"), 0.0)) > 0.05
                    or max(0.0, _ass_shuzi(gs_hua.get("shad"), 0.0)) > 0.05
                )
                if ju_lu is lu_huamian:
                    tb.setClipRect(kb)
                else:
                    tb.setClipPath(ju_lu)
                # 有描边/阴影：图里只放描边和阴影，字身等会儿清清楚楚压上去；
                # 描边阴影全没有的（\bord0\shad0），照 VSFilter 整字一起糊。
                # bei 传 1.0：位图里存全不透明版，渐变透明度贴回时再乘
                # （\fad 每帧都变，存进位图缓存就永远命不中）
                _hua_yi_hang_nei(
                    tb, lu, gs_hua, 1.0, fscx, zhong_x, 1.0,
                    "kuang" if you_bian else "quan", vc_kuang,
                )
            tb.end()
            _mo_tu(tu, sigma / jc)
            if ke_huancun:
                _MO_TU_HUANCUN[jian] = tu
                try:
                    _MO_TU_ZIJIE[0] += tu.sizeInBytes()
                except AttributeError:
                    _MO_TU_ZIJIE[0] += tu.width() * tu.height() * 4
                if (
                    len(_MO_TU_HUANCUN) > 600
                    or _MO_TU_ZIJIE[0] > 200 * 1024 * 1024
                ):
                    _MO_TU_HUANCUN.clear()
                    _MO_TU_ZIJIE[0] = 0
        # 贴回画面：目标框给脚本坐标，画布的缩放 / 整块旋转由画笔自己带上。
        # 这一刻的透明度（\fad 渐变）在贴的时候乘，位图本身全程复用
        baoqian = huabi.opacity()
        huabi.setOpacity(baoqian * bei)
        huabi.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        huabi.drawImage(kb, tu, QtCore.QRectF(0.0, 0.0, float(W), float(H)))
        huabi.setOpacity(baoqian)
    # 第二遍：不糊的那些段，阴影 + 描边直接画
    for lu, gs_hua, ju_lu, zhong_x, _dj in wen_duan:
        if max(0.0, _ass_shuzi(gs_hua.get("blur"), 0.0)) > 0.05:
            continue
        if ju_lu is lu_huamian:
            huabi.setClipPath(lu_huamian)
        else:
            huabi.setClipPath(ju_lu)
        _hua_yi_hang_nei(huabi, lu, gs_hua, 1.0, fscx, zhong_x, bei, "kuang")
    # 第三遍：所有段的字身（填充）清清楚楚压在最上面 —— 到这儿描边再也咬不到字
    for lu, gs_hua, ju_lu, zhong_x, _dj in wen_duan:
        mo = max(0.0, _ass_shuzi(gs_hua.get("blur"), 0.0))
        you_bian = (
            max(0.0, _ass_shuzi(gs_hua.get("bord"), 0.0)) > 0.05
            or max(0.0, _ass_shuzi(gs_hua.get("shad"), 0.0)) > 0.05
        )
        if mo > 0.05 and not you_bian:
            # 描边阴影全没有的段整字已经糊进位图了，不再画清晰版
            continue
        if ju_lu is lu_huamian:
            huabi.setClipPath(lu_huamian)
        else:
            huabi.setClipPath(ju_lu)
        _hua_yi_hang_nei(
            huabi, lu, gs_hua, 1.0, fscx, zhong_x, bei, "zi", vc_kuang
        )
    # 第四遍：矢量绘图段照原来的次序画（它那份 \blur 柔边是自带的）
    for lu_h, gs_hua, ju_lu in hui_duan:
        if ju_lu is lu_huamian:
            huabi.setClipPath(lu_huamian)
        else:
            huabi.setClipPath(ju_lu)
        _tian_huitu(huabi, lu_h, gs_hua, bei)
    huabi.restore()


def _zimu_qian(tiao_men, qu, jizhun):
    """给画面上这一屏字幕算个指纹：指纹一样就不用重画

    影响画面的全在这儿：折好的行、各段格式、这一刻的透明度、画面多大（含
    原点 —— 只看框选区域时原点不是 0）、ASS 的基准分辨率。毫秒不进指纹 ——
    毫秒只用来算透明度，剔掉之后正常播放（没写 \\fad 的那种）每一帧的指纹
    都跟上一帧一模一样，图直接复用。
    """
    bu = []
    for tiao in tiao_men:
        bu.append(
            (
                repr(tiao.get("hang") or []),
                repr(tiao.get("gs") or {}),
                round(float(_fad_bei(tiao)), 3),
                _dong_qian(tiao),
            )
        )
    return (
        tuple(bu),
        int(qu.x()),
        int(qu.y()),
        int(qu.width()),
        int(qu.height()),
        tuple(jizhun or ()),
    )


def _chai_ass(wenben):
    """把 ASS 拆开留着"原样"：骨架原文 + 每行 Dialogue 的完整字段

    {"tou": [Events 之前的所有原文行], "events": Events 段头原文,
     "geshi": Format 行原文, "ming": 字段名, "zai": Events 段里的其它行,
     "hang": [每行的 {字段名: 值}, ...]}。没有 Events 段就返回 None。
    """
    tou, zai, hang, ming = [], [], [], list(_ASS_ZIDUAN)
    events, geshi = "", ""
    zai_events = False
    you_events = False
    for yuan_hang in (wenben or "").splitlines():
        tiao = yuan_hang.strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai_events = tiao.lower() == "[events]"
            if zai_events:
                you_events = True
                events = yuan_hang
            else:
                tou.append(yuan_hang)
            continue
        if not zai_events:
            tou.append(yuan_hang)
            continue
        if tiao.lower().startswith("format:"):
            geshi = yuan_hang
            lie = [x.strip() for x in tiao.split(":", 1)[1].split(",")]
            if lie:
                ming = lie
            continue
        if tiao.lower().startswith(("dialogue:", "comment:")):
            # Text 是最后一个字段、里面可以有逗号：只切前面那几个
            bu = tiao.split(":", 1)[1].strip().split(",", len(ming) - 1)
            bu += [""] * (len(ming) - len(bu))
            hang.append(
                dict(
                    zip(ming, bu),
                    _lei=(
                        "Comment"
                        if tiao.lower().startswith("comment:")
                        else "Dialogue"
                    ),
                )
            )
            continue
        zai.append(yuan_hang)
    if not you_events:
        return None
    return {
        "tou": tou,
        "events": events,
        "geshi": geshi,
        "ming": ming,
        "zai": zai,
        "hang": hang,
    }


GUI_JIAN = "ysgtrack"     # [Script Info] 里记"每块摆在第几轨"的那一行（小写比对）


def _du_ass_gui(tou):
    """从 ASS 头部读出每块的轨道号：YsgTrack: 0,0,1,2,...（没有 = None）

    一条字幕一个数字，顺序跟字幕条一致。只认纯数字，写坏了就当没写过，
    免得整片字幕被摆到乱七八糟的行上。
    """
    for tiao in tou or []:
        tiao = str(tiao).strip()
        if tiao.lower().startswith(GUI_JIAN + ":"):
            men = []
            for x in tiao.split(":", 1)[1].split(","):
                x = x.strip()
                if not x.isdigit():
                    return None
                men.append(int(x))
            return men
    return None


def _tou_xie_gui(tou, gui):
    """把轨道号写进 [Script Info] 段（旧的先删掉）

    写一条 `YsgTrack: 0,0,1,2` 就够 —— Aegisub / 播放器都不认这行，原样留着，
    不影响别的软件打开。
    """
    tou = [
        t for t in (tou or [])
        if not str(t).strip().lower().startswith(GUI_JIAN + ":")
    ]
    jian = "YsgTrack: " + ",".join(str(int(h)) for h in gui)
    ci = -1
    for i, t in enumerate(tou):
        if str(t).strip().lower() == "[script info]":
            ci = i
            break
    if ci < 0:
        return tou + [jian]
    wei = ci
    for j in range(ci + 1, len(tou)):
        s = str(tou[j]).strip()
        if s.startswith("[") and s.endswith("]"):
            break
        if s:
            wei = j
    tou.insert(wei + 1, jian)
    return tou


# 编辑位置段：Aegisub 管它叫 [Aegisub Project Garbage]，记「上次编辑到哪儿」
# （源码 src/subtitle_format_ass.cpp 第 92 行起、src/ass_parser.cpp 第 59 行起）
_JILU_DUAN = "[aegisub project garbage]"


def _ass_jilu_du(wenben):
    """读 ASS 里记的编辑位置 -> {"you": 有没有这个段, "xuan": 第几行, "zhen": 第几帧}

    行号是 0 起的（跟 Aegisub 一样，它那个 Active Line 从 0 数）。没写那行就
    给 -1 —— 跟 Aegisub 的「0 不写」一个意思，只是它读回来当 0（等于第一行）。
    """
    you, xuan, zhen, zai = False, -1, -1, False
    for yuan_hang in (wenben or "").splitlines():
        tiao = yuan_hang.strip()
        if tiao.startswith("[") and tiao.endswith("]"):
            zai = tiao.lower() == _JILU_DUAN
            if zai:
                you = True
            continue
        if not zai or ":" not in tiao:
            continue
        jian, zhi = tiao.split(":", 1)
        jian = jian.strip().lower()
        if jian in ("active line", "aegisub active line"):
            try:
                xuan = int(zhi.strip())
            except ValueError:
                pass
        elif jian in ("video position", "aegisub video position"):
            try:
                zhen = int(zhi.strip())
            except ValueError:
                pass
    return {"you": you, "xuan": xuan, "zhen": zhen}


def _tou_qu_jilu(tou):
    """骨架里旧的编辑位置段拿出来 ->（剩下的骨架, 旧段里我们不写的那几行）

    AEG 这一段里除了编辑位置，还记着 Audio File / Video File / Video AR Mode /
    Video AR Value / Video Zoom Percent（上次用的是哪个视频、画面怎么缩放的）。
    整段删掉重写会把它们一起抹了 —— AEG 再打开就不认视频了。所以旧段里除了
    我们管的那三样，其余原样留着，位置也不动。
    """
    chu, bao, zai = [], [], False
    for tiao in tou or []:
        t = tiao.strip()
        if t.startswith("[") and t.endswith("]"):
            zai = t.lower() == _JILU_DUAN
            if zai:
                continue
        if zai:
            if t:
                bao.append(tiao)
            continue
        chu.append(tiao)
    return chu, bao


# 这一段里只有这三样归我们写，别的键（Audio File 那些）原样留着
_JILU_ZIJI = (
    "scroll position", "active line", "video position",
    "aegisub active line", "aegisub video position",
)


def _jilu_duan_hang(jilu, bao=None):
    """照 Aegisub 把 [Aegisub Project Garbage] 段拼出来；没记的就给空表

    jilu = {"gun": 列表顶上第几行, "xuan": 选中第几行(0 起), "zhen": 第几帧}，
    -1 表示没记（不写那一行）；手写的旧段里已经有了的也留着。

    bao = 旧段里我们不管的行（Audio File / Video File / 缩放那些），原样排在
    我们那三行前面 —— 顺序跟 AEG 写出来的一致（见 src/subtitle_format_ass.cpp
    第 108 行起：先视频那几项，再 Scroll / Active / Video Position）。
    """
    men = {}
    for jian, moren in (("gun", -1), ("xuan", -1), ("zhen", -1)):
        try:
            men[jian] = int((jilu or {}).get(jian, moren))
        except (TypeError, ValueError):
            men[jian] = -1
    liu = [t for t in (bao or []) if t.split(":", 1)[0].strip().lower()
           not in _JILU_ZIJI]
    if all(x < 0 for x in men.values()) and not liu:
        return []
    hang = ["[Aegisub Project Garbage]"]
    hang.extend(liu)
    for ming, jian in (("Scroll Position", "gun"),
                       ("Active Line", "xuan"),
                       ("Video Position", "zhen")):
        if men[jian] >= 0:
            hang.append(f"{ming}: {men[jian]}")
    hang.append("")
    return hang


def _tou_cha_jilu(tou, jilu):
    """把编辑位置段插进骨架里，位置照 Aegisub：紧跟在 [Script Info] 段之后

    （    Aegisub 是 Script Info -> Project Garbage -> Styles -> Events 这个顺序；
    它读的时候是按段头认的，放哪儿都认，但存回去会按这个顺序排，我们写出来
    就照它的顺序，两边打开看到的一模一样。）

    旧段里 AEG 记的视频那几行（Audio File / Video File / 缩放）一并带过去，
    只更新我们管的三样。
    """
    chu, bao = _tou_qu_jilu(tou)
    duan = _jilu_duan_hang(jilu, bao)
    if not duan:
        return chu
    cha = len(chu)
    zai = False
    for i, tiao in enumerate(chu):
        t = tiao.strip()
        if t.startswith("[") and t.endswith("]"):
            if zai:
                cha = i
                break
            zai = t.lower() == "[script info]"
    if not zai:                     # 没有 [Script Info] 段：摆在最前头
        cha = 0
    while cha > 0 and not chu[cha - 1].strip():
        cha -= 1
    hou = cha
    if cha < len(chu):              # 后面还有段头：中间的旧空行并成一个
        while hou < len(chu) and not chu[hou].strip():
            hou += 1
    return chu[:cha] + [""] + duan + chu[hou:]


def _du_faguang(wen):
    """从一行文字里读 \\1fg(宽, 模糊, 浓度) -> (宽, 模糊, 浓度) 或 None"""
    m = re.search(r"\\1fg\(([^)]*)\)", str(wen or ""))
    if not m:
        return None
    shu = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))]
    if len(shu) < 3:
        return None
    return (
        max(0.0, shu[0]),
        max(0.0, shu[1]),
        max(0, min(255, int(shu[2]))),
    )


def _faguang_wenben(wen, kuan, mo, nong):
    """拿本体那行做出光晕那行：锚点 / 对齐照抄，字身换成"粗白边 + 大模糊"

    照 Aegisub 手工做发光的写法：\\bord 放到发光宽度、\\blur 给足、\\3c 纯白、
    \\1a&HFF& 让字身全透明 —— 只剩那圈被糊开的描边，就是外发光。全标准标签，
    Aegisub / libass / VSFilterMod 都认，不依赖工作台自己的私有标签。

    末尾留个 \\1fg(hui) 记号：只是给工作台认出"这条是发光线"用的（重设时靠它
    找回配对，不再多插一条），Aegisub 里当未知标签原样留着，不影响显示。
    """
    s = str(wen or "")
    # 上一次留在最前面那块光晕（管 {\fnX}「 里那个「）先摘掉，不然每设一次多一块
    s = re.sub(r"^\{(?=[^{}]*\\1fg\(hui\))[^{}]*\}", "", s)
    # 再把工作台自己加的那块摘干净（行首有 {\r} 就是它后面那块，否则是第一块）：
    # 本体的 \bord5 留在光晕条里会把 \bord10\blur22 盖掉，发光就没了。
    # 清完这一步，行首只剩 {\fnX}「{\r} 这类给人看的块，一个字都不动。
    s = _qu_biaoqian_li(
        s,
        r"\\1vc\([^)]*\)",              # 渐变色：光晕不要
        r"\\1fg\([^)]*\)",              # 上一次的发光参数 / 记号
        r"\\bord-?\d+(?:\.\d+)?",
        r"\\blur-?\d+(?:\.\d+)?",
        r"\\shad-?\d+(?:\.\d+)?",
        r"\\3c&?H?[0-9A-Fa-f]{6,8}&?",
        r"\\1c&?H?[0-9A-Fa-f]{6,8}&?",
        r"\\1a&?H?[0-9A-Fa-f]{2,8}&?",
        r"\\3a&?H?[0-9A-Fa-f]{2,8}&?",
    )
    jia = "\\bord%g\\blur%g\\3c&HFFFFFF&\\3a&H%02X&\\1a&HFF&\\shad0\\1fg(hui)" % (
        max(0.0, float(kuan)),
        max(0.0, float(mo)),
        255 - max(0, min(255, int(nong))),
    )
    # 清完可能剩个 {\pos(x,y)} 的空壳：锚点是有用的（光晕跟本体要标同一个点），
    # 但没必要留一串碎块，并进光晕那块里
    m = re.search(r"\{\\pos\([^)]*\)\}", s)
    if m is not None:
        s = s[:m.start()] + s[m.end():]
        jia = m.group(0)[1:-1] + jia
    # 行首写了 {\fnX}「{\r} 的话要加两块：
    #   最前面一块管 {\fnX}「 里那个「（\r 之前），不加的话引号不带光；
    #   \r 后面一块管正文（\r 会把前面全重置，所以得再写一遍）。
    # 没有 \r 就是普通一行，_jia_biaoqian 会塞进第一块。
    if _hangtou_r_wei(s) is not None:
        s = "{" + jia + "}" + s
    return _jia_biaoqian(s, jia)


def _du_jianbian_wenzi(wen):
    """从一行文字里把「渐变 / 描边 / 发光」现在的设置读回来（弹框回显用）

    返回的键都是"有才给"：si=四角色、fangxiang=上下/左右、bord=描边宽度、
    bian=描边颜色、fg=外发光三元组。什么都没写就给空字典。
    """
    s = str(wen or "")
    chu = {}
    m = re.search(r"\\1vc\(([^)]*)\)", s)
    if m:
        si = _ass_sijiao(m.group(1))
        if si:
            chu["si"] = si
            a, b, c, d = [x.lower() for x in si]
            if a == b and c == d:
                chu["fangxiang"] = "上下"
            elif a == c and b == d:
                chu["fangxiang"] = "左右"
            elif b == c:
                chu["fangxiang"] = "左上→右下"
            elif a == d:
                chu["fangxiang"] = "右上→左下"
            else:
                chu["fangxiang"] = "上下"
    m = re.search(r"\\bord(-?\d+(?:\.\d+)?)", s)
    if m:
        chu["bord"] = max(0, int(float(m.group(1))))
    m = re.search(r"\\3c(&?H?[0-9A-Fa-f]{6,8}&?)", s)
    if m:
        y = _ass_yanse(m.group(1))
        if y:
            chu["bian"] = y[0]
    fg = _du_faguang(s)
    if fg:
        chu["fg"] = fg
    return chu



def _xie_ass_baoliu(lu, jiegou, zimu, fu_liebiao=None, jilu=None, gui=None):
    """按原 ASS 的结构写出去：骨架 / 样式表 / 每行的字段原样带过去

    只有时间、条数、文字会变：每条字幕优先认原来的那一行（先认文字、再认原来
    的时间），认到就把那行的 Style / Name / 边距 / Effect 一起带上；认不到
    （新加的行）就照原来第一条 Dialogue 的样子复制一份。

    fu_liebiao = 每条的字段表（样式 / 说话人 / 层 / 边距 / 特效 / 注释），给了就
    盖在认出来的那一行上。

    jilu = 这次的编辑位置（选中第几行 + 播放头第几帧），照 Aegisub 写在
    [Script Info] 之后、[Events] 之前，下次打开能接回去。

    gui = 每块摆在第几轨（一条一个数），写进 [Script Info] 的 YsgTrack 那行，
    下次打开照它摆回去；不给 / 条数对不上就不写。
    """
    from anylabeling.views.labeling.utils.video import (
        ASS_TEMPLATE,
        format_ass_time,
    )

    ming = jiegou.get("ming") or list(_ASS_ZIDUAN)
    lao = [dict(x) for x in (jiegou.get("hang") or [])]
    fu_men = list(fu_liebiao or [])
    yong = [False] * len(lao)
    muban = dict(lao[0]) if lao else {k: "" for k in ming}
    muban.setdefault("Style", "Default")

    hang_xin = []
    for xu, (qi, zhi, wenben) in enumerate(zimu):
        wen = str(wenben or "")
        chun = _ass_chun_wen(wen)
        zhao = -1
        for i, h in enumerate(lao):                     # 先按文字认
            if not yong[i] and _ass_chun_wen(h.get("Text")) == chun:
                zhao = i
                break
        if zhao < 0:                                    # 文字改过就按原时间认
            for i, h in enumerate(lao):
                if (
                    not yong[i]
                    and _ass_hao_ms(h.get("Start")) == int(qi)
                    and _ass_hao_ms(h.get("End")) == int(zhi)
                ):
                    zhao = i
                    break
        if zhao >= 0:
            yong[zhao] = True
            bu = dict(lao[zhao])
            # 文字没动过就沿用原来那一串：内联标签（\pos、\k 之类）原样留着，
            # 真改了字（或者改了标签）才换成新的那一串
            if _ass_yuan_wen(bu.get("Text")) != _ass_yuan_wen(wen):
                bu["Text"] = wen.replace("\n", "\\N")
        else:
            bu = dict(muban)
            bu["Text"] = wen.replace("\n", "\\N")
        bu["Start"] = format_ass_time(int(qi))
        bu["End"] = format_ass_time(int(zhi))
        # 编辑区上方那排改过的字段：盖在原行上（没给就照原样）
        fu = fu_men[xu] if xu < len(fu_men) else {}
        if fu:
            if fu.get("yang"):
                bu["Style"] = str(fu["yang"])
            if fu.get("shuo") is not None and "shuo" in fu:
                bu["Name"] = str(fu["shuo"] or "")
            if fu.get("ceng") is not None and "ceng" in fu:
                bu["Layer"] = str(int(fu.get("ceng") or 0))
            for jian, lie in (("zuo", "MarginL"), ("you", "MarginR"),
                              ("shu", "MarginV")):
                if jian in fu:
                    bu[lie] = f"{max(0, int(fu.get(jian) or 0)):04d}"
            if "texiao" in fu:
                bu["Effect"] = str(fu.get("texiao") or "")
            if "zhushi" in fu:
                bu["_lei"] = "Comment" if fu.get("zhushi") else "Dialogue"
        # 层和三个边距是数字位：留空的话 AEG 读不了，会抛 bad lexical cast
        # 直接把整个文件打不开。照 AEG 新建一条的默认来：空 / 不是数字就补 0。
        for jian in ("Layer", "MarginL", "MarginR", "MarginV"):
            if not str(bu.get(jian, "") or "").strip().isdigit():
                bu[jian] = "0"
        # 外发光：\1fg 是工作台自己的标签，Aegisub 不认。写出去时拆成两条标准
        # Dialogue（光晕 + 本体），Aegisub 打开也能看到一样的效果。
        # 光晕那条带 \1fg(hui) 记号，再打开时靠它认出来（_jiexi_ass 里跳过），
        # 不会每存一次就多出一条字幕。
        fg = _du_faguang(bu.get("Text"))
        if fg:
            bu["Text"] = re.sub(r"\\1fg\([^)]*\)", "", str(bu.get("Text") or ""))
            guang = dict(bu)
            wen_g = re.sub(r"\\1vc\([^)]*\)", "", str(guang.get("Text") or ""))
            guang["Text"] = _jia_biaoqian(
                wen_g,
                "\\bord%g\\blur%g\\3c&HFFFFFF&\\3a&H%02X&\\1a&HFF&\\shad0\\1fg(hui)"
                % (fg[0], fg[1], 255 - fg[2]),
            )
            hang_xin.append(guang)
        hang_xin.append(bu)

    lei_zhi = str(hang_xin[0].get("_lei") or "Dialogue") if hang_xin else ""
    tou = jiegou.get("tou") or []
    if gui is not None and len(gui) == len(zimu):
        tou = _tou_xie_gui(tou, gui)     # 轨道摆放写进 [Script Info]
    if tou and jilu is not None:
        # 编辑位置段：旧的先清掉，新的插在 [Script Info] 之后（顺序照 AEG）
        tou = _tou_cha_jilu(tou, jilu)
    with open(lu, "w", encoding="utf-8-sig") as f:
        if tou:
            for tiao in tou:
                f.write(tiao + "\n")
        else:
            f.write(ASS_TEMPLATE)
        f.write((jiegou.get("events") or "[Events]") + "\n")
        if jiegou.get("geshi"):
            f.write(jiegou["geshi"] + "\n")
        for tiao in jiegou.get("zai") or []:
            f.write(tiao + "\n")
        for bu in hang_xin:
            f.write(
                str(bu.get("_lei") or lei_zhi or "Dialogue")
                + ": "
                + ",".join(str(bu.get(k, "")) for k in ming)
                + "\n"
            )


def _xie_zimu_dao_wenjian(lu, zimu, ass_yuan=None, fu_liebiao=None, jilu=None,
                          gui=None):
    """按扩展名挑写法：.ass / .ssa 有原结构就按原结构写，否则用模板"""
    if ass_yuan and osp.splitext(lu)[1].lower() in (".ass", ".ssa"):
        _xie_ass_baoliu(lu, ass_yuan, zimu, fu_liebiao, jilu, gui)
    else:
        _xie_zimu_wenjian(lu, zimu)


def _kuai_zi_yanse(yanse):
    """字幕块上的字用什么色：块底色亮 -> 黑字，块底色暗 -> 白字

    块底色是说话人那个样式的主文字色（半透明铺在轨道上）。套上白样式时整块
    一片白，白字压上去一个字都看不见，所以按块底色的亮度翻字色。
    """
    if yanse is None:
        return QtGui.QColor(YANSE_ZIMU_ZI)
    se = QtGui.QColor(yanse)
    tou = max(0, min(255, se.alpha())) / 255.0
    liang = 0.299 * se.red() + 0.587 * se.green() + 0.114 * se.blue()
    # 底色是半透明的，铺在深色轨道上实看比原色暗一档，按轨道底色混一下再判
    liang = tou * liang + (1.0 - tou) * 30.0
    return QtGui.QColor(YANSE_ZIMU_ZI_AN if liang >= YANSE_ZIMU_LIANG else YANSE_ZIMU_ZI)


# ---------------------------------------------------------------------
# 时间轴
# ---------------------------------------------------------------------
class ShijianZhou(QtWidgets.QWidget):
    """刻度尺 + 音频波形 + 播放头；点击/拖动定位；可缩放、可左右平移"""

    tiaozheng = pyqtSignal(int)     # 请求定位到 ms
    tuo_kaishi = pyqtSignal()       # 鼠标按在刻度尺上、准备拖播放头了
    tuo_jieshu = pyqtSignal()       # 手松了（拖播放头结束）
    shitu_bian = pyqtSignal()       # 视图（缩放/平移）变了 -> 外面刷新滚动条
    xuan_zhong = pyqtSignal(int)    # 点了字幕块 -> 第几条（跟右侧列表对齐）
    zimu_tuo = pyqtSignal(int, int, int)    # 拖完字幕块 -> 第几条, 新起ms, 新止ms
    shanchu_zimu = pyqtSignal(object)       # 请求删掉这几条（右键菜单 / Delete）
    hebing_zimu = pyqtSignal(object)        # 请求把这几条并成一条
    fangxiang_jian = pyqtSignal(int)        # 焦点在时间轴上按左右方向键 -> -1 后退 / +1 前进一帧
    zimu_nuo = pyqtSignal(object)           # 方向键挪了选中的块 -> [(第几条, 新起ms, 新止ms), ...]
    xiayitiao = pyqtSignal()                # 焦点在时间轴上按 Ins -> 换到下一条字幕
    fuzhi_kuai = pyqtSignal()               # 时间轴上 Ctrl+C -> 复制选中的块（外面写剪贴板）
    zhantie_kuai = pyqtSignal()             # 时间轴上 Ctrl+V -> 复制一份落在原块的下面一行
    kuang_xuan = pyqtSignal(object)         # 空白处拖框选了一批块 -> 第几条的列表（外面同步列表多选）
    shuangji_zimu = pyqtSignal(int)         # 双击某块字幕 -> 第几条（外面切到「字幕编辑」并开打）
    qiepian = pyqtSignal()                  # 右键菜单「以时间轴切片」-> 外面按现在的块 + 框选区域截图
    qiepian_shezhi = pyqtSignal()           # 右键菜单「切片设置」-> 外面弹设置框
    kuai_jiange = pyqtSignal()              # 右键菜单「块间隔帧设置」-> 外面弹设置框
    yanse_xuan = pyqtSignal(object)         # 右键「提取选中字幕块的颜色」-> 带选中下标走⑨单条那路
    yanse_quan = pyqtSignal()               # 空白处右键「批量提取字幕颜色」-> 走⑨全量那路
    shuohua_fenpei = pyqtSignal()           # 空白处右键「用颜色设置样式和说话人」-> 外面弹预览框
    shuohua_fen_gui = pyqtSignal()          # 空白处右键「按说话人分轨道」-> 外面重排行号
    yangshi_fen_gui = pyqtSignal()          # 空白处右键「按样式分轨道」
    meitiao_fen_gui = pyqtSignal()          # 空白处右键「每条字幕一个轨道」
    yangshi_kuai_yanse = pyqtSignal()       # 空白处右键「用样式设置字幕块颜色」-> 按每条字幕的 Style 取色
    hebing_gui = pyqtSignal()               # 空白处右键「合并到一条轨道」-> 外面收回第 1 轨
    hebing_xuan_gui = pyqtSignal(object)    # 选中块右键「合并到一条轨道（选中块）」
    hebing_zheng_gui = pyqtSignal(object)   # 选中块右键「合并到一条轨道（块所在整轨）」
    jianbian_zi = pyqtSignal(object)        # 选中块右键「设置渐变发光」-> 外面弹设置框
    cun_zimu_gui = pyqtSignal(object)       # 右键「保存字幕」子菜单 -> [轨号]（None = 全部轨道）
    qingkong_wenben = pyqtSignal(object)    # 选中块右键「清空文本」-> 外面把这几块的文字清空
    shanchu_kong = pyqtSignal()             # 右键「删除空字幕块」-> 外面把所有没字的块一口气删掉
    xinjian_xuanzhong_gai = pyqtSignal(bool)  # 空白处右键切「创建字幕块后选中字幕块」-> 外面存 ini
    j_qu_gai = pyqtSignal(int)              # 按住 J 拖动 -> 范围这头跟到鼠标那一毫秒
    j_qu_tuo = pyqtSignal()                 # 按住 J 又按了鼠标 -> 外面先停下播放
    yin_hang_bian = pyqtSignal()            # 开关了轨道（眼睛）-> 外面把画面叠加字幕重刷一遍

    # 右键菜单末尾「谁放在下方」那两项由主窗口填（菜单是模态的，只能回调进来）
    tian_weizhi = None          # 回调：往菜单里加那两项，返回 (时间轴项, 列表项)
    dian_weizhi = None          # 回调：菜单关掉后处理点中的那项
    # 「四块区域藏 / 显」那四项也一样由主窗口填（画面收起来了还得点得回来）
    tian_ceng = None            # 回调：往菜单里加那四项，返回 {action: 区域名}
    dian_ceng = None            # 回调：菜单关掉后处理点中的那一项
    # 回调：拿主窗口那边记的播放头（毫秒）。时间轴自己那份 _bofangtou 只在
    # 定位 / 拖动时被喂，右键那一刻不一定是准的，菜单里算前后块得问主窗口。
    bofangtou_qu = None
    # 「创建字幕块后选中字幕块」开没开：主窗口按 ini 喂进来，菜单里只读它来打勾。
    # 默认关 = 老样子（建完就建完，接着按回车能一条接一条往后建）。
    xinjian_xuanzhong = False

    CHIDU_GAO = 28
    ZUO_PAD = 12
    XIA_PAD = 6
    ZUI_XIAO_GAO = 70
    SUOLVETU_GAO = 48               # 顶部缩略图那条带多高（关掉就是 0，不占地方）
    SUOLVETU_ZUI_XIAO_GAO = 32      # 缩略图条下面剩不到一行字幕那么高就不显示（拖高时间轴再开）
    SUOLVETU_DENG_MS = 120          # 播放头一动 / 视图一挪，隔这么久才开始抽（防抖）
    SUOLVETU_BING = 6               # 同时开几路抽（1080p 一路太慢，几路并行才跟得上）
    SUOLVETU_JIAN_MS = 1500         # 缩略图隔多久一张（片短就按这张数铺满，片长自动放宽）
    SUOLVETU_ZUI_DUO = 600          # 全片总共留多少张（缩略图看个大概，够用就行）
    ZIMU_BIAN_KUAN = 6              # 离块边缘这么近就算点在边上（能左右拖）
    ZIMU_FEN_GE_KUAN = 4            # 离字幕带下边缘这么近就算点在下边缘上（能上下拖单行高度）
    ZIMU_BIAN_KUAN_DU = 2           # 字幕块描边粗细（奇数/偶数块交替两种颜色）
    ZIMU_HANG_ZUIDA = 64            # 字幕带最多摞几行（自己往上/往下挪，想摆哪行摆哪行）
    GUIDAO_KAIGUAN_KUAN = 26        # 左边那条窄列：只放轨道序号（点序号开关这条轨）
    BO_SHOU_KUAN = 16               # 波形左上角调振幅的小把手多大（正方形边长）
    KUANG_DONG_PX = 4               # 空白处按住拖这么多像素才算框选（不到就算点了一下空白）
    XIFU_PX = 8                     # 拖块时离别的块边缘这么近（像素）就吸上去
    GENSUI_BI = 0.25                # 自动跟随时播放头放在视图左边这个比例处

    _BUCHANG_MIAO = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600]

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(self.ZUI_XIAO_GAO)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self._shichang = 0
        self._bofangtou = 0
        self._fps = 0.0
        self._tuodong = False
        self._kuaisu = False            # 外面正在拖播放头（进度条那种）：只画窄带
        self._xuanfu_x = None

        # 波形包络：每格（BO_HAO_MIAO 毫秒）一组 最大/最小振幅
        self._bo_max = np.zeros(0, dtype=np.int16)
        self._bo_min = np.zeros(0, dtype=np.int16)
        self._bo_you = 0                # 已解出来的格数
        self._bo_cankao = None          # (已算到第几格, 满量程参考幅值)
        self._bo_tishi = "正在解析音频…"
        self._bo_zong = 0               # 这条视频一共要解几格（算进度用）
        self._bo_zhengzai = False       # 音频正在解析：波形带中间画进度条
        self._bo_wancheng = ""          # 解完了在同一个位置闪一下"波形就绪"
        self._bo_wancheng_ji = QtCore.QTimer(self)
        self._bo_wancheng_ji.setSingleShot(True)
        self._bo_wancheng_ji.setInterval(BO_WANCHENG_MIAO)
        self._bo_wancheng_ji.timeout.connect(self._bo_wancheng_wan)
        self._shangci_shuaxin = 0.0     # 解析期间限频用
        self._bo_fangda = _du_bo_fangda() or BO_FANGDA_MOREN  # 波形振幅缩放（波形左下角的小把手拖它）
        self._tuo_bo = None             # 正在拖那个把手
        self._bo_shou_liang = False     # 鼠标是不是停在小把手上（停上去要亮起来）

        # 时间轴顶部的视频缩略图条（没视频 / 手动关掉都不显示）
        self._suolvetu_kai = _du_suolvetu()
        self._suolvetu_lujing = ""
        self._suolvetu_hua = QtCore.QTimer(self)     # 几路同时交图：攒一下再重画
        self._suolvetu_hua.setSingleShot(True)
        self._suolvetu_hua.setInterval(30)
        self._suolvetu_hua.timeout.connect(self.update)
        # 缩略图就一层：整片隔一段留一张，抽完就定死 —— 不跟着缩放 / 滚动重抽，
        # 所以滚到哪儿都是现成的图，永远不会看到"重新刷一遍"
        self._suolvetu_tu = OrderedDict()   # 时刻ms -> QImage
        self._suolvetu_hao = 0
        self._suolvetu_xian = []
        self._suolvetu_gu = []           # 叫停了还没来得及退出的（等它自己退，别硬等）
        self._suolvetu_huai = set()      # 抽不出来的时刻（别一遍遍重试，换片子才清）
        self._suolvetu_deng = QtCore.QTimer(self)    # 抽帧防抖：视图 / 播放头一动就重新看缺不缺
        self._suolvetu_deng.setSingleShot(True)
        self._suolvetu_deng.setInterval(self.SUOLVETU_DENG_MS)
        self._suolvetu_deng.timeout.connect(self._suolvetu_tan)
        # 视图窗口
        self._beishu = 1.0              # 1 = 整条铺满；越大越放大
        self._shi_ms = 0                # 视图左边界
        self._shishi_gun = False        # 「时间轴实时滚动」：开着 = 播放时把播放头锁在视口中间
        self._zai_bofang = False        # 外面告诉的：现在在不在播放
        self._huatu_huancun = None      # (key, QPixmap)
        self._jing_huancun = None       # (key, QPixmap) 整条轨道的静层（见 _jing_tu）
        self._jing_ban = 0              # 静层版本号：字幕数据一改就 +1，让静层缓存作废

        # 字幕块（硬字幕提取出来的），叠在波形下半截
        self._zimu = []                 # [(起ms, 止ms, 文字), ...]
        self._jinxing = None            # 提取中「还没收尾」那一段：(起ms, 当前ms, 文字)
                                        # 只画在实时层，不进 _zimu（不写 SRT / 不进撤销）
        self._zimu_tao = []             # 每块字幕摆在第几行（0 起，自己挪的）
        self._kuai_yanse = []           # 每块字幕的底色（外面按说话人用的样式色喂进来的）；None = 默认蓝
        # 「锁定代码」开着时：块上只画台词（第一个 { 到最后一个 } 那段不画），跟编辑框一个样
        self._suoding_daima = False
        self._xuan_zhong = -1           # 主选是第几段（跟右侧字幕列表对齐）
        self._xuan_duo = []             # 多选里都是第几段（有序；单选时只有一个）
        # 播放头现在压在哪几块上（只用来判断"要不要整条重画"：进 / 出块时那块
        # 的描边要换色，窄带擦不干净。画的时候还是实时看 _bofangtou）
        self._zai_kuai = None
        self._miao_dian = None          # Shift 连选的锚点（上一次主选那条）
        self._tuo_zimu = None           # 正在拖的那块（拖动中只改本地，松手才提交）
        self._xifu_ms = None            # 拖动中吸到了哪个时间点上（画那根吸附提示线）
        self._xuanfu_zimu = None        # 鼠标悬在哪块字幕上（描边 + 底下整条竖带）
        self._zimu_bian_yu = None       # 鼠标悬在哪个块的哪条边（换光标 / 画把手）
        self._zimu_gao_guding = _du_zimu_gao()   # 用户调过的每行字幕块高度；None = 用默认
        # 竖向滚动滚到第几行（整数，只会停在整行上 —— 一格滚轮滚一行，不露半行）
        self._hang_gun = 0
        # 手动"加轨道"加出来的空轨数（不算块占的行）：行数至少这么多
        self._guidao_shu = 0
        # 被关掉的轨道（行号集合）：块不画、点不中，数据照旧留着
        self._yin_hang = set()
        # 按说话人隐藏的那批字幕（下标集合）：跟关轨道一个待遇 —— 块变灰、
        # 画面不画，数据一个字不动。由「选择」窗口里那些勾控制
        self._yin_xu = set()
        self._tuo_gao = None            # 正在拖字幕带下边缘调高度：{"an_y": y, "an_gao": 高度}
        self._fen_ge_liang = False      # 鼠标有没有停在字幕带下边缘上（只换光标，不画线）
        # 空白处按住拖出来的选框：{"x0","y0","x1","y1","dong"}；None = 没在框选
        self._kuang = None
        # 按住 J 拉出来的建块范围（ms 起止）；None = 没按着 J。
        # 只管"画一条预览框 + 拖动时不碰别的"，真建块在窗口那边（松开 J 才建）
        self._jian_qu = None
        self._j_tuo = False             # 按着 J 期间鼠标也按下去了（拖动中）
        # 切片点的预览（切片设置里勾了「预览切片点」才画）：开没开 + 靠它算切点
        self._qiepian_yulan = False
        self._qiepian_peizhi = {}

    def qiepian_yulan_shezhi(self, kai, peizhi=None):
        """外面（切片设置框）改了就调这儿：开着没 + 设置，马上重画预览"""
        kai = bool(kai)
        peizhi = dict(peizhi or {})
        if kai == self._qiepian_yulan and peizhi == self._qiepian_peizhi:
            return
        self._qiepian_yulan = kai
        self._qiepian_peizhi = peizhi
        self._jing_huancun = None       # 静层里画了切片点，设置一变得重画
        self.update()

    def _qiepian_dian(self, xu):
        """第 xu 块字幕真正会截图的时刻（ms）：中间值 1 个点，前后轴 2 个点

        跟后台切片用同一套算法（_qiepian_wei_tiao），所以预览画在哪、
        切出来就是哪一帧。
        """
        qi, zhi, _w = self._zimu[xu]
        p = self._qiepian_peizhi
        if str(p.get("moshi")) == QIEPIAN_MOSHI_QIANHOU:
            return [
                _qiepian_wei_tiao(
                    qi, p.get("qian_moshi"), p.get("qian_zhi"), self._fps
                ),
                _qiepian_wei_tiao(
                    zhi, p.get("hou_moshi"), p.get("hou_zhi"), self._fps
                ),
            ]
        zhong = (int(qi) + int(zhi)) // 2
        return [
            _qiepian_wei_tiao(
                zhong, p.get("zhong_moshi"), p.get("zhong_zhi"), self._fps
            )
        ]

    # ---- 字幕块 ----
    def shezhi_suoding_daima(self, kai):
        """「锁定代码」开关：开 / 关都让块重画一遍

        开着时块上只画台词（第一个 { 到最后一个 } 那段不画），跟编辑框、列表一个样。
        """
        kai = bool(kai)
        if kai == self._suoding_daima:
            return
        self._suoding_daima = kai
        # 块上的字是画在静层里的：得让静层缓存作废，不然还是旧的样子
        self._jing_ban += 1
        self.update()

    def shezhi_zimu(self, zimu):
        xin = [tuple(x) for x in (zimu or [])]
        # 每行位置跟着"内容"走：外面（右侧列表改完字、删完块）每次都是把整个
        # 列表重塞一遍，按索引留行号会错位，按内容认就乱不了。
        jiu = {}
        for i, t in enumerate(self._zimu):
            jiu.setdefault(t, []).append(
                self._zimu_tao[i] if i < len(self._zimu_tao) else 0
            )
        tao = []
        for t in xin:
            sheng = jiu.get(t)
            tao.append(sheng.pop(0) if sheng else 0)
        self._zimu = xin
        self._zimu_tao = tao
        if len(self._kuai_yanse) != len(self._zimu):
            self._kuai_yanse = []   # 条数变了，颜色表先作废（外面马上重喂一遍）
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        n = len(self._zimu)
        # 字幕条数变了（删了 / 合并了）：把越界的选中项清掉
        self._xuan_duo = [x for x in self._xuan_duo if 0 <= x < n]
        if self._xuan_zhong >= n:
            self._xuan_zhong = -1
        if self._xuan_zhong >= 0 and self._xuan_zhong not in self._xuan_duo:
            self._xuan_duo = [self._xuan_zhong]
        self._zai_kuai = None       # 块变了，播放头压着哪几块重新认
        self.update()

    def shezhi_jinxing(self, tiao):
        """提取中「正在讲的这一段」：入点先把块画上，出点跟着往后长

        tiao = (起ms, 当前ms, 文字) 或 None（收发尾那条 / 停了就传 None）。

        这条只画在实时层，不进 _zimu —— 它每处理一帧就变一次，塞进真账
        （字幕列表 / SRT / 撤销）会跟着乱；等收尾那条来了，真块才落下来。
        """
        xin = None
        if tiao:
            xin = (int(tiao[0]), int(tiao[1]), str(tiao[2] or ""))
        if xin == self._jinxing:
            return
        self._jinxing = xin
        self.update()

    def shezhi_kuai_yanse(self, men):
        """整表喂进每块字幕的底色（外面按说话人那个样式的主文字色算好）

        None = 这块照旧用默认蓝。长度跟现存块数对不上就整表作废 ——
        宁可全用默认色，也不要拿错颜色糊到别的块上。
        """
        men = list(men or [])
        if len(men) != len(self._zimu):
            men = []
        if men == self._kuai_yanse:
            return
        self._kuai_yanse = men
        self._jing_ban += 1     # 块色变了，静层缓存作废（见 _jing_tu）
        self.update()

    def tianjia_zimu(self, qi_ms, zhi_ms, wenben):
        """新建一块：按时间插到该在的位置，行号表跟着插一格；返回插在第几块

        原来选中的那块跟着往后挪一格，插在前面也不会选中别的块。
        """
        wei = zimu_charu_weizhi(self._zimu, qi_ms, zhi_ms)
        self._zimu.insert(wei, (int(qi_ms), int(zhi_ms), str(wenben or "")))
        self._zimu_tao.insert(wei, 0)   # 新块默认摆第一行
        if len(self._kuai_yanse) == len(self._zimu) - 1:
            self._kuai_yanse.insert(wei, None)  # 新块先按默认色，外面重喂再换
        self._jing_ban += 1             # 字幕数据变了，静层缓存作废（见 _jing_tu）
        if wei <= self._xuan_zhong:
            self._xuan_zhong += 1
        self._xuan_duo = [x + 1 if x >= wei else x for x in self._xuan_duo]
        self._zai_kuai = None       # 块变了，播放头压着哪几块重新认
        self.update()
        return wei

    def charu_zimu(self, wei, qi_ms, zhi_ms, wenben, hua=True):
        """按指定行号插一块（照 tianjia_zimu 那一套账，位置由外面指定）

        遮盖矢量图就走这儿：要插在它盖的那条字幕**前面** —— 同一层里先画的在
        下头，白块才盖得住原文、又不挡字幕。
        hua=False：只改数据、不重画。批量插（几百条一起设发光）时每条都重画，
        窗口会直接卡死；批量收尾时外面统一刷一次。
        """
        wei = max(0, min(int(wei), len(self._zimu)))
        self._zimu.insert(wei, (int(qi_ms), int(zhi_ms), str(wenben or "")))
        self._zimu_tao.insert(wei, 0)   # 新块默认摆第一行
        if len(self._kuai_yanse) == len(self._zimu) - 1:
            self._kuai_yanse.insert(wei, None)  # 新块先按默认色，外面重喂再换
        self._jing_ban += 1             # 字幕数据变了，静层缓存作废（见 _jing_tu）
        if wei <= self._xuan_zhong:
            self._xuan_zhong += 1
        self._xuan_duo = [x + 1 if x >= wei else x for x in self._xuan_duo]
        self._zai_kuai = None       # 块变了，播放头压着哪几块重新认
        if hua:
            self.update()
        return wei

    def gai_zimu_wenben(self, xu, wenben, hua=True):
        """只改这一块的文字，别的都不动

        字幕编辑区每敲一个字就走这儿：整份重塞一遍（shezhi_zimu）会把行号也
        重算一遍，敲字的时候没必要，也卡。
        hua=False：只改数据、不重画（批量改完外面统一刷一次）。
        """
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            return
        qi, zhi, jiu = self._zimu[xu]
        wenben = str(wenben or "")
        if wenben == jiu:
            return
        self._zimu[xu] = (qi, zhi, wenben)
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        if hua:
            self.update()

    def qingkong_zimu(self):
        self.shezhi_jinxing(None)
        if self._zimu:
            self._zimu = []
            self._zimu_tao = []
            self._kuai_yanse = []
            self._yin_xu = set()    # 按说话人藏的下标跟着作废（换片了）
            self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
            self._xuan_zhong = -1
            self._xuan_duo = []
            self._miao_dian = None
            self._zai_kuai = None
            self.update()

    def zimu_shu(self):
        return len(self._zimu)

    def zimu_liebiao(self):
        """时间轴上现在的字幕块（起, 止, 文字）"""
        return list(self._zimu)

    def shezhi_kuai_bian(self, qi_ms=None, zhi_ms=None):
        """把选中的那一条字幕块的开始 / 结束时间设成指定毫秒（帧级夹住）

        选中的每一块都改（多选就是一批）。给 qi_ms 就改开始，给 zhi_ms 就改
        结束；至少留一帧的宽度。播放头落在够不着的地方（给开始时间时人已经在
        块尾后面，或给结束时间时人还在块头前面）会做出一块倒挂的块，这种那一
        块跳过，别的照改。直接改本地块时间，再喊外面同步右侧列表 / SRT。
        """
        xuan = self.xuan_zhong_liebiao()
        if not xuan or self._shichang <= 0:
            return False
        fps = float(self._fps or 0)
        if fps <= 0:
            return False
        jian = max(1, int(round(1000.0 / fps)))
        gai = []
        for xu in xuan:
            if not (0 <= xu < len(self._zimu)):
                continue
            qi, zhi, wen = self._zimu[xu]
            if qi_ms is not None:
                xin = max(0, min(int(round(qi_ms)), self._shichang))
                if xin > zhi - jian:
                    continue        # 这一块倒挂了：跳过，别的照改
                qi = xin
            if zhi_ms is not None:
                xin = max(0, min(int(round(zhi_ms)), self._shichang))
                if xin < qi + jian:
                    continue
                zhi = xin
            if (qi, zhi) == self._zimu[xu][:2]:
                continue
            self._zimu[xu] = (qi, zhi, wen)
            gai.append((xu, qi, zhi))
        if not gai:
            return False
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        self.update()
        self.zimu_nuo.emit(gai)
        return True

    def jin_tie(self, fangxiang, jiange=0):
        """把选中的那一条字幕块的边紧贴到相邻块的边上

        fangxiang=+1：块尾贴到下一块的块头；fangxiang=-1：块头贴到上一块的块尾。
        jiange = 块间隔帧：对齐点往前让开几帧（正数往左 / 更早，负数往右 / 更晚，
                 0 = 可丁可卯贴上去）。见右键「块间隔帧设置」。
        多选时每一块各贴各的（选中几块就贴几块）。邻块按开始时间认（内部列表
        顺序不一定排好），贴完会倒挂或者不够一帧宽的那一块跳过，别的照贴。
        """
        xuan = self.xuan_zhong_liebiao()
        if not xuan or self._shichang <= 0:
            return False
        fps = float(self._fps or 0)
        if fps <= 0:
            return False
        paixu = sorted(
            range(len(self._zimu)),
            key=lambda i: (self._zimu[i][0], self._zimu[i][1]),
        )
        jian = max(1, int(round(1000.0 / fps)))
        gai = []
        for xu in xuan:
            if not (0 <= xu < len(self._zimu)):
                continue
            wei = paixu.index(xu) + fangxiang
            if not 0 <= wei < len(paixu):
                continue
            lin = paixu[wei]
            qi, zhi, wen = self._zimu[xu]
            if fangxiang > 0:
                # A：本块尾贴下一块头 + 间隔（正数往右 = 尾巴往后延，块加长；
                # 跟 D 一个直觉：正数都是"让这一块更长 / 两块挨得更紧"）
                zhi = int(self._zimu[lin][0])
                if jiange:
                    # 间隔是按「帧」算的，得按帧号挪，不能拿毫秒直接减帧数
                    zhen = ms_tou_zhen(zhi, fps, wei=False) + int(jiange)
                    zhi = zhen_tou_ms(zhen, fps, wei=False)
                if zhi < qi + jian:
                    continue
            else:
                # D：本块头 = 上一块尾 - 间隔
                qi = int(self._zimu[lin][1])
                if jiange:
                    zhen = ms_tou_zhen(qi, fps, wei=True) - int(jiange)
                    qi = zhen_tou_ms(zhen, fps, wei=True)
                if qi > zhi - jian:
                    continue
            if (qi, zhi) == self._zimu[xu][:2]:
                continue
            self._zimu[xu] = (qi, zhi, wen)
            gai.append((xu, qi, zhi))
        if not gai:
            return False
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        self.update()
        self.zimu_nuo.emit(gai)
        return True

    def tie_xiayikuai_tou(self, jiange=0):
        """把**下一块的开头**拉到当前块的结尾（A 是反过来：挪当前块的尾巴）

        A：当前块尾 <- 下一块头（当前块变长 / 变短）
        T：下一块头 <- 当前块尾（下一块往前挪 / 往后挪）
        jiange = 块间隔帧：下一块头 = 本块尾 - 间隔（正数往左 / 更早，负数往右 /
                 更晚，0 = 贴死）。见右键「块间隔帧设置」。
        多选时每一块各管各的下一块。邻块按开始时间找（内部列表顺序不一定排
        好）；拉完下一块不够一帧宽、或者头跑到自己尾巴后面去了，那一块跳过。
        """
        xuan = self.xuan_zhong_liebiao()
        if not xuan or self._shichang <= 0:
            return False
        fps = float(self._fps or 0)
        if fps <= 0:
            return False
        paixu = sorted(
            range(len(self._zimu)),
            key=lambda i: (self._zimu[i][0], self._zimu[i][1]),
        )
        jian = max(1, int(round(1000.0 / fps)))
        gai = []
        for xu in xuan:
            if not (0 <= xu < len(self._zimu)):
                continue
            wei = paixu.index(xu) + 1
            if not 0 <= wei < len(paixu):
                continue
            lin = paixu[wei]
            _qi, zhi_ben, _w = self._zimu[xu]
            qi_lin, zhi_lin, wen_lin = self._zimu[lin]
            xin_qi = int(zhi_ben)
            if jiange:
                # 本块尾那一帧的下一帧 = 下一块头，再往左让 jiange 帧
                zhen = ms_tou_zhen(xin_qi, fps, wei=True) + 1 - int(jiange)
                xin_qi = zhen_tou_ms(zhen, fps, wei=False)
            if xin_qi > zhi_lin - jian:
                continue        # 拉过来以后下一块还不够一帧宽（或者倒挂了）
            if xin_qi == int(qi_lin):
                continue
            self._zimu[lin] = (xin_qi, zhi_lin, wen_lin)
            gai.append((lin, xin_qi, zhi_lin))
        if not gai:
            return False
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        self.update()
        self.zimu_nuo.emit(gai)
        return True

    # ---- 选中（单选 / 多选）----
    def xuan_zhong_liebiao(self):
        """现在选中了哪几条（从小到大排好）"""
        return sorted(int(x) for x in self._xuan_duo)

    def nuo_xuan_zhong(self, zhen_shu):
        """选中的字幕块整体左右挪 zhen_shu 帧（撞到片头 / 片尾就整组停）

        直接改本地的块时间，不等外面回填 —— 连着调才能一下一下累加。
        改完喊外面同步右侧列表 / SRT。

        注意：方向键已经不走这条路了（方向键只挪播放头，块的起止用 Q/W/E/R
        拉），这里当前没有调用者，留着备用。
        """
        xuan = self.xuan_zhong_liebiao()
        if not xuan or self._shichang <= 0 or not zhen_shu:
            return False
        fps = float(self._fps or 0)
        if fps <= 0:
            return False
        dong = float(zhen_shu) * (1000.0 / fps)
        zui_zuo = min(self._zimu[xu][0] for xu in xuan)
        zui_you = max(self._zimu[xu][1] for xu in xuan)
        if dong > 0:
            dong = min(dong, self._shichang - zui_you)
        else:
            dong = -min(-dong, zui_zuo)
        if abs(dong) < 0.5:
            return False
        gai = []
        for xu in xuan:
            qi, zhi, wen = self._zimu[xu]
            xin_qi = max(0, min(self._shichang, int(round(qi + dong))))
            xin_zhi = max(0, min(self._shichang, int(round(zhi + dong))))
            self._zimu[xu] = (xin_qi, xin_zhi, wen)
            gai.append((xu, xin_qi, xin_zhi))
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        self.update()
        self.zimu_nuo.emit(gai)
        return True

    def shezhi_xuan_zhong(self, xu):
        """外部（右侧字幕列表）选了第几条，这边跟着高亮（只留这一条）"""
        xu = int(xu)
        if xu < 0 or xu >= len(self._zimu):
            xu = -1
        if xu != self._xuan_zhong or self._xuan_duo != (
            [] if xu < 0 else [xu]
        ):
            self._xuan_ze_dan(xu)
            self.update()

    def shezhi_xuan_zhong_duo(self, xu_liebiao):
        """外部（字幕列表多选 / 全选）选中了这一批，这边整批跟着高亮"""
        xu = sorted(
            {int(x) for x in (xu_liebiao or [])
             if 0 <= int(x) < len(self._zimu)}
        )
        if not xu:
            self._xuan_ze_dan(-1)
            self.update()
            return
        self._xuan_duo = list(xu)
        self._xuan_zhong = xu[-1]
        self._miao_dian = xu[-1]        # Shift 连选的锚点落在这批的最后一条
        self.update()

    def _xuan_ze_dan(self, xu):
        """只留某一条（-1 = 一条都不选）；不改外观（调用方自己刷）"""
        xu = int(xu)
        if not (0 <= xu < len(self._zimu)):
            xu = -1
        self._xuan_zhong = xu
        self._xuan_duo = [] if xu < 0 else [xu]
        self._miao_dian = xu if xu >= 0 else None

    def _jia_jian_xuan(self, xu, kua_gui=False):
        """Ctrl 点击：这条没选中就加上，已选中就去掉

        多选默认只在一条轨里进行：现在选中的是另一条轨的块时，这一下先把选中
        换成这一条（不把别的轨的块混进同一批）—— 时间轴上选中的一批永远
        是一条轨的，Shift 连选、框选、Ctrl+A 都守这个规矩。
        kua_gui=True（按住 Alt 点）：上面那条轨的限制不管，几条轨的块也能混成
        一批（对轴时经常要把上下两轨的同一句一起挪）。
        """
        xu = int(xu)
        dang = self.zimu_hang(xu)
        if self._xuan_duo and not kua_gui:
            zhuan = self._xuan_zhong
            if not (0 <= zhuan < len(self._zimu)):
                zhuan = self._xuan_duo[0]
            if dang != self.zimu_hang(zhuan):
                # 点到别的轨上：选中换到这条轨，从这一条起算
                self._xuan_ze_dan(xu)
                self.update()
                self._xuan_le_shuo()
                return
        if xu in self._xuan_duo:
            self._xuan_duo.remove(xu)
        else:
            self._xuan_duo.append(xu)
        self._xuan_zhong = self._xuan_duo[-1] if self._xuan_duo else -1
        self._miao_dian = xu
        self.update()
        self._xuan_le_shuo()

    def _lian_xuan(self, xu):
        """Shift 点击：从锚点到这条，**同一条轨里**的中间整片一起选上

        字幕带能摞好几行：锚点到这条之间隔着别的轨的块时，整片连选会把
        不想选的块一起圈进来。所以只选锚点所在这一条轨的块；点中的是
        别的轨的块时，这一下就是把选中换到那条轨上（从它起算）。
        """
        xu = int(xu)
        mao = self._miao_dian
        if mao is None or not (0 <= mao < len(self._zimu)):
            mao = xu
        if self.zimu_hang(xu) != self.zimu_hang(mao):
            # 点到别的轨了：选中换到那条轨，从这一条开始
            self._xuan_ze_dan(xu)
            self.update()
            self._xuan_le_shuo()
            return
        qi, zhi = (mao, xu) if mao <= xu else (xu, mao)
        hang = self.zimu_hang(mao)
        self._xuan_duo = [
            i for i in range(qi, zhi + 1) if self.zimu_hang(i) == hang
        ]
        self._xuan_zhong = xu
        self.update()
        self._xuan_le_shuo()

    def _xuan_le_shuo(self):
        """选完喊外面一声（Ctrl 点 / Shift 连选用）

        选到 2 条以上按"多选"发（跟框选一个信号），外面把字幕列表整批选上、
        编辑区那句写"选中了 N 个字幕"；只选到 1 条按单选发；一条不剩就发 -1。
        """
        hang = list(self._xuan_duo)
        if len(hang) >= 2:
            self.kuang_xuan.emit(hang)
        elif len(hang) == 1:
            self.xuan_zhong.emit(int(hang[0]))
        else:
            self.xuan_zhong.emit(-1)

    def quan_xuan_kuai(self):
        """Ctrl+A：时间轴上**所有轨道**的字幕块全选上

        跟框选一条路：选中一批之后喊外面，让字幕列表也整批跟着选上。
        注意别写成「只选当前这一条轨」—— Ctrl+A 就是全选，一轨一块都不落。
        """
        n = len(self._zimu)
        if n <= 0:
            return
        mu = list(range(n))
        self._xuan_duo = mu
        self._xuan_zhong = mu[-1]
        self._miao_dian = mu[0]
        self.update()
        self.kuang_xuan.emit(list(self._xuan_duo))

    def _bofangtou_qianhou_mu(self, xuan, zhi_qian):
        """选中块所在那几条轨上，播放头之前（后）的所有块下标

        之前 = 块头早于播放头；之后 = 块尾晚于播放头。播放头正压着的那一块
        两头都算（它既在播放头前开始、又在播放头后才结束）：1~9 号块、播放头
        压在 4 上 → 之前选 1 2 3 4，之后选 4 5 6 7 8 9。
        轨：只算选中块所在的那几条（选中几条轨就算几条，别的轨一块都不碰）。
        """
        if not xuan:
            return []
        hang = self._zimu_hang()
        hang_men = {hang[x] for x in xuan if 0 <= x < len(hang)}
        if not hang_men:
            return []
        # 播放头：优先问主窗口（那边记的最准），问不到才用自己这份
        ms = 0
        if callable(self.bofangtou_qu):
            try:
                ms = int(self.bofangtou_qu() or 0)
            except (TypeError, ValueError):
                ms = 0
        if not ms:
            ms = int(self._bofangtou or 0)
        chu = []
        for xu in range(len(self._zimu)):
            if hang[xu] not in hang_men:
                continue
            qi = int(self._zimu[xu][0])
            zhi = int(self._zimu[xu][1])
            if (qi < ms) if zhi_qian else (zhi > ms):
                chu.append(xu)
        return chu

    def _xuan_zimu_mu(self, mu):
        """把选中换成这一批（字幕列表 / 编辑区跟着整批选上）

        空批什么都不做：播放头在片头时「之前」一条都不剩，点了也不能把现有的
        选中冲掉。
        """
        mu = sorted(int(x) for x in (mu or []))
        if not mu:
            return False
        self._xuan_duo = mu
        self._xuan_zhong = mu[-1]
        self._miao_dian = mu[0]
        self.update()
        self._xuan_le_shuo()
        return True

    def _xuan_zheng_gui(self, g):
        """选中第 g 轨上的全部字幕块（右键「选中轨道」子菜单）

        只换选中，不动播放头、也不滚视图 —— 时间轴和字幕列表停在原处，
        整轨的字幕块直接变选中状态。
        """
        hang = self._zimu_hang()
        mu = [i for i, h in enumerate(hang) if int(h) == int(g)]
        if not mu:
            return False
        return self._xuan_zimu_mu(mu)

    def gundong_dao_hang(self, hang):
        """竖向把第 hang 行滚进"看得见的那几行"里（已经在视野里就不动）

        滚到哪儿也是整行：目标在上方就对齐到最上一行，在下方就对到最下一行，
        不会出现半行。
        """
        hang = int(hang)
        ke = self._kejian_hang_shu()
        fan = self._gun_fanwei()
        shang = int(self._hang_gun)
        if shang <= hang <= shang + ke - 1:
            return
        xin = hang if hang < shang else hang - ke + 1
        self.shezhi_hang_gun(max(0, min(xin, fan)))

    def gundong_dao_zimu(self, xu):
        """把第 xu 段滚进视野（只动视图，不动播放头）

        这块的起点已经在视野里就什么都别做 —— 贴着屏幕边缘、尾巴探出去一点
        的那种块本来就在眼前，再按"整块要装得下"去判，就会把它拽到正中间，
        看着就是"块自己乱跑"。只有起点也在视野外（比如在右侧列表里选了很后
        面的一条）才真滚过去。
        """
        if not (0 <= int(xu) < len(self._zimu)):
            return
        # 竖向：这条要是摆在被滚上去 / 滚下去看不见的那几行，先把轨道滚回来
        hang = self._zimu_hang()
        if int(xu) < len(hang):
            self.gundong_dao_hang(hang[int(xu)])
        qi, zhi, _w = self._zimu[int(xu)]
        ke = self._keshi_ms()
        if ke > 0 and self._shi_ms <= int(qi) < self._shi_ms + ke:
            return
        self.gundong_dao_ms(qi, int(zhi) - int(qi))

    def gundong_dao_ms(self, qi_ms, chang_ms=0):
        """让 [qi_ms, qi_ms+chang_ms] 这段落在视野里；已经在视野里就不动"""
        ke = self._keshi_ms()
        if ke <= 0 or self._shichang <= 0:
            return
        qi_ms = int(qi_ms)
        jie = qi_ms + max(0, int(chang_ms))
        if qi_ms >= self._shi_ms and jie <= self._shi_ms + ke:
            return
        if jie - qi_ms <= ke:
            # 这一段装得下：摆中间
            zhong = (qi_ms + jie) / 2.0
            self._shi_ms = int(round(zhong - ke / 2.0))
        else:
            # 比视野还长：对齐段首，左边留一点余量
            self._shi_ms = qi_ms - int(round(ke * 0.1))
        self._qia_zheng()
        self._huatu_huancun = None
        self.shitu_bian.emit()
        self.update()

    # ---- 外部接口 ----
    def shezhi_shichang(self, ms):
        self._shichang = max(0, int(ms or 0))
        self._beishu = 1.0
        self._shi_ms = 0
        self._huatu_huancun = None
        self.shitu_bian.emit()
        self.update()

    def _bofangtou_zai_kuai(self):
        """播放头现在压在哪几块上（只给"要不要整条重画"用）

        画的时候不靠它 —— 那边直接看 _bofangtou 实时判断；这个只用来发现
        "进 / 出块"这个时刻。半开区间，跟画的时候一个口径。
        """
        t = self._bofangtou
        return tuple(
            xu
            for xu, (qi, zhi, _wen) in enumerate(self._zimu)
            if min(int(qi), int(zhi)) <= t < max(int(qi), int(zhi))
        )

    def shezhi_bofangtou(self, ms, gensui=True):
        if self._tuodong:
            # 正在用鼠标拖播放头：这时候只认鼠标位置。
            # 外面（帧回调定时器 / 异步定位回来的结果）还在不停回写位置，
            # 跟鼠标一抢，播放头就在原地来回抖，所以拖动期间一律不理。
            return
        self._nuo_bofangtou(ms, gensui)

    def _nuo_bofangtou(self, ms, gensui=True):
        """把播放头挪到 ms 并重画

        播放头只挪一点点的时候，只重画它扫过的那一条窄带，不整条时间轴重绘
        （拖动的时候每挪一个像素就调一次，整条重绘会卡）。
        """
        jiu_x = self._ms_to_x(self._bofangtou)
        jiu_shi = self._shi_ms
        self._bofangtou = max(0, min(int(ms or 0), self._shichang or int(ms or 0)))
        if gensui and self._beishu > 1.0:
            # 实时滚动开着 + 正在播（而且这会儿不是拿鼠标在拖）：播放头锁在视口
            # 正中间；其余时候还是老规矩 —— 跑出视野才挪一屏
            if (
                self._shishi_gun
                and self._zai_bofang
                and not (self._tuodong or self._kuaisu)
            ):
                self._suoding_bofangtou()
            else:
                self._gensui_bofangtou()
        xin_x = self._ms_to_x(self._bofangtou)
        if self._tuodong or self._kuaisu:
            # 鼠标正拖着播放头：只擦播放头扫过的那一条窄带。
            # 这里特意不算"播放头压着哪一块"（那要扫一遍所有字幕块），
            # 也不整条重绘 —— 鼠标一快就会频繁整条重绘，播放头就落在
            # 鼠标后头，看着完全不跟手。块上的描边高亮等松手再统一刷。
            self.update(
                min(jiu_x, xin_x) - 10, 0, abs(xin_x - jiu_x) + 20,
                self.height(),
            )
            return
        xin_zai = self._bofangtou_zai_kuai()
        if xin_zai != self._zai_kuai:
            # 播放头进 / 出了哪块：那块的描边要换色，窄带擦不干净 —— 整条重画
            self._zai_kuai = xin_zai
            self.update()
        elif self._shi_ms != jiu_shi:
            self.update()               # 视图跟着滚了，整条重画
        elif xin_x != jiu_x:
            # 播放头只挪了一点点：只重画它扫过的那一条窄带，别整条时间轴重绘。
            # 两边余量给够 10 像素：免得线宽和抗锯齿的残影擦不干净。
            self.update(
                min(jiu_x, xin_x) - 10, 0, abs(xin_x - jiu_x) + 20,
                self.height(),
            )
        else:
            self.update()

    def bofangtou_ms(self):
        """播放头现在停在哪一毫秒"""
        return int(self._bofangtou)

    def shezhi_kuaisu_hua(self, kai):
        """外面（视频下方那条进度条）正按着拖播放头：这期间只画窄带

        不然进度条一拖，时间轴整条来回重绘，播放头就跟不上手。
        进出这个状态各重画一次：把"正播到哪块"的红圈擦掉 / 补回来。
        """
        self._kuaisu = bool(kai)
        self.update()

    def shezhi_fps(self, fps):
        try:
            self._fps = max(0.0, float(fps or 0.0))
        except (TypeError, ValueError):
            self._fps = 0.0
        self.update()

    def shezhi_bo_tishi(self, wenben):
        """波形那行的提示 / 进度

        外面一共调三次：
          · 打开视频时「正在解析音频…」→ 开始解析，画进度条
          · 解完了给空串 → 进度条收掉，原地闪一下「波形就绪」
          · 出错给「没有波形：…」→ 进度条收掉，只留错误提示
        """
        wenben = str(wenben or "")
        self._bo_tishi = wenben
        if "正在解析" in wenben:
            self._bo_wancheng = ""
            self._bo_wancheng_ji.stop()
        else:
            self._bo_zhengzai = False
            self._bo_wancheng = "波形就绪" if not wenben else ""
            if self._bo_wancheng:
                self._bo_wancheng_ji.start()
        self._huatu_huancun = None
        self.update()

    def _bo_wancheng_wan(self):
        """「波形就绪」闪完收掉"""
        self._bo_wancheng = ""
        self.update()

    # ---- 波形数据 ----
    def zhunbei_bofang(self, zong_ge):
        """按视频长度先开好波形缓冲区"""
        zong_ge = max(16, int(zong_ge))
        self._bo_max = np.zeros(zong_ge, dtype=np.int16)
        self._bo_min = np.zeros(zong_ge, dtype=np.int16)
        self._bo_you = 0
        self._bo_zong = zong_ge             # 进度条按这个算百分比
        self._bo_zhengzai = True            # 开始解析：画进度条
        self._bo_wancheng = ""
        self._bo_wancheng_ji.stop()
        self._huatu_huancun = None
        self.update()

    def qingkong_bofang(self):
        self._bo_max = np.zeros(0, dtype=np.int16)
        self._bo_min = np.zeros(0, dtype=np.int16)
        self._bo_you = 0
        self._bo_zong = 0
        self._bo_zhengzai = False
        self._bo_wancheng = ""
        self._bo_wancheng_ji.stop()
        self._huatu_huancun = None
        self.update()

    def tianjia_bofang(self, ge_hao, mx, mn):
        ge_hao = max(0, int(ge_hao))
        xu = ge_hao + len(mx)
        if xu > len(self._bo_max):
            kuan = max(xu, len(self._bo_max) * 2, 16)
            a = np.zeros(kuan, dtype=np.int16)
            a[: len(self._bo_max)] = self._bo_max
            self._bo_max = a
            b = np.zeros(kuan, dtype=np.int16)
            b[: len(self._bo_min)] = self._bo_min
            self._bo_min = b
        self._bo_max[ge_hao:xu] = mx
        self._bo_min[ge_hao:xu] = mn
        self._bo_you = max(self._bo_you, xu)
        self._huatu_huancun = None
        # 解析音频时会一段接一段地送进来，不必每段都重绘整条时间轴，
        # 否则解析那十几秒里主线程全在画画，画面跟着掉帧。
        xian = time.perf_counter()
        if xian - self._shangci_shuaxin >= 0.2:
            self._shangci_shuaxin = xian
            self.update()

    def man_liang_cheng(self):
        """画波形时的满量程幅值（这条视频自己的响度）

        按 32768 满刻度画，动画片、录屏这类音量偏低的片源会缩成细细
        一条线；改用本条视频自己的响度当满量程，波形才能像音频软件
        那样撑满整条带子。取 99.5% 分位而非最大值：个别爆音（爆炸、
        拍手）不会把整条波形压扁。放大封顶 16 倍（2048），免得全程
        近乎无声的片子把底噪放大成一片假波形。
        """
        if self._bo_you <= 0:
            return 32768.0
        if self._bo_cankao is not None and self._bo_cankao[0] == self._bo_you:
            return self._bo_cankao[1]
        zhi = np.concatenate([
            np.abs(self._bo_max[: self._bo_you].astype(np.int32))[::16],
            np.abs(self._bo_min[: self._bo_you].astype(np.int32))[::16],
        ])
        can = float(np.percentile(zhi, 99.5)) if zhi.size else 32768.0
        can = max(can, 2048.0)
        self._bo_cankao = (self._bo_you, can)
        return can

    # ---- 缩放 / 平移 ----
    def beishu(self):
        return self._beishu

    def shezhi_beishu(self, bei, ding_wei_ms=None):
        """设置放大倍数；ding_wei_ms 是希望原地不动的时间点（默认拿播放头）"""
        bei = max(1.0, min(float(SUOFANG_ZUIDA), float(bei or 1.0)))
        if abs(bei - self._beishu) < 1e-9:
            return
        if ding_wei_ms is None:
            ding_wei_ms = self._bofangtou
        quan = self._keshi_ms()
        bi = 0.5
        if quan > 0:
            bi = (float(ding_wei_ms) - self._shi_ms) / float(quan)
            bi = max(0.0, min(1.0, bi))
        self._beishu = bei
        ke = self._keshi_ms()
        self._shi_ms = int(round(float(ding_wei_ms) - bi * ke))
        self._qia_zheng()
        self._huatu_huancun = None
        self.shitu_bian.emit()
        self.update()

    def shezhi_shitu_bili(self, bi):
        """按 0~1 的比例左右平移（滚动条用）"""
        bi = max(0.0, min(1.0, float(bi or 0.0)))
        self._shi_ms = int(round(bi * self._shi_shangxian()))
        self._qia_zheng()
        self._huatu_huancun = None
        self.update()

    def shitu_bili(self):
        xian = self._shi_shangxian()
        if xian <= 0:
            return 0.0
        return max(0.0, min(1.0, self._shi_ms / float(xian)))

    def _keshi_ms(self):
        if self._shichang <= 0:
            return 0
        return max(1, int(round(self._shichang / max(1.0, self._beishu))))

    def _shi_shangxian(self):
        return max(0, self._shichang - self._keshi_ms())

    def _qia_zheng(self):
        self._shi_ms = max(0, min(int(self._shi_ms), self._shi_shangxian()))

    def _gensui_bofangtou(self):
        """播放头跑出视野时把视图挪过去"""
        ke = self._keshi_ms()
        if ke <= 0:
            return
        if (
            self._bofangtou < self._shi_ms
            or self._bofangtou > self._shi_ms + ke
        ):
            self._shi_ms = self._bofangtou - int(round(ke * self.GENSUI_BI))
            self._qia_zheng()
            self._huatu_huancun = None
            self.shitu_bian.emit()

    def shezhi_shishi_gun(self, kai):
        """「时间轴实时滚动」开关（照 ARC）：开着 = 播放时播放头定在视口中间、轴往左滚"""
        self._shishi_gun = bool(kai)
        self.update()

    def shezhi_zai_bofang(self, zai):
        """外面告诉的：现在在播还是在暂停（实时滚动只在播的时候生效）"""
        zai = bool(zai)
        qian = self._zai_bofang
        self._zai_bofang = zai
        if qian and not zai:
            # 一停下来接着把剩下的缩略图抽完（播放中不抽，见 _suolvetu_tan）
            self._suolvetu_deng.start()
        elif zai and not qian:
            # 一开播就把抽帧停掉：抽帧是整片撒网，跟播放抢 CPU 会卡
            self._suolvetu_ting_xian()

    def _suoding_bofangtou(self):
        """照 ARC：把播放头摆在视口正中间 —— 播放头看着不动，是时间轴在往左走

        只有放大到一屏装不下整条视频时才有区别（1 倍铺满时整条都在视野里，
        播放头本来就跑不出画面）。
        """
        ke = self._keshi_ms()
        if ke <= 0:
            return
        jiu = self._shi_ms
        self._shi_ms = int(round(self._bofangtou - ke / 2.0))
        self._qia_zheng()
        if self._shi_ms != jiu:
            self._huatu_huancun = None
            self.shitu_bian.emit()

    # ---- 坐标换算 ----
    def _guidao_qu(self):
        """轨道区（刻度尺下面那一大片）

        左边让出 GUIDAO_KAIGUAN_KUAN 那么窄一条，专门放"开关轨道"的眼睛 ——
        波形、字幕带都从眼睛右边开始，鼠标坐标换算也跟着一起让。
        顶上开着「显示缩略图」时先让出 SUOLVETU_GAO 那么高给缩略图条，
        字幕带 / 波形都从它下面开始 —— 缩略图不压在字幕块底下（字幕块是不
        透明的，压底下等于白抽）。
        """
        zuo = self.ZUO_PAD + self.GUIDAO_KAIGUAN_KUAN
        ding = self.CHIDU_GAO + 6
        gao = max(0, self.height() - ding - self.XIA_PAD)
        if self._suolvetu_yao():
            ding += self.SUOLVETU_GAO
            gao = max(0, gao - self.SUOLVETU_GAO)
        return QtCore.QRect(
            zuo,
            ding,
            max(0, self.width() - zuo - self.ZUO_PAD),
            gao,
        )

    def _suolvetu_yao(self):
        """缩略图条要不要占地方：开着 + 有片子 + 挤掉这一条之后字幕带还看得清"""
        if not self._suolvetu_kai or not self._suolvetu_lujing:
            return False
        if self._shichang <= 0:
            return False
        gao = self.height() - self.CHIDU_GAO - 6 - self.XIA_PAD
        return gao - self.SUOLVETU_GAO >= self.SUOLVETU_ZUI_XIAO_GAO

    def _suolvetu_qu(self):
        """缩略图条占的那一条（轨道区正上方，横向跟轨道区一样宽）"""
        if not self._suolvetu_yao():
            return QtCore.QRect()
        qu = self._guidao_qu()
        return QtCore.QRect(
            qu.left(), qu.top() - self.SUOLVETU_GAO, qu.width(), self.SUOLVETU_GAO
        )

    def _suolvetu_kai_qu(self):
        """左上角那个「显示 / 隐藏缩略图」的小按钮：位置固定，不跟着缩略图条显隐跑"""
        return QtCore.QRect(
            self.ZUO_PAD,
            4,
            max(16, self.GUIDAO_KAIGUAN_KUAN - 6),
            max(16, self.CHIDU_GAO - 8),
        )

    def _hua_suolvetu_kai(self, huabi):
        """画那个小按钮：开着是实心蓝底，关掉变灰底 + 一道斜杠（跟开关轨道一个意思）"""
        c = _ys()
        ju = self._suolvetu_kai_qu()
        kai = bool(self._suolvetu_kai)
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
        huabi.setPen(QtGui.QPen(QtGui.QColor(c["biankuang"]), 1))
        huabi.setBrush(
            QtGui.QBrush(QtGui.QColor(c["zhuse"] if kai else c["mian"]))
        )
        huabi.drawRoundedRect(ju.adjusted(0, 0, -1, -1), 3, 3)
        ziti = huabi.font()
        ziti.setPointSize(7)
        ziti.setBold(True)
        huabi.setFont(ziti)
        huabi.setPen(QtGui.QColor(c["wenzi"] if kai else c["wenzi_ci"]))
        huabi.drawText(ju, Qt.AlignCenter, "图")
        if not kai:
            huabi.setPen(QtGui.QPen(QtGui.QColor(c["wenzi_ci"]), 1))
            huabi.drawLine(
                ju.left() + 3, ju.bottom() - 3, ju.right() - 3, ju.top() + 3
            )
        huabi.restore()

    # ---- 缩略图 ----
    def shezhi_shipin_lujing(self, lu):
        """外面换了片子（或只开字幕、根本没片子）就调这儿：旧图全丢，重新抽"""
        lu = str(lu or "")
        if lu == self._suolvetu_lujing:
            return
        self._suolvetu_qing()
        self._suolvetu_lujing = lu
        self._suolvetu_hao += 1        # 换了世代：还在跑的那批结果一律作废
        self._jing_huancun = None
        self.update()
        self._suolvetu_deng.start()

    def shezhi_suolvetu(self, kai):
        """开 / 关「显示缩略图」：关掉后高度立刻收回去，也不再抽帧

        关掉时**不清已抽的图**（只停线程）：再打开时整条缩略图原样回来，
        不用重抽一遍 —— 否则每次开关都是一次"重新加载"，能看出来。
        """
        kai = bool(kai)
        if kai == self._suolvetu_kai:
            return
        self._suolvetu_kai = kai
        _cun_suolvetu(kai)
        self._jing_huancun = None
        if kai:
            self.update()
            self._suolvetu_deng.start()
        else:
            self._suolvetu_deng.stop()
            self._suolvetu_ting_xian()
            self.update()

    def suolvetu_kai(self):
        return bool(self._suolvetu_kai)

    def suolvetu_ting(self):
        """外面关窗时叫一声：先把抽帧线程停了，别让它在关窗后背着一路解码"""
        self._suolvetu_deng.stop()
        self._suolvetu_qing()
        # 关窗了就没有"后台慢慢退"的余地：这儿必须真等到它退干净
        for xian in list(self._suolvetu_gu):
            xian.wait(2000)
            if xian.isFinished():
                xian.deleteLater()
        self._suolvetu_gu.clear()

    def _suolvetu_ting_xian(self):
        """把手上这几路抽帧叫停（不清图）：先都举牌，再挨个等一小会儿

        等得很短：一路可能正解着一串，硬等会把界面拖住。等不到的就记进
        「还没退干净的」，让它在后台自己退出、自己收尸 —— 抽帧线程每解一张
        都会看一眼举牌，退得很快。
        """
        xian_lie = self._suolvetu_xian
        self._suolvetu_xian = []
        if not xian_lie:
            return
        for xian in xian_lie:
            xian.jiao_ting()
        for xian in xian_lie:
            if xian.wait(120):
                xian.deleteLater()
            else:
                self._suolvetu_gu.append(xian)
                xian.finished.connect(self._suolvetu_gu_wan)

    def _suolvetu_gu_wan(self):
        """没退干净的线程退出来了：从名单里摘掉、销毁"""
        xian = self.sender()
        if xian is None:
            return
        if xian in self._suolvetu_gu:
            self._suolvetu_gu.remove(xian)
        xian.deleteLater()

    def _suolvetu_qing(self):
        """清掉整片缩略图、把正在跑的抽帧线程都叫停（换片子走这儿）"""
        self._suolvetu_tu.clear()
        self._suolvetu_huai.clear()
        self._suolvetu_ting_xian()

    def _ge_kuan(self):
        """一格多宽：正好一张 16:9 的图，一格挨一格，中间不留缝"""
        gao = self.SUOLVETU_GAO - 6
        return max(16, int(round(gao * 16 / 9.0)))

    def _suolvetu_ge_lie(self):
        """这一屏的格子：[(左边界x, 时刻ms), ...]，外加「一格多少毫秒」

        时刻对齐到固定的时间网格（不是按屏幕左边算），所以横向滚一下
        格子不会全体变号 —— 一格该配哪张图是定死的，不用重算。
        """
        qu = self._suolvetu_qu()
        kuan = self._ge_kuan()
        if qu.isEmpty():
            return [], kuan, 0
        ke = self._keshi_ms()
        if qu.width() <= 0 or ke <= 0:
            return [], kuan, 0
        bu = max(100, int(round(ke * kuan / float(qu.width())) / 100) * 100)
        ms0 = self._x_to_ms(qu.left(), xifu=False)
        i = int(math.floor(float(ms0) / bu))
        lie = []
        while True:
            ms = i * bu
            x = self._ms_to_x(ms)
            if x >= qu.right() or len(lie) > 500:
                break
            lie.append((x, ms))
            i += 1
        return lie, kuan, bu

    def _suolvetu_jian(self):
        """缩略图隔多久一张：全片就想留这么多张，间隔按片长摊开"""
        if self._shichang <= 0:
            return 0
        return max(self.SUOLVETU_JIAN_MS, int(self._shichang / self.SUOLVETU_ZUI_DUO))

    def _suolvetu_tan(self):
        """缺哪张抽哪张：全片一次性排完，几路并行铺满

        缩略图只是看个大概，所以全片就固定这么多张，**抽完就定死**：
        滚动、缩放、开关都不重抽 —— 图一直躺在内存里，滚到哪儿都是现成的，
        不会出现"又刷一遍"。开头没抽完的那一下按离视图近的先来。
        播放中不抽（跟播放抢 CPU 会卡），暂停后接着把剩下的补齐。
        """
        if not self._suolvetu_yao() or self._suolvetu_xian:
            return
        if self._zai_bofang:
            return
        if len(self._suolvetu_gu) >= self.SUOLVETU_BING * 2:
            # 上一批还在后台慢慢退：别再叠新的，隔一会儿再来看
            QtCore.QTimer.singleShot(300, self._suolvetu_tan)
            return
        jian = self._suolvetu_jian()
        if jian <= 0:
            return
        man = int(self._shichang / jian) + 1
        if len(self._suolvetu_tu) >= man:
            return
        # 全片该有的时刻，按离当前视图中心的远近排：眼前的先来
        zhong = self._shi_ms + self._keshi_ms() // 2
        lie = [i * jian for i in range(man)]
        lie = [
            ms
            for ms in lie
            if ms not in self._suolvetu_tu and ms not in self._suolvetu_huai
        ]
        lie.sort(key=lambda ms: abs(ms - zhong))
        if not lie:
            return
        gao = self.SUOLVETU_GAO - 6
        kuan = self._ge_kuan()
        kong_lu = min(self.SUOLVETU_BING, max(1, len(lie)))
        # 每路一段连着的时刻：一路一次定位就能顺着抽一串，不用一张一张 seek
        kuai = max(1, (len(lie) + kong_lu - 1) // kong_lu)
        for i in range(0, len(lie), kuai):
            yi_duan = lie[i : i + kuai]
            xian = _SuolvetuXiancheng(
                self._suolvetu_hao,
                self._suolvetu_lujing,
                [(ms, ms) for ms in yi_duan],
                kuan,
                gao,
                self,
            )
            xian.chu_tu.connect(self._shoudao_suolvetu, Qt.QueuedConnection)
            xian.finished.connect(self._suolvetu_xian_wan)
            self._suolvetu_xian.append(xian)
            xian.start()

    def _shoudao_suolvetu(self, dai_hao, ms, _zhen_ms, tu):
        """收到一张：进缓存；重画攒一下，别一张一刷"""
        if int(dai_hao) != self._suolvetu_hao:
            return
        self._suolvetu_tu[int(ms)] = tu
        if not self._suolvetu_hua.isActive():
            self._suolvetu_hua.start()

    def _suolvetu_xian_wan(self):
        """一路跑完：放掉它；全退完了就对账，把没出来的记成坏帧（别反复重试）"""
        xian = self.sender()
        if xian not in self._suolvetu_xian:
            return          # 已经被换片子 / 关窗那边清掉了，别动新线程的位置
        self._suolvetu_xian.remove(xian)
        xian.deleteLater()
        if self._suolvetu_xian:
            return
        jian = self._suolvetu_jian()
        man = int(self._shichang / jian) + 1 if jian > 0 else 0
        for i in range(man):
            ms = i * jian
            if ms not in self._suolvetu_tu:
                self._suolvetu_huai.add(ms)
        if not self._zai_bofang:
            QtCore.QTimer.singleShot(0, self._suolvetu_tan)

    @staticmethod
    def _zui_jin(you, ms):
        """已排好序的时刻表里，离 ms 最近的那个"""
        i = bisect.bisect_left(you, ms)
        if i <= 0:
            return you[0]
        if i >= len(you):
            return you[-1]
        return you[i] if (you[i] - ms) < (ms - you[i - 1]) else you[i - 1]

    @staticmethod
    def _hua_chongman(huabi, ju, tu):
        """把一张图按比例裁满这一格（不留黑边、不把人拉扁）"""
        tw, th = ju.width(), ju.height()
        iw, ih = tu.width(), tu.height()
        if tw <= 0 or th <= 0 or iw <= 0 or ih <= 0:
            return
        if iw * th >= tw * ih:          # 图比格子更宽：左右裁
            sw = max(1, min(iw, int(round(ih * tw / float(th)))))
            sx = max(0, (iw - sw) // 2)
            yuan = QtCore.QRect(sx, 0, sw, ih)
        else:                           # 图比格子更高：上下裁
            sh = max(1, min(ih, int(round(iw * th / float(tw)))))
            sy = max(0, (ih - sh) // 2)
            yuan = QtCore.QRect(0, sy, iw, sh)
        huabi.drawImage(ju, tu, yuan)

    def _hua_suolvetu(self, huabi):
        """把抽好的图贴到那条带里，一格紧挨一格铺满

        画在实时层：静层里只有这条带子的底色，图一张张盖上去 —— 新图出来时
        只重画这一小块。每格取「时间上最近的那张」，所以不管滚到哪、放多大，
        都有图，不存在"这一格还没抽到"。还没抽完之前只画个暗格。
        """
        qu = self._suolvetu_qu()
        if qu.isEmpty():
            return
        c = _ys()
        gao = self.SUOLVETU_GAO - 6
        lie, kuan, _bu = self._suolvetu_ge_lie()
        you = sorted(self._suolvetu_tu)
        kong = QtGui.QColor(c["bo_di"]).lighter(140)
        huabi.save()
        huabi.setClipRect(qu)
        huabi.setPen(Qt.NoPen)
        for x, ms in lie:
            ju = QtCore.QRect(x, qu.top() + 3, min(kuan, qu.right() - x + 1), gao)
            tu = self._suolvetu_tu.get(self._zui_jin(you, ms)) if you else None
            if tu is None:
                huabi.fillRect(ju, kong)
            else:
                self._hua_chongman(huabi, ju, tu)
        huabi.restore()

    def _ms_to_x(self, ms):
        qu = self._guidao_qu()
        ke = self._keshi_ms()
        if ke <= 0 or qu.width() <= 0:
            return qu.left()
        bi = (float(ms) - self._shi_ms) / float(ke)
        return int(round(qu.left() + bi * qu.width()))

    def _x_to_ms(self, x, xifu=True):
        """横坐标 -> 毫秒

        xifu=True 时把结果吸附到帧格上（定位用，保证落在整帧）；
        正在拖动播放头时用 False —— 拖的时候要跟手，吸附会让播放头
        一格一格往外蹦，看着就是抖。
        """
        qu = self._guidao_qu()
        ke = self._keshi_ms()
        if qu.width() <= 0 or ke <= 0:
            return 0
        bi = (x - qu.left()) / float(qu.width())
        ms = self._shi_ms + bi * ke
        ms = int(round(max(0.0, min(float(self._shichang), ms))))
        if xifu and self._fps > 0:
            jian = 1000.0 / self._fps
            ms = int(round(round(ms / jian) * jian))
        return max(0, min(ms, self._shichang))

    def _xuan_buchang(self):
        qu = self._guidao_qu()
        ke = self._keshi_ms()
        if self._shichang <= 0 or qu.width() <= 0 or ke <= 0:
            return 1
        mubiao = (ke / 1000.0) * 96.0 / qu.width()
        for bu in self._BUCHANG_MIAO:
            if bu >= mubiao:
                return bu
        return self._BUCHANG_MIAO[-1]

    # ---- 绘制 ----
    def paintEvent(self, event):
        qu = self._guidao_qu()
        huabi = QtGui.QPainter(self)
        # 先贴静层：背景、波形、刻度、字幕块、重叠标记这些不跟鼠标走的东西，
        # 全在这张现成的图里（Qt 只合成要擦的那一小块，所以擦一条窄带就只贴一条）
        huabi.drawPixmap(0, 0, self._jing_tu())
        # 缩略图那条带：图本身画在实时层（新图出来只重画这一块），
        # 静层里只有一个底色。抽帧是防抖发起的，视图 / 播放头一动就重新看缺不缺。
        self._hua_suolvetu(huabi)
        self._suolvetu_deng.start()
        # 再画实时层：提取中「正在讲的那一段」、播放头、它正压着的那块、
        # 鼠标悬停的高亮、吸附线、鼠标处的时间线
        # 字幕相关的这几层也裁在轨道区里（跟静层一个道理，别露到下面去）
        huabi.save()
        huabi.setClipRect(qu)
        self._hua_jinxing(huabi, qu)
        self._hua_kuai_zai(huabi, qu)
        self._hua_xuan_lv(huabi, qu)
        self._hua_xuanfu_zimu(huabi, qu)
        huabi.restore()
        self._hua_bofangtou(huabi, qu)
        self._hua_xifu(huabi, qu)
        self._hua_xuanfu(huabi)
        self._hua_xuan_kuang(huabi)
        huabi.save()
        huabi.setClipRect(qu)
        self._hua_jian_qu(huabi, qu)
        huabi.restore()
        # 左上角那个显示 / 隐藏缩略图的小按钮：画在最上面，别被刻度盖掉
        self._hua_suolvetu_kai(huabi)
        huabi.end()

    def shezhi_jian_qu(self, qi_ms=None, zhi_ms=None):
        """按住 J 时那条建块预览范围（起止毫秒）；两个都给 None = 清掉

        只管画：真建块在窗口那边松手时做（见 _j_qu_song）。
        """
        if qi_ms is None or zhi_ms is None:
            if self._jian_qu is None:
                return
            self._jian_qu = None
            self._j_tuo = False
            self.update()
            return
        a, b = int(qi_ms), int(zhi_ms)
        if b < a:
            a, b = b, a
        if self._jian_qu == (a, b):
            return
        self._jian_qu = (a, b)
        self.update()

    def _jian_qu_hang(self, qi, zhi):
        """这条范围将来落在第几行（0 起）：哪一轨空着就挑哪一轨

        跟窗口建块那条路（_kong_hang_wei）是一套规矩：1→2→… 顺次找"这一刻
        没有块"的轨，全占着就回卷。预览只按一行高画 —— 以前按整条字幕带的
        高度画，摞了几轨预览就撑几轨，看着像一次要建好几条。
        """
        hang = self._zimu_hang()
        zhan = set()
        chong = 0
        for xu, (a, b, _w) in enumerate(self._zimu):
            if b <= qi or a >= zhi:
                continue
            chong += 1
            zhan.add(hang[xu] if xu < len(hang) else 0)
        for h in range(self.ZIMU_HANG_ZUIDA):
            if h in self._yin_hang:
                continue            # 关掉的轨道不往里落
            if h not in zhan:
                return h
        return chong % max(1, self.ZIMU_HANG_ZUIDA)

    def _hua_jian_qu(self, huabi, qu):
        """按住 J 拉范围时那条虚线框：只占将来落地的那一行，淡橘色 + 虚线边 + 秒数

        跟框选那个框分开放：框选是"挑块"（主题蓝细边），这个是"要在这儿建
        一块新的"——用橘黄 #F07427，还没落定的时候一眼就跟已经存在的蓝字幕块
        区分开。
        """
        if self._jian_qu is None or self._shichang <= 0:
            return
        qi, zhi = self._jian_qu
        x1 = self._ms_to_x(qi)
        x2 = self._ms_to_x(zhi)
        if x2 < x1:
            x1, x2 = x2, x1
        if x2 - x1 < 3:
            x2 = x1 + 3
        tiao = self._zimu_qu(qu)
        # 只画一行，高度就是"现在每行多高"（带高 / 现在几行）——不跟着新行号缩水。
        # 挑中的那一行要是还没露出来（比如两轨都占着、要落第三行），就贴着带子
        # 往下画，看着就是"这条会掉到下一轨"，大小跟已经在的蓝块一模一样。
        hangshu = max(1, self._zimu_hang_shu())
        mei_hang = tiao.height() / float(hangshu)
        hang = self._jian_qu_hang(qi, zhi)
        top = tiao.top() + int(round(hang * mei_hang))
        gao = max(2, int(round(mei_hang)))
        ju = QtCore.QRect(x1, top, max(1, x2 - x1), gao)
        ju = ju.intersected(self.rect())
        if ju.width() <= 0 or ju.height() <= 0:
            return
        se = QtGui.QColor(JIAN_QU_YANSE)
        tian = QtGui.QColor(se)
        tian.setAlpha(70)
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, False)
        huabi.fillRect(ju, tian)
        huabi.setPen(QtGui.QPen(se, 2, Qt.DashLine))
        huabi.setBrush(Qt.NoBrush)
        huabi.drawRect(ju)
        # 框够宽才写秒数，窄了写字糊成一团
        if ju.width() >= 56:
            ziti = huabi.font()
            ziti.setPointSize(8)
            huabi.setFont(ziti)
            huabi.setPen(QtGui.QColor(_ys()["wenzi"]))
            huabi.drawText(
                ju.adjusted(6, 0, -6, 0),
                Qt.AlignVCenter | Qt.AlignLeft,
                "%.2f 秒" % ((zhi - qi) / 1000.0),
            )
        huabi.restore()

    def _hua_xuan_kuang(self, huabi):
        """框选时那个框：淡蓝填一层 + 主题色细边（照 ARC，画在最上面）"""
        if self._kuang is None or not self._kuang["dong"]:
            return
        se = QtGui.QColor(_ys()["zhuse"])
        tian = QtGui.QColor(se)
        tian.setAlpha(48)               # 底下一层淡淡的，字幕块还看得清
        huabi.setPen(QtGui.QPen(se, 1))
        huabi.setBrush(tian)
        huabi.drawRect(self._kuang_ju())
        huabi.setBrush(Qt.NoBrush)

    def _hua_bo_jindu(self, huabi, bo, c):
        """波形带中间那条解析进度：解到几成就填几成，解完写「波形就绪」

        进度按「已解格数 / 一共要解几格」算 —— 一共几格在 zhunbei_bofang
        里照视频长度算好了（每格 BO_HAO_MIAO 毫秒），跟 ffmpeg 这一下送出
        了多少无关，所以能一路走到 100%，不用去 CMD 看日志。
        """
        zong = max(1, int(self._bo_zong))
        if self._bo_wancheng:
            bili = 1.0
            shuo = self._bo_wancheng
        else:
            bili = min(1.0, self._bo_you / float(zong))
            shuo = f"正在解析音频 {int(round(bili * 100))}%"
        gao = 26
        kuan = max(220, min(460, bo.width() // 3))
        jing = QtCore.QRectF(
            bo.center().x() - kuan / 2.0,
            bo.center().y() - gao / 2.0,
            kuan,
            gao,
        )
        # 照「字号 N」那个浮标做：黑底 + 白字，整块不透明，压在白波形带上
        # 也一眼看得清。进度是块里一条绿从左往右长；整体形状走裁剪，所以
        # 长到一半时右端是平的，外框不会跟着变圆。
        kuang = QtGui.QPainterPath()
        kuang.addRoundedRect(jing, 4.0, 4.0)
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)   # 圆角才不毛
        huabi.setPen(Qt.NoPen)
        huabi.setBrush(QtGui.QColor(c["wenzi"]))          # 黑底
        huabi.drawPath(kuang)
        if bili > 0:
            huabi.setClipPath(kuang)
            huabi.setBrush(QtGui.QColor(c["qing"]))       # 已经解好的部分
            huabi.drawRect(
                QtCore.QRectF(
                    jing.left(), jing.top(), jing.width() * bili, gao
                )
            )
        huabi.restore()
        # 白字：黑底白字本来就清楚。这里用 drawText 而不是画路径 —— 路径走的是
        # 图形绘制、不带字体抗锯齿，字会发虚（上面那版就是），drawText 走系统
        # 字体渲染，边缘才实。
        jiu_ziti = huabi.font()
        ziti = QtGui.QFont(jiu_ziti)
        ziti.setPixelSize(16)
        ziti.setBold(True)
        huabi.setFont(ziti)
        huabi.setPen(QtGui.QColor(c["beijing2"]))
        huabi.drawText(jing, Qt.AlignCenter, shuo)
        huabi.setFont(jiu_ziti)

    def _jing_tu(self):
        """整条轨道的"静层"：背景 + 波形 + 刻度 + 字幕块 + 重叠标记 + 波形把手

        这些东西每画一遍都要几十毫秒（几千块得一块块画、重叠区间得整个重算
        一遍），可它们只在"视图挪了 / 字幕改了 / 尺寸变了 / 播放头换了块"的
        时候才变。所以合成一张图存起来，重绘时只贴这张图；播放头、悬停高亮、
        吸附线这些跟着鼠标每一动都在变的东西，才实时盖在上面。
        """
        qu = self._guidao_qu()
        key = (
            self._jing_ban,                 # 字幕数据（内容 / 起止 / 摆第几行）改过
            self._shi_ms,                   # 视图左边界
            self._keshi_ms(),               # 一屏铺多少毫秒（= 缩放倍率）
            self._shichang,
            self._fps,
            self.width(),
            self.height(),
            self._bo_you,                   # 波形解到第几格
            self._bo_zhengzai,              # 正在解析：带中间那条进度条
            self._bo_wancheng,              # 解完闪的「波形就绪」
            self._bo_fangda,
            self._bo_tishi,
            self.man_liang_cheng(),
            self._zimu_gao(qu),
            self._hang_gun,                 # 竖向滚到第几行
            tuple(sorted(self._yin_hang)),  # 哪几条轨道被关掉了
            tuple(sorted(self._yin_xu)),    # 按说话人藏起来的那批
            self._guidao_shu,               # 手动加的空轨数
            # 选中（_xuan_zhong / _xuan_duo）故意不进 key：选中是鼠标每一动
            # 都在变的，画在静层里就是每改一次选择整条轨道重画一遍（800 块时
            # 一次一百多毫秒，「选中播放头之前所有字幕块」一下选几百块能点到
            # 卡死）。选中那圈绿框挪到实时层画，见 _hua_xuan_lv。
            self._bo_shou_liang,
            ZHUTI,                          # 换主题了整张都得重画
            # 切片点预览：开关 + 设置（切点位置的算法全看设置，设置一改要重画）
            self._qiepian_yulan,
            tuple(sorted(self._qiepian_peizhi.items())),
            # 缩略图条开没开（开 / 关都会让轨道区上下挪一截，整张得重画）
            self._suolvetu_yao(),
        )
        if self._jing_huancun is not None and self._jing_huancun[0] == key:
            return self._jing_huancun[1]

        c = _ys()
        tu = QtGui.QPixmap(max(1, self.width()), max(1, self.height()))
        tu.fill(QtGui.QColor(c["beijing2"]))
        huabi = QtGui.QPainter(tu)

        bo = self._bo_qu(qu)
        huabi.fillRect(bo, QtGui.QColor(c["bo_di"]))

        # 缩略图条：底色 + 下沿一条细线（图本身在实时层盖上去，见 _hua_suolvetu）
        suo = self._suolvetu_qu()
        if not suo.isEmpty():
            di = QtGui.QColor(c["bo_di"])
            huabi.fillRect(suo, di.lighter(108))
            huabi.setPen(QtGui.QPen(QtGui.QColor(c["bo_zhong"]), 1))
            huabi.drawLine(
                suo.left(), suo.bottom() + 1, suo.right(), suo.bottom() + 1
            )

        # 中线：整条一条、颜色极淡（深色主题照 ARC 取色 #373839）。粗细看
        # BO_ZHONG_GAO。画在波形底下，有波形的地方让波形自己盖住
        if self._bo_you > 0:
            zhong_y = bo.top() + bo.height() / 2.0
            huabi.setPen(QtGui.QPen(QtGui.QColor(c["bo_zhong"]), BO_ZHONG_GAO))
            huabi.drawLine(bo.left(), int(zhong_y), bo.right(), int(zhong_y))

        huabi.drawPixmap(bo.left(), bo.top(), self._qu_bofang_tupian(bo))

        # 正在解析音频：波形带中间压一条进度（解完在原地闪一下「波形就绪」）
        if self._bo_zhengzai or self._bo_wancheng:
            self._hua_bo_jindu(huabi, bo, c)
        elif self._bo_you <= 0:
            # 视图里没有波形数据时给个提示
            huabi.setPen(QtGui.QColor(c["wenzi_ci"]))
            if self._shichang <= 0:
                tishi = "（还没打开视频）"
            else:
                tishi = self._bo_tishi or "（没有音频波形）"
            huabi.drawText(bo, Qt.AlignCenter, tishi)

        # 字幕带那几层一律裁在轨道区里：滚到最后一屏时底下会多出不到一行的
        # 余量，不裁的话下一行的顶边会露到轨道区外面（看着就是"上一行的影子"）
        huabi.save()
        # 左边多让出眼睛那一列：裁剪从轨道区左沿开始的话，会把眼睛整个裁掉
        huabi.setClipRect(qu.adjusted(-self.GUIDAO_KAIGUAN_KUAN, 0, 0, 0))
        self._hua_guidao_kaiguan(huabi, qu)
        self._hua_zimu(huabi, qu)
        self._hua_guidao_biaozhu(huabi, qu)   # 「← 此轨道已关闭」压在块上面
        self._hua_qiepian_dian(huabi, qu)   # 预览切片点（没勾就什么都不画）
        huabi.restore()
        self._hua_chidu(huabi, qu)
        # 重叠标记放在刻度之后画：它的竖线要竖到刻度条里去，先画会被刻度条盖掉
        self._hua_chongdie(huabi, qu)
        self._hua_bo_shou(huabi)
        huabi.end()

        self._jing_huancun = (key, tu)
        return tu

    # ---- 字幕块 ----
    def _zimu_gao_shangxian(self, qu):
        """单行字幕块最高能到多少

        字幕块是压在波形上的上层，加高不占波形的地方，所以一行最高能盖满整条轨道区。
        """
        return max(ZIMU_GAO_ZUI_XIAO, min(ZIMU_GAO_ZUIDA, int(qu.height())))

    def _mei_hang_gao(self, qu=None):
        """一行字幕块多高（像素）：存的是每行高，不是整条带子的总高"""
        qu = self._guidao_qu() if qu is None else qu
        mei_hang = (
            ZIMU_GAO_MOREN
            if self._zimu_gao_guding is None
            else self._zimu_gao_guding
        )
        return max(
            ZIMU_GAO_ZUI_XIAO, min(int(mei_hang), self._zimu_gao_shangxian(qu))
        )

    def _zimu_gao(self, qu):
        """字幕带占多高 = 每行高 × 行数

        存的是每一行的高（不是整条带子的总高）：挪块换行、行数一变，只有带子
        整体跟着变高变矮，每一行的高度雷打不动 —— 块不会因为换行就长高。
        默认 ZIMU_GAO_MOREN；自己拖过就按调好的来（记在配置里，下次打开还在）。
        """
        return self._mei_hang_gao(qu) * max(1, self._zimu_hang_shu())

    def _zimu_qu(self, qu):
        """字幕块那条带子：轨道区最上面一条（波形上方）

        行数多到一屏放不下时，整条带子按 _hang_gun（滚到第几行）整体往上挪，
        挪出去的部分被控件裁掉 —— 这样"第几行在哪"始终按行高算，滚到哪儿都准。
        """
        mei = self._mei_hang_gao(qu)
        self._hang_gun = max(0, min(int(self._hang_gun), self._gun_fanwei()))
        hangshu = max(1, self._zimu_hang_shu())
        gao = mei * hangshu
        top = qu.top() - int(self._hang_gun) * mei
        # 滚到最底下那一屏时，末屏常常差半行才顶到底（一屏放不下整数行）——
        # 这时把整条带子往下挪一点，让最后一条轨的底边正好贴着轨道区底边，
        # 底下不留那块空白。只在"已经滚到底"的时候挪，中间几屏照旧按行距走。
        if self._hang_gun > 0 and self._hang_gun >= self._gun_fanwei():
            top = qu.bottom() + 1 - gao
        return QtCore.QRect(qu.left(), top, qu.width(), gao)

    # ---- 竖向滚动 / 轨道开关 ----
    def _kejian_hang_shu(self):
        """一屏能看见几行"""
        qu = self._guidao_qu()
        return max(1, qu.height() // max(1, self._mei_hang_gao(qu)))

    def _gun_fanwei(self):
        """竖向最多能滚几行（总行数 - 一屏能看见的行数）"""
        return max(0, self._zimu_hang_shu() - self._kejian_hang_shu())

    def gun_fanwei(self):
        return int(self._gun_fanwei())

    def kejian_hang_shu(self):
        return int(self._kejian_hang_shu())

    def hang_gun(self):
        return int(self._hang_gun)

    def gun_hang(self, bu):
        """竖向滚轨道：一次滚整数行（不会停在半行上）"""
        fan = self._gun_fanwei()
        xin = max(0, min(int(self._hang_gun) + int(bu), fan))
        if xin == int(self._hang_gun):
            return False
        self._hang_gun = xin
        self._jing_huancun = None
        self.shitu_bian.emit()
        self.update()
        return True

    def shezhi_hang_gun(self, hang):
        """滚到第几行（竖向滚动条拉过来的）"""
        return self.gun_hang(int(hang) - int(self._hang_gun))

    def hang_yin_le(self, hang):
        return int(hang) in self._yin_hang

    def yin_hang_liebiao(self):
        return sorted(int(h) for h in self._yin_hang)

    def zimu_zai_yin_hang(self, xu):
        """第 xu 条字幕该不该藏起来（轨道被关掉 / 说话人被勾了隐藏）"""
        xu = int(xu)
        if xu < 0:
            return False
        if xu in self._yin_xu:
            return True
        if xu >= len(self._zimu_tao):
            return False
        return int(self._zimu_tao[xu]) in self._yin_hang

    def yin_xu_ji(self):
        """现在被按说话人 / 样式藏起来的块（下标集合）"""
        return set(self._yin_xu)

    def shezhi_yin_xu(self, xu_ji):
        """按说话人隐藏哪几条（下标集合）：只改画法，字幕数据一个字不动"""
        xin = {int(x) for x in (xu_ji or ()) if int(x) >= 0}
        if xin == self._yin_xu:
            return
        self._yin_xu = xin
        self._jing_ban += 1         # 静层缓存作废
        self.yin_hang_bian.emit()   # 画面里那层跟着撤掉 / 放回来
        self.update()

    def qiehuan_yin_hang(self, hang):
        """开关一条轨道：开着 -> 关掉（块变灰、还看得见也点得动）；关着 -> 打开"""
        hang = int(hang)
        if hang in self._yin_hang:
            self._yin_hang.discard(hang)
        else:
            self._yin_hang.add(hang)
        # 关掉的轨要是正滚在视野里，别的轨不动 —— 位置不变，只是这行的块变灰
        self._jing_ban += 1
        self.shitu_bian.emit()
        self.yin_hang_bian.emit()     # 画面里那条也一起撤掉 / 放回来
        self.update()

    def quan_bu_xian_shi(self):
        """把所有关掉的轨道重新打开"""
        if not self._yin_hang:
            return
        self._yin_hang.clear()
        self._jing_ban += 1
        self.shitu_bian.emit()
        self.yin_hang_bian.emit()
        self.update()

    def jia_guidao(self, shu=1):
        """加空轨道（轨道数 = max(块占的行数, 手动加的轨道数)）"""
        xin = min(int(self._zimu_hang_shu()) + int(shu), self.ZIMU_HANG_ZUIDA)
        if xin <= int(self._zimu_hang_shu()):
            return False
        self._guidao_shu = xin
        self._jing_ban += 1
        self.shitu_bian.emit()
        self.update()
        return True

    def chaifen_dao_gui(self, xu_lie):
        """把一条轨上互相压着的块拆到不同轨道（跟"合并到一条轨道"是反操作）

        选中一块就够：只看它所在的这条轨 —— 重叠是同一轨里才有的事，别的轨
        各占各的，谈不上重叠。把这条轨上的块按开始时间排一遍，每块放到"第一条
        已经空出来的位子"上（那位子上最后一块的结束时间不晚于本块开头），
        都占着就往下新开一轨。时间上不重叠的块照旧挤在同一轨，不会平白多出
        空轨。只改摆放位置，字幕内容 / 时间 / 样式一个字不动。
        返回用掉了几条轨（没动 = 0）。
        """
        if not self._zimu:
            return 0
        ji = {int(x) for x in (xu_lie or []) if 0 <= int(x) < len(self._zimu)}
        if not ji:
            return 0
        hang = self._zimu_hang()
        # 只捞"选中的块所在那条轨"上的块（按说话人 / 样式藏起来的不参与）
        gui_ji = {hang[x] for x in ji}
        kuo = {
            i for i in range(len(self._zimu))
            if hang[i] in gui_ji and i not in self._yin_xu
        }
        if len(kuo) < 2:
            return 0
        qi_hang = min(hang[x] for x in kuo)
        zhan = []       # 下标 = 相对行号，值 = 那条轨最后一块的结束毫秒
        xin = {}
        for x in sorted(
            kuo, key=lambda i: (int(self._zimu[i][0]), -int(self._zimu[i][1]))
        ):
            q, z, _w = self._zimu[x]
            fang = -1
            for i, jieshu in enumerate(zhan):
                if int(q) >= jieshu:
                    fang = i
                    break
            if fang < 0:
                fang = len(zhan)
                zhan.append(int(z))
            else:
                zhan[fang] = int(z)
            xin[x] = qi_hang + fang
        yong = max(1, len(zhan))
        dui = [(x, xin[x]) for x in kuo if hang[x] != xin[x]]
        if not dui:
            return 0
        # 拆成了 yong 条轨：原来这条轨下面的所有轨整体往下让 (yong-1) 行，
        # 不然新开出来的轨会正好压在下面那些轨身上，跟人家叠在一起
        if yong > 1:
            for i in range(len(self._zimu)):
                if i in kuo:
                    continue
                if hang[i] > qi_hang:
                    dui.append((i, hang[i] + yong - 1))
        self.shezhi_hang(dui)
        return yong

    def shou_kong_gui(self):
        """把空掉的轨道收掉：有块的行按顺序压紧成 0、1、2…

        合并到一条轨道之后，被并走的那几行就空了。留着的话下面那些轨还停在
        原来的号上，中间白出一段 —— 看着像"轨道没动"，实际是空轨占着位。
        这里只重排行号：字幕内容 / 时间 / 样式一个字不动，选中下标也不变。
        按轨道开关藏起来的那几行跟着一起换号（不然关的就成别人了）。
        """
        if not self._zimu:
            return False
        tao = self._zimu_hang()
        you = sorted({int(h) for h in tao})
        ying = {h: i for i, h in enumerate(you)}
        xin = [ying[int(h)] for h in tao]
        kong = int(getattr(self, "_guidao_shu", 0) or 0)
        if xin == tao and not kong:
            return False
        self._zimu_tao = list(xin)
        self._guidao_shu = 0
        if self._yin_hang:
            self._yin_hang = {ying[h] for h in self._yin_hang if h in ying}
        self._hang_gun = max(0, min(int(self._hang_gun), self._gun_fanwei()))
        self._jing_ban += 1
        self.shitu_bian.emit()
        self.update()
        return True

    def hebing_hang(self):
        """所有块都收回第 1 行，手动加出来的空轨一并收掉

        只改摆放位置，字幕内容 / 时间 / 样式一个字不动。原来分在不同轨的块
        并到一条轨上，时间上撞在一起的会叠着显示 —— 那是数据本来就重叠，
        想分开就选中它按 Alt+↑/↓ 挪走。
        """
        n = len(self._zimu)
        tao = self._zimu_hang()
        # 藏起来（按说话人 / 样式勾掉）的块留在它原来那一行，不参与合并
        xin = [tao[i] if i in self._yin_xu else 0 for i in range(n)]
        gai = xin != tao or int(self._guidao_shu) > 0
        if not gai:
            return False
        if n:
            self._zimu_tao = list(xin)
        self._guidao_shu = 0
        self._hang_gun = 0          # 行数缩回一行，原来滚的位置没意义了
        self._jing_ban += 1
        self.shitu_bian.emit()
        self.update()
        return True

    def _kaiguan_hang_zai(self, x, y):
        """鼠标点没点在左边那一列轨道开关上 -> 第几行（-1 = 没点）"""
        if self._shichang <= 0:
            return -1
        if not (self.ZUO_PAD <= x <= self.ZUO_PAD + self.GUIDAO_KAIGUAN_KUAN):
            return -1
        qu = self._guidao_qu()
        if y < qu.top():
            return -1          # 刻度条那一条不归轨道管（滚过轨后行会探上去）
        tiao = self._zimu_qu(qu)
        if not (tiao.top() <= y <= tiao.bottom()):
            return -1
        hangshu = max(1, self._zimu_hang_shu())
        mei = self._zimu_gao(qu) / float(hangshu)
        if mei <= 0:
            return -1
        hang = int((y - tiao.top()) // mei)
        if 0 <= hang < hangshu:
            return hang
        return -1

    def _hang_zai_dian(self, y):
        """这个 y 落在第几条轨上（-1 = 不在字幕带里）

        跟左边那列轨道开关（_kaiguan_hang_zai）一个算法，只是不限 x ——
        框选从哪儿起手，就认哪条轨。
        """
        if self._shichang <= 0:
            return -1
        qu = self._guidao_qu()
        if y < qu.top():
            return -1          # 刻度条那一条不归轨道管（滚过轨后行会探上去）
        tiao = self._zimu_qu(qu)
        if not (tiao.top() <= y <= tiao.bottom()):
            return -1
        hangshu = max(1, self._zimu_hang_shu())
        mei = self._zimu_gao(qu) / float(hangshu)
        if mei <= 0:
            return -1
        hang = int((y - tiao.top()) // mei)
        return hang if 0 <= hang < hangshu else -1

    def _zimu_hang(self):
        """每块字幕摆在第几行（0 起），跟 _zimu 一一对应

        行是自己挪的（拖块上下 / 右键菜单），不按重叠自动排 —— 想摆哪行摆哪行。
        """
        n = len(self._zimu)
        tao = list(self._zimu_tao)
        if len(tao) < n:
            tao.extend([0] * (n - len(tao)))
        elif len(tao) > n:
            tao = tao[:n]
        return [max(0, min(int(x), self.ZIMU_HANG_ZUIDA - 1)) for x in tao]

    def _zimu_hang_shu(self):
        """字幕带现在有几行（= 最下面那一块的行号 + 1，至少一行）

        手动"加轨道"加出来的空轨（_guidao_shu）也算 —— 空轨是能摆块的行，
        不跟着显示出来就没接法往上摆。
        """
        tao = self._zimu_hang()
        zui = max(tao) + 1 if tao else 1
        return max(1, zui, int(getattr(self, "_guidao_shu", 0) or 0))

    def _gai_zimu_hang(self, xu_liebiao, xin_hang):
        """把这几块挪到第 xin_hang 行（一次挪一整批，多选时一起动）"""
        n = len(self._zimu)
        xin_hang = max(0, min(int(xin_hang), self.ZIMU_HANG_ZUIDA - 1))
        gai = False
        for xu in xu_liebiao:
            xu = int(xu)
            if 0 <= xu < n and self._zimu_tao[xu] != xin_hang:
                self._zimu_tao[xu] = xin_hang
                self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
                gai = True
        if gai:
            self.update()
        return gai

    def zimu_hang(self, xu):
        """第 xu 块现在摆在第几行（重复行要照原件往下沉一行）"""
        tao = self._zimu_hang()
        xu = int(xu)
        return tao[xu] if 0 <= xu < len(tao) else 0

    def zimu_hang_quan(self):
        """整份行号表，一次拿齐

        外面别一条一条地问 zimu_hang(i)：那条每条都把整表拷一遍再 clamp，
        存文件时几百行就是几百次全表拷贝（几百毫秒白等）。
        """
        return self._zimu_hang()

    def shezhi_hang(self, dui, hua=True):
        """按 [(第几条, 第几行), ...] 把行号摆上去

        整份 shezhi_zimu 是按"内容"认行号的，重复出来的块跟原件内容一模一样，
        认不到旧行号会落到第一行；所以重复完得再喊这一声，把副本沉到原件下面。
        hua=False：只改数据、不重画（批量摆完外面统一刷一次）。
        """
        n = len(self._zimu)
        tao = self._zimu_tao
        # 长度不齐才走补齐 + 夹紧那条老路；平时直接用现成的（以前每次调用都把
        # 整表拷一遍再逐项 clamp，批量设发光时几百条 × 几百行，纯白等）
        if len(tao) < n:
            tao = self._zimu_hang()
        gai = False
        for xu, hang in dui or ():
            xu = int(xu)
            hang = max(0, min(int(hang), self.ZIMU_HANG_ZUIDA - 1))
            if 0 <= xu < n and tao[xu] != hang:
                tao[xu] = hang
                gai = True
        if gai:
            self._zimu_tao = tao
            self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
            self._zai_kuai = None       # 块变了，播放头压着哪几块重新认
            if hua:
                self.update()
        return gai

    def kong_hang_gei(self, xu, tiaoguo=None):
        """给第 xu 块在它**下面**找一条空轨（这段时间里没别的块占着）

        发光那条要摆在本体下面又不挡人：先看紧挨着下面那条，这段时间空着就用
        它；被别人占了就继续往下找。一条空的都找不着就顺延到最后，时间轴自己
        会把新行开出来（字幕带就是个能摞好几层的轨道）。
        tiaoguo = 不算进去的那一条（新插进来的光晕条自己，不然它就算占位了）。
        """
        # 长度齐了就直读现成的（只读不改）；以前每次先把整表拷一遍再逐项
        # clamp，批量设发光时几百条 × 几百行，光这儿就白等一百多毫秒
        tao = self._zimu_tao if len(self._zimu_tao) >= len(self._zimu) else self._zimu_hang()
        n = min(len(self._zimu), len(tao))
        xu = int(xu)
        if not (0 <= xu < n):
            return 0
        qi = int(self._zimu[xu][0])
        zhi = int(self._zimu[xu][1])
        ben = max(0, min(int(tao[xu]), self.ZIMU_HANG_ZUIDA - 1))
        for k in range(1, 10):
            hang = ben + k
            zhan = False
            for i in range(n):
                if tiaoguo is not None and i == int(tiaoguo):
                    continue
                if int(tao[i]) != hang:
                    continue
                if int(self._zimu[i][1]) > qi and int(self._zimu[i][0]) < zhi:
                    zhan = True
                    break
            if not zhan:
                return hang
        return ben + 9

    def _yi_zimu_hang(self, fangxiang):
        """选中的块整批往上 / 往下挪一行（-1 上移，+1 下移）

        往下挪到底会再开一行（跟别人软件一样，字幕带是个能摞好几行的轨道层）。
        """
        xuan = self.xuan_zhong_liebiao()
        if not xuan or not self._zimu:
            return
        gai = False
        for xu in xuan:
            if 0 <= xu < len(self._zimu_tao):
                xin = max(
                    0,
                    min(
                        self._zimu_tao[xu] + int(fangxiang),
                        self.ZIMU_HANG_ZUIDA - 1,
                    ),
                )
                if xin != self._zimu_tao[xu]:
                    self._zimu_tao[xu] = xin
                    self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
                    gai = True
        if gai:
            self.update()
            # 挪到屏幕外面就跟着滚过去 —— 不然按一下上去 / 下去，块看不见了等于没动
            hang_men = [
                self._zimu_tao[x] for x in xuan if 0 <= x < len(self._zimu_tao)
            ]
            if hang_men:
                self.gundong_dao_hang(
                    min(hang_men) if int(fangxiang) < 0 else max(hang_men)
                )

    def _zimu_hang_kuang(self, tiao, hang, hangshu):
        """第 hang 行（一共 hangshu 行）在字幕带里占的那一条

        整条字幕带按行数等分：行数不变时把字幕带拉高，每行就更高、块更大更清楚。
        """
        hangshu = max(1, int(hangshu))
        gao = tiao.height() / float(hangshu)
        top = tiao.top() + int(round(int(hang) * gao))
        di = tiao.top() + int(round((int(hang) + 1) * gao))
        return QtCore.QRect(tiao.left(), top, tiao.width(), max(1, di - top))

    def _zai_fen_ge_xian(self, y):
        """鼠标是不是落在字幕带下边缘上（上下拖它调高度，不画任何线）

        滚到最底一屏时带子底边会贴住轨道区底边，照样认 —— 在最后一条轨上
        往下拖，整排轨道一起变高，这是正常用法。
        """
        if self._shichang <= 0:
            return False
        qu = self._guidao_qu()
        if qu.height() <= 0 or y < qu.top():
            return False
        tiao = self._zimu_qu(qu)
        return abs(y - min(tiao.bottom(), qu.bottom())) <= self.ZIMU_FEN_GE_KUAN

    def _tuo_gao_dao(self, y):
        """拖动中：按鼠标上下位置改每行字幕块的高度（夹在允许范围内）

        鼠标拖的是整条带子的底边，落到"每行"上要除以行数 —— 存的才是每行高。
        """
        if self._tuo_gao is None:
            return
        qu = self._guidao_qu()
        hangshu = max(1, self._zimu_hang_shu())
        zong = self._tuo_gao["an_gao"] + (y - self._tuo_gao["an_y"])
        zui_di = ZIMU_GAO_ZUI_XIAO * hangshu
        # 上限必须留出"按下时本来多高"：满轨时带子本来就比可视区高，只按
        # qu.height() 夹的话，按下去那一下整排轨道"唰"地缩成一屏（还滚不动），
        # 看着就像拖拽把轨道全压扁了。留出原高度，拖动才是连续的。
        zui_gao = max(zui_di, int(qu.height()), int(self._tuo_gao.get("an_gao") or 0))
        zong = max(zui_di, min(int(zong), zui_gao))
        mei_hang = int(round(zong / float(hangshu)))
        if mei_hang != self._zimu_gao_guding:
            self._zimu_gao_guding = mei_hang
            self.update()

    def _bo_qu(self, qu):
        """波形占满整条轨道区，画在最底层

        字幕块是上层，半透明地盖在波形上 —— 加高字幕块只是往上多盖一点，
        不会把波形压矮。两个图层互不干扰（跟别人的软件一样）。
        """
        return QtCore.QRect(qu.left(), qu.top(), qu.width(), qu.height())

    def _bo_shou_qu(self):
        """波形左下角那个小把手占的位置（按住上下拖它 = 调波形振幅缩放）

        放左下角是因为左上角被字幕块压着（字幕块是上层），放上去会被盖住。
        """
        if self._shichang <= 0:
            return QtCore.QRect()
        bo = self._bo_qu(self._guidao_qu())
        if bo.width() < self.BO_SHOU_KUAN * 2:
            return QtCore.QRect()
        if bo.height() < self.BO_SHOU_KUAN + 6:
            return QtCore.QRect()
        return QtCore.QRect(
            bo.left() + 2,
            bo.bottom() - 1 - self.BO_SHOU_KUAN,
            self.BO_SHOU_KUAN,
            self.BO_SHOU_KUAN,
        )

    def _shezhi_bo_fangda(self, fang):
        """设波形振幅缩放倍率（改了就作废波形缓存，下次重画）"""
        fang = max(BO_FANGDA_ZUI_XIAO, min(float(fang), BO_FANGDA_ZUIDA))
        if abs(fang - self._bo_fangda) < 1e-6:
            return
        self._bo_fangda = fang
        self._huatu_huancun = None
        self.update()

    def _bo_fangda_dao(self, y):
        """拖把手：往上拖 = 放大，往下拖 = 缩小（挪 60 像素翻一倍）"""
        if self._tuo_bo is None:
            return
        self._shezhi_bo_fangda(
            self._tuo_bo["an_fang"]
            * (1.0 + (self._tuo_bo["an_y"] - y) / 60.0)
        )

    def _hua_bo_shou(self, huabi):
        """波形左上角的小把手：上下双箭头，提示这里能按住上下拖"""
        shou = self._bo_shou_qu()
        if shou.isEmpty():
            return
        c = _ys()
        liang = self._bo_shou_liang or self._tuo_bo is not None
        di = QtGui.QColor(c["beijing2"])
        di.setAlpha(230 if liang else 150)
        huabi.setPen(Qt.NoPen)
        huabi.setBrush(di)
        huabi.drawRoundedRect(shou, 3, 3)

        yanse = QtGui.QColor(c["zhuse"] if liang else c["wenzi_ci"])
        cx = shou.center().x()
        huabi.setBrush(yanse)
        huabi.setPen(QtGui.QPen(yanse, 1))
        huabi.drawLine(cx, shou.top() + 5, cx, shou.bottom() - 5)
        huabi.setPen(Qt.NoPen)
        huabi.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(cx, shou.top() + 3),
                    QtCore.QPoint(cx - 3, shou.top() + 7),
                    QtCore.QPoint(cx + 3, shou.top() + 7),
                ]
            )
        )
        huabi.drawPolygon(
            QtGui.QPolygon(
                [
                    QtCore.QPoint(cx, shou.bottom() - 3),
                    QtCore.QPoint(cx - 3, shou.bottom() - 7),
                    QtCore.QPoint(cx + 3, shou.bottom() - 7),
                ]
            )
        )
        huabi.setBrush(Qt.NoBrush)

    def _hua_guidao_kaiguan(self, huabi, qu):
        """左边那条窄列：一条轨道一个序号，点序号就关掉 / 打开这条轨道

        关掉的轨道字幕块变灰、画面里也不显示（数据照旧留着，导出照旧写）。
        序号画成粗体：开着 = 主题蓝，关掉 = 灰 + 删除线，一眼看出状态。
        行数是滚到第几行开始往下画，只画看得见的那几行。
        """
        if self._shichang <= 0:
            return
        c = _ys()
        tiao = self._zimu_qu(qu)
        hangshu = max(1, self._zimu_hang_shu())
        gao = self._zimu_gao(qu)
        if gao <= 0 or tiao.width() <= 0:
            return
        mei = gao / float(hangshu)
        if mei < 6:
            return
        kai_se = QtGui.QColor(c["zhuse"])
        guan_se = QtGui.QColor(c["wenzi_ci"])
        huabi.save()
        huabi.setRenderHint(QtGui.QPainter.Antialiasing, True)
        shang = int(self._hang_gun)
        xia = min(hangshu, shang + self._kejian_hang_shu() + 1)
        ziti = huabi.font()
        ziti.setBold(True)
        for h in range(shang, xia):
            top = tiao.top() + int(round(h * mei))
            gao_hang = max(2, int(round(mei)) - 1)
            ju = QtCore.QRect(
                self.ZUO_PAD, top, self.GUIDAO_KAIGUAN_KUAN - 4, gao_hang
            )
            if ju.bottom() < qu.top() or ju.top() > qu.bottom():
                continue
            yin = h in self._yin_hang
            if mei >= 9:
                ziti.setPointSize(8 if mei >= 16 else 7 if mei >= 11 else 6)
                ziti.setStrikeOut(bool(yin))
                huabi.setFont(ziti)
                huabi.setPen(guan_se if yin else kai_se)
                huabi.drawText(ju, Qt.AlignCenter, "%02d" % (h + 1))
            else:
                # 行矮到字都挤不下：画一道横线，至少知道这行在
                huabi.fillRect(
                    QtCore.QRect(ju.left(), ju.center().y(), ju.width(), 2),
                    guan_se,
                )
        huabi.restore()

    def _hua_zimu(self, huabi, qu):
        if not self._zimu or self._shichang <= 0 or qu.width() <= 0:
            return
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()

        # 默认所有块一个样：半透明蓝底 + 白字，选不选中都不变。
        # 套过槽位（说话人非空）的块，外面会按它那个说话人用的样式的主文字色
        # 喂一份颜色进来（_kuai_yanse），没喂到的照旧用这个默认蓝。
        moren = QtGui.QColor(YANSE_ZIMU)
        moren.setAlpha(ZIMU_TOUMING_DU)
        # 关掉的轨道：块还在、还能点能改，只是整块画成灰的 —— 一眼看出这轨关了
        guan_di = QtGui.QColor(GUAN_HANG_DI)
        guan_di.setAlpha(ZIMU_TOUMING_DU)
        guan_bian = QtGui.QColor(GUAN_HANG_BIAN)
        ziti = huabi.font()
        ziti.setPointSize(8)
        huabi.setFont(ziti)
        for xu, (qi, zhi, wenben) in enumerate(self._zimu):
            if xu in self._yin_xu:
                continue        # 按说话人 / 样式藏起来的：时间轴上直接不画
            yin = hang[xu] in self._yin_hang
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            if x2 < qu.left() or x1 > qu.right():
                continue
            kuan = x2 - x1
            kuai = QtCore.QRect(
                x1, hang_qu.top(), max(1, kuan), hang_qu.height()
            )
            kuai = kuai.intersected(tiao)
            if kuai.width() <= 0:
                continue
            # 这块的底色：外面喂了就用外面的（说话人那个样式的色），没有就默认蓝
            yanse = moren
            if xu < len(self._kuai_yanse) and self._kuai_yanse[xu] is not None:
                yanse = self._kuai_yanse[xu]
            if yin:
                yanse = guan_di        # 关掉的轨道：不管原来是蓝是白，一律灰底
            # 紧挨着的块靠描边分个数：奇数块、偶数块交替用两种深色描边，
            # 交界处永远是"这块的深蓝边 | 那块的深棕边"，一眼数得清几块。
            # （播放头正压着的那块的红边不画在这儿 —— 那是跟着播放头每帧
            # 在变的，画在这儿会让整条轨道静层反复作废，见 _hua_kuai_zai。
            # 选中那圈绿框同理，见 _hua_xuan_lv）
            bian = QtGui.QColor(
                YANSE_ZIMU_BIAN_A if xu % 2 == 0 else YANSE_ZIMU_BIAN_B
            )
            if yin:
                bian = guan_bian
            kuan_bi = self.ZIMU_BIAN_KUAN_DU
            # 底色直接铺在时间轴背景上（半透明），再沿块的四条内边刷一圈描边色。
            # 描边全刷在自己块里，不糊到隔壁块上——两块紧挨着时交界就是
            # "这块的描边 | 那块的描边"，一眼数得清块数。
            huabi.setPen(Qt.NoPen)
            huabi.fillRect(kuai, yanse)
            if kuan_bi * 2 + 1 > kuai.width():
                # 块太窄，四条边会互相压住、还容易伸到隔壁块上，整块刷描边色
                huabi.fillRect(kuai, bian)
            else:
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuai.width(), kuan_bi), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.left(), kuai.bottom() - kuan_bi + 1, kuai.width(), kuan_bi
                    ),
                    bian,
                )
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuan_bi, kuai.height()), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.right() - kuan_bi + 1, kuai.top(), kuan_bi, kuai.height()
                    ),
                    bian,
                )
            # 有文字的那块：左上角点一个小圆球，扫一眼就知道哪几段已经填了词、
            # 哪几段还是空的（空块没有球）。块太窄放不下球就不点，免得压到隔壁块。
            if wenben and kuai.width() >= 14 and kuai.height() >= 12:
                huabi.setPen(Qt.NoPen)
                huabi.setBrush(QtGui.QBrush(QtGui.QColor(YANSE_ZIMU_QIU)))
                huabi.drawEllipse(
                    QtCore.QPoint(kuai.left() + 6, kuai.top() + 6), 3, 3
                )
            if kuai.width() > 44 and wenben and kuai.height() >= 12:
                # 「锁定代码」开着时只画台词：第一个 { 到最后一个 } 那段不画
                hua = (
                    _suoding_chun_wen(wenben)
                    if self._suoding_daima
                    else str(wenben or "")
                )
                # 白样式的块一整块白，白字看不见，所以字色按块底色亮度翻
                huabi.setPen(_kuai_zi_yanse(yanse))
                wen = huabi.fontMetrics().elidedText(
                    hua, Qt.ElideRight, kuai.width() - 6
                )
                huabi.drawText(
                    kuai.adjusted(3, 0, -3, 0),
                    Qt.AlignVCenter | Qt.AlignLeft,
                    wen,
                )
        huabi.setBrush(Qt.NoBrush)

    def _hua_jinxing(self, huabi, qu):
        """画「正在讲的这一段」：一条还在长的活块

        跟真块一样压在波形上、走同一套行高位置，只是描边用主题色 —— 一眼
        分得开「这条还在长」和「这条已经收尾了」。收尾那条一到就撤掉。
        """
        if self._jinxing is None or self._shichang <= 0 or qu.width() <= 0:
            return
        qi, zhi, wenben = self._jinxing
        tiao = self._zimu_qu(qu)
        hang_qu = self._zimu_hang_kuang(tiao, 0, max(1, self._zimu_hang_shu()))
        x1 = self._ms_to_x(qi)
        x2 = self._ms_to_x(zhi)
        if x2 < x1:
            x1, x2 = x2, x1
        if x2 - x1 < 3:
            x2 = x1 + 3
        kuai = QtCore.QRect(x1, hang_qu.top(), max(1, x2 - x1), hang_qu.height())
        kuai = kuai.intersected(tiao)
        if kuai.width() <= 0:
            return
        yanse = QtGui.QColor(YANSE_ZIMU)
        yanse.setAlpha(ZIMU_TOUMING_DU)
        huabi.setPen(Qt.NoPen)
        huabi.fillRect(kuai, yanse)
        # 描一圈主题色：跟已收尾的块（那两种深色描边）一眼分开
        bian = QtGui.QColor(_ys()["zhuse"])
        kuan_bi = self.ZIMU_BIAN_KUAN_DU + 1
        huabi.fillRect(
            QtCore.QRect(kuai.left(), kuai.top(), kuai.width(), kuan_bi), bian
        )
        huabi.fillRect(
            QtCore.QRect(
                kuai.left(), kuai.bottom() - kuan_bi + 1, kuai.width(), kuan_bi
            ),
            bian,
        )
        huabi.fillRect(
            QtCore.QRect(kuai.left(), kuai.top(), kuan_bi, kuai.height()), bian
        )
        huabi.fillRect(
            QtCore.QRect(
                kuai.right() - kuan_bi + 1, kuai.top(), kuan_bi, kuai.height()
            ),
            bian,
        )
        if wenben and kuai.width() > 44 and kuai.height() >= 12:
            jiu_ziti = huabi.font()
            ziti = QtGui.QFont(jiu_ziti)
            ziti.setPointSize(8)
            huabi.setFont(ziti)
            huabi.setPen(_kuai_zi_yanse(yanse))
            huabi.drawText(
                kuai.adjusted(3, 0, -3, 0),
                Qt.AlignVCenter | Qt.AlignLeft,
                huabi.fontMetrics().elidedText(
                    # 「锁定代码」开着时只画台词（代码那段不画）
                    _suoding_chun_wen(wenben)
                    if self._suoding_daima
                    else str(wenben or ""),
                    Qt.ElideRight,
                    kuai.width() - 6,
                ),
            )
            huabi.setFont(jiu_ziti)

    def _hua_guidao_biaozhu(self, huabi, qu):
        """关掉的轨道行：在块上面写一句「← 此轨道已关闭」（跟 ARC 一样）

        块本身还在（画成灰的，能点能改），这句只是把"这轨是关的"说出来 ——
        免得轨道空着的时候看不出来到底是关了还是本来就没内容。
        """
        if self._shichang <= 0 or not self._yin_hang:
            return
        tiao = self._zimu_qu(qu)
        gao = tiao.height()
        hangshu = max(1, self._zimu_hang_shu())
        if gao <= 0 or tiao.width() <= 0:
            return
        mei = gao / float(hangshu)
        if mei < 8:
            return
        c = _ys()
        se = QtGui.QColor(c["juzi"])
        ziti = huabi.font()
        ziti.setPointSize(9)
        huabi.save()
        huabi.setFont(ziti)
        shang = int(self._hang_gun)
        xia = min(hangshu, shang + self._kejian_hang_shu() + 1)
        for h in range(shang, xia):
            if h not in self._yin_hang:
                continue
            top = tiao.top() + int(round(h * mei))
            ju = QtCore.QRect(
                qu.left() + 8, top, max(1, qu.width() - 16), max(1, int(round(mei)))
            )
            if ju.bottom() < qu.top() or ju.top() > qu.bottom():
                continue
            # 先描一圈深色影子再画字：压在灰块 / 蓝块上也看得清
            huabi.setPen(QtGui.QColor(0, 0, 0, 180))
            huabi.drawText(ju.adjusted(1, 1, 0, 0), Qt.AlignVCenter | Qt.AlignLeft,
                           "← 此轨道已关闭")
            huabi.setPen(se)
            huabi.drawText(ju, Qt.AlignVCenter | Qt.AlignLeft, "← 此轨道已关闭")
        huabi.restore()

    def _hua_qiepian_dian(self, huabi, qu):
        """预览切片点：在每块字幕内部画一根紫线，标出真正会截图的那一刻

        线的位置跟后台切图用的是同一套算法（_qiepian_dian），所以预览画在
        哪儿、切出来就是哪一帧，微调帧数 / 秒数能直接看着调。
        紫线只画在块自己那一格里头（超出块的部分裁掉），不糊到隔壁块上。
        """
        if not self._qiepian_yulan or not self._zimu or self._shichang <= 0:
            return
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        if tiao.width() <= 0:
            return
        huabi.save()
        huabi.setPen(QtGui.QPen(QtGui.QColor(QIEPIAN_YANSE_DIAN), 2))
        for xu, (qi, zhi, _w) in enumerate(self._zimu):
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 < qu.left() or x1 > qu.right():
                continue
            # 裁剪到这块里头：微调把切点挪出块外的部分就不画
            huabi.setClipRect(
                QtCore.QRect(
                    x1, hang_qu.top(), max(1, x2 - x1), hang_qu.height()
                )
            )
            for dian in self._qiepian_dian(xu):
                x = self._ms_to_x(dian)
                huabi.drawLine(x, hang_qu.top() + 2, x, hang_qu.bottom() - 2)
        huabi.restore()

    def _chongdie_qujian(self):
        """一行里头哪几段时间上摞了不止一块字幕 -> [(第几行, 起ms, 止ms), ...]

        首尾正好接上的（前一块的止 == 后一块的起）不算摞在一起。
        """
        if len(self._zimu) < 2:
            return []
        hang = self._zimu_hang()
        fen = {}
        for xu, h in enumerate(hang):
            if xu in self._yin_xu:
                continue        # 藏起来的块不参与"摞在一起"的统计
            qi, zhi = int(self._zimu[xu][0]), int(self._zimu[xu][1])
            if zhi < qi:
                qi, zhi = zhi, qi
            fen.setdefault(h, []).append((qi, zhi))
        jieguo = []
        for h, lie in fen.items():
            if len(lie) < 2:
                continue
            bian = []
            for qi, zhi in lie:
                bian.append((qi, 1))
                bian.append((zhi, -1))
            # 同一时刻先算结束（-1 排在 +1 前面）：首尾相接的两块不算摞
            bian.sort(key=lambda x: (x[0], x[1]))
            duo = 0
            qishi = None
            for t, d in bian:
                duo += d
                if duo >= 2 and qishi is None:
                    qishi = t
                elif duo < 2 and qishi is not None:
                    if t > qishi:
                        jieguo.append((h, qishi, t))
                    qishi = None
        jieguo.sort()
        return jieguo

    def _hua_chongdie(self, huabi, qu):
        """摞在一起的那几段：块的颜色压深，时间轴顶端再画个 L 形标出起止

        一眼就能看出哪几段撞上了、从哪儿撞到哪儿。
        """
        qujian = self._chongdie_qujian()
        if not qujian or qu.width() <= 0:
            return
        tiao = self._zimu_qu(qu)
        hangshu = self._zimu_hang_shu()
        shen = QtGui.QColor(0, 0, 0)
        shen.setAlpha(CHONGDIE_SHEN_ALPHA)
        huabi.setPen(Qt.NoPen)
        for h, qi, zhi in qujian:
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 <= x1:
                x2 = x1 + 1
            if x2 < qu.left() or x1 > qu.right():
                continue
            hang_qu = self._zimu_hang_kuang(tiao, h, hangshu)
            # 在块上面再压一层暗色 —— 重叠的那一截看着就是深了一截
            # 裁在轨道区里：滚到最后一屏时别把暗色铺到轨道区外面去
            kuai = QtCore.QRect(
                x1, hang_qu.top(), x2 - x1, hang_qu.height()
            ).intersected(qu)
            if kuai.width() > 0 and kuai.height() > 0:
                huabi.fillRect(kuai, shen)
        # L 形标记：横线贴着字幕带顶边横跨整个重叠区间，竖线从横线的左端往上
        # 竖进时间轴的刻度条里（之前是往下垂进字幕块，正好画反了）
        huabi.save()
        huabi.setPen(QtGui.QPen(QtGui.QColor(YANSE_CHONGDIE), 2))
        y_ding = max(0, qu.top() - CHONGDIE_L_GAO)
        for _h, qi, zhi in qujian:
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 <= x1:
                x2 = x1 + 1
            if x2 < qu.left() or x1 > qu.right():
                continue
            x1 = max(x1, qu.left())
            x2 = min(x2, qu.right())
            huabi.drawLine(x1, qu.top(), x2, qu.top())
            huabi.drawLine(x1, qu.top(), x1, y_ding)
        huabi.restore()
        huabi.setBrush(Qt.NoBrush)

    def _zimu_zai_ms(self, ms):
        for qi, zhi, wenben in self._zimu:
            if qi <= ms <= zhi:
                return (qi, zhi, wenben)
        return None

    def _zimu_xu_zai_ms(self, ms):
        """这个时刻落在第几段字幕上（找不到返回 -1）"""
        for xu, (qi, zhi, _w) in enumerate(self._zimu):
            if qi <= ms <= zhi:
                return xu
        return -1

    def _zimu_zai_dian(self, x, y):
        """按像素找鼠标点在哪块字幕上 -> (第几条, 落在哪部分)

        部分："zuo" = 左边缘（拖它改开头）、"you" = 右边缘（拖它改结尾）、
        "yi" = 中间（拖它整块平移）。没点中返回 (-1, None)。
        按像素而不是按毫秒找，是为了"贴着块边点"能稳稳命中边缘。
        """
        if not self._zimu or self._shichang <= 0:
            return -1, None
        qu = self._guidao_qu()
        if y < qu.top():
            return -1, None     # 刻度条那一条不算点中块（滚过轨后块会探上去）
        tiao = self._zimu_qu(qu)
        if not (tiao.top() <= y <= tiao.bottom()):
            return -1, None
        # 从后往前找：后画的块压在前面的上面，跟绘制顺序一致
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        for xu in range(len(self._zimu) - 1, -1, -1):
            if xu in self._yin_xu:
                continue        # 藏起来的块看不见，也不该点得着
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            if not (hang_qu.top() <= y <= hang_qu.bottom()):
                continue            # 多行轨道：点到的行不对，不是这块
            qi, zhi, _w = self._zimu[xu]
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            if not (x1 <= x <= x2):
                continue
            # 块太窄时分不出左右，一律当中间
            if x2 - x1 > self.ZIMU_BIAN_KUAN * 2:
                if x - x1 <= self.ZIMU_BIAN_KUAN:
                    return xu, "zuo"
                if x2 - x <= self.ZIMU_BIAN_KUAN:
                    return xu, "you"
            return xu, "yi"
        return -1, None

    def _zimu_zai_dian_song(self, x, y):
        """宽口径命中：给右键菜单用，只看"轨道行对不对 + x 落在块里"

        跟严口径（_zimu_zai_dian）的区别：不求点进字幕区的上下边界，轨道行
        和块左右各放宽 2 像素。右键点在块上沿 / 边缘一两个像素、或点在字幕区
        边框外一点，严口径会判成"空白处"，菜单就换成另一套了。
        """
        if not self._zimu or self._shichang <= 0:
            return -1
        qu = self._guidao_qu()
        if y < qu.top() - 2:
            return -1           # 刻度条那一条不算点中块（滚过轨后块会探上去）
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        for xu in range(len(self._zimu) - 1, -1, -1):
            if xu in self._yin_xu:
                continue        # 藏起来的块看不见，右键也点不着
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            if not (hang_qu.top() - 2 <= y <= hang_qu.bottom() + 2):
                continue
            qi, zhi, _w = self._zimu[xu]
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            if x1 - 2 <= x <= x2 + 2:
                return xu
        return -1

    def _ms_xifu_rongcha(self):
        """吸附的范围有多大：屏幕上 XIFU_PX 像素换成毫秒是多少

        按像素算，视图放大缩小后手感一样——永远都是"离得就差几个像素才吸"。
        """
        qu = self._guidao_qu()
        ke = self._keshi_ms()
        if qu.width() <= 0 or ke <= 0:
            return 0.0
        return ke * float(self.XIFU_PX) / qu.width()

    def _xifu_dao(self, ms, paichu):
        """把一个时间点吸到别的字幕块的起止边上（离得够近才吸）

        返回 (吸完的时间, 吸到了哪个时间点)；附近没别人的边就是 (ms, None)。
        paichu 是正拖的那块，不能吸到它自己的另一头上去。
        """
        rong = self._ms_xifu_rongcha()
        if rong <= 0:
            return ms, None
        zui, zui_cha = None, None
        for xu, (qi, zhi, _w) in enumerate(self._zimu):
            if xu == paichu:
                continue
            for dian in (int(qi), int(zhi)):
                cha = abs(ms - dian)
                if cha <= rong and (zui_cha is None or cha < zui_cha):
                    zui, zui_cha = dian, cha
        return (ms, None) if zui is None else (zui, zui)

    def _xifu_zheng_kuai(self, xin_qi, chang, paichu):
        """整块平移时：左右两条边都试着吸，哪条离得近就按哪条对齐

        返回 (吸完的新开头, 吸到了哪个时间点)。
        """
        a, shun_a = self._xifu_dao(xin_qi, paichu)
        b, shun_b = self._xifu_dao(xin_qi + chang, paichu)
        if shun_a is None and shun_b is None:
            return xin_qi, None
        if shun_b is None:
            return a, shun_a
        if shun_a is None:
            return b - chang, shun_b
        if abs(shun_a - xin_qi) <= abs(shun_b - (xin_qi + chang)):
            return a, shun_a
        return b - chang, shun_b

    def _zimu_tuo_dao(self, x, y=None):
        """拖动中：左右 = 改本块起止时间，上下 = 换到别的行（松手才提交）

        拖着走过别的字幕块的起止边附近时，自动吸上去对齐。
        """
        tuo = self._tuo_zimu
        if tuo is None or not (0 <= tuo["xu"] < len(self._zimu)):
            return
        if not tuo["dong"]:
            # 还在"点一下"的范围内（左右都没挪够 3 像素），先不算拖
            an_y = tuo.get("an_y")
            if abs(x - tuo["an_x"]) < 3 and (
                an_y is None or y is None or abs(y - an_y) < 3
            ):
                return
            tuo["dong"] = True

        if y is not None:
            self._zimu_tuo_hang(tuo, y)

        ms = self._x_to_ms(x)
        zui_xiao = 1
        if self._fps > 0:
            zui_xiao = max(1, int(round(1000.0 / self._fps)))   # 最短一帧
        qi, zhi = tuo["qi"], tuo["zhi"]
        shun = None
        if tuo["buwei"] == "zuo":
            qi = max(0, min(ms, zhi - zui_xiao))
            qi, shun = self._xifu_dao(qi, tuo["xu"])
            qi = max(0, min(qi, zhi - zui_xiao))
        elif tuo["buwei"] == "you":
            zhi = min(self._shichang, max(ms, qi + zui_xiao))
            zhi, shun = self._xifu_dao(zhi, tuo["xu"])
            zhi = min(self._shichang, max(zhi, qi + zui_xiao))
        else:
            chang = zhi - qi
            xin_qi = ms - (tuo["an_ms"] - tuo["qi"])
            xin_qi = max(0, min(self._shichang - chang, xin_qi))
            xin_qi, shun = self._xifu_zheng_kuai(xin_qi, chang, tuo["xu"])
            xin_qi = max(0, min(self._shichang - chang, xin_qi))
            qi, zhi = xin_qi, xin_qi + chang
        self._xifu_ms = shun
        self._zimu[tuo["xu"]] = (int(qi), int(zhi), self._zimu[tuo["xu"]][2])
        self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）
        self.update()

    def _zimu_tuo_hang(self, tuo, y):
        """拖动中上下移动：按鼠标走过的距离把这块挪到第几行

        行高用按下那一刻的行高，出发点用按下时那块原来在第几行 —— 不拿实时行高
        算，不然目标行一超出现有行数、行数就涨、行高就变，下一帧又算回原来那行，
        块就卡在最下面一行拖不出去了（原来就是这么卡住的）。
        往下拖过半行高就落到下一行，一直往下拖就一直往下，最多 ZIMU_HANG_ZUIDA 行。
        """
        tiao = self._zimu_qu(self._guidao_qu())
        if tiao.height() <= 0:
            return
        an_y = tuo.get("an_y")
        if an_y is None:
            return
        hangshu = max(1, int(tuo.get("hangshu") or 1))
        hang_gao = max(1.0, tiao.height() / float(hangshu))
        an_hang = int(tuo.get("an_hang") or 0)
        xin = an_hang + int(round((y - an_y) / hang_gao))
        xin = max(0, min(xin, self.ZIMU_HANG_ZUIDA - 1))
        xu = int(tuo["xu"])
        if xu >= len(self._zimu_tao):
            self._zimu_tao.extend([0] * (xu + 1 - len(self._zimu_tao)))
        if xin != self._zimu_tao[xu]:
            self._zimu_tao[xu] = xin
            self._jing_ban += 1     # 字幕数据变了，静层缓存作废（见 _jing_tu）

    def _qu_bofang_tupian(self, qu):
        """把当前视图这段波形画成一张图缓存起来（只画一次，之后直接贴）"""
        if qu.width() <= 0 or qu.height() <= 0:
            return QtGui.QPixmap()
        ke = self._keshi_ms()
        man = self.man_liang_cheng()
        key = (
            self._shi_ms,
            ke,
            qu.width(),
            qu.height(),
            self._bo_you,
            man,
            self._bo_fangda,
        )
        if self._huatu_huancun is not None and self._huatu_huancun[0] == key:
            return self._huatu_huancun[1]

        c = _ys()
        tupian = QtGui.QPixmap(qu.width(), qu.height())
        tupian.fill(QtCore.Qt.transparent)
        if self._bo_you <= 0 or ke <= 0:
            self._huatu_huancun = (key, tupian)
            return tupian

        # 「毫秒 -> 格号」的除数：一格 = BO_HAO_MIAO 毫秒（解码线程就是按这个
        # 格长把采样点分组的）。以前这里误用了「每格的采样点数」，等于把时间轴
        # 压缩了 BO_CAN_YANG_LV/1000 倍：屏幕上每一列只取到零点几毫秒的一个瞬间，
        # 语音那种忽高忽低的波形大半被跳过去，只剩持续大音量才画得出来。
        mei_ge_haomiao = float(max(1, BO_HAO_MIAO))
        kuan = qu.width()
        gao = qu.height()
        ban = gao / 2.0 - 2.0

        # 每一列像素覆盖的毫秒区间 -> 取这段的最大/最小振幅
        bian = np.linspace(
            self._shi_ms, self._shi_ms + ke, kuan + 1, dtype=np.float64
        )
        qi = np.clip(
            np.floor(bian / mei_ge_haomiao).astype(np.int64), 0, self._bo_you
        )
        shang = np.zeros(kuan, dtype=np.float32)
        xia = np.zeros(kuan, dtype=np.float32)
        for i in range(kuan):
            a = int(qi[i])
            b = int(qi[i + 1])
            if b <= a:
                b = a + 1
            if a >= self._bo_you:
                break
            b = min(b, self._bo_you)
            shang[i] = self._bo_max[a:b].max()
            xia[i] = self._bo_min[a:b].min()

        xian = []
        for i in range(kuan):
            # 振幅乘上缩放倍率：倍率大了波形就顶到上下边缘（超出部分被图片裁掉）
            y1 = gao / 2.0 - shang[i] * self._bo_fangda / man * ban
            y2 = gao / 2.0 - xia[i] * self._bo_fangda / man * ban
            if y2 - y1 < 1.0:
                y1 -= 0.5
                y2 += 0.5
            xian.append(QtCore.QLineF(i + 0.5, y1, i + 0.5, y2))

        hb = QtGui.QPainter(tupian)
        hb.setRenderHint(QtGui.QPainter.Antialiasing, False)
        hb.setPen(QtGui.QPen(QtGui.QColor(c["bo"]), 1))
        hb.drawLines(xian)
        hb.end()

        self._huatu_huancun = (key, tupian)
        return tupian

    def _hua_chidu(self, huabi, qu):
        c = _ys()
        if self._shichang <= 0 or qu.width() <= 0:
            return
        bu_miao = self._xuan_buchang()
        bu_ms = bu_miao * 1000
        ziti = huabi.font()
        ziti.setPointSize(8)
        huabi.setFont(ziti)
        fm = QtGui.QFontMetrics(ziti)

        huabi.fillRect(
            QtCore.QRect(qu.left(), 0, qu.width(), self.CHIDU_GAO),
            QtGui.QColor(c["mian"]),
        )

        fu = QtGui.QColor(c["biankuang_liang"])
        fu.setAlpha(70)

        # 主刻度之间再补一层小刻度（每格一分为五）：只有粗刻度时，两个标签
        # 之间一大片空，看不出时间走到哪儿了。小刻度太挤（不到 8 像素）就不画。
        ke = self._keshi_ms()
        xi_ms = int(bu_ms) // 5
        if xi_ms > 0 and ke > 0 and qu.width() * xi_ms / float(ke) >= 8:
            xiao = QtGui.QColor(c["biankuang_liang"])
            xiao.setAlpha(160)
            huabi.setPen(xiao)
            xi = int(self._shi_ms // xi_ms * xi_ms)
            xi = max(0, min(xi, self._shichang))
            while xi <= self._shichang:
                if int(xi) % int(bu_ms):
                    x = self._ms_to_x(xi)
                    if x > qu.right() + 4:
                        break
                    huabi.drawLine(x, self.CHIDU_GAO - 8, x, self.CHIDU_GAO)
                xi += xi_ms

        ms = int(self._shi_ms // bu_ms * bu_ms)
        ms = max(0, min(ms, self._shichang))
        shang_ge_y = qu.left() - 999
        while ms <= self._shichang:
            x = self._ms_to_x(ms)
            if x > qu.right() + 4:
                break
            huabi.setPen(QtGui.QColor(c["wenzi_ci"]))
            huabi.drawLine(x, self.CHIDU_GAO - 13, x, self.CHIDU_GAO)
            huabi.setPen(fu)
            huabi.drawLine(x, self.CHIDU_GAO, x, qu.bottom())
            huabi.setPen(QtGui.QColor(c["wenzi_ci"]))
            wenben = _shijian_wenben(ms, self._fps).rsplit(":", 1)[0]
            kuan = fm.horizontalAdvance(wenben)
            tx = max(qu.left(), min(qu.right() - kuan, x - kuan // 2))
            if tx > shang_ge_y + 14:
                huabi.drawText(tx, fm.ascent() + 3, wenben)
                shang_ge_y = tx + kuan
            ms += bu_ms

    def _hua_xuanfu_zimu(self, huabi, qu):
        """鼠标悬在哪块字幕上：那块描一圈亮边，底下整个轨道也亮出一条带子

        不点也能看出鼠标对着的是哪一块、这块占了多长（一直贯到轨道底下）。
        """
        xu = self._xuanfu_zimu
        if xu is None or not (0 <= xu < len(self._zimu)) or self._shichang <= 0:
            return
        qi, zhi, _w = self._zimu[xu]
        x1 = self._ms_to_x(qi)
        x2 = self._ms_to_x(zhi)
        if x2 < x1:
            x1, x2 = x2, x1
        if x2 - x1 < 3:
            x2 = x1 + 3
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
        kuan = x2 - x1
        kuang = QtCore.QRect(x1, hang_qu.top(), max(1, kuan), hang_qu.height())

        c = _ys()
        dai = QtGui.QColor(YANSE_ZIMU)
        dai.setAlpha(50)
        # 竖带只从字幕块下边缘往下画（波形那一段），别糊到字幕块上
        huabi.fillRect(
            QtCore.QRect(
                kuang.left(),
                tiao.bottom() + 1,
                kuang.width(),
                max(0, qu.bottom() - tiao.bottom()),
            ),
            dai,
        )
        if xu in self._xuan_duo:
            # 这块已经选中：选中本身就是一圈绿框，再描一圈会正好压在绿框上，
            # 鼠标一放上去就看不见选中了。所以只留底下的竖带，不再描边。
            return
        # 描边用主题的前景色（浅色主题深、深色主题浅），两个主题下都看得见。
        # 往里缩 1 像素再画：2 像素的笔是以边界为中心铺开的，不缩就会糊到块外面去。
        huabi.setPen(QtGui.QPen(QtGui.QColor(c["wenzi"]), 2))
        huabi.setBrush(Qt.NoBrush)
        huabi.drawRect(kuang.adjusted(1, 1, -1, -1))

    def _hua_xuan_lv(self, huabi, qu):
        """选中的字幕块：块内部描一圈绿框

        这一圈不能画进静层（见 _jing_tu）：选择是鼠标每一动都在变的
        （Ctrl 点选 / 框选 /「选中播放头之前所有字幕块」一下选几百块），
        塞进静层就是每改一次选择整条轨道重画一遍 —— 800 块时一次一百多
        毫秒，点一下右键菜单就卡死。所以挪到实时层：静层那张图一动不动，
        只把选中那几块描个框。
        底色和文字都保持原样（选中只是"圈一下"，内容一个像素都不动）。
        """
        if not self._xuan_duo:
            return
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        bian = QtGui.QColor(YANSE_ZIMU_XUAN)
        huabi.setPen(Qt.NoPen)
        for xu in self._xuan_duo:
            if xu in self._yin_xu:
                continue            # 藏起来的块不画，绿框也不能画
            if not (0 <= xu < len(self._zimu)):
                continue
            qi, zhi, _w = self._zimu[xu]
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            if x2 < qu.left() or x1 > qu.right():
                continue
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            kuai = QtCore.QRect(
                x1, hang_qu.top(), max(1, x2 - x1), hang_qu.height()
            )
            kuai = kuai.intersected(tiao)
            if kuai.width() <= 0:
                continue
            kuan_bi = 5     # 选中那圈绿 5 像素（跟播放头压着的红一样粗）
            if kuan_bi * 2 + 1 > kuai.width():
                huabi.fillRect(kuai, bian)
            else:
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuai.width(), kuan_bi), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.left(), kuai.bottom() - kuan_bi + 1, kuai.width(), kuan_bi
                    ),
                    bian,
                )
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuan_bi, kuai.height()), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.right() - kuan_bi + 1, kuai.top(), kuan_bi, kuai.height()
                    ),
                    bian,
                )

    def _hua_xifu(self, huabi, qu):
        """拖着字幕块吸到别的块边上时，在那条边上画一根实线

        不然只是块自己对齐上了，眼睛看不出来到底是吸上了还是差一点点。
        """
        if self._xifu_ms is None:
            return
        x = self._ms_to_x(self._xifu_ms)
        if x < qu.left() - 8 or x > qu.right() + 8:
            return
        c = _ys()
        huabi.save()
        huabi.setPen(QtGui.QPen(QtGui.QColor(c["zhuse"]), 2))
        huabi.drawLine(x, qu.top(), x, qu.bottom())
        huabi.restore()

    def _hua_kuai_zai(self, huabi, qu):
        """播放头正压着的那几块：描边换成"正播到这块"的红

        这一圈不能画进静层（见 _jing_tu）：播放的时候播放头每一换块都要重画，
        塞进静层就是每换块整条轨道重画一遍，白等一百多毫秒。所以挪到实时层，
        静层那张图一动不动，只重画这几块所在的那一小片。
        拖动播放头的时候不画：那会儿鼠标说了算，红圈跟着手乱跑没意义。
        """
        if self._tuodong or self._kuaisu or not self._zai_kuai:
            return
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        bian = QtGui.QColor(YANSE_ZIMU_ZAI)
        huabi.setPen(Qt.NoPen)
        for xu in self._zai_kuai:
            if xu in self._yin_xu:
                continue            # 藏起来的块不画，红框也不能画
            if not (0 <= xu < len(self._zimu)) or xu in self._xuan_duo:
                continue            # 选中的那圈绿框优先，别盖上去
            qi, zhi, _w = self._zimu[xu]
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            kuai = QtCore.QRect(
                x1, hang_qu.top(), max(1, x2 - x1), hang_qu.height()
            )
            kuai = kuai.intersected(tiao)
            if kuai.width() <= 0:
                continue
            kuan_bi = 5     # 播放头压着的红框 5 像素（跟选中那圈绿一样粗）
            if kuan_bi * 2 + 1 > kuai.width():
                huabi.fillRect(kuai, bian)
            else:
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuai.width(), kuan_bi), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.left(), kuai.bottom() - kuan_bi + 1, kuai.width(), kuan_bi
                    ),
                    bian,
                )
                huabi.fillRect(
                    QtCore.QRect(kuai.left(), kuai.top(), kuan_bi, kuai.height()), bian
                )
                huabi.fillRect(
                    QtCore.QRect(
                        kuai.right() - kuan_bi + 1, kuai.top(), kuan_bi, kuai.height()
                    ),
                    bian,
                )

    def _hua_bofangtou(self, huabi, qu):
        c = _ys()
        x = self._ms_to_x(self._bofangtou)
        if x < qu.left() - 8 or x > qu.right() + 8:
            return
        huabi.setPen(QtGui.QPen(QtGui.QColor(c["hong"]), 2))
        huabi.drawLine(x, 0, x, qu.bottom())

    def _hua_xuanfu(self, huabi):
        if self._xuanfu_x is None or self._shichang <= 0:
            return
        c = _ys()
        ms = self._x_to_ms(self._xuanfu_x)
        x = self._ms_to_x(ms)
        yu = QtGui.QColor(c["zhuse"])
        yu.setAlpha(170)
        huabi.save()
        huabi.setPen(QtGui.QPen(yu, 1, Qt.PenStyle.DashLine))
        huabi.drawLine(x, self.CHIDU_GAO, x, self._guidao_qu().bottom())
        huabi.restore()

    # ---- 鼠标 ----
    def _kai_shi_tuo_zimu(self, xu, buwei, x, bao_xuan=False, y=None):
        """按下字幕块：选中它，并进入拖动态（松手才提交）

        bao_xuan=True 表示这块本来就在多选里，保持多选不动（只拖它这一块）。
        y 是按下时的上下位置：上下拖 = 把这块挪到别的行。
        """
        qi, zhi, _w = self._zimu[xu]
        if bao_xuan:
            self._miao_dian = int(xu)
            self._xuan_zhong = int(xu)
        else:
            self._xuan_ze_dan(xu)
            self.xuan_zhong.emit(xu)
        self._tuo_zimu = {
            "xu": xu,
            "buwei": buwei,
            "an_x": x,
            "an_y": y,
            "an_ms": self._x_to_ms(x),
            "qi": int(qi),
            "zhi": int(zhi),
            "dong": False,
            # 按下时它本来就在多选里：拖起来先保持整批选中，松手没拖再收敛成单选
            "bao": bool(bao_xuan),
            # 行数和这块原来在第几行都按下时锁死：拖动中行数一变行高就变，
            # 拿实时行高去算目标行会自己往上跳，越拖越乱。
            "hangshu": self._zimu_hang_shu(),
            "an_hang": self._zimu_hang()[xu],
        }
        self._xifu_ms = None

    def _fanyie(self, bu):
        """PgDn / PgUp：前后翻一屏，拿当前屏里头 / 尾那条字幕当对齐点

        往后翻（bu>0）：新视野左边界 = 当前屏最后一条字幕的**起点** —— 翻过去
        那条贴在新屏最左，后面接着的内容都露出来。
        往前翻（bu<0）：新视野右边界 = 当前屏第一条字幕的**结束点** —— 块是从
        起点往右长的，拿起点去顶右边界等于整块掉到屏外面；用结束点顶，那条才
        完整贴在新屏最右，前面接着的内容都露出来。
        屏里一条字幕都没有（大段空白）就按一屏滚，不至于按了没反应。
        只挪视野，播放头不动。
        """
        ke = self._keshi_ms()
        if ke <= 0 or ke >= self._shichang:
            return
        jie = self._shi_ms + ke
        zai = [i for i, (qi, _zhi, _w) in enumerate(self._zimu)
               if self._shi_ms <= qi < jie]
        if zai:
            if bu > 0:
                xin = self._zimu[zai[-1]][0]
            else:
                xin = self._zimu[zai[0]][1] - ke
        else:
            xin = self._shi_ms + (ke if bu > 0 else -ke)
        jiu = self._shi_ms
        self._shi_ms = int(xin)
        self._qia_zheng()
        if self._shi_ms == jiu:
            return
        self._huatu_huancun = None
        self.shitu_bian.emit()
        self.update()

    def keyPressEvent(self, event):
        # 焦点在时间轴上时，左右方向键逐帧移动播放头。时间轴自己拿到焦点后，
        # 按键不会再冒泡到外层窗口，得在这儿接住再喊外面去调帧。
        jian = event.key()
        # Alt + ↑/↓：选中的块整批往上 / 往下挪一条轨道（挪出屏幕会跟着滚）
        if event.modifiers() == Qt.AltModifier:
            if jian == Qt.Key_Up:
                self._yi_zimu_hang(-1)
                event.accept()
                return
            if jian == Qt.Key_Down:
                self._yi_zimu_hang(1)
                event.accept()
                return
        # PgUp / PgDn：前后翻一屏（带字幕对齐，见 _fanyie）
        if jian == Qt.Key_PageUp:
            self._fanyie(-1)
            event.accept()
            return
        if jian == Qt.Key_PageDown:
            self._fanyie(1)
            event.accept()
            return
        if jian == Qt.Key_Left:
            self.fangxiang_jian.emit(-1)
            event.accept()
            return
        if jian == Qt.Key_Right:
            self.fangxiang_jian.emit(1)
            event.accept()
            return
        # Ins = 换到下一条字幕（跟字幕列表回车一个手感）
        if jian == Qt.Key_Insert:
            self.xiayitiao.emit()
            event.accept()
            return
        # Ctrl+A / Ctrl+C / Ctrl+V：全选整条轨道 / 复制选中的块 / 粘一份到下面一行
        if event.modifiers() & Qt.ControlModifier:
            if jian == Qt.Key_A:
                self.quan_xuan_kuai()
                event.accept()
                return
            if jian == Qt.Key_C:
                self.fuzhi_kuai.emit()
                event.accept()
                return
            if jian == Qt.Key_V:
                self.zhantie_kuai.emit()
                event.accept()
                return
        # 回车不在这儿接：让它冒泡到窗口那边（回车 = 建一条新字幕块）
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        # 点一下就把键盘焦点拿过来：后面的空格 / 方向键 / 回车才接得住
        self.setFocus(Qt.MouseFocusReason)
        if self._jian_qu is not None and event.button() == Qt.LeftButton:
            # 按着 J 的这段时间：鼠标不干别的，只把范围那头拉过来（照 ARC）。
            # 点在块上、刻度尺上都不算数 —— 这时候是在"画范围"，不是选块/挪播放头。
            self._j_tuo = True
            self.setCursor(Qt.CrossCursor)
            self.j_qu_tuo.emit()        # 播放中就停下：这头改由鼠标说了算
            self.j_qu_gai.emit(self._x_to_ms(event.pos().x(), xifu=False))
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._shichang > 0:
            x, y = event.pos().x(), event.pos().y()
            # 左上角那个小按钮：开 / 关缩略图条（关掉就跟没加缩略图时一模一样）
            if self._suolvetu_kai_qu().contains(x, y):
                self.shezhi_suolvetu(not self._suolvetu_kai)
                event.accept()
                return
            # 刻度条那一条只归播放头，最先接住：
            # 轨道多了往下滚以后，最上面那几行会探到刻度条位置（画面上被裁掉
            # 看不见，可坐标还在），不先拦这一下，点刻度就被"看不见的块 /
            # 开关"抢走 —— 块被选中、或者那条轨被关掉，播放头根本不动。
            if y <= self._guidao_qu().top():
                self._tuodong = True
                self.tuo_kaishi.emit()      # 先跟外面说一声：鼠标接管播放头了
                ms = self._x_to_ms(x)
                self._bofangtou = max(0, min(int(ms), self._shichang or int(ms)))
                self.tiaozheng.emit(int(ms))
                self.update()
                event.accept()
                return
            # 点在左边那一列轨道开关上：开关这条轨道，别的什么都不做
            kaiguan = self._kaiguan_hang_zai(x, y)
            if kaiguan >= 0:
                self.qiehuan_yin_hang(kaiguan)
                event.accept()
                return
            if self._bo_shou_qu().contains(x, y):
                # 按在波形左上角的小把手上：上下拖 = 调波形振幅缩放
                self._tuo_bo = {"an_y": y, "an_fang": self._bo_fangda}
                self.update()
                event.accept()
                return
            # 点在字幕块上 -> 先选中；接着拖 = 改时间
            xu, buwei = self._zimu_zai_dian(x, y)
            xiu = event.modifiers()
            # Ctrl / Shift 点击只改选择：不拖动，也不跳转
            # Alt 点击 = 跨轨加选（Ctrl 那个只在一条轨里选）
            if xu >= 0 and (xiu & Qt.AltModifier):
                self._jia_jian_xuan(xu, kua_gui=True)
                event.accept()
                return
            if xu >= 0 and (xiu & Qt.ControlModifier):
                self._jia_jian_xuan(xu)
                event.accept()
                return
            if xu >= 0 and (xiu & Qt.ShiftModifier):
                self._lian_xuan(xu)
                event.accept()
                return
            # 点在已经多选中的一块上：选择保持不动，只拖这一块；
            # 没拖动的话松手只是跳到这一段开头，选择照样不变。
            bao = xu >= 0 and len(self._xuan_duo) > 1 and xu in self._xuan_duo
            if xu >= 0 and buwei != "yi":
                # 贴着块的左 / 右边缘按下的，一定是想改长短，优先当拖块
                self._kai_shi_tuo_zimu(xu, buwei, x, bao_xuan=bao, y=y)
                event.accept()
                return
            if self._zai_fen_ge_xian(y):
                # 点在下边缘的分隔线上：上下拖 = 调字幕带多高（贴底时不认，
                # 见 _zai_fen_ge_xian）
                self._tuo_gao = {
                    "an_y": y,
                    "an_gao": self._zimu_gao(self._guidao_qu()),
                }
                self.update()
                event.accept()
                return
            if xu >= 0:
                self._kai_shi_tuo_zimu(xu, buwei, x, bao_xuan=bao, y=y)
                event.accept()
                return
            # 其它空白（字幕带的空处、下面波形那一片）：不动播放头。
            # 按住拖 = 拉一个框框选字幕块（框到哪几行就选哪几行，可跨轨）；
            # 原地松手（没拖）= 清空选中。
            # hang = 起手那一下落在第几条轨上（-1 = 在波形那一片，不限轨）
            self._kuang = {
                "x0": x, "y0": y, "x1": x, "y1": y, "dong": False,
                "hang": self._hang_zai_dian(y),
                # 按住 Alt 起手 = 加选：框到的并进原来那批，不清掉已选的
                "bao": (
                    list(self._xuan_duo)
                    if (event.modifiers() & Qt.AltModifier) else None
                ),
            }
            self._xuanfu_zimu = None
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            if self._bo_shou_qu().contains(event.pos()):
                # 双击小把手：波形振幅缩放回到默认
                self._tuo_bo = None
                self._shezhi_bo_fangda(BO_FANGDA_MOREN)
                _cun_gao_ji(bo_fangda=None)
                event.accept()
                return
            # 双击字幕块：外面切到「字幕编辑」页、把光标放进编辑框，直接开打。
            # 双击的头一下已经先按过一次左键（可能把"拖块"点起来了），这里收掉 ——
            # 双击只是去编辑，不许顺手把块挪了。
            if self._shichang > 0 and self._jian_qu is None:
                xu, _buwei = self._zimu_zai_dian(event.pos().x(), event.pos().y())
                if xu >= 0:
                    self._tuo_zimu = None
                    self._kuang = None
                    self._tuodong = False
                    self._xuan_ze_dan(xu)
                    self.xuan_zhong.emit(int(xu))
                    self.shuangji_zimu.emit(int(xu))
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        self._xuanfu_x = event.pos().x()
        if self._jian_qu is not None:
            # 按着 J：光标一律十字；按下去了就把范围那头拉到鼠标这儿
            self.setCursor(Qt.CrossCursor)
            if self._j_tuo:
                self.j_qu_gai.emit(self._x_to_ms(event.pos().x(), xifu=False))
            super().mouseMoveEvent(event)
            return
        if self._tuo_bo is not None:
            self._bo_fangda_dao(event.pos().y())
        elif self._tuo_gao is not None:
            self._tuo_gao_dao(event.pos().y())
        elif self._tuo_zimu is not None:
            self._zimu_tuo_dao(event.pos().x(), event.pos().y())
        elif self._tuodong and self._shichang > 0:
            self._xuanfu_zimu = None
            # 拖播放头：本地先按鼠标位置画（不吸附帧格，跟着手走），
            # 再把位置告诉外面去定位视频画面。拖动期间外面的回写会被
            # shezhi_bofangtou 挡掉，所以播放头不会被拉回去。
            # 只擦播放头扫过的那一条窄带（别整条重画 —— 波形加所有字幕块
            # 每挪一个像素画一遍，就是拖起来卡的原因）。
            ms = self._x_to_ms(event.pos().x(), xifu=False)
            self._nuo_bofangtou(ms, gensui=False)
            self.tiaozheng.emit(int(ms))
        elif self._kuang is not None:
            # 正在空白处拉框选
            self._kuang_dao(event.pos().x(), event.pos().y())
        else:
            # 光标提示：块左右边缘 = 左右拉伸（拖长短）、字幕带下边缘 =
            # 上下拉伸（拖高度）、波形左上角小把手 = 上下拉伸（调振幅）、
            # 别的地方 = 手型
            x, y = event.pos().x(), event.pos().y()
            xu, buwei = self._zimu_zai_dian(x, y)
            # 鼠标对着哪块：那块描边、底下整条轨道也亮出来（不点也有反馈）
            self._xuanfu_zimu = xu if xu >= 0 else None
            bian = (xu, buwei) if (xu >= 0 and buwei != "yi") else None
            zai_shou = bian is None and self._bo_shou_qu().contains(x, y)
            zai_fen = bian is None and not zai_shou and self._zai_fen_ge_xian(y)
            huan = False
            if bian != self._zimu_bian_yu:
                self._zimu_bian_yu = bian
                huan = True
            if zai_fen != self._fen_ge_liang:
                self._fen_ge_liang = zai_fen
                huan = True
            if zai_shou != self._bo_shou_liang:
                self._bo_shou_liang = zai_shou
                huan = True
            if huan:
                if zai_shou:
                    self.setCursor(Qt.SizeVerCursor)
                elif bian is not None:
                    self.setCursor(Qt.SizeHorCursor)
                elif zai_fen:
                    self.setCursor(Qt.SizeVerCursor)
                else:
                    self.setCursor(Qt.PointingHandCursor)
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._j_tuo:
            # 松鼠标只是"这头拉完了"，块等松开 J 才建（手不用离开 J，还能接着拖）
            self._j_tuo = False
            event.accept()
            return
        if event.button() == Qt.LeftButton:
            if self._tuo_bo is not None:
                # 松手：振幅缩放就这样了（拖动过程里已经实时改过），记下来下次打开还是这么大
                self._tuo_bo = None
                _cun_gao_ji(bo_fangda=round(self._bo_fangda, 4))
                self.update()
            if self._tuo_gao is not None:
                # 松手：把这次调好的高度记下来，下次打开还是这么高
                self._tuo_gao = None
                if self._zimu_gao_guding is not None:
                    _cun_zimu_gao(self._zimu_gao_guding)
                self.update()
            tuo = self._tuo_zimu
            if tuo is not None:
                self._tuo_zimu = None
                self._xifu_ms = None
                xu = tuo["xu"]
                if tuo["dong"] and 0 <= xu < len(self._zimu):
                    qi, zhi, _w = self._zimu[xu]
                    if (int(qi), int(zhi)) != (tuo["qi"], tuo["zhi"]):
                        self.zimu_tuo.emit(int(xu), int(qi), int(zhi))
                elif tuo.get("bao") and 0 <= xu < len(self._zimu):
                    # 多选状态下"点"了一下这块（没拖动）：把它单独选中，
                    # 其余那批撤掉 —— 不用先找空白点一下取消再回来点
                    self._xuan_ze_dan(xu)
                    self.xuan_zhong.emit(int(xu))
                self.update()
            if self._tuodong:
                # 松手了：这时才把位置吸附到整帧并提交一次，
                # 播放头落到精确帧上，也把外面的回写解禁。
                self._tuodong = False
                ms = self._x_to_ms(event.pos().x())
                self._bofangtou = max(0, min(int(ms), self._shichang or int(ms)))
                self.tuo_jieshu.emit()       # 先跟外面说一声：手松了
                self.tiaozheng.emit(int(ms))  # 这一下才真定位（画面 + 音频）
                self.update()
            self._tuodong = False
            self._kuang_fang()
        super().mouseReleaseEvent(event)

    def _kuang_dao(self, x, y):
        """拉框选中：起点到鼠标之间那个矩形，四个方向都能拉

        照 ARC：拖的过程中**碰到就选中**，不用等松手 —— 框拉到哪儿，
        被框压住的块当场就亮起来，往回缩也会当场取消。
        """
        k = self._kuang
        if k is None:
            return
        k["x1"], k["y1"] = x, y
        if not k["dong"] and (
            abs(k["x1"] - k["x0"]) > self.KUANG_DONG_PX
            or abs(k["y1"] - k["y0"]) > self.KUANG_DONG_PX
        ):
            # 拖过几个像素才算框选（手抖一下不算）
            k["dong"] = True
            self.setCursor(Qt.CrossCursor)
        if k["dong"]:
            ming = self._kuang_ming_zhong()
            if k.get("bao"):
                # Alt 起手的框选 = 加选：框里的并进起手前那批，往回缩也只减框里的
                ming = sorted(set(k["bao"]) | set(ming))
            if ming != self._xuan_duo:
                # 只有"框到的块变了"才重设选中并通知外面：每挪一个像素都
                # 去刷一遍字幕列表没必要，那一批本来就是同一次选择
                self._xuan_duo = list(ming)
                self._xuan_zhong = ming[-1] if ming else -1
                self._miao_dian = ming[-1] if ming else None
                self.kuang_xuan.emit(list(ming))
        self.update()

    def _kuang_ju(self):
        """选框的像素矩形（起点终点对角，不分成谁大谁小）"""
        k = self._kuang
        if k is None:
            return QtCore.QRect()
        return QtCore.QRect(
            QtCore.QPoint(min(k["x0"], k["x1"]), min(k["y0"], k["y1"])),
            QtCore.QPoint(max(k["x0"], k["x1"]), max(k["y0"], k["y1"])),
        )

    def _kuang_ming_zhong(self):
        """框套住了哪几块（按屏幕上块的像素矩形相交算）

        框到哪几行就选哪几行的块，**可以跨轨**：分了十几条轨之后从上面拉到
        下面，一次就能把这一片全选上（以前只认起手那条轨，分轨之后框选就
        形同废掉）。
        """
        if self._kuang is None or not self._zimu:
            return []
        ju = self._kuang_ju()
        qu = self._guidao_qu()
        tiao = self._zimu_qu(qu)
        hang = self._zimu_hang()
        hangshu = self._zimu_hang_shu()
        ming = []
        for xu in range(len(self._zimu)):
            if xu in self._yin_xu:
                continue        # 藏起来的块看不见，框选也不圈它
            hang_qu = self._zimu_hang_kuang(tiao, hang[xu], hangshu)
            qi, zhi, _w = self._zimu[xu]
            x1 = self._ms_to_x(qi)
            x2 = self._ms_to_x(zhi)
            if x2 < x1:
                x1, x2 = x2, x1
            if x2 - x1 < 3:
                x2 = x1 + 3
            kuai = QtCore.QRect(
                x1, hang_qu.top(), max(1, x2 - x1), hang_qu.height()
            )
            if ju.intersects(kuai):
                ming.append(xu)
        return ming

    def _kuang_fang(self):
        """松手：框选结果按拖动中实时选好的定下（没拖过 = 就是点了一下空白）"""
        if self._kuang is None:
            return
        dong = self._kuang["dong"]
        bao = bool(self._kuang.get("bao"))
        self._kuang = None
        self.setCursor(Qt.PointingHandCursor)
        if dong or bao:
            # 拖过：选谁在拖动中已经实时选好了
            # Alt 起手的：这一下只是"想加选但没框到东西"，原来那批留着
            return
        # 没拖（就是点了一下空白）：清空选中
        if self._xuan_duo or self._xuan_zhong >= 0:
            self._xuan_ze_dan(-1)
            self.xuan_zhong.emit(-1)
        self.update()

    def contextMenuEvent(self, event):
        """右键时间轴画布：弹这一个菜单（位置那两项由主窗口回调补上）"""
        self.tan_caidan(event.globalPos(), event.pos())

    def tan_caidan(self, quanju, dian=None):
        """时间轴的右键菜单，只此一处

        - 点在字幕块上：块操作（上移轨道 / 下移轨道 / 合并 / 删除）
        - 任何位置：「以时间轴切片」「切片设置…」（没块时不给切）
        - 末尾「谁放在下方」：由主窗口回调填（点工具条 / 边框进来时 dian=None，
          就只当没点在块上）
        """
        xuan = []
        dian_xu = -1        # 右键压在哪个字幕块上（-1 = 没压在块上）
        if dian is None:
            # 从外框 / 工具条 / 键盘调起来的右键菜单没带坐标：拿鼠标现在的屏幕
            # 位置换算成画布坐标，照样能认出压着的是哪一块 —— 不然「清空文本」
            # 永远是灰的（外框那条路传的就是 None）
            try:
                dian = self.mapFromGlobal(QtGui.QCursor.pos())
            except (TypeError, RuntimeError):
                dian = None
        if dian is not None and self._shichang > 0 and self._zimu:
            xu, _buwei = self._zimu_zai_dian(dian.x(), dian.y())
            if xu < 0:
                # 严口径没认出来（点在块上沿 / 边缘一两像素、点在字幕区边框外
                # 一点）—— 右键菜单用宽口径再认一次，别让它落到"空白处"那套
                xu = self._zimu_zai_dian_song(dian.x(), dian.y())
            if xu >= 0:
                dian_xu = xu
                # 右键不抢选择：点在一块**已经选中的**块上才出菜单①（对整批操作），
                # 点在一块**没选中**的块上就出菜单②（只针对这一块，不改变现有选择）
                if xu in self._xuan_duo:
                    xuan = self.xuan_zhong_liebiao()

        cai = QtWidgets.QMenu(self)
        a_shang = a_xia = a_he = a_shan = a_yanse = a_yanse_quan = None
        a_jianbian = None
        a_shuohua_fenpei = None
        a_shuohua_fen_gui = None
        a_hebing_gui = None
        a_xinjian_xuan = None
        a_qingwen = None
        a_yangshi_yanse = None
        a_yangshi_fen_gui = None
        a_meitiao_fen_gui = None
        a_jiange = None
        a_yin_gui = a_jia_gui = a_xian_gui = None
        a_zhi_qian = a_zhi_hou = None
        a_he_xuan_gui = a_he_zheng_gui = a_chaifen = None
        mu_qian, mu_hou = [], []
        # ==========================================================
        # 时间轴右键一共两套菜单，按"右键点到的块是不是选中的"分：
        #   菜单①【选中字幕块的右键菜单】
        #       右键点在一块**已经选中**的块上 —— 对整批选中的块操作
        #   菜单②【非选中字幕块的右键菜单】
        #       右键点在一块**没选中**的块上（或点在空白处）—— 只针对这一块
        # 右键不改变选择，所以点没选中的块不会跳成菜单①。
        # 「清空文本」两套里都有，右键压着哪一块就清哪一块（dian_xu）。
        # ==========================================================
        # ---- 菜单①：选中字幕块 ----------------------------------
        if xuan:
            hang = self._zimu_hang()
            biao = cai.addAction(f"操作 {len(xuan)} 段字幕")
            biao.setEnabled(False)
            cai.addSeparator()
            a_shang = cai.addAction("上移轨道")
            a_shang.setEnabled(any(hang[x] > 0 for x in xuan))
            a_xia = cai.addAction("下移轨道")
            a_xia.setEnabled(
                all(hang[x] < self.ZIMU_HANG_ZUIDA - 1 for x in xuan)
            )
            a_yin_gui = cai.addAction("关闭这条轨道（字幕块变灰）")
            cai.addSeparator()
            # 选中播放头之前 / 之后所有字幕块：只算选中块所在的那几条轨
            # （选中几条轨就几条，别的轨一块不碰）；括号里是轨道号，动态显示。
            # 播放头正压着的那块两头都算 —— 之前那项里有它，之后那项里也有它。
            hao = "、".join(str(h + 1) for h in sorted({hang[x] for x in xuan}))
            mu_qian = self._bofangtou_qianhou_mu(xuan, True)
            mu_hou = self._bofangtou_qianhou_mu(xuan, False)
            a_zhi_qian = cai.addAction(
                f"选中播放头之前所有字幕块（第 {hao} 轨）"
            )
            a_zhi_qian.setEnabled(bool(mu_qian))
            a_zhi_hou = cai.addAction(
                f"选中播放头之后所有字幕块（第 {hao} 轨）"
            )
            a_zhi_hou.setEnabled(bool(mu_hou))
            logger.info(
                f"视频工作台：右键前后块 —— 播放头 "
                f"{int(self.bofangtou_qu() if callable(self.bofangtou_qu) else self._bofangtou)} ms，"
                f"选中 {len(xuan)} 块，轨 {sorted({hang[x] for x in xuan})}，"
                f"之前 {len(mu_qian)} 块，之后 {len(mu_hou)} 块"
            )
            cai.addSeparator()
            a_he = cai.addAction("合并字幕块（Ctrl+M）")
            a_he.setEnabled(len(xuan) >= 2)
            # 轨道层面上的合并（跟上面那个"时间上并成一条"不是一回事）：
            # 选中的这些块一起挪到最上面那条轨
            a_he_xuan_gui = cai.addAction("合并到一条轨道（选中块）")
            a_he_xuan_gui.setEnabled(len(xuan) >= 1)
            # 选中的块所在的那几条轨，整条轨上的块一起挪（不只选中的）
            a_he_zheng_gui = cai.addAction("合并到一条轨道（块所在整轨）")
            a_he_zheng_gui.setEnabled(len(xuan) >= 1)
            # 反操作：只选一块也行 —— 会把它跟时间上压着的块一起找出来分轨
            a_chaifen = cai.addAction("拆分到不同轨道（重叠的块各占一轨）")
            a_chaifen.setEnabled(bool(xuan))
            cai.addSeparator()
            a_shan = cai.addAction(
                "删除字幕块（Delete）" if len(xuan) <= 1
                else f"删除这 {len(xuan)} 段字幕块（Delete）"
            )
            # 做字幕时留下的空壳（建了块忘了写字）：一口气全删，不用一个个点
            a_kong = cai.addAction("删除空字幕块")
            a_kong.setEnabled(any(_zi_mu_kong(z[2]) for z in self._zimu))
            a_kong.triggered.connect(lambda _=False: self.shanchu_kong.emit())
            cai.addSeparator()
            # 渐变发光：给选中的块套 \1vc 四角渐变 / \bord 描边 / \1fg 外发光
            a_jianbian = cai.addAction(
                "设置渐变发光" if len(xuan) <= 1
                else f"设置这 {len(xuan)} 段字幕的渐变发光"
            )
            cai.addSeparator()
            # ⑨ 取色：选中的块（一或多）重新提取文字颜色
            a_yanse = cai.addAction(
                "提取选中字幕块的颜色" if len(xuan) <= 1
                else f"提取这 {len(xuan)} 段字幕块的颜色"
            )
            cai.addSeparator()
        # ---- 菜单②：非选中字幕块（含空白处）----------------------
        else:
            # 【非选中字幕块的右键菜单】右键点在一块没选中的块上就出这一套
            # （你截图里「批量提取字幕颜色」那套）。
            # 「清空文本」：一键清空**全部**字幕块的文字 —— 不用先选中任何块。
            # 块 / 时间 / 样式 / 说话人全留着，只把字清掉。
            a_qingwen = cai.addAction("清空文本")
            a_qingwen.setEnabled(bool(self._zimu))
            # 空字幕块（建了没写字）一口气删掉
            a_kong = cai.addAction("删除空字幕块")
            a_kong.setEnabled(any(_zi_mu_kong(z[2]) for z in self._zimu))
            a_kong.triggered.connect(lambda _=False: self.shanchu_kong.emit())
            cai.addSeparator()
            # 空白处：没选中块 -> 批量提取 + 按颜色设说话人
            a_yanse_quan = cai.addAction("批量提取字幕颜色")
            a_shuohua_fenpei = cai.addAction("用颜色设置样式和说话人")
            a_shuohua_fenpei.setEnabled(bool(self._zimu))
            # 投稿的字幕常没有说话人（大佬们只用样式区分角色），按说话人取色
            # 会整屏一片默认蓝。这一下不看说话人，直接按每条自己的 Style 取色。
            a_yangshi_yanse = cai.addAction("用样式设置字幕块颜色")
            a_yangshi_yanse.setEnabled(bool(self._zimu))
            # 每个说话人一条轨道：同一人说的全排到同一行，认轨 / 改样式都方便
            a_shuohua_fen_gui = cai.addAction("按说话人分轨道")
            a_shuohua_fen_gui.setEnabled(bool(self._zimu))
            # 每个样式一条轨道（投稿稿子常只用样式区分角色）
            a_yangshi_fen_gui = cai.addAction("按样式分轨道")
            a_yangshi_fen_gui.setEnabled(bool(self._zimu))
            # 一条字幕一条轨道：互不遮挡，逐条核对时好用
            a_meitiao_fen_gui = cai.addAction("每条字幕一个轨道")
            a_meitiao_fen_gui.setEnabled(bool(self._zimu))
            # 反过来：全收回第 1 轨（分完轨觉得空轨太多、想还原成一条）
            a_hebing_gui = cai.addAction("合并到一条轨道")
            a_hebing_gui.setEnabled(bool(self._zimu))
            cai.addSeparator()
            # 回车建空白块之后要不要顺手把它选中（勾上 = 建完直接能编辑；
            # 不勾 = 老样子，接着按回车能一条接一条往后建）。勾不勾记在 ini 里。
            a_xinjian_xuan = cai.addAction("创建字幕块后选中字幕块")
            a_xinjian_xuan.setCheckable(True)
            a_xinjian_xuan.setChecked(bool(self.xinjian_xuanzhong))
            cai.addSeparator()
            # 轨道：加一条空轨 / 把关掉的那些重新打开（开关本身在左边眼睛那儿）
            a_jia_gui = cai.addAction("增加一条轨道")
            a_jia_gui.setEnabled(self._zimu_hang_shu() < self.ZIMU_HANG_ZUIDA)
            a_xian_gui = cai.addAction(
                f"重新打开被关掉的 {len(self._yin_hang)} 条轨道"
            )
            a_xian_gui.setEnabled(bool(self._yin_hang))
            cai.addSeparator()

        # 选中轨道 / 保存字幕：两个子菜单都按轨道列（两套右键菜单里都有，
        # 所以放在 if/else 外面）。选中轨道 = 直接把那条轨上的块全选上，
        # 跟下面「保存字幕」一个排法（第几轨 + 几条），一眼看得出选哪条。
        xuan_gui = []       # [(子菜单项, 轨号)]
        cun_gui = []        # [(子菜单项, [轨号] 或 None)]，None = 全部轨道
        if self._zimu:
            tao = self.zimu_hang_quan()
            gui_shu = {}
            for i in range(min(len(tao), len(self._zimu))):
                g = int(tao[i])
                gui_shu[g] = gui_shu.get(g, 0) + 1
            hao_men = sorted(gui_shu)
            cai_xuan_gui = cai.addMenu("选中轨道")
            for g in hao_men:
                a = cai_xuan_gui.addAction(f"第 {g + 1} 轨（{gui_shu[g]} 条）")
                xuan_gui.append((a, g))
            cai.addSeparator()
            cai_cun = cai.addMenu("保存字幕")
            for g in hao_men:
                a = cai_cun.addAction(f"第 {g + 1} 轨（{gui_shu[g]} 条）")
                cun_gui.append((a, [g]))
            if len(hao_men) > 1:
                cai_cun.addSeparator()
                a = cai_cun.addAction(
                    f"全部轨道（{sum(gui_shu.values())} 条）"
                )
                cun_gui.append((a, None))
            cai.addSeparator()

        # 切片两项：跟时间轴上有没有块无关都能进设置；没块时不给切
        a_qie = cai.addAction("以时间轴切片")
        a_qie.setEnabled(bool(self._zimu))
        a_shezhi = cai.addAction("切片设置")
        # 打轴 A / D / T 贴边对齐时留几帧（正数往左 = 更早，负数往右 = 更晚）
        a_jiange = cai.addAction("块间隔帧设置")
        # 缩略图开关：有片子才给点（只开字幕时没东西可抽）
        a_suolvetu = cai.addAction("显示缩略图")
        a_suolvetu.setCheckable(True)
        a_suolvetu.setChecked(bool(self._suolvetu_kai))
        a_suolvetu.setEnabled(bool(self._suolvetu_lujing))

        zhou = lie = None
        if callable(self.tian_weizhi):
            cai.addSeparator()
            zhou, lie = self.tian_weizhi(cai)
        ji_ceng = {}
        if callable(self.tian_ceng):
            cai.addSeparator()
            ji_ceng = self.tian_ceng(cai)

        dian_xuan = cai.exec_(quanju)
        if dian_xuan is None:
            return
        for a, g in xuan_gui:
            if dian_xuan is a:
                self._xuan_zheng_gui(g)
                return
        for a, gui in cun_gui:
            if dian_xuan is a:
                self.cun_zimu_gui.emit(gui)
                return
        if dian_xuan is a_shang:
            self._yi_zimu_hang(-1)
        elif dian_xuan is a_xia:
            self._yi_zimu_hang(1)
        elif dian_xuan is a_he:
            self.hebing_zimu.emit(xuan)
        elif dian_xuan is a_he_xuan_gui:
            self.hebing_xuan_gui.emit(list(xuan))
        elif dian_xuan is a_he_zheng_gui:
            self.hebing_zheng_gui.emit(list(xuan))
        elif dian_xuan is a_chaifen:
            self.chaifen_dao_gui(xuan)
        elif dian_xuan is a_zhi_qian:
            self._xuan_zimu_mu(mu_qian)
        elif dian_xuan is a_zhi_hou:
            self._xuan_zimu_mu(mu_hou)
        elif dian_xuan is a_qingwen:
            # 非选中块菜单里的「清空文本」= 清空全部字幕块的文字（不用先选中）
            self.qingkong_wenben.emit(None)
        elif dian_xuan is a_shan:
            self.shanchu_zimu.emit(xuan)
        elif dian_xuan is a_yin_gui:
            for h in sorted({int(hang[x]) for x in xuan}):
                self.qiehuan_yin_hang(h)
        elif dian_xuan is a_jia_gui:
            self.jia_guidao(1)
        elif dian_xuan is a_xian_gui:
            self.quan_bu_xian_shi()
        elif dian_xuan is a_yanse:
            self.yanse_xuan.emit(xuan)
        elif dian_xuan is a_yanse_quan:
            self.yanse_quan.emit()
        elif dian_xuan is a_shuohua_fenpei:
            self.shuohua_fenpei.emit()
        elif dian_xuan is a_yangshi_yanse:
            self.yangshi_kuai_yanse.emit()
        elif dian_xuan is a_shuohua_fen_gui:
            self.shuohua_fen_gui.emit()
        elif dian_xuan is a_yangshi_fen_gui:
            self.yangshi_fen_gui.emit()
        elif dian_xuan is a_meitiao_fen_gui:
            self.meitiao_fen_gui.emit()
        elif dian_xuan is a_hebing_gui:
            self.hebing_gui.emit()
        elif dian_xuan is a_jianbian:
            self.jianbian_zi.emit(list(xuan))
        elif dian_xuan is a_xinjian_xuan:
            kai = bool(a_xinjian_xuan.isChecked())
            self.xinjian_xuanzhong = kai
            self.xinjian_xuanzhong_gai.emit(kai)
        elif dian_xuan is a_qie:
            self.qiepian.emit()
        elif dian_xuan is a_shezhi:
            self.qiepian_shezhi.emit()
        elif dian_xuan is a_jiange:
            self.kuai_jiange.emit()
        elif dian_xuan is a_suolvetu:
            self.shezhi_suolvetu(not self._suolvetu_kai)
        if callable(self.dian_weizhi):
            self.dian_weizhi(dian_xuan, zhou, lie)
        if callable(self.dian_ceng):
            self.dian_ceng(dian_xuan, ji_ceng)

    def leaveEvent(self, event):
        self._xuanfu_x = None
        self._xuanfu_zimu = None
        gai = self._fen_ge_liang or self._bo_shou_liang
        self._fen_ge_liang = False
        self._bo_shou_liang = False
        if self._zimu_bian_yu is not None:
            self._zimu_bian_yu = None
            gai = True
        if gai:
            self.setCursor(Qt.PointingHandCursor)
        self.update()
        return super().leaveEvent(event)

    def wheelEvent(self, event):
        """滚轮：左右平移整条时间轴，看前面 / 后面的段落用

        往下滚 = 往右看（往后走），往上滚 = 往左看（往前走）。
        一格滚轮挪视野的 1/10 左右，按住滚轮连续滚就是快速拖。
        没放大时（整条视频都在视野里）本来就没得挪，什么都不做。

        按住 Alt / Shift 再滚 = 上下滚轨道，一次滚一整行（不会停在半行上）。
        """
        if self._shichang <= 0:
            event.accept()
            return
        jiao = event.angleDelta().y()
        if jiao == 0:
            jiao = event.angleDelta().x()
        if jiao == 0:
            event.accept()
            return
        if event.modifiers() & (Qt.AltModifier | Qt.ShiftModifier):
            # 上下滚轨道：一格滚轮 = 一行，只落在整行上
            if self._gun_fanwei() > 0:
                self.gun_hang(1 if jiao < 0 else -1)
            event.accept()
            return
        if self._shi_shangxian() <= 0:
            event.accept()
            return
        # 按滚动量成比例地挪（鼠标一格是 120；触摸板一次给一点点，
        # 按比例算就不会一划拉就飞出去）
        bu = int(round(self._keshi_ms() * GUNDONG_BU_BI * abs(jiao) / 120.0))
        bu = max(1, bu)
        self._shi_ms += bu if jiao < 0 else -bu
        self._qia_zheng()
        self._huatu_huancun = None
        self.shitu_bian.emit()
        self.update()
        event.accept()

    def resizeEvent(self, event):
        """尺寸变了：一屏能看见几行跟着变，滚过头的位置拉回范围内"""
        super().resizeEvent(event)
        jiu = self._hang_gun
        self._hang_gun = max(0, min(int(self._hang_gun), self._gun_fanwei()))
        self._jing_huancun = None
        if self._hang_gun != jiu:
            self.shitu_bian.emit()


# ---------------------------------------------------------------------
# 主窗口
# ---------------------------------------------------------------------
class _JiazaiMoxingXiancheng(QtCore.QThread):
    """后台加载检测 / OCR 模型

    模型初始化要好几秒，搁主线程点「开始」整个界面会冻住，
    所以丢后台跑，加载完把结果发回来再真正开始。
    """

    jiazai_wan = pyqtSignal(object, object, object, object, str)
    # 检测模型, OCR 模型, 类别 id, 类别名, 错误说明（空串 = 成功）

    def __init__(self, zhu, canyu, parent=None):
        super().__init__(parent)
        self.zhu = zhu                # 主窗口：借它的 _jiazai_moxing
        self.canyu = canyu
        self.quxiao = False

    def run(self):
        moxing = ocr_moxing = None
        leibie_id = []
        leibie_ming = {}
        cuowu = ""
        try:
            moxing, ocr_moxing, leibie_id, leibie_ming, cuowu = (
                self.zhu._jiazai_moxing(self.canyu)
            )
        except Exception as yi_chang:  # noqa
            logger.error(f"视频工作台：加载模型出错 {yi_chang}")
            cuowu = f"加载模型出错：{yi_chang}"
        self.jiazai_wan.emit(moxing, ocr_moxing, leibie_id, leibie_ming,
                             cuowu)


class _ShangXiaLaShou(QtWidgets.QSplitterHandle):
    """上下大分栏底下那条拉手

    拖到窗口最底下 / 再拖上来，马上跟分栏说一声（不用等松手）。判"到没到最
    底下"必须看鼠标，不能看拉手停在哪儿 —— 下面那一格里头装着时间轴（有最小
    高度），拖到底拉手会被顶住，光看位置永远判不出来。
    """

    def mouseMoveEvent(self, shijian):
        super().mouseMoveEvent(shijian)
        if not (shijian.buttons() & Qt.LeftButton):
            return
        fen = self.splitter()
        if isinstance(fen, ShangXiaFenlan):
            fen.tuo_dong_le(self.ai_zui_di())

    def mouseReleaseEvent(self, shijian):
        super().mouseReleaseEvent(shijian)
        fen = self.splitter()
        if isinstance(fen, ShangXiaFenlan):
            fen.tuo_wan_le(self.ai_zui_di())

    def ai_zui_di(self):
        """鼠标这会儿是不是已经拖到这一栏的最底下了

        留了个 30 像素的宽裕量：下面那一格里装着时间轴（有最小高度），拉手会被
        顶住停在半路，人不会正好把鼠标压到最边上去，得容一点。
        """
        fen = self.splitter()
        if fen is None:
            return False
        dao = fen.mapFromGlobal(QtGui.QCursor.pos()).y()
        return dao >= fen.height() - 30


class ShangXiaFenlan(QtWidgets.QSplitter):
    """上下大分栏：上面是「画面列 + 右栏」，下面那一格放时间轴（或字幕列表）

    照 AEG 的摆法：下面那一格贯穿整个宽度。底下那条拉手拖到最底下（这一格
    基本收没）＝「画面铺满整列」—— 时间轴改塞进右栏、只占右半屏；再把它拖
    上来就变回贯穿整个宽度。拖到就切，不用松手。
    """

    zui_di_le = QtCore.pyqtSignal(bool)      # True=拖到最底了，False=又拖上来了

    def __init__(self, fangxiang, fu=None):
        super().__init__(fangxiang, fu)
        self._shou_zhe = None                # 上次报出去的状态，别反复报

    def createHandle(self):
        return _ShangXiaLaShou(self.orientation(), self)

    def tuo_dong_le(self, ai_zui_di):
        """拖的当中（鼠标一动就来）"""
        self._bao(ai_zui_di)

    def tuo_wan_le(self, ai_zui_di):
        """松手了"""
        self._bao(ai_zui_di)

    def _bao(self, ai_zui_di):
        da_xiao = self.sizes()
        if len(da_xiao) < 2:
            return
        # 鼠标已经在最底下，或者下面那一格已经收得只剩一条边
        shou = bool(ai_zui_di or da_xiao[1] <= 8)
        if shou == self._shou_zhe:
            return
        self._shou_zhe = shou
        self.zui_di_le.emit(shou)


class SiXiangGe(QtWidgets.QWidget):
    """田字四宫格：四条分界线各管各的，拖哪条只动它挨着的两块

    上排「块A | 块B」   竖线 x_shang 分这两块
    下排「块C | 块D」   竖线 x_xia   分这两块
    左列「块A / 块C」   横线 y_zuo   分这两块
    右列「块B / 块D」   横线 y_you   分这两块

    四条线全独立：拖上竖线只有 A/B 变宽窄，C/D 一点不动；拖左横线只有
    A/C 变高低，B/D 一点不动。上下竖线错开时中间那条竖缝、左右横线错开
    时中间那条横缝，就是本控件的底色（四条线全独立绕不开这个代价）。
    """

    bian_le = QtCore.pyqtSignal(str)      # 哪条线拖完了："shang"/"xia"/"zuo"/"you"

    XI = 9          # 拖动条粗细（跟别处分栏手把一样宽）
    ZUI = 8         # 每块最少留这么宽 / 高，再小就拖不动了

    def __init__(self, fu=None):
        super().__init__(fu)
        self.blk = [None, None, None, None]     # A 左上 / B 右上 / C 左下 / D 右下
        self.x_shang = 0                        # 上竖线（像素）
        self.x_xia = 0                          # 下竖线
        self.y_zuo = 0                          # 左横线
        self.y_you = 0                          # 右横线
        self._tuo = None
        self._qi = None
        self.bi = None          # 四条线的比例（窗口变大变小时照这个跟着缩）
        self.gang = {}
        for ming in ("shang", "xia", "zuo", "you"):
            g = QtWidgets.QWidget(self)
            g.setCursor(
                Qt.SizeHorCursor if ming in ("shang", "xia") else Qt.SizeVerCursor
            )
            g.setStyleSheet("background: transparent;")
            g.installEventFilter(self)
            self.gang[ming] = g

    # ---- 摆位置 ----
    def shezhi_kuai(self, a, b, c, d):
        """四块按 A 左上 / B 右上 / C 左下 / D 右下 塞进来"""
        for i, w in enumerate((a, b, c, d)):
            if w is None:
                continue
            if w.parentWidget() is not self:
                w.setParent(self)
            w.show()        # setParent 会让它变隐藏，挂进来得显出来
            self.blk[i] = w
        self.bai()

    def shezhi_xian(self, x_shang, x_xia, y_zuo, y_you):
        W, H = max(1, self.width()), max(1, self.height())
        self.x_shang = int(x_shang if x_shang else W // 2)
        self.x_xia = int(x_xia if x_xia else W // 2)
        self.y_zuo = int(y_zuo if y_zuo else H // 2)
        self.y_you = int(y_you if y_you else H // 2)
        self.bai()

    def xian(self):
        """现在四条线的位置（存配置用）"""
        return (self.x_shang, self.x_xia, self.y_zuo, self.y_you)

    def _jia(self, zhi, zong):
        return max(self.ZUI, min(zong - self.ZUI, int(zhi)))

    def bai(self):
        W, H = self.width(), self.height()
        if W <= 0 or H <= 0:
            return
        x1 = self._jia(self.x_shang or W // 2, W)
        x2 = self._jia(self.x_xia or W // 2, W)
        y1 = self._jia(self.y_zuo or H // 2, H)
        y2 = self._jia(self.y_you or H // 2, H)
        self.x_shang, self.x_xia = x1, x2
        self.y_zuo, self.y_you = y1, y2
        a, b, c, d = self.blk
        if a is not None:
            a.setGeometry(0, 0, x1, y1)
        if b is not None:
            b.setGeometry(x1, 0, W - x1, y2)
        if c is not None:
            c.setGeometry(0, y1, x2, H - y1)
        if d is not None:
            d.setGeometry(x2, y2, W - x2, H - y2)
        ban = self.XI // 2
        # 拖动条照「这条边真正露出来的整段」铺：错位时两块长短不一，
        # 取并集 —— 手放在这条边的哪一段都能抓，不用非得去接缝处。
        shang_gao = max(y1, y2)          # 上竖线：A 右边缘(0..y1) ∪ B 左边缘(0..y2)
        xia_ding = min(y1, y2)           # 下竖线：C 右边缘(y1..H) ∪ D 左边缘(y2..H)
        zuo_kuan = max(x1, x2)           # 左横线：A 下边缘(0..x1) ∪ C 上边缘(0..x2)
        you_qi = min(x1, x2)             # 右横线：B 下边缘(x1..W) ∪ D 上边缘(x2..W)
        self.gang["shang"].setGeometry(x1 - ban, 0, self.XI, max(1, shang_gao))
        self.gang["xia"].setGeometry(
            x2 - ban, xia_ding, self.XI, max(1, H - xia_ding)
        )
        self.gang["zuo"].setGeometry(0, y1 - ban, max(1, zuo_kuan), self.XI)
        self.gang["you"].setGeometry(
            you_qi, y2 - ban, max(1, W - you_qi), self.XI
        )
        for g in self.gang.values():
            g.raise_()
        self.bi = (
            x1 / float(W),
            x2 / float(W),
            y1 / float(H),
            y2 / float(H),
        )

    def resizeEvent(self, shi):
        super().resizeEvent(shi)
        W, H = self.width(), self.height()
        if self.bi and W > 0 and H > 0:
            self.x_shang = int(W * self.bi[0])
            self.x_xia = int(W * self.bi[1])
            self.y_zuo = int(H * self.bi[2])
            self.y_you = int(H * self.bi[3])
        self.bai()

    def eventFilter(self, dui, shi):
        ming = None
        for k, g in self.gang.items():
            if dui is g:
                ming = k
                break
        if ming is None:
            return super().eventFilter(dui, shi)
        lei = shi.type()
        if lei == QtCore.QEvent.MouseButtonPress:
            self._tuo = ming
            self._qi = shi.globalPos()
            return True
        if lei == QtCore.QEvent.MouseMove and self._tuo == ming:
            d = shi.globalPos() - self._qi
            self._qi = shi.globalPos()
            W, H = max(1, self.width()), max(1, self.height())
            if ming == "shang":
                self.x_shang = self._jia(self.x_shang + d.x(), W)
            elif ming == "xia":
                self.x_xia = self._jia(self.x_xia + d.x(), W)
            elif ming == "zuo":
                self.y_zuo = self._jia(self.y_zuo + d.y(), H)
            else:
                self.y_you = self._jia(self.y_you + d.y(), H)
            self.bai()
            return True
        if lei == QtCore.QEvent.MouseButtonRelease and self._tuo == ming:
            self._tuo = None
            self._qi = None
            self.bian_le.emit(ming)
            return True
        return super().eventFilter(dui, shi)


class ShangXiaGang(QtWidgets.QWidget):
    """一条上下拖的细线（握把）：夹在两块之间，只管下面那一块的高度

    田字布局里时间轴塞进了画面列，跟画面竖着摞 —— 这一列不是 QSplitter
    （画面里那套零件搬不得），没有现成的拉手可挂，就给它这么一条：
    上拖，下面那块变高；下拖，变矮。上面画面自己把剩下的空间吃掉。
    """

    an_xia = QtCore.pyqtSignal()        # 按住了（外面把当前高度记下来）
    tuo = QtCore.pyqtSignal(int)        # 拖动位移（像素，往下为正）
    song_kai = QtCore.pyqtSignal()      # 松手了

    def __init__(self, fu=None):
        super().__init__(fu)
        self.setObjectName("YsgShangXiaGang")
        self.setFixedHeight(9)
        self.setCursor(Qt.SizeVerCursor)
        self._qi = None

    def mousePressEvent(self, shijian):
        if shijian.button() == Qt.LeftButton:
            self._qi = shijian.globalPos().y()
            self.an_xia.emit()
            shijian.accept()
            return
        super().mousePressEvent(shijian)

    def mouseMoveEvent(self, shijian):
        if self._qi is not None:
            self.tuo.emit(int(shijian.globalPos().y()) - self._qi)
            shijian.accept()
            return
        super().mouseMoveEvent(shijian)

    def mouseReleaseEvent(self, shijian):
        if self._qi is not None:
            self._qi = None
            self.song_kai.emit()
        super().mouseReleaseEvent(shijian)


# ---------------------------------------------------------------------
# 时间轴切片（右键菜单：以时间轴切片 / 切片设置）
#   把「拖拽ass来对视频进行截图…」那个脚本收进来：按时间轴上现在的块切图，
#   并且直接拿硬字幕的框选区域把字幕条裁出来（省掉黑条 + 手动裁切）。
# ---------------------------------------------------------------------
def _qiepian_moren():
    """切片设置的出厂默认（跟脚本顶部那几个配置项对齐）"""
    return {
        "moshi": QIEPIAN_MOSHI_ZHONG,     # 中间值 / 前后轴
        "zhong_moshi": "delay_frames",    # 中间值偏移方式
        "zhong_zhi": 0,                   # 中间值偏移数值
        "qian_moshi": "delay_frames",     # 前后轴：开始点偏移方式
        "qian_zhi": 0,
        "hou_moshi": "advance_frames",    # 前后轴：结束点偏移方式
        "hou_zhi": 0,
        "yulan": False,                   # 预览切片点：在字幕块里用紫线标出要截的时刻
        "shuchu": "",                     # 空 = 视频所在目录
    }


def _qiepian_ms_wenben(ms):
    """毫秒 -> ASS 时间串 h:mm:ss.cs（跟脚本的 ms_to_timestamp 一个算法）"""
    ms = max(0, int(ms))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    cs = ms // 10
    return "%01d:%02d:%02d.%02d" % (h, m, s, cs)


def _qiepian_wenjian_ming(qi_ms, zhi_ms):
    """切片文件名：VideoSubFinder 那套（时间里的 : 和 . 换成 _，末尾再补个 0）"""
    qi = _qiepian_ms_wenben(qi_ms).replace(":", "_").replace(".", "_") + "0"
    zhi = _qiepian_ms_wenben(zhi_ms).replace(":", "_").replace(".", "_") + "0"
    return "%s__%s%s.jpeg" % (qi, zhi, QIEPIAN_WENJIAN_WEI)


def _chang_lu(lu):
    """Windows 上给路径套一个「长路径」前缀，绕开 260 字符上限。

    视频名 + 目录名一长（日文片名那种），整条路径就超 260，建目录 / 存图会
    一声不吭全失败。套上 \\\\?\\ 之后就没有这个限制了。别的系统原样返回。
    """
    if os.name != "nt":
        return lu
    lu = osp.abspath(lu)
    if lu.startswith("\\\\?\\"):
        return lu
    if lu.startswith("\\\\"):       # 网络路径 \\主机\共享
        return "\\\\?\\UNC\\" + lu[2:]
    return "\\\\?\\" + lu


def _qiepian_wei_tiao(ms, moshi, shu, fps):
    """一个时间点按「延后 / 提前 × 帧 / 秒」挪一下（跟脚本一个算法）"""
    shu = int(shu or 0)
    if shu == 0:
        return max(0, int(ms))
    if "seconds" in str(moshi):
        dong = shu * 1000.0
    else:
        dong = shu * 1000.0 / (float(fps) if fps else 24.0)
    if "advance" in str(moshi):
        ms = ms - dong
    else:
        ms = ms + dong
    return max(0, int(ms))


def _ys_ge_zi_anniu(xuan=False):
    """预览框展开区里那种行号小格子（鼠标移上去变主色）

    直角、不留边 —— 跟表里那些格子一个规矩，别搞成圆角。
    xuan=True：这一条被 Ctrl / Shift 选中了（准备挪到别的组），换成主色
    """
    c = _ys()
    if xuan:
        return f"""
    QPushButton {{
        background-color: {c['zhuse']};
        color: #ffffff;
        border: 1px solid {c['zhuse']};
        border-radius: 0;
        font-size: 11px;
        padding: 0;
    }}
    """
    return f"""
    QPushButton {{
        background-color: {c['mian']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 0;
        font-size: 11px;
        padding: 0;
    }}
    QPushButton:hover {{
        background-color: {c['zhuse']};
        color: #ffffff;
        border-color: {c['zhuse']};
    }}
    """


def _ys_tiao_shu_anniu():
    """预览框「条数」格里那个展开按钮（直角、铺满整格，跟旁边的色块齐）

    不能借视频底栏那个小按钮样式（_ys_ci_anniu_xiao）：那个是圆角 + 定高，
    摆在表格里跟色块对不齐。
    """
    c = _ys()
    return f"""
    QPushButton {{
        background-color: {c['mian']};
        color: {c['wenzi']};
        border: none;
        border-radius: 0;
        font-size: 12px;
        padding: 0 6px;
    }}
    QPushButton:hover {{
        background-color: {c['zhuse']};
        color: #ffffff;
    }}
    QPushButton:disabled {{
        color: {c['wenzi_ci']};
    }}
    """


class _LiushiBuJu(QtWidgets.QLayout):
    """一行一行铺开的布局（一行摆满了就自动换行）—— 摆行号格子用的

    照 anylabeling/views/labeling/vqa/layout.py 里那个 FlowLayout 抄的瘦身版：
    每个格子大小是钉死的，按容器当下的宽度决定一行摆几个，宽度一变就重排。
    """

    def __init__(self, parent=None, jian_ju=4):
        super().__init__(parent)
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(jian_ju)
        self._xiang = []

    def addItem(self, xiang):
        self._xiang.append(xiang)

    def count(self):
        return len(self._xiang)

    def itemAt(self, i):
        return self._xiang[i] if 0 <= i < len(self._xiang) else None

    def takeAt(self, i):
        return self._xiang.pop(i) if 0 <= i < len(self._xiang) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientations(QtCore.Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, kuan):
        return self._pai(QtCore.QRect(0, 0, max(1, int(kuan)), 0), zhi_suan=True)

    def setGeometry(self, kuang):
        super().setGeometry(kuang)
        self._pai(kuang, zhi_suan=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        wei = QtCore.QSize()
        for xiang in self._xiang:
            wei = wei.expandedTo(xiang.minimumSize())
        return wei

    def _pai(self, kuang, zhi_suan):
        """真正摆位置；zhi_suan=True 时只算高度不落地（给 heightForWidth 用）"""
        x, y = kuang.x(), kuang.y()
        hang_gao = 0
        for xiang in self._xiang:
            k = xiang.widget()
            jian_ge = self.spacing()
            if k is not None:
                jian_ge += k.style().layoutSpacing(
                    QtWidgets.QSizePolicy.PushButton,
                    QtWidgets.QSizePolicy.PushButton,
                    Qt.Horizontal,
                )
            xia = x + xiang.sizeHint().width() + jian_ge
            if xia - jian_ge > kuang.right() and hang_gao > 0:
                x, y = kuang.x(), y + hang_gao + jian_ge
                xia = x + xiang.sizeHint().width() + jian_ge
                hang_gao = 0
            if not zhi_suan:
                xiang.setGeometry(
                    QtCore.QRect(QtCore.QPoint(x, y), xiang.sizeHint())
                )
            x = xia
            hang_gao = max(hang_gao, xiang.sizeHint().height())
        return y + hang_gao - kuang.y()


class BianjuDuiqiDialog(QtWidgets.QDialog):
    """⑨里的「边距 / 对齐」：左 / 右 / 垂直三个数 + 九宫格对齐

    跟样式编辑器那块一模一样（数字键盘那种排法：7 8 9 / 4 5 6 / 1 2 3）。
    改的是一套公用值 —— ⑨点确定时建的每一个样式都照这套写边距和对齐，所以
    这部片子出来的样式位置是一致的。想给某一个样式单独挪，事后进样式编辑器。
    """

    def __init__(self, zhi, parent=None):
        super().__init__(parent)
        self.setWindowTitle("边距 / 对齐")
        self.setMinimumWidth(360)
        self._zhi = dict(SHUOHUA_DUIQI_MOREN)
        self._zhi.update(dict(zhi or {}))

        zong = QtWidgets.QVBoxLayout(self)
        zong.setContentsMargins(14, 12, 14, 12)
        zong.setSpacing(10)

        he = QtWidgets.QHBoxLayout()
        he.setSpacing(14)
        self.shuzi = {}
        for jian, zi in (("ml", "左"), ("mr", "右"), ("mv", "垂直")):
            lie = QtWidgets.QVBoxLayout()
            biao = QtWidgets.QLabel(zi)
            biao.setAlignment(Qt.AlignCenter)
            lie.addWidget(biao)
            kuang = QtWidgets.QSpinBox()
            kuang.setRange(-9999, 99999)
            kuang.setValue(int(self._zhi.get(jian) or 0))
            kuang.setFixedWidth(72)
            kuang.setToolTip(f"{zi}边距（像素）")
            lie.addWidget(kuang)
            he.addLayout(lie)
            self.shuzi[jian] = kuang

        wang = QtWidgets.QGridLayout()
        wang.setSpacing(2)
        self.duiqi = {}
        dang = int(self._zhi.get("an") or 2)
        for i, zhi_an in enumerate((7, 8, 9, 4, 5, 6, 1, 2, 3)):
            qian = QtWidgets.QRadioButton(str(zhi_an))
            qian.setToolTip(f"对齐 {zhi_an}（数字键盘那种排法）")
            qian.setChecked(zhi_an == dang)
            wang.addWidget(qian, i // 3, i % 3)
            self.duiqi[zhi_an] = qian
        he.addLayout(wang)
        he.addStretch(1)
        zong.addLayout(he)

        tishi = QtWidgets.QLabel(
            "⑨建的每个样式都照这套边距 / 对齐写一份，所有样式共用这一个。\n"
            "想给某一个样式单独微调，事后进样式编辑器改。"
        )
        tishi.setWordWrap(True)
        zong.addWidget(tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        qu = QtWidgets.QPushButton("取消")
        qu.setStyleSheet(_ys_ci_anniu())
        ding = QtWidgets.QPushButton("确定")
        ding.setStyleSheet(_ys_zhu_anniu())
        for x in (qu, ding):
            x.setFixedHeight(26)
            x.setMinimumWidth(80)
            an.addWidget(x)
        zong.addLayout(an)
        qu.clicked.connect(self.reject)
        ding.clicked.connect(self.accept)

    def jieguo(self):
        """确定之后的这套值：{"an":…, "ml":…, "mr":…, "mv":…}"""
        zhi = {
            "ml": int(self.shuzi["ml"].value()),
            "mr": int(self.shuzi["mr"].value()),
            "mv": int(self.shuzi["mv"].value()),
        }
        for zhi_an, qian in self.duiqi.items():
            if qian.isChecked():
                zhi["an"] = int(zhi_an)
                break
        else:
            zhi["an"] = int(SHUOHUA_DUIQI_MOREN["an"])
        return zhi


class KuaiJiangeDialog(QtWidgets.QDialog):
    """「块间隔帧设置」：A / D / T 贴边对齐时各让开几帧

    字幕轴是横的：左边 = 更早，右边 = 更晚。所以这里的数跟视觉一致：
    正数 = 往左（对齐点提前），负数 = 往右（往后推），0 = 可丁可卯贴上去。
    三个键各配一个数，互不影响。非模态：开着它照样能按 A / D / T 试。
    """

    baocun = pyqtSignal(object)     # 点「确定」：{"a":…, "d":…, "t":…} 交给外面写 ini
    gaile = pyqtSignal(object)      # 窗口里改了一个数：先让 A / D / T 当场照新值对齐

    def __init__(self, ji, parent=None):
        super().__init__(parent)
        self.setWindowTitle("块间隔帧设置")
        self.setModal(False)        # 非模态：开着照样能打轴试手感
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setMinimumWidth(420)
        self._ji = {"a": 0, "d": 0, "t": 0}
        self._ji.update({k: int(v or 0) for k, v in dict(ji or {}).items()
                         if k in self._ji})

        zong = QtWidgets.QVBoxLayout(self)
        zong.setContentsMargins(14, 12, 14, 12)
        zong.setSpacing(10)

        shuo = QtWidgets.QLabel(
            "A 正数字幕块往右扩展 负数往左缩减\n"
            "DT正数字幕块往左扩展 负数往右缩减"
        )
        shuo.setWordWrap(True)
        zong.addWidget(shuo)

        wang = QtWidgets.QGridLayout()
        wang.setHorizontalSpacing(10)
        wang.setVerticalSpacing(8)
        self.shuzi = {}
        for i, (jian, ming, shuo_ming) in enumerate((
            ("a", "A", "当前块尾贴下一块头"),
            ("d", "D", "当前块头贴上一块尾"),
            ("t", "T", "下一块头贴当前块尾"),
        )):
            biao = QtWidgets.QLabel(f"{jian.upper()}：{shuo_ming}")
            wang.addWidget(biao, i, 0)
            kuang = QtWidgets.QSpinBox()
            kuang.setRange(-120, 120)
            kuang.setValue(int(self._ji.get(jian) or 0))
            kuang.setFixedWidth(80)
            kuang.setSuffix(" 帧")
            fang = (
                "正数 = 往右（更晚，块加长），负数 = 往左（更早，块缩短）"
                if jian == "a" else
                "正数 = 往左（更早），负数 = 往右（更晚）"
            )
            kuang.setToolTip(
                fang + "，0 = 贴死\n"
                "这个数只影响按这个键对齐的时候，别的键不受影响"
            )
            wang.addWidget(kuang, i, 1)
            # 改一下就立刻生效：窗口开着能接着按 A / D / T 试手感
            # （不点确定就不写 ini，取消还是原来的值）
            kuang.valueChanged.connect(lambda _=0: self.gaile.emit(self.jieguo()))
            self.shuzi[jian] = kuang
        wang.setColumnStretch(0, 1)
        zong.addLayout(wang)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        qu = QtWidgets.QPushButton("取消")
        qu.setStyleSheet(_ys_ci_anniu())
        ding = QtWidgets.QPushButton("确定")
        ding.setStyleSheet(_ys_zhu_anniu())
        for x in (qu, ding):
            x.setFixedHeight(26)
            x.setMinimumWidth(80)
            an.addWidget(x)
        zong.addLayout(an)
        qu.clicked.connect(self.reject)
        ding.clicked.connect(self._queding)

    def jieguo(self):
        """现在这三个数：{"a":…, "d":…, "t":…}"""
        return {jian: int(kuang.value()) for jian, kuang in self.shuzi.items()}

    def _queding(self):
        """点确定：把三个数交出去写 ini，再关窗"""
        self.baocun.emit(self.jieguo())
        self.accept()


class JianbianZiKuang(QtWidgets.QDialog):
    """渐变发光：渐变（两色 + 方向）、描边、外发光，三样各管各的

    渐变 / 发光都能单开、单关、或者一起开。只负责"拼标签"，字幕文本怎么改由
    外面做。确定后调 biaoqian() 拿那串标签。
    """

    def __init__(
        self,
        you_jianbian=True,
        se_shang="#000000",
        se_xia="#FF0000",
        fangxiang="上下",
        bi_kuan=5,
        bi_se="#FFFFFF",
        fa_guang=True,
        fa_kuan=10,
        fa_mo=22,
        fa_nong=150,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("渐变发光")
        self.setModal(True)
        self._se = {
            "a": QtGui.QColor(se_shang),
            "b": QtGui.QColor(se_xia),
            "bian": QtGui.QColor(bi_se),
        }

        zong = QtWidgets.QVBoxLayout(self)
        zong.setContentsMargins(16, 14, 16, 12)
        zong.setSpacing(10)

        biao = QtWidgets.QFormLayout()
        biao.setSpacing(8)

        # 渐变：勾上才写 \1vc；不勾就保持原来的字色，只做后面的描边 / 发光
        self.you_jianbian = QtWidgets.QCheckBox("加渐变（两种颜色）")
        self.you_jianbian.setChecked(bool(you_jianbian))
        biao.addRow("", self.you_jianbian)

        self._an_a = self._se_an("a")
        self._an_b = self._se_an("b")
        self._an_bian = self._se_an("bian")
        biao.addRow("颜色 A（上 / 左）", self._an_a)
        biao.addRow("颜色 B（下 / 右）", self._an_b)

        self.fangxiang = QtWidgets.QComboBox()
        # \1vc 是"四角各一个颜色"，所以除了正上下 / 正左右，还能走两条对角线
        self._fangxiang_ming = ["上下", "左右", "左上→右下", "右上→左下"]
        self.fangxiang.addItems(self._fangxiang_ming)
        self.fangxiang.setCurrentText(
            fangxiang if fangxiang in self._fangxiang_ming else "上下"
        )
        biao.addRow("渐变方向", self.fangxiang)

        self.bi_kuan = QtWidgets.QSpinBox()
        self.bi_kuan.setRange(0, 30)
        self.bi_kuan.setValue(int(bi_kuan))
        biao.addRow("描边宽度（0 = 不要描边）", self.bi_kuan)
        biao.addRow("描边颜色", self._an_bian)

        # 外发光：勾上才画，参数存在 \1fg(宽, 模糊, 浓度) 里
        self.fa_guang = QtWidgets.QCheckBox("加白色外发光")
        self.fa_guang.setChecked(bool(fa_guang))
        biao.addRow("", self.fa_guang)
        self.fa_kuan = QtWidgets.QSpinBox()
        self.fa_kuan.setRange(1, 40)
        self.fa_kuan.setValue(int(fa_kuan))
        biao.addRow("发光宽度（要比描边宽）", self.fa_kuan)
        self.fa_mo = QtWidgets.QSpinBox()
        self.fa_mo.setRange(0, 60)
        self.fa_mo.setValue(int(fa_mo))
        biao.addRow("发光模糊（越大越散）", self.fa_mo)
        self.fa_nong = QtWidgets.QSpinBox()
        self.fa_nong.setRange(0, 255)
        self.fa_nong.setValue(int(fa_nong))
        biao.addRow("发光浓度（越大越白，255 最浓）", self.fa_nong)
        zong.addLayout(biao)

        # 没勾的那一摊灰掉，省得以为改了却没生效
        self.you_jianbian.toggled.connect(self._genxin_kai)
        self.fa_guang.toggled.connect(self._genxin_kai)
        self._genxin_kai()

        tishi = QtWidgets.QLabel(
            "渐变按整条文字的外框算，两色填一样就是纯色。\n"
            "只想要发光就关掉渐变，只想要渐变色就关掉发光。"
        )
        tishi.setWordWrap(True)
        zong.addWidget(tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        qu = QtWidgets.QPushButton("取消")
        qu.setStyleSheet(_ys_ci_anniu())
        ding = QtWidgets.QPushButton("确定")
        ding.setStyleSheet(_ys_zhu_anniu())
        for x in (qu, ding):
            x.setFixedHeight(26)
            x.setMinimumWidth(80)
            an.addWidget(x)
        zong.addLayout(an)
        qu.clicked.connect(self.reject)
        ding.clicked.connect(self.accept)

    def _genxin_kai(self):
        """按两个勾选框把对应的控件灰掉 / 放开"""
        jian = self.you_jianbian.isChecked()
        for k in (self._an_a, self._an_b, self.fangxiang):
            k.setEnabled(jian)
        guang = self.fa_guang.isChecked()
        for k in (self.fa_kuan, self.fa_mo, self.fa_nong):
            k.setEnabled(guang)

    def _zhong_se(self):
        """A、B 的正中间色：走对角线时另外两个角填它，四个角的插值才顺"""
        a = self._se["a"]
        b = self._se["b"]
        return QtGui.QColor(
            (a.red() + b.red()) // 2,
            (a.green() + b.green()) // 2,
            (a.blue() + b.blue()) // 2,
        )


    def _se_an(self, jian):
        an = QtWidgets.QPushButton()
        an.setFixedSize(70, 24)
        an.setCursor(Qt.PointingHandCursor)
        an.clicked.connect(lambda: self._xuan_se(jian, an))
        self._shua(an, jian)
        return an

    def _shua(self, an, jian):
        an.setStyleSheet(
            "background:%s;border:1px solid #555;border-radius:3px;"
            % self._se[jian].name()
        )

    def _xuan_se(self, jian, an):
        se = QtWidgets.QColorDialog.getColor(
            self._se[jian], self, "选一个颜色"
        )
        if se.isValid():
            self._se[jian] = se
            self._shua(an, jian)

    def biaoqian(self):
        """拼出要往字幕文本里插的那串标签（不带花括号）

        渐变 / 发光各看各的勾：只勾一样就只写那样，两样都不勾就只剩描边。
        """
        def _h(c):
            return "&H%02X%02X%02X&" % (c.blue(), c.green(), c.red())

        chu = ""
        if self.you_jianbian.isChecked():
            a = _h(self._se["a"])
            b = _h(self._se["b"])
            # \1vc(左上, 右上, 左下, 右下)：两个色摆在哪两个角，就是哪个方向
            fx = self.fangxiang.currentText()
            if fx == "左右":
                chu += "\\1vc(%s,%s,%s,%s)" % (a, b, a, b)
            elif fx == "左上→右下":
                m = _h(self._zhong_se())
                chu += "\\1vc(%s,%s,%s,%s)" % (a, m, m, b)
            elif fx == "右上→左下":
                m = _h(self._zhong_se())
                chu += "\\1vc(%s,%s,%s,%s)" % (m, a, b, m)
            else:
                chu += "\\1vc(%s,%s,%s,%s)" % (a, a, b, b)
        kuan = int(self.bi_kuan.value())
        if kuan > 0:
            chu += "\\bord%d\\3c%s" % (kuan, _h(self._se["bian"]))
        if self.fa_guang.isChecked():
            chu += "\\1fg(%d,%d,%d)" % (
                int(self.fa_kuan.value()),
                int(self.fa_mo.value()),
                int(self.fa_nong.value()),
            )
        return chu


class _TuoShouBing(QtWidgets.QLabel):
    """⑨预览框表格最左边那个小点：按住它上下拖，整行跟着换位置

    不走 Qt 自带的拖放 —— 这表每一格都是控件（色块按钮 / 条数按钮 / 输入框 /
    下拉框），Qt 拖放搬不动这些控件，拖完行会错位（第 3 行显示第 5 行的名字）。
    这里只认「按住 - 移动 - 松开」，由框子在松手那一下整表重建，控件和数据
    一定是对得上的。
    """

    def __init__(self, kuang, zu):
        super().__init__("\u283f")
        self._kuang = kuang
        self.zu = zu
        self._an_zhu = False
        self.setCursor(Qt.OpenHandCursor)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "color:#A0A0A0;font-size:15px;background:transparent;"
        )
        self.setToolTip("按住这里上下拖，调这一组的顺序")

    def mousePressEvent(self, shijian):
        if shijian.button() != Qt.LeftButton:
            return
        self._an_zhu = True
        self.setCursor(Qt.ClosedHandCursor)
        self._kuang._tuo_kaishi(self.zu)

    def mouseMoveEvent(self, shijian):
        if self._an_zhu:
            self._kuang._tuo_yidong(shijian.globalPos())
            shijian.accept()

    def mouseReleaseEvent(self, shijian):
        if not self._an_zhu:
            return
        self._an_zhu = False
        self.setCursor(Qt.OpenHandCursor)
        self._kuang._tuo_jieshu(shijian.globalPos())


class ShuohuaFenpeiDialog(QtWidgets.QDialog):
    """⑨「用颜色设置样式和说话人」的预览框（非阻塞：show 不是 exec）

    按颜色把字幕分成几组摆进表里：序号 / 色块 / 条数 / 说话人名 / 样式名。说话人
    和样式都能在这儿改；色块本身点一下还能重设这一组的代表色（走主界面那个
    调色板 YsgColorDialog）。底下一个「合并阈值」滑条，拖了当场重新分组、看
    条数怎么变。点确定才把这份分组交回去（工作台照着建样式 + 套用）。

    分组的规矩（界面上不写这些，省地方，看这里就行）：
      · 行里带「」『』（）() 的算对话；整行没括号的算旁白，说话人叫「旁白」
      · 对话按提取到的文字颜色分：每种颜色一条
      · 「合并阈值」往右拉：颜色相近的并成一个人（组变少）
      · 说话人 / 样式就是 F 键那 12 个槽位（F1 旁白、F2 起往后），在这儿能改
      · 点确定：按这份分组建样式 + 套用，同时把这 12 个槽位改写掉
      · 点「条数」格：这一组展开，下面铺一排行号小格子（跟漫画选集一个意思），
        点某个号就跳到那条字幕去（选中 + 播放头挪过去），外面去干活
      · 点序号格：整行选中；在表上点右键 -> 「并入到…」可以把这一组并进别的
        组（提取时同一个人被拆成两组的那种，手动合起来）；并入后这一组就没了
      · 表上右键还有「设置边距对齐…」：一套公用的文字位置（左 / 右 / 垂直边距
        + 对齐 1~9），⑨建的每个样式都照它写；想单独微调进样式编辑器
    """

    tiao_dao = pyqtSignal(int)      # 点了某个行号 -> 第几条（外面跳过去）

    def __init__(self, tiao, yang_men, bianju=None, parent=None):
        """
        tiao = [(色 or None, 是不是对话), ...]，跟时间轴字幕一条对一条
        yang_men = 当前字幕的样式名（样式下拉的候选）
        bianju = 这一套「边距 / 对齐」（外面拿基准样式的值传进来；不给就用出厂值）

        说话人 / 样式自带一套默认名字（F1旁白、F2说话人1、F3说话人2…，就是槽位
        那 12 个键位）。点确定之后，这份分组反过来写回「设置说话人+样式」那 12
        个槽位，把旧配置改掉。
        """
        super().__init__(parent)
        # 标题栏给个最小化按钮（QDialog 默认只有关闭 + 那个「?」帮助）。
        # 带最小化按钮的无模态框才会出现在任务栏 —— 不然最小化之后就找不回来了
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowSystemMenuHint
        )
        self.setWindowTitle("用颜色设置样式和说话人")
        self.setMinimumSize(680, 520)
        self._tiao = list(tiao or [])
        self._yang_men = list(yang_men or [])
        # 这一套「边距 / 对齐」所有样式共用（右键菜单里设，见 _she_bianju）
        self._bianju = dict(SHUOHUA_DUIQI_MOREN)
        self._bianju.update(dict(bianju or {}))
        self._hang = []
        self._jieguo = []
        self._zhankai = set()       # 展开了哪几组（组下标）
        self._biao_hang = {}        # 组下标 -> 它在表里的行号（展开行不算）
        self._tiao_xuan = set()     # 展开区里选中的条目（字幕下标），准备挪组
        self._tiao_mao = None       # 上次点的那一条（Shift 连选从这儿算起）
        self._gezi_an = {}          # 字幕下标 -> 展开区那个行号按钮（刷样式用）

        zong = QtWidgets.QVBoxLayout(self)
        zong.setContentsMargins(14, 12, 14, 12)
        zong.setSpacing(8)

        self.biao = QtWidgets.QTableWidget(0, 7)
        self.biao.setHorizontalHeaderLabels(
            ("", "", "序号", "颜色", "条数", "说话人", "样式")
        )
        self.biao.verticalHeader().setVisible(False)
        self.biao.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        # 点序号格（或行里没控件的地方）就整行选中 —— 右键菜单里的「并入」
        # 拿选中这一组当要并进去的那一边
        self.biao.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.biao.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.biao.setContextMenuPolicy(Qt.CustomContextMenu)
        self.biao.customContextMenuRequested.connect(self._you_jian_cai_dan)
        tou = self.biao.horizontalHeader()
        # 0 拖动  1 排序箭头  2 序号  3 颜色  4 条数  5 说话人  6 样式
        for _lie in (0, 1, 2, 3, 4):
            tou.setSectionResizeMode(_lie, QtWidgets.QHeaderView.Fixed)
        tou.setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        tou.setSectionResizeMode(6, QtWidgets.QHeaderView.Stretch)
        self.biao.setColumnWidth(0, TUBIAO_TUO_KUAN)
        self.biao.setColumnWidth(1, TUBIAO_JIAN_KUAN)
        self.biao.setColumnWidth(2, 34)
        self.biao.setColumnWidth(3, 130)
        self.biao.setColumnWidth(4, 70)
        zong.addWidget(self.biao, 1)

        # 拖动排序那条落点横线（挂在表格里面那块，拖的时候才露出来）
        self._tuo_xian = QtWidgets.QFrame(self.biao.viewport())
        self._tuo_xian.setStyleSheet("background:#2F7DD1;border:none;")
        self._tuo_xian.setFixedHeight(2)
        self._tuo_xian.hide()
        self._tuo_zu = None            # 正在拖的组下标
        self._tuo_mubiao = None        # 松手会插到第几个位置

        # 分组规则：按旁白 / 按颜色 两条，选了就照这条重新分组（存 ini 里）
        gui = QtWidgets.QHBoxLayout()
        gui.setSpacing(6)
        gui.addWidget(QtWidgets.QLabel("分组规则"))
        self.guize = QtWidgets.QComboBox()
        for _zhi in SHUOHUA_GUIZE:
            self.guize.addItem(SHUOHUA_GUIZE_MING[_zhi], _zhi)
        self.guize.setCurrentIndex(
            list(SHUOHUA_GUIZE).index(_du_fenzu_guize())   # 上次选的那条
        )
        self.guize.setMinimumWidth(180)
        self.guize.setToolTip(
            "按旁白：整行没括号的全算一组「旁白」，只有带括号的对话按颜色分\n"
            "按颜色：旁白那批也按颜色拆（旁白1、旁白2……），对话照旧（说话人1、说话人2……）\n"
            "选哪条会记住，下次开这个框照它来"
        )
        self.guize.currentIndexChanged.connect(self._guize_gai)
        gui.addWidget(self.guize, 1)
        zong.addLayout(gui)

        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(6)
        hang.addWidget(QtWidgets.QLabel("合并阈值"))
        self.rong = QtWidgets.QSlider(Qt.Horizontal)
        self.rong.setRange(0, 120)
        rong_now = _du_hebing_yuzhi()      # 上次用的那档（记在 ini 里）
        self.rong.setValue(rong_now)
        self.rong.setToolTip(
            "颜色差多少以内算同一组（RGB 距离）\n"
            "往左：差一点点就算两组（组多）\n"
            "往右：颜色相近的并成一组（组少）\n"
            "旁白和对话都照这个分\n"
            "这个数会记住，下次开这个框照这个来"
        )
        self.rong.valueChanged.connect(self._rong_gai)
        hang.addWidget(self.rong, 1)
        self.rong_wen = QtWidgets.QLabel(str(rong_now))
        self.rong_wen.setFixedWidth(36)
        hang.addWidget(self.rong_wen)
        zong.addLayout(hang)

        # 拖滑条不每一下都写盘（拖一趟几十次），停手半秒才记一次
        self._ji_rong = QtCore.QTimer(self)
        self._ji_rong.setSingleShot(True)
        self._ji_rong.setInterval(500)
        self._ji_rong.timeout.connect(
            lambda: _cun_hebing_yuzhi(int(self.rong.value()))
        )

        self.tishi = QtWidgets.QLabel("")
        self.tishi.setWordWrap(True)
        zong.addWidget(self.tishi)

        an = QtWidgets.QHBoxLayout()
        an.addStretch(1)
        qu = QtWidgets.QPushButton("取消")
        qu.setStyleSheet(_ys_ci_anniu())
        ding = QtWidgets.QPushButton("确定")
        ding.setStyleSheet(_ys_zhu_anniu())
        for x in (qu, ding):
            x.setFixedHeight(26)
            x.setMinimumWidth(80)
            an.addWidget(x)
        zong.addLayout(an)
        qu.clicked.connect(self.reject)
        ding.clicked.connect(self.accept)

        self._chong_fen()

    # ---- 样式候选 ----
    def _yang_ming(self):
        ming = [str(x) for x in self._yang_men if str(x)]
        if "Default" not in ming:
            ming.append("Default")
        return ming

    def caowei_pei(self):
        """把这份分组拍成槽位配置（第 1 行占槽位1、第 2 行槽位2…），外面拿去改写配置

        表里几行就占几个槽位，从槽位1 往后排。
        """
        return [
            {"shuohua": z["ming"], "yangshi": z["yang"]}
            for z in self.fen_zu()
        ][:SHUOHUA_CAOWEI]

    def tiao_shu(self):
        """开框时那份字幕有多少条（外面点确定时拿它对一下时间轴动没动过）"""
        return len(self._tiao)

    def bianju(self):
        """这套「边距 / 对齐」（外面建样式时照它写边距 + 对齐，所有样式共用）"""
        return dict(self._bianju)

    def _she_bianju(self):
        """右键「设置边距对齐…」：改这一套公用值（⑨建的样式都照它写位置）"""
        kuang = BianjuDuiqiDialog(self._bianju, self)
        if kuang.exec_() != QtWidgets.QDialog.Accepted:
            return
        self._bianju = kuang.jieguo()
        self._shua_tishi()

    # ---- 重新分组 ----
    def _rong_gai(self, zhi):
        self.rong_wen.setText(str(int(zhi)))
        self._ji_rong.start()       # 停手半秒把这一档记进 ini
        self._chong_fen()

    def _chong_fen(self):
        """照现在选的「分组规则」+「合并阈值」重新分组，重建表

        分组本身在 _shuohua_fen_zu 里（按旁白 / 按颜色两条规则，见那儿）。
        组数没变的话，把你改过的说话人 / 样式名字接着用（换规则 / 拖滑条不白改）。
        """
        self._cun_biao()            # 表里改过的名字先收回来，别一分组就白改
        self._zhankai = set()       # 组要重排了，之前展开的那几行不跟了
        jiu = [
            (h.get("ming"), h.get("yang"), h.get("se"), bool(h.get("se_gai")))
            for h in (self._hang or [])
        ]
        hang_men = _shuohua_fen_zu(
            self._tiao, int(self.rong.value()), self._dangqian_guize()
        )

        if len(jiu) == len(hang_men):
            for h, (ming, yang, se, se_gai) in zip(hang_men, jiu):
                if ming:
                    h["ming"] = ming
                if yang:
                    h["yang"] = yang
                if se_gai:              # 手动点色块改过的主色接着用
                    h["se"] = se
                    h["se_gai"] = True

        self._hang = hang_men
        self._tian_biao()
        self._shua_tishi()

    def _dangqian_guize(self):
        """下拉里现在选的那条分组规则（存的是 pangbai / yanse 这种键）"""
        zhi = self.guize.currentData()
        return zhi if zhi in SHUOHUA_GUIZE else SHUOHUA_GUIZE_MOREN

    def _guize_gai(self, _i):
        """换了分组规则：记进 ini，照新规矩重新分组"""
        _cun_fenzu_guize(self._dangqian_guize())
        self._chong_fen()

    def _shua_tishi(self):
        """底下那行小字：一共几条、旁白几条几组、对话几条几组、边距对齐是多少

        边距对齐也写这儿 —— 右键设完得有个地方看得见（不然设了什么自己都不知道）。
        """
        pang_shu = sum(1 for _se, dui in self._tiao if not dui)
        dui_shu = sum(1 for _se, dui in self._tiao if dui)
        pang_zu = sum(1 for h in self._hang if h.get("pang"))
        dui_zu = sum(1 for h in self._hang if not h.get("pang"))
        self.tishi.setText(
            f"共 {len(self._tiao)} 条：旁白 {pang_shu} 条（{pang_zu} 组）"
            f"，对话 {dui_shu} 条（{dui_zu} 组）\n"
            f"边距对齐 {_duiqi_ming(self._bianju)}"
            f"（右键「设置边距对齐…」改，所有样式共用这一个）"
        )

    def _tian_biao(self):
        """重建表：一组一行；展开过的那几组在它下面多插一行摆行号格子

        表里改过的名字得由调用方先 _cun_biao() 收回去（这儿一上来就把旧格子
        全清了，旧映射也跟着作废，收不回来）。
        """
        self.biao.setRowCount(0)
        self._biao_hang = {}
        self._gezi_an = {}
        ming = self._yang_ming()
        for i, h in enumerate(self._hang):
            r = self.biao.rowCount()
            self.biao.insertRow(r)
            self._biao_hang[i] = r
            # 拖动格：左边那个小点，按住上下拖能整行换位置
            self.biao.setCellWidget(r, TUBIAO_LIE_TUO, _TuoShouBing(self, i))
            # 排序格：一对小箭头，点一下挪一格
            self.biao.setCellWidget(r, TUBIAO_LIE_JIAN, self._pai_xu_jian_tou(i))
            # 序号格：点它就整行选中（右键的「并入」认选中这一行）
            hao = QtWidgets.QTableWidgetItem(str(i + 1))
            hao.setTextAlignment(Qt.AlignCenter)
            hao.setToolTip("点这一格选中整行；再在表上点右键可以「并入到…」别的组")
            self.biao.setItem(r, TUBIAO_LIE_XU, hao)
            # 颜色格：一个小色块按钮 —— 点一下就能弹调色板重设这一组的主色
            self.biao.setCellWidget(r, TUBIAO_LIE_SE, self._se_an(h["se"]))
            # 条数格：点一下展开这一组的行号（再点收起）
            self.biao.setCellWidget(r, TUBIAO_LIE_SHU, self._shu_an(i))
            # 说话人
            shu = QtWidgets.QLineEdit(h["ming"])
            shu.setStyleSheet(_ys_shuru())
            self.biao.setCellWidget(r, TUBIAO_LIE_MING, shu)
            # 样式
            ya = QtWidgets.QComboBox()
            ya.setEditable(True)
            ya.addItems(ming)
            if h["yang"] and ya.findText(h["yang"]) < 0:
                ya.addItem(h["yang"])
            ya.setCurrentText(h["yang"])
            ya.setMaxVisibleItems(20)
            self.biao.setCellWidget(r, TUBIAO_LIE_YANG, ya)
            if i in self._zhankai:
                self._cha_zhan_kai(i)
        self.biao.resizeRowsToContents()
        # 展开行的高度得等 resizeRowsToContents 之后再定，不然会被它盖回去
        for i in list(self._zhankai):
            self._zhan_gai_gao(i)

    # ---- 展开：点「条数」格，下面铺一排行号格子，点号跳过去 ----
    def _shu_an(self, i):
        """条数格那个按钮（点一下展开 / 收起这一组的行号格子）"""
        h = self._hang[i]
        kai = i in self._zhankai
        an = QtWidgets.QPushButton(
            f"{h['shu']} 条 " + ("\u25b4" if kai else "\u25be")
        )
        an.setCursor(Qt.PointingHandCursor)
        an.setStyleSheet(_ys_tiao_shu_anniu())
        an.setToolTip("点开看这一组都是哪几条（点行号跳过去）")
        an.clicked.connect(lambda _=False, x=i: self._kai_he(x))
        return an

    # ---- 排序：左边小点按住拖 / 点上下箭头，两种都能整行换位置 ----
    def _pai_xu_jian_tou(self, i):
        """排序格那一对小箭头（点一下这一组往上 / 往下挪一格）"""
        kuang = QtWidgets.QWidget()
        bu = QtWidgets.QVBoxLayout(kuang)
        bu.setContentsMargins(0, 0, 0, 0)
        bu.setSpacing(0)
        for biao, pian in (("\u25b2", -1), ("\u25bc", 1)):
            an = QtWidgets.QPushButton(biao)
            an.setCursor(Qt.PointingHandCursor)
            an.setFocusPolicy(Qt.NoFocus)
            an.setFixedSize(TUBIAO_JIAN_KUAN - 2, 13)
            an.setStyleSheet(
                "QPushButton{border:none;background:transparent;color:#7A7A7A;"
                "font-size:9px;padding:0;}"
                "QPushButton:hover{background:#DCE9F7;color:#1A5FA8;}"
            )
            an.setToolTip("上移一组" if pian < 0 else "下移一组")
            an.clicked.connect(
                lambda _=False, x=i, d=pian: self._yi_dong_zu(x, d)
            )
            bu.addWidget(an)
        return kuang

    def _yi_dong_zu(self, i, pian):
        """这一组往上 / 往下挪一格（箭头按钮走这里）"""
        if pian < 0:
            self._yi_dong_dao(i, i - 1)
        else:
            self._yi_dong_dao(i, i + 2)

    def _yi_dong_dao(self, cong, dao):
        """把第 cong 组挪到 dao 这个插入点（dao 取值 0..组数）

        组挪了，展开状态跟着一起挪；默认名（说话人1 / 说话人2…）按新顺序
        重算，自己手改过的名字不动（_chong_bian_hao 只碰默认名）。
        """
        if not (0 <= cong < len(self._hang)):
            return
        dao = max(0, min(int(dao), len(self._hang)))
        if dao > cong:
            dao -= 1
        if dao == cong:
            return
        self._cun_biao()                # 表里刚改过的名字先收回来
        hang = self._hang.pop(cong)
        self._hang.insert(dao, hang)
        xin = set()
        for x in self._zhankai:
            if x == cong:
                xin.add(dao)
            elif cong < x <= dao:
                xin.add(x - 1)
            elif dao <= x < cong:
                xin.add(x + 1)
            else:
                xin.add(x)
        self._zhankai = xin
        self._chong_bian_hao()
        self._tian_biao()
        self._shua_tishi()
        self.biao.selectRow(self._biao_hang.get(dao, dao))

    def _tuo_kaishi(self, zu):
        """手柄被按住：记下拖的是哪一组，落点线先收起来"""
        self._tuo_zu = zu
        self._tuo_mubiao = zu
        self._tuo_xian.hide()

    def _tuo_yidong(self, quanju):
        """拖的途中：算出会插到哪儿、把那条横线画在那儿

        拖到表格上下边缘就自己滚，不然组多了拖不到远处去。
        """
        if self._tuo_zu is None:
            return
        dian = self.biao.viewport().mapFromGlobal(quanju)
        tiao = self.biao.verticalScrollBar()
        if dian.y() < 6:
            tiao.setValue(tiao.value() - 14)
        elif dian.y() > self.biao.viewport().height() - 6:
            tiao.setValue(tiao.value() + 14)
        mu = self._tuo_dao_hang(dian.y())
        self._tuo_mubiao = mu
        self._hua_tuo_xian(mu)

    def _tuo_jieshu(self, quanju):
        """松手：真挪了才挪，原地没动就什么都不做"""
        self._tuo_xian.hide()
        qi = self._tuo_zu
        mu = self._tuo_mubiao
        self._tuo_zu = None
        self._tuo_mubiao = None
        if qi is None or mu is None:
            return
        self._yi_dong_dao(qi, mu)

    def _tuo_dao_hang(self, y):
        """鼠标落在表格的 y 位置上 -> 会插到第几组之前（末尾返回组数）

        展开行（点条数铺出来那行）不参与排序，落在它上面就算它头顶那一组
        的后面 —— 因为下一组那一行的上沿还远着呢。
        """
        for zu in range(len(self._hang)):
            r = self._biao_hang.get(zu)
            if r is None:
                continue
            kuang = self.biao.visualRect(self.biao.model().index(r, 0))
            if y < kuang.top() + kuang.height() / 2.0:
                return zu
        return len(self._hang)

    def _hua_tuo_xian(self, mu):
        """把落点那条横线画在第 mu 个位置的上沿（拖到最后就画在最末行下沿）"""
        hang_men = sorted(self._biao_hang.items())
        if not hang_men:
            return
        if mu >= len(hang_men):
            r = hang_men[-1][1]
            kuang = self.biao.visualRect(self.biao.model().index(r, 0))
            y = kuang.bottom() + 1
        else:
            r = hang_men[mu][1]
            kuang = self.biao.visualRect(self.biao.model().index(r, 0))
            y = kuang.top()
        self._tuo_xian.setGeometry(
            0, max(0, y - 1), self.biao.viewport().width(), 2
        )
        self._tuo_xian.show()
        self._tuo_xian.raise_()

    def _kai_he(self, i):
        """这一组展开 / 收起（展开就是在它下面插一行摆行号格子）"""
        if not (0 <= i < len(self._hang)):
            return
        self._cun_biao()
        if i in self._zhankai:
            self._zhankai.discard(i)
        else:
            self._zhankai.add(i)
        self._tian_biao()
        if i in self._zhankai:
            self._gun_dao_zhan_kai(i)

    def _gun_dao_zhan_kai(self, i):
        """展开完了把这块滚进视野里

        点的是最下面那几行的条数格时，展开的行号格子本来就落在表格下沿外边，
        不滚一下等于点了没反应 —— 露出来了才看得见。本来就看得见就不动它
        （免得表格自己跳一下）。
        """
        r = self._biao_hang.get(i, -1) + 1
        if r <= 0 or r >= self.biao.rowCount():
            return
        zhi = self.biao.model().index(r, 0)
        if self.biao.visualRect(zhi).bottom() <= self.biao.viewport().rect().bottom():
            return
        self.biao.scrollTo(
            zhi, QtWidgets.QAbstractItemView.PositionAtBottom
        )

    def _cha_zhan_kai(self, i):
        """在某一组下面插一行，摆这一组所有条目的行号小格子

        行号就是字幕第几条（从 1 数），点一下就跳过去看那一句。一行摆不下自动
        换行，再多这块自己上下滚，不会把表撑老长。
        """
        h = self._hang[i]
        r = self.biao.rowCount()
        self.biao.insertRow(r)
        self.biao.setSpan(r, 0, 1, self.biao.columnCount())
        qu = QtWidgets.QScrollArea()
        qu.setWidgetResizable(True)
        qu.setFrameShape(QtWidgets.QFrame.NoFrame)
        qu.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        qu.setStyleSheet("QScrollArea{background:transparent;}")
        nei = QtWidgets.QWidget()
        bu = _LiushiBuJu(nei, 4)
        for xu in h["xu"]:
            xu = int(xu)
            an = QtWidgets.QPushButton(str(xu + 1))
            an.setFixedSize(48, SHUOHUA_GE_ZI_GAO)
            an.setCursor(Qt.PointingHandCursor)
            an.setStyleSheet(_ys_ge_zi_anniu(xu in self._tiao_xuan))
            an.setToolTip(f"第 {xu + 1} 条（Ctrl 加选 / Shift 连选，右键可并入别的组）")
            self._gezi_an[xu] = an
            an.clicked.connect(
                lambda _=False, x=xu, z=i, b=an: self._dian_tiao(x, z, b)
            )
            an.setContextMenuPolicy(Qt.CustomContextMenu)
            an.customContextMenuRequested.connect(
                lambda p, x=xu, z=i, b=an: self._tiao_you_jian(x, z, b, p)
            )
            bu.addWidget(an)
        qu.setWidget(nei)
        self.biao.setCellWidget(r, 0, qu)
        return r

    def _shua_gezi(self):
        """按当前选中状态把展开区那排行号格子重刷一遍（Shift 一次要刷一片）"""
        for xu, an in self._gezi_an.items():
            try:
                an.setStyleSheet(_ys_ge_zi_anniu(xu in self._tiao_xuan))
            except RuntimeError:        # 格子已经被重建掉了
                pass

    def _dian_tiao(self, xu, zu, an):
        """点了行号格子

        · Ctrl：选中 / 取消这一条，可以连着挑
        · Shift：从上次点的那条连到这条，中间全选上
        · 不带修饰键：清空选中，只跳过去看
        三种情况画面都跟着跳到点到的这一条 —— 加选时也得看着画面才知道这条
        该不该归到这个组里。
        """
        zhu = QtWidgets.QApplication.keyboardModifiers()
        if zhu & Qt.ShiftModifier and self._tiao_mao is not None:
            lie = (
                [int(x) for x in self._hang[zu]["xu"]]
                if 0 <= zu < len(self._hang) else []
            )
            if xu in lie and self._tiao_mao in lie:
                a, b = lie.index(self._tiao_mao), lie.index(xu)
                if a > b:
                    a, b = b, a
                self._tiao_xuan.update(lie[a:b + 1])
            else:
                self._tiao_xuan.add(xu)
                self._tiao_mao = xu
            self._shua_gezi()
        elif zhu & Qt.ControlModifier:
            if xu in self._tiao_xuan:
                self._tiao_xuan.discard(xu)
            else:
                self._tiao_xuan.add(xu)
            self._tiao_mao = xu
            an.setStyleSheet(_ys_ge_zi_anniu(xu in self._tiao_xuan))
        else:
            self._tiao_xuan.clear()
            self._tiao_mao = xu
            self._shua_gezi()
        self.tiao_dao.emit(xu)

    def _tiao_you_jian(self, xu, zu, an, dian):
        """行号格子上点右键：把选中的这几个条目并入别的组

        只处理跟右键这一条**同一组**的选中项（跨组挑的不动，免得把别的组也
        端走）。右键压在没选中的格子上就只挪它自己。
        """
        if not (0 <= zu < len(self._hang)):
            return
        ben_zu = {int(x) for x in self._hang[zu]["xu"]}
        mu = sorted(x for x in self._tiao_xuan if x in ben_zu)
        if xu not in mu:
            mu = [xu]
        cai = QtWidgets.QMenu(self)
        if len(mu) == 1:
            biaoti = cai.addAction(f"第 {mu[0] + 1} 条（在第 {zu + 1} 组里）")
        else:
            hao = "、".join(str(x + 1) for x in mu[:10])
            if len(mu) > 10:
                hao += "…"
            biaoti = cai.addAction(f"这 {len(mu)} 条：第 {hao} 条")
        biaoti.setEnabled(False)
        cai.addSeparator()
        zi = cai.addMenu("并入到…")
        for i, h in enumerate(self._hang):
            if i == zu:
                continue
            dong = zi.addAction(
                f"第 {i + 1} 组 · {h['ming']} · {h['shu']} 条"
            )
            dong.triggered.connect(
                lambda _=False, a=list(mu), c=zu, b=i:
                self._ba_tiao_bing_ru(a, c, b)
            )
        if not zi.actions():
            zi.setEnabled(False)
        cai.exec_(an.mapToGlobal(dian))

    def _ba_tiao_bing_ru(self, xu_men, cong, dao):
        """把第 cong 组里的这几个条目挪到第 dao 组

        只挪条目的归属：颜色表、旁白 / 对话的判定一个都不动。原来那组挪空了
        就整行删掉，展开状态跟着往前挪一格。
        """
        if cong == dao:
            return
        if not (0 <= cong < len(self._hang)) or not (0 <= dao < len(self._hang)):
            return
        self._cun_biao()        # 表里刚改过的名字先收回来
        yuan = {int(x) for x in self._hang[cong]["xu"]}
        pao = {int(x) for x in (xu_men or [])} & yuan
        if not pao:
            return
        cong_xu = [int(x) for x in self._hang[cong]["xu"] if int(x) not in pao]
        dao_xu = sorted({int(x) for x in self._hang[dao]["xu"]} | pao)
        self._hang[cong]["xu"] = cong_xu
        self._hang[cong]["shu"] = len(cong_xu)
        self._hang[dao]["xu"] = dao_xu
        self._hang[dao]["shu"] = len(dao_xu)
        self._tiao_xuan.clear()
        if not cong_xu:
            xin = set()
            for i in self._zhankai:
                if i == cong:
                    continue
                xin.add(i - 1 if i > cong else i)
            self._zhankai = xin
            del self._hang[cong]
        self._chong_bian_hao()
        self._tian_biao()
        self._shua_tishi()

    def _zhan_gai_gao(self, i):
        """重算某个展开行要多高（表宽一变，一行摆几个格子就跟着变）

        最多露 5 行格子（SHUOHUA_ZHANKAI_HANG），再多这块自己上下滚。
        """
        r = self._biao_hang.get(i, -1) + 1
        if r <= 0 or r >= self.biao.rowCount():
            return
        qu = self.biao.cellWidget(r, TUBIAO_LIE_TUO)
        nei = qu.widget() if qu is not None else None
        bu = nei.layout() if nei is not None else None
        if bu is None:
            return
        kuan = qu.width() if qu.width() > 60 else self.biao.viewport().width() - 12
        gao = max(SHUOHUA_GE_ZI_GAO, int(bu.heightForWidth(max(120, kuan - 4))))
        nei.setFixedHeight(gao)
        # 一行格子占多高 = 格子高 + 行间距（跟布局自己算的那个一样），乘 5 行
        # 就是"最多露 5 行"；内容没那么多就照实际高度露
        hang_gao = SHUOHUA_GE_ZI_GAO
        xiang = bu.itemAt(0)
        if xiang is not None and xiang.widget() is not None:
            k = xiang.widget()
            hang_gao += bu.spacing() + k.style().layoutSpacing(
                QtWidgets.QSizePolicy.PushButton,
                QtWidgets.QSizePolicy.PushButton,
                Qt.Vertical,
            )
        lu = min(
            gao + 6,
            (SHUOHUA_ZHANKAI_HANG - 1) * hang_gao + SHUOHUA_GE_ZI_GAO + 6,
        )
        qu.setFixedHeight(lu)
        self.biao.setRowHeight(r, lu + 4)

    def _cun_biao(self):
        """把表里的 说话人 / 样式 收进 _hang（重建表之前先收，不然一重建就白改）"""
        for i, h in enumerate(self._hang):
            r = self._biao_hang.get(i)
            if r is None:
                continue
            shu = self.biao.cellWidget(r, TUBIAO_LIE_MING)
            ya = self.biao.cellWidget(r, TUBIAO_LIE_YANG)
            if shu is not None:
                ming = shu.text().strip()
                if ming:
                    h["ming"] = ming
            if ya is not None:
                yang = ya.currentText().strip()
                if yang:
                    h["yang"] = yang

    def resizeEvent(self, shijian):
        """框被拉大拉小：展开的那几块重算高度（一行又能多摆几个格子了）"""
        super().resizeEvent(shijian)
        for i in list(self._zhankai):
            self._zhan_gai_gao(i)

    def done(self, jieguo):
        """框要关了：把「合并阈值」最后补记一下

        拖着滑条还没停满半秒就关窗（那个定时器还没到点），这一档就丢了 ——
        关框这一下补存。
        """
        if getattr(self, "_ji_rong", None) is not None and self._ji_rong.isActive():
            self._ji_rong.stop()
            _cun_hebing_yuzhi(int(self.rong.value()))
        super().done(jieguo)

    # ---- 颜色格：点一下就换这一组的主色 ----
    def _se_an(self, se):
        """颜色格那个小色块按钮（点了弹调色板，换这一组的主色）"""
        an = QtWidgets.QPushButton()
        an.setCursor(Qt.PointingHandCursor)
        an.clicked.connect(lambda _=False, x=an: self._gai_zu_se(x))
        self._hua_se_an(an, se)
        return an

    @staticmethod
    def _hua_se_an(an, se):
        """照颜色把色块按钮画出来（底色浅就用黑字，深就用白字）

        直角、不留边框：整格铺满，跟表里别的格子齐平（不搞圆角那一套）。
        """
        if se is None:
            an.setText("未取到色")
            an.setStyleSheet(
                "QPushButton{border:none;border-radius:0;"
                "background:#E8E8E8;color:#666666;font-size:12px;}"
            )
            return
        r, g, b = se
        liang = (r * 299 + g * 587 + b * 114) / 1000.0
        qian = "#000000" if liang > 140 else "#FFFFFF"
        an.setText(f"#{r:02X}{g:02X}{b:02X}")
        an.setStyleSheet(
            "QPushButton{border:none;border-radius:0;"
            f"background:rgb({r},{g},{b});color:{qian};font-size:12px;}}"
        )

    def _gai_zu_se(self, an):
        """色块被点了：弹调色板换这一组的代表色（调色板跟主界面「边框颜色」同一个）

        换的是「这组样式的主色」，不是字幕本身的颜色 —— 字幕每行的字色还是它
        自己提取出来的那个。改过就记上 se_gai，拖「合并阈值」重新分组时只要组数
        没变就接着用，不会白改。
        """
        hang = None
        for i, r in self._biao_hang.items():
            if self.biao.cellWidget(r, TUBIAO_LIE_SE) is an:
                hang = i
                break
        if hang is None:
            return
        se = self._hang[hang]["se"]
        yan, hao = YsgColorDialog.tiao(
            self,
            QtGui.QColor(*(se if se else (255, 255, 255))),
            alpha=False,
            biaoti="这一组字幕主色",
        )
        if not hao or yan is None:
            return
        xin = (yan.red(), yan.green(), yan.blue())
        self._hang[hang]["se"] = xin
        self._hang[hang]["se_gai"] = True
        self._hua_se_an(an, xin)

    def fen_zu(self):
        """确定之后的这份分组：每组的 说话人 / 样式 / 代表色 / 下标表"""
        self._cun_biao()
        jieguo = []
        for i, h in enumerate(self._hang):
            r = self._biao_hang.get(i)
            shu = self.biao.cellWidget(r, TUBIAO_LIE_MING) if r is not None else None
            ya = self.biao.cellWidget(r, TUBIAO_LIE_YANG) if r is not None else None
            ming = (shu.text().strip() if shu is not None else "") or h["ming"]
            yang = (ya.currentText().strip() if ya is not None else "") or h["yang"]
            jieguo.append({
                "ming": ming,
                "yang": yang,
                "se": h["se"],
                "pang": bool(h.get("pang")),
                "xu": list(h["xu"]),
            })
        return jieguo

    # ---- 右键「并入」：提取时同一个人被拆成两组的那种，手动合起来 ----
    def _zu_zai_hang(self, r):
        """表里这一行是第几组（展开行 / 表外的行给 None）"""
        for i, x in self._biao_hang.items():
            if x == r:
                return i
        return None

    def _you_jian_cai_dan(self, wei):
        """表上点右键：给「设置边距对齐…」和「并入到…」两样

        「设置边距对齐…」是全局的 —— 所有样式共用这一套（点哪儿都能用，不用
        先选中哪一组）。「并入到…」只在你点到某一组时才有：并进去之后这一组
        就没了 —— 它的字幕全归目标组，颜色 / 说话人 / 样式都照目标组的来
        （意思就是"这几条其实是同一个人在说"，提取时被拆开了）。

        认哪一组：先认你选中的那一行（点序号选中的那行），没选中才看鼠标右键
        落在哪一行 —— 不然"点了第 7 组选中、右键时鼠标一歪压到第 6 组"，并的
        就成了第 6 组。
        """
        # 右键给的是整个表的坐标，行号要按表格里面那块（viewport）算，不然
        # 会被表头那一条的高度带偏一行
        dian = self.biao.viewport().mapFrom(self.biao, wei)
        zu = self._zu_zai_hang(self.biao.currentRow())
        if zu is None:
            r = self.biao.rowAt(int(dian.y()))
            zu = self._zu_zai_hang(r) if r >= 0 else None
        cai = QtWidgets.QMenu(self)
        she = cai.addAction(
            f"设置边距对齐…（现在：{_duiqi_ming(self._bianju)}）"
        )
        she.setToolTip("⑨建的每个样式都照这套写文字位置（左 / 右 / 垂直边距 + 对齐）")
        she.triggered.connect(self._she_bianju)
        if zu is None or not (0 <= zu < len(self._hang)):
            cai.exec_(self.biao.viewport().mapToGlobal(dian))
            return
        self.biao.selectRow(self._biao_hang.get(zu, zu))
        cai.addSeparator()
        biaoti = cai.addAction(
            f"第 {zu + 1} 组：{self._hang[zu]['ming']}（{self._hang[zu]['shu']} 条）"
        )
        biaoti.setEnabled(False)
        cai.addSeparator()
        zi = cai.addMenu("并入到…")
        for i, h in enumerate(self._hang):
            if i == zu:
                continue
            dong = zi.addAction(
                f"第 {i + 1} 组 · {h['ming']} · {h['shu']} 条"
            )
            dong.triggered.connect(
                lambda _=False, a=zu, b=i: self._bing_ru(a, b)
            )
        if not zi.actions():
            zi.setEnabled(False)
        cai.exec_(self.biao.viewport().mapToGlobal(dian))

    def _bing_ru(self, cong, dao):
        """把第 cong 组并进第 dao 组：条数 / 行号表累到目标组，自己整行消失

        代表色、说话人、样式都照目标组（并进去就是"这些人跟目标组是一个人"）。
        并完把颜色组的默认名字（F2说话人1 这种）按新顺序重排一遍 —— 自己改过
        的名字一个都不动。
        """
        if cong == dao:
            return
        if not (0 <= cong < len(self._hang)) or not (0 <= dao < len(self._hang)):
            return
        self._cun_biao()            # 表里刚改过的名字先收回来
        mu = self._hang[dao]
        bei = self._hang[cong]
        mu["xu"] = sorted(set(int(x) for x in list(mu["xu"]) + list(bei["xu"])))
        mu["shu"] = len(mu["xu"])
        # 组少了，展开的那几行跟着往前挪一格（被并的那组收起）
        self._zhankai = {
            (i - 1 if i > cong else i)
            for i in self._zhankai
            if i != cong
        }
        del self._hang[cong]
        self._chong_bian_hao()
        self._tian_biao()
        self._shua_tishi()

    def _chong_bian_hao(self):
        """并入之后把默认名字按新顺序重排（自己改过的名字不动）

        跟刚分组时一套规矩：按旁白那条 —— 旁白占 F1，说话人从 F2 起；按颜色那条 ——
        旁白1/旁白2 和 说话人1/说话人2 各自从头数，槽位（F1、F2……）按表里行序发。
        只认系统给的默认名字，你手改过的原样留着。
        """
        if self._dangqian_guize() == SHUOHUA_GUIZE_YANSE:
            for j, h in enumerate(self._hang):
                lei = SHUOHUA_PANGBAI if h.get("pang") else "说话人"
                hao = sum(
                    1 for x in self._hang[:j + 1]
                    if bool(x.get("pang")) == bool(h.get("pang"))
                )
                if _shi_moren_shuohua_ming(h.get("ming")):
                    h["ming"] = _shuohua_ming_hang(j + 1, lei, hao)
                if _shi_moren_shuohua_ming(h.get("yang")):
                    h["yang"] = f"{lei}{hao}"
            return
        k = 0
        for h in self._hang:
            if h.get("pang"):
                continue
            k += 1
            if _shi_moren_shuohua_ming(h.get("ming")):
                h["ming"] = _shuohua_ming(k)
            if _shi_moren_shuohua_ming(h.get("yang")):
                h["yang"] = f"说话人{k}"


class QiepianShezhiKuang(QtWidgets.QDialog):
    """「切片设置」：模式 / 时间微调 / 预览切片点 / 输出到哪

    裁切范围不用在这儿设：直接跟硬字幕那边的「检测区域」走 —— 框了区域就
    只存那一块，是整图就存整幅（见 _qiepian_yi_shijianzhou）。

    这个框是非阻塞的（show 不是 exec）：开着它照样能操作时间轴，而且里面
    改一下，时间轴上的切片点预览马上跟着变（peizhi_bian 发出去）。
    """

    peizhi_bian = pyqtSignal(object)    # 框里改了任何一处 -> 发整份设置给外面

    def __init__(self, peizhi, shipin_mulu="", parent=None):
        super().__init__(parent)
        self.setWindowTitle("切片设置")
        self.setMinimumWidth(500)
        self._shipin_mulu = shipin_mulu or ""

        zong = QtWidgets.QVBoxLayout(self)
        zong.setContentsMargins(16, 14, 16, 14)
        zong.setSpacing(10)

        # ---- 截图模式 ----
        zu = QtWidgets.QGroupBox("截图模式")
        bu = QtWidgets.QVBoxLayout(zu)
        bu.setSpacing(4)
        self.a_zhong = QtWidgets.QRadioButton(
            "中间值：每条字幕截 1 张（取开始 / 结束的中点）"
        )
        self.a_qianhou = QtWidgets.QRadioButton(
            "前后轴：每条字幕截 2 张（开始一张、结束一张）"
        )
        bu.addWidget(self.a_zhong)
        bu.addWidget(self.a_qianhou)
        zong.addWidget(zu)

        # ---- 中间值的时间微调 ----
        self.zhong_zu = QtWidgets.QGroupBox("中间值的时间微调")
        hb = QtWidgets.QHBoxLayout(self.zhong_zu)
        hb.setSpacing(6)
        hb.addWidget(QtWidgets.QLabel("把截图点"))
        self.zhong_moshi = QtWidgets.QComboBox()
        for ming, _zhi in QIEPIAN_WEITIAO:
            self.zhong_moshi.addItem(ming)
        hb.addWidget(self.zhong_moshi)
        self.zhong_zhi = QtWidgets.QSpinBox()
        self.zhong_zhi.setRange(0, 1000000)
        self.zhong_zhi.setFixedWidth(90)
        hb.addWidget(self.zhong_zhi)
        hb.addStretch(1)
        zong.addWidget(self.zhong_zu)

        # ---- 前后轴的时间微调 ----
        self.qianhou_zu = QtWidgets.QGroupBox("前后轴的时间微调")
        vb = QtWidgets.QVBoxLayout(self.qianhou_zu)
        vb.setSpacing(6)
        h1 = QtWidgets.QHBoxLayout()
        h1.setSpacing(6)
        h1.addWidget(QtWidgets.QLabel("开始点"))
        self.qian_moshi = QtWidgets.QComboBox()
        for ming, _zhi in QIEPIAN_WEITIAO:
            self.qian_moshi.addItem(ming)
        h1.addWidget(self.qian_moshi)
        self.qian_zhi = QtWidgets.QSpinBox()
        self.qian_zhi.setRange(0, 1000000)
        self.qian_zhi.setFixedWidth(90)
        h1.addWidget(self.qian_zhi)
        h1.addStretch(1)
        vb.addLayout(h1)
        h2 = QtWidgets.QHBoxLayout()
        h2.setSpacing(6)
        h2.addWidget(QtWidgets.QLabel("结束点"))
        self.hou_moshi = QtWidgets.QComboBox()
        for ming, _zhi in QIEPIAN_WEITIAO:
            self.hou_moshi.addItem(ming)
        h2.addWidget(self.hou_moshi)
        self.hou_zhi = QtWidgets.QSpinBox()
        self.hou_zhi.setRange(0, 1000000)
        self.hou_zhi.setFixedWidth(90)
        h2.addWidget(self.hou_zhi)
        h2.addStretch(1)
        vb.addLayout(h2)
        zong.addWidget(self.qianhou_zu)

        # ---- 存哪块画面 ----
        # 裁切范围不在这儿勾：跟硬字幕的检测区域一致，这儿只把规矩说清楚
        self.biao_quyu = QtWidgets.QLabel(
            "裁切范围：跟硬字幕的「检测区域」走 ——\n"
            "那边是整图就存整幅；框选了区域，就只存框出来那一块。"
        )
        self.biao_quyu.setWordWrap(True)
        zong.addWidget(self.biao_quyu)

        # ---- 预览切片点 ----
        self.gou_yulan = QtWidgets.QCheckBox(
            "预览切片点（在字幕块里用紫线标出真正要截的那一刻）"
        )
        zong.addWidget(self.gou_yulan)

        # ---- 输出目录 ----
        zu2 = QtWidgets.QGroupBox("输出目录")
        vb2 = QtWidgets.QVBoxLayout(zu2)
        vb2.setSpacing(6)
        h3 = QtWidgets.QHBoxLayout()
        h3.setSpacing(6)
        self.shuchu = QtWidgets.QLineEdit()
        self.shuchu.setPlaceholderText("留空 = 视频所在目录")
        h3.addWidget(self.shuchu, 1)
        a_xuan = QtWidgets.QPushButton("选择…")
        a_xuan.clicked.connect(self._xuan_shuchu)
        h3.addWidget(a_xuan)
        a_mulu = QtWidgets.QPushButton("用视频所在目录")
        a_mulu.clicked.connect(self._yong_shipin_mulu)
        h3.addWidget(a_mulu)
        vb2.addLayout(h3)
        zong.addWidget(zu2)

        # ---- 确定 / 取消 ----
        an = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        an.button(QtWidgets.QDialogButtonBox.Ok).setText("确定")
        an.button(QtWidgets.QDialogButtonBox.Cancel).setText("取消")
        an.accepted.connect(self.accept)
        an.rejected.connect(self.reject)
        zong.addWidget(an)

        self._tian(peizhi)
        self.a_zhong.toggled.connect(self._shuaxin_kai)
        self._shuaxin_kai()
        # 非阻塞：任一处改动都立刻把整份设置发出去（外面一边存一边重画预览）
        for kj in (self.a_zhong, self.a_qianhou, self.gou_yulan):
            kj.toggled.connect(self._qing_bao)
        for kj in (self.zhong_moshi, self.qian_moshi, self.hou_moshi):
            kj.currentIndexChanged.connect(self._qing_bao)
        for kj in (self.zhong_zhi, self.qian_zhi, self.hou_zhi):
            kj.valueChanged.connect(self._qing_bao)
        self.shuchu.textChanged.connect(self._qing_bao)

    def _qing_bao(self, *_):
        """控件一改就把整份设置发出去"""
        self.peizhi_bian.emit(self.peizhi())

    def _tian(self, peizhi):
        """把上次存的设置填进控件"""
        p = _qiepian_moren()
        p.update(dict(peizhi or {}))
        biao = {zhi: i for i, (_ming, zhi) in enumerate(QIEPIAN_WEITIAO)}
        qianhou = str(p.get("moshi")) == QIEPIAN_MOSHI_QIANHOU
        self.a_qianhou.setChecked(qianhou)
        self.a_zhong.setChecked(not qianhou)
        self.zhong_moshi.setCurrentIndex(biao.get(str(p.get("zhong_moshi")), 0))
        self.zhong_zhi.setValue(int(p.get("zhong_zhi") or 0))
        self.qian_moshi.setCurrentIndex(biao.get(str(p.get("qian_moshi")), 0))
        self.qian_zhi.setValue(int(p.get("qian_zhi") or 0))
        self.hou_moshi.setCurrentIndex(biao.get(str(p.get("hou_moshi")), 3))
        self.hou_zhi.setValue(int(p.get("hou_zhi") or 0))
        self.gou_yulan.setChecked(bool(p.get("yulan", False)))
        self.shuchu.setText(str(p.get("shuchu") or ""))

    def _shuaxin_kai(self):
        """按模式灰掉用不上的那组微调"""
        zhong = self.a_zhong.isChecked()
        self.zhong_zu.setEnabled(zhong)
        self.qianhou_zu.setEnabled(not zhong)

    def _xuan_shuchu(self):
        qi = self.shuchu.text().strip() or self._shipin_mulu or osp.expanduser("~")
        mulu = QtWidgets.QFileDialog.getExistingDirectory(self, "选择输出目录", qi)
        if mulu:
            self.shuchu.setText(mulu)

    def _yong_shipin_mulu(self):
        """一键填回视频所在目录"""
        if self._shipin_mulu:
            self.shuchu.setText(self._shipin_mulu)

    def peizhi(self):
        """把控件里的设置收成一个字典"""
        biao = [zhi for _ming, zhi in QIEPIAN_WEITIAO]
        return {
            "moshi": (
                QIEPIAN_MOSHI_QIANHOU if self.a_qianhou.isChecked()
                else QIEPIAN_MOSHI_ZHONG
            ),
            "zhong_moshi": biao[self.zhong_moshi.currentIndex()],
            "zhong_zhi": int(self.zhong_zhi.value()),
            "qian_moshi": biao[self.qian_moshi.currentIndex()],
            "qian_zhi": int(self.qian_zhi.value()),
            "hou_moshi": biao[self.hou_moshi.currentIndex()],
            "hou_zhi": int(self.hou_zhi.value()),
            "yulan": bool(self.gou_yulan.isChecked()),
            "shuchu": self.shuchu.text().strip(),
        }


class _YanseXiancheng(QtCore.QThread):
    """⑨ 文字颜色提取：每条字幕取一帧，在检测区域里取文字色（后台跑，不卡界面）

    跟硬字幕提取没关系，独立的一件事：只在时间轴上已有的字幕块上干活。
    取图和切片一个路子 —— 切点排好序、从头顺着一路 grab 过去，只在往回或
    跨度太大时才定位，机械盘也吃得快。
    """

    zhuangtai = pyqtSignal(str)        # 加载模型 / 取色中的说明
    jindu = pyqtSignal(int, int)       # 已完成 / 总共
    jieguo = pyqtSignal(int, object)   # 第几条, ((文字色R,G,B), (描边色R,G,B)或None) 或 None
    wancheng = pyqtSignal(bool, str)   # 成不成 / 说明
    moxing_hao = pyqtSignal(str, object)   # (YAML 路径, 模型) —— 交回界面存着，下次复用

    def __init__(self, shipin, mu, quyu, fps, yaml_lu, yanse_moxing=None,
                 parent=None):
        super().__init__(parent)
        self.shipin = shipin
        self.mu = [int(v) for v in mu]        # 每条要取的那一帧的时刻 (ms)
        self.quyu = tuple(int(v) for v in quyu) if quyu else None
        self.fps = float(fps or 0.0)
        self.yaml_lu = str(yaml_lu or "")
        self.yanse_moxing = yanse_moxing      # 上次加载好的模型（有就直接用）
        self._ting = False

    def ting(self):
        self._ting = True

    def run(self):
        from anylabeling.views.labeling.utils.video import _load_model_from_yaml

        moxing = self.yanse_moxing
        if moxing is not None:
            # 上次加载好的那份接着用，不再重新读几百兆权重
            self.zhuangtai.emit("用已加载的文字颜色模型…")
        else:
            self.zhuangtai.emit("正在加载文字颜色模型…（第一次要十几秒）")
            try:
                moxing = _load_model_from_yaml(self.yaml_lu)
            except Exception as cuowu:      # noqa
                logger.error(f"视频工作台：加载文字颜色模型失败 {cuowu}")
                moxing = None
        if moxing is not None:
            # 交回界面存着：这次跑完，下次点按钮直接接着用
            self.moxing_hao.emit(self.yaml_lu, moxing)
        if moxing is None or not hasattr(moxing, "_run_color_only"):
            self.wancheng.emit(
                False,
                "文字颜色模型没加载起来：看看 YAML 选对没有（要 Manga-OCR 那个）",
            )
            return

        cap = cv2.VideoCapture(self.shipin)
        if not cap.isOpened():
            self.wancheng.emit(False, "视频打不开，取不了颜色")
            return
        zong = len(self.mu)
        cheng = 0
        shang_hao = -1
        try:
            self.zhuangtai.emit("正在取文字颜色…")
            for i, ms in enumerate(self.mu):
                if self._ting:
                    break
                shang_hao, zhen = self._qu_zhen(cap, ms, shang_hao)
                se = self._qu_yanse(moxing, zhen) if zhen is not None else None
                if se is not None:
                    cheng += 1
                self.jieguo.emit(i, se)
                self.jindu.emit(i + 1, zong)
        finally:
            cap.release()

        if self._ting:
            self.wancheng.emit(True, f"文字颜色提取已停止：{cheng}/{zong} 条取到了颜色")
        else:
            self.wancheng.emit(True, f"文字颜色提取完成：{cheng}/{zong} 条取到了颜色")

    def _qu_zhen(self, shipin, ms, shang_hao):
        """挪到 ms 那一帧并读出来（只往后走就一帧帧 grab，跟切片一个算法）
        返回 (这一帧的序号, 帧图)；挪不过去给 (shang_hao, None)。
        """
        try:
            hao = int(round(max(0.0, float(ms)) / 1000.0 * self.fps))
            if (
                shang_hao < 0
                or hao <= shang_hao
                or (hao - shang_hao) > QIEPIAN_TUI_JIN_ZHEN
            ):
                shipin.set(cv2.CAP_PROP_POS_FRAMES, hao)
                shang_hao = hao
            else:
                for _ in range(hao - shang_hao - 1):
                    if not shipin.grab():
                        return shang_hao, None
                shang_hao = hao
            cheng, zhen = shipin.read()
            if not cheng or zhen is None:
                return shang_hao, None
            return shang_hao, zhen
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：取色取帧失败 {ms} {cuowu}")
            return shang_hao, None

    def _qu_yanse(self, moxing, zhen):
        """在检测区域里跑颜色模型，取面积最大那个框的（文字色, 描边色）

        模型本身一次就给出两个颜色：文字内部色 + 外圈那一层（背景）色。
        这里两个都带回去，界面按「提取文字颜色 / 描边颜色」那个开关挑用哪
        个 —— 碰上「白字 + 彩色描边」那种片子也不用重跑。

        直接喂 BGR 数组给模型（不走它的读图那一步，那一步只认 QImage）。
        """
        try:
            tu = zhen
            if self.quyu:
                x, y, w, h = self.quyu
                H, W = zhen.shape[:2]
                x = max(0, min(x, W - 1))
                y = max(0, min(y, H - 1))
                w = max(1, min(w, W - x))
                h = max(1, min(h, H - y))
                tu = zhen[y:y + h, x:x + w]
                if tu.size == 0:
                    return None
            kuang, _fen = moxing._run_detection(tu)
            if not kuang:
                return None
            try:
                # zhen_bian：第二个色用模型自己判的那个（真描边 / 衬底），
                # 不要「白字就配黑边」那套兜底
                yan = moxing._run_color_only(tu, kuang, zhen_bian=True)
            except TypeError:
                # 别的模型 / 老实现没这个开关：按老样子来
                yan = moxing._run_color_only(tu, kuang)
            zui = None
            zui_mian = -1.0
            for i, xiang in enumerate(yan):
                if not xiang:
                    continue
                fg = xiang[0]
                if not fg or len(fg) < 3:
                    continue
                bg = xiang[1] if len(xiang) > 1 else None
                try:
                    xs = [float(p[0]) for p in kuang[i]]
                    ys = [float(p[1]) for p in kuang[i]]
                except Exception:       # noqa
                    continue
                mian = (max(xs) - min(xs)) * (max(ys) - min(ys))
                if mian > zui_mian:
                    zui_mian = mian
                    zui = (
                        (int(fg[0]), int(fg[1]), int(fg[2])),
                        (int(bg[0]), int(bg[1]), int(bg[2]))
                        if bg and len(bg) >= 3 else None,
                    )
            return zui
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：取文字颜色失败 {cuowu}")
            return None


class _QiepianXiancheng(QtCore.QThread):
    """按时间轴切片：后台把每条字幕的图截出来存盘（不卡界面）"""

    jindu = pyqtSignal(int, int)       # 已完成 / 总共
    wancheng = pyqtSignal(bool, str)   # 成不成 / 说明
    quxiao = pyqtSignal(str)           # 用户自己按的取消：只在底栏说一声，不弹框

    def __init__(self, shipin, tiao, peizhi, quyu, shuchu, parent=None):
        super().__init__(parent)
        self.shipin = shipin
        self.tiao = [(int(a), int(b)) for a, b in tiao]   # [(起ms, 止ms), ...]
        self.peizhi = dict(peizhi)
        self.quyu = tuple(int(v) for v in quyu) if quyu else None
        self.shuchu = shuchu or ""
        self._ting = False

    def ting(self):
        self._ting = True

    def run(self):
        p = self.peizhi
        zhong = str(p.get("moshi")) != QIEPIAN_MOSHI_QIANHOU
        try:
            if zhong:
                # 中间值模式：在用户选的目录里建「中间值切片」一个文件夹
                mu_zhong = osp.join(self.shuchu, QIEPIAN_JIA_ZHONG)
                os.makedirs(_chang_lu(mu_zhong), exist_ok=True)
            else:
                # 前后轴模式：就在用户选的目录里建「前轴」「后轴」两个文件夹
                mu_qian = osp.join(self.shuchu, QIEPIAN_JIA_QIAN)
                mu_hou = osp.join(self.shuchu, QIEPIAN_JIA_HOU)
                os.makedirs(_chang_lu(mu_qian), exist_ok=True)
                os.makedirs(_chang_lu(mu_hou), exist_ok=True)
        except Exception as cuowu:      # noqa
            self.wancheng.emit(False, f"建输出目录失败：{cuowu}")
            return

        shipin = cv2.VideoCapture(self.shipin)
        if not shipin.isOpened():
            self.wancheng.emit(False, "打不开视频，切片没做")
            return

        try:
            fps = float(shipin.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0:
                fps = 24.0
            zong = len(self.tiao) * (1 if zhong else 2)

            # ---------- 先把要切的点全列出来，按时间从小到大排队 ----------
            # 原先是「一个点定位一次」：335 个块就是 335 次随机定位，每次都得
            # 从关键帧往后重解一串帧，所以慢。改成从头顺着解一遍，解码器只管
            # 往前走，走到要的那一帧就存 —— 总耗时约等于「把视频解一遍」。
            ren = []
            for qi, zhi in self.tiao:
                ming = _qiepian_wenjian_ming(qi, zhi)
                if zhong:
                    ms = _qiepian_wei_tiao(
                        (qi + zhi) // 2, p.get("zhong_moshi"), p.get("zhong_zhi"), fps
                    )
                    ren.append((max(0, int(ms)), osp.join(mu_zhong, ming)))
                else:
                    ms_q = _qiepian_wei_tiao(
                        qi, p.get("qian_moshi"), p.get("qian_zhi"), fps
                    )
                    ms_h = _qiepian_wei_tiao(
                        zhi, p.get("hou_moshi"), p.get("hou_zhi"), fps
                    )
                    ren.append((max(0, int(ms_q)), osp.join(mu_qian, ming)))
                    ren.append((max(0, int(ms_h)), osp.join(mu_hou, ming)))
            ren.sort(key=lambda dian: dian[0])

            wan = 0
            cheng = 0
            zhen_hao = -1        # 手上这帧是视频里第几帧；-1 = 还没读过
            for ms, lu in ren:
                if self._ting:
                    break
                zhen_hao, zhen = self._qu_zhen(shipin, ms, fps, zhen_hao)
                if self._cun(zhen, lu):
                    cheng += 1
                wan += 1
                self.jindu.emit(wan, zong)
        finally:
            shipin.release()

        if self._ting:
            self.quxiao.emit(
                f"已取消：切到一半停了，{cheng} 张已存进 {self.shuchu}"
            )
            return
        # 按实际存成功的张数报，别拿「块数」冒充张数（一张没存也报完成）
        kuai = len(self.tiao)
        if cheng <= 0:
            self.wancheng.emit(
                False,
                f"切片失败：{kuai} 个块一张都没存成。看看输出目录能不能写、"
                f"路径是不是太长。目录：{self.shuchu}",
            )
            return
        if zhong:
            shuo = f"切片完成：共存 {cheng} 张（{kuai} 个块），存到 {mu_zhong}"
        else:
            shuo = (
                f"切片完成：共存 {cheng} 张（{kuai} 个块，"
                f"「{QIEPIAN_JIA_QIAN}」「{QIEPIAN_JIA_HOU}」各一张），"
                f"存到 {self.shuchu}"
            )
        self.wancheng.emit(True, shuo)

    def _qu_zhen(self, shipin, ms, fps, shang_hao):
        """把播放头挪到 ms 那一帧并读出来。

        只往后走就一帧帧 grab 过去（解码器只管往前，最省）；要往回、或者隔得
        太远（超过 QIEPIAN_TUI_JIN_ZHEN 帧）才做一次定位。原来是每个点都定位，
        所以才慢。
        返回 (这一帧的序号, 帧图)；挪不过去给 (shang_hao, None)。
        """
        try:
            hao = int(round(max(0.0, float(ms)) / 1000.0 * fps))
            if (
                shang_hao < 0
                or hao <= shang_hao
                or (hao - shang_hao) > QIEPIAN_TUI_JIN_ZHEN
            ):
                shipin.set(cv2.CAP_PROP_POS_FRAMES, hao)
                shang_hao = hao
            else:
                for _ in range(hao - shang_hao - 1):
                    if not shipin.grab():
                        return shang_hao, None
                shang_hao = hao
            cheng, zhen = shipin.read()
            if not cheng or zhen is None:
                return shang_hao, None
            return shang_hao, zhen
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：切片取帧失败 {ms} {cuowu}")
            return shang_hao, None

    def _cun(self, zhen, lu):
        """把一帧按框选区域裁一下、存 jpeg"""
        try:
            if zhen is None:
                return False
            if self.quyu:
                x, y, w, h = self.quyu
                H, W = zhen.shape[:2]
                x = max(0, min(x, W - 1))
                y = max(0, min(y, H - 1))
                w = max(1, min(w, W - x))
                h = max(1, min(h, H - y))
                zhen = zhen[y:y + h, x:x + w]
                if zhen.size == 0:
                    return False
            hao, bian = cv2.imencode(".jpeg", zhen)
            if not hao:
                return False
            bian.tofile(_chang_lu(lu))
            return True
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：切片存图失败 {lu} {cuowu}")
            return False


class _JianPanGouZi_JieGou(ctypes.Structure):
    """KBDLLHOOKSTRUCT：低级键盘钩子回调里那个 lParam 指的结构"""

    _fields_ = [
        ("vkCode", ctypes.c_ulong),
        ("scanCode", ctypes.c_ulong),
        ("flags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


_GOUZI_HUIDIAO = ctypes.WINFUNCTYPE(
    ctypes.c_ssize_t,
    ctypes.c_int,
    ctypes.wintypes.WPARAM,
    ctypes.wintypes.LPARAM,
)


class _BoLangHao_Gouzi:
    """低级键盘钩子：赶在输入法前面把 ` 键（VK_OEM_3）拿下来

    为什么不用 Qt 的按键事件、也不用原生消息过滤器（QAbstractNativeEventFilter）：
    光标在字幕编辑区里时，中文输入法会在消息"刚出队"那一步就把这个键转成符号，
    WM_KEYDOWN 根本递不到应用层 —— 实测原生过滤器一次都没被调用，键照样变成 `。

    WH_KEYBOARD_LL 是在键还躺在系统队列里就播报的，输入法排它后面，所以只有这条
    路一定赶得上：
        · 单按      = 播当前行，键直接吞掉，输入法再也看不到（不会变成符号）
        · 带 Shift  = 原样放行，让输入法 / 编辑框照常打出 ~

    钩子是系统级的，但只在视频工作台开着时挂，而且只认"工作台自己是前台窗口"，
    其余窗口、其余组合键一律原样放行（CallNextHookEx）。
    """

    VK_OEM_3 = 0xC0             # ESC 下面那个 ` / ~ 键
    VK_SHIFT = 0x10
    VK_CONTROL = 0x11
    VK_MENU = 0x12
    WM_KEYDOWN = 0x0100
    WM_KEYUP = 0x0101
    WM_SYSKEYDOWN = 0x0104
    HC_ACTION = 0
    WH_KEYBOARD_LL = 13

    def __init__(self, chuang):
        self.chuang = chuang
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._gouzi = None
        self._huidiao = None    # 回调对象必须存住，被回收掉钩子就成了哑巴
        self._an_zhu = False    # 这个键是不是正按着（滤掉长按的自动重复）
        # 这几个函数的参数 / 返回值都是 64 位句柄或 LRESULT，不声明就会被按
        # 32 位截断：钩子挂不上（错误 126）、前台窗口永远比不相等。
        self._user32.SetWindowsHookExW.restype = ctypes.c_void_p
        self._user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int, _GOUZI_HUIDIAO, ctypes.c_void_p, ctypes.c_ulong
        ]
        self._user32.UnhookWindowsHookEx.restype = ctypes.c_bool
        self._user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
        self._user32.CallNextHookEx.restype = ctypes.c_ssize_t
        self._user32.CallNextHookEx.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.wintypes.WPARAM, ctypes.wintypes.LPARAM
        ]
        self._user32.GetForegroundWindow.restype = ctypes.c_void_p
        self._kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        self._kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]

    # -- 挂 / 卸 ----------------------------------------------------
    def anzhuang(self):
        """挂上钩子；挂不上返回 False（不影响其它功能）"""
        if self._gouzi:
            return True
        try:
            hui = _GOUZI_HUIDIAO(self._guocheng)
            gouzi = self._user32.SetWindowsHookExW(
                self.WH_KEYBOARD_LL,
                hui,
                self._kernel32.GetModuleHandleW(None),
                0,
            )
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：挂波浪号键盘钩子失败 {cuowu}")
            return False
        if not gouzi:
            logger.error("视频工作台：挂波浪号键盘钩子失败（系统拒绝）")
            return False
        self._huidiao = hui
        self._gouzi = gouzi
        return True

    def xiezai(self):
        if self._gouzi:
            try:
                self._user32.UnhookWindowsHookEx(self._gouzi)
            except Exception:       # noqa
                pass
        self._gouzi = None
        self._huidiao = None
        self._an_zhu = False

    # -- 回调 -------------------------------------------------------
    def _guocheng(self, ncode, wparam, lparam):
        try:
            if ncode == self.HC_ACTION:
                xiao = int(wparam)
                if xiao in (self.WM_KEYDOWN, self.WM_SYSKEYDOWN, self.WM_KEYUP):
                    jian = _JianPanGouZi_JieGou.from_address(int(lparam))
                    if int(jian.vkCode) == self.VK_OEM_3:
                        if xiao == self.WM_KEYUP:
                            self._an_zhu = False
                        elif self._ying_gai_jie():
                            chongfu = self._an_zhu
                            self._an_zhu = True
                            # 不在钩子里直接动 mpv（会重入），扔回事件循环去办；
                            # 长按的自动重复只认第一下
                            if not chongfu:
                                QtCore.QTimer.singleShot(
                                    0, self.chuang._bofang_dangqian_kuai
                                )
                            return 1        # 吞掉：输入法看不到这个键
                        else:
                            self._an_zhu = False
        except Exception:           # noqa
            pass
        return self._user32.CallNextHookEx(None, ncode, wparam, lparam)

    def _ying_gai_jie(self):
        """这一下该不该由我们接管"""
        chuang = self.chuang
        if chuang is None:
            return False
        if chuang._zhengzai_guan or not chuang.isVisible():
            return False
        # Shift / Ctrl / Alt 任意一个按着都放行（Shift+` 要能打出波浪号）
        for xu in (self.VK_SHIFT, self.VK_CONTROL, self.VK_MENU):
            if self._user32.GetKeyState(xu) & 0x8000:
                return False
        # 只认工作台自己是前台窗口：主界面、字体框、查找替换一概不碰
        if int(self._user32.GetForegroundWindow() or 0) != int(chuang.winId()):
            return False
        return True


class VideoWorkDialog(QtWidgets.QDialog):
    """视频工作台窗口"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("YsgVideoWork")
        self.setWindowTitle("视频工作台")
        # 标题栏只留 最小化 / 最大化 / 关闭，去掉那个问号
        self.setWindowFlags(
            Qt.Window
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowCloseButtonHint
        )
        # 界面记忆（窗口位置 / 分栏 / 标签页 / 时间轴缩放）跟「谁在下面」存同一个地方：
        # 软件根目录的 gongzuotai.ini
        self._weizhi_peizhi = buju_qsettings()
        # 四块区域（视频 / 字幕列表 / 字幕编辑区 / 时间轴）各自的「藏起来」状态
        self._ceng_cang = self._du_ceng_cang()
        # 窗口空白处右键也放一份那四项：四块都藏了的时候靠它收回来
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._tan_kongbai_caidan)
        # 上次关窗时的窗口位置 + 大小：存过就还原，头一回给 1280x800
        if self._weizhi_peizhi.value(JIEMIAN_ZHENGGE_JIAN):
            self.restoreGeometry(self._weizhi_peizhi.value(JIEMIAN_ZHENGGE_JIAN))
        else:
            self.resize(1280, 800)
        self.setStyleSheet(_yangshi_quanju())
        # 画面拆到独立窗口（照 AEG 的 Detach Video）：没拆的时候是 None
        self._duli_chuang = None
        # 正在画字幕遮罩（\clip）：记着这次画的是哪一条，画完就往它身上写
        self._zhemo_mu = None
        # 画面鼠标模式：标准（双击画面定位字幕）/ 拖放（拖锚点方块移动字幕）
        self._shu_biao_mo = "biaozhun"
        # 拖放进行中：[(第几条, 按住时它锚在哪(脚本坐标)), ...] 和这次拖的起点
        self._tuo_pos_qi = None
        self._tuo_pos_dian = None
        # 拆出去之前左右分栏的尺寸（搬回来照着摆回去）
        self._zuo_you_chi = None
        # 正在关窗口：这期间别再挂渲染上下文、别再排延时活
        self._zhengzai_guan = False
        # 时间轴切片：开着的「切片设置」框（非阻塞，同时只开一个）+ 打开时那份设置
        self._qiepian_shezhi_tiao = None
        self._qiepian_chushi_peizhi = {}
        # 时间轴切片：正在跑的后台线程 + 那个进度框（没跑时都是 None）
        self._qiepian_xiancheng = None
        self._qiepian_tiao = None
        self._qiepian_kuai_shu = 0      # 这一轮总共多少个字幕块（进度框那行字要用）
        self._qiepian_mei_kuai = 1      # 每个块出几张（中间值 1 / 前后轴 2）
        self._qiepian_ting_le_guo = False   # 这一轮是不是已经被用户取消了

        self.lujing = ""
        self.fps = 0.0
        self.shichang_ms = 0
        self.zong_zhen = 0
        self.zhen_kuan = 0
        self.zhen_gao = 0
        self.beisu = MO_REN_BEISU
        self.zhengzai_bofang = False
        self.duqu = None
        self.bo_xiancheng = None
        # 播放内核：解码 / 声音 / 定位 / 变速 / 时钟全归 mpv
        self.mpv = MpvBofang(self)
        self._daowei_bao = False     # 结尾这件事只报一次
        # 上一停是「播当前块」播到块尾自己停的：mpv 那会儿可能进了 eof 状态，
        # 下次按播放得先把 eof 清掉，不然设 pause=no 它不理（没画面没声音）
        self._ting_zai_kuaiwei = False
        # 停在块尾的是第几条：停住那会儿画面得继续显示这一条（块尾那一刻按
        # "还在块里"算），但不能顺手把紧挨着的下一条也画出来
        self._bo_dao_xu = None
        self.tuili_qu = None         # 跟随播放做推理时那一路取帧（只喂模型）

        # 推理 / 硬字幕提取
        self.chuliqi = None          # ZhenChuli：单帧处理
        self.yunsuan = None          # 正在跑的后台线程
        self._yanse_xiancheng = None  # ⑨ 文字颜色提取的线程（独立功能）
        self._yanse_gai_le = False    # 这次取色改过字幕没有（跑完才统一刷/写）
        self._yanse_moxing = None     # ⑨ 加载好的文字颜色模型（存着复用，不再每次重点）
        self._yanse_moxing_lu = ""    # 上面那份模型是从哪个 YAML 来的（换 YAML 才重加载）
        self._yanse_xu_biao = None    # 只跑选中时的「本次下标 -> 原下标」表；None = 全量
        self._yanse_tiao = None       # ⑨ 取色时独立弹出的进度框（跟切片那个一个意思）
        self._yanse_ting_le_guo = False   # 进度框上按过取消没有（别重复取消）
        self.yunsuan_moshi = ""      # "gensui" 跟随播放 / "saomiao" 全片扫描
        self._jiazai_xc = None       # 正在后台加载模型的线程
        self._jiazai_quxiao = False  # 加载期间点了停止 / 关了窗口
        self._kaishi_paofa = ""      # 这次开始选的是哪种跑法
        self._kaishi_canyu = None    # 这次开始的参数快照（等模型加载完用）
        self._moxing_huancun = {}    # 加载过的模型留着复用：key=(用途, YAML 绝对路径)
        self._bofang_ms = 0          # 播放头当前毫秒（画面下方字幕条用）
        # 方向键微调：按一下走一帧，按住不放越走越快
        self._shangci_fangxiang = 0      # 上一次按的是哪个方向（+1 右 / -1 左 / 0 刚起步）
        self._lianxu_cishu = 0           # 这一串里连着按了多少下（决定快慢）
        self._shangci_shike = 0.0        # 上一次按下的时刻（隔得久就当新的一串）
        self._zou_dao_ms = 0.0           # 这一串已经走到哪儿了（下一次从这儿接着走）
        # 定位守卫：值 = (要定位到的帧号, 请求时刻)。
        # 定位是后台异步做的，刚按方向键时取帧线程手里可能还攥着上一帧，
        # 那一帧一回来就把播放头往回拽 —— 于是播放头在"新位置"和"旧位置"
        # 之间来回蹦。定着位的时候不认旧帧的回写就不会抖。
        self._mubiao_zhen = None
        # 上次已经让读取线程跳过去的帧号：同一个帧号不重复跳（拖播放头时省事）
        self._shang_ci_tiaozheng_zhen = None
        # 鼠标是不是正按着拖播放头（时间轴刻度尺 / 进度条）
        self._tuo_bt_zhong = False
        # 拖动期间攒着的最新帧号：等节拍到点才发给 mpv（见 _fa_tuo_dingwei）
        self._tuo_dingwei_zhen = None
        # 「只播当前字幕块」的终点线：值 = 块尾毫秒（AEG 里音频播到的那一下，
        # 也是我们交给 mpv 的那条 end 线）；None = 一路播下去
        self._bo_dao_ms = None
        # 「播放当前块」先跳到块头，等这次定位落地了才开播（不然是接着老位置
        # 往下播，跳过去那一下的画面后面才出来 —— 重播时会先闪一下上一趟停的地方）
        self._deng_luo_bofang = False
        # 这一趟「跟随播放」提取开始时的播放是不是我们自己开的：是的话，点停止
        # 就顺手把视频也停了（用户按开始前视频本来就在播的，不动它）
        self._wo_kai_de_bofang = False
        self._zimu_tiao_wen = None   # 字幕条现在显示的是哪句话（避免每帧重设）
        # 撤销 / 重做（照 AEG）：一步存一整版字幕的快照，Ctrl+Z 往回退、Ctrl+Y 再往前。
        # 栈里的元素 = (说明, 快照, 动作类别, 时刻)；快照 = (字幕表, 字段表, 选中行)。
        self._chexiao_zhan = []
        self._chongzuo_zhan = []
        self._chexiao_zhong = False  # 正在撤销 / 重做：这期间的写盘别再重复记账
        self.zimu_wenjian = ""       # 当前字幕文件（打开 / 另存过就是它）
        self.zimu_geshi = ""         # "srt" / "ass"，决定存回去用哪种格式
        # 自动保存 / 自动备份（照 AEG 那套）：
        #   备份 = 动一份字幕之前，先把磁盘上的原件抄一份，同名覆盖、只留一份
        #   自动保存 = 定时存一份带时间戳的，一次一份、从不覆盖，攒成历史版本
        self._zidong_beifen_guo = set()   # 这一趟已经备份过的文件（同一个只备份一次）
        self._zidong_gai_dong = False     # 字幕改过、还没自动存过
        self._zidong_shange = None        # 上次自动保存时字幕长什么样
        self._zidong_jishi = QtCore.QTimer(self)
        self._zidong_jishi.setInterval(ZIDONG_BAOCUN_MIAO * 1000)
        self._zidong_jishi.timeout.connect(self._zidong_baocun)
        self._zidong_jishi.start()
        # 打开的是 ASS 时留一份原结构（骨架 / 样式表 / 每行字段）：保存按它写，
        # 只有时间和条数会变，样式之类原样保留
        self._ass_yuan = None
        # 样式库（全局的，跟 gongzuotai.ini 摆一块）：一个库都没有就建个默认库，
        # 里面先放一条 Default（照 AEG），免得样式下拉空着
        try:
            yangshiku_que_bao()
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：样式库建不出来 {cuowu}")
        # 画面里叠字幕：样式表缓存 + 每条字幕配的字段表 / ASS 原文缓存
        self._zimu_hua_ji = None      # (原结构, 基准分辨率, 样式表) 读一次存着
        self._zimu_pei_ji = []        # 每条配的（样式, 说话人, ASS 原文, 字段）
        self._zimu_fu_ji = []         # 每条的字段表（原 ASS 的 + 编辑区上方改过的）
        self._fu_wai = {}             # 外面直接指定字段的行（粘贴进来的那种）
                                      # 键 = tuple(起, 止, 文字)
        # 播放时每帧都要整份字幕 + 逐条解析 ASS 标签，两样都缓存着：
        # 字幕没动（版本号没变）就直接用上一份；同一条文字 + 同样式解析结果
        # 不变，不用每帧重解（几百条时每帧全表拷贝 + 重解析就卡）
        self._huamian_ban = -1        # 字幕面板数据版本（整表缓存用）
        self._huamian_zimu = []       # 缓存的那份整表
        # 时间轴块底色按哪套规矩取：False = 照说话人（老规矩）；
        # True = 只照每条自己的样式（右键「用样式设置字幕块颜色」之后一直用它，
        # 不然改一个字就整屏刷回默认蓝）
        self._yanse_an_yangshi = False
        self._jie_ji = ({}, None)     # ({(文字, 样式, 边距): 解析结果}, 样式表)
        # 画面字幕上一帧发下去的签名：一模一样就不重发（见 _shuaxin_huamian_zimu）
        self._huamian_zimu_qian = None
        # 字体面板里鼠标扫过某支字体时的临时预览：只把第 N 条的字幕文本换成
        # 「\fn 后面那段名字改掉」的那一版再画，别的字一个不动（数据不动，
        # 不进撤销栈，鼠标一挪开就按原文重画）
        self._ziti_yulan_xu = -1
        self._ziti_yulan_wen = None
        self._jie_ji_shii = 0       # 解析缓存重建世代（样式表换了就 +1，进签名）
        # 画面列宽度：左边那一列按画面比例贴着来，左右不留黑边（省出来的给右栏）。
        # 改分栏这个动作一律延到下一轮事件循环，不在 resize 里直接动（会打架）。
        self._he_dai = None          # 待改成的画面列宽度
        self._he_sile = None         # (想改成的高, 当时的宽)：动不了的组合，别再试
        self._he_jishi = QtCore.QTimer(self)
        self._he_jishi.setSingleShot(True)
        self._he_jishi.timeout.connect(self._shishi_he_gao)

        # 定时处理 mpv 事件及片尾检测；播放头等新视频帧实际渲染后再更新。
        self.xianshi_dingshi = QtCore.QTimer(self)
        self.xianshi_dingshi.setInterval(16)
        self.xianshi_dingshi.timeout.connect(self._qu_zhen_xianshi)

        # 拖播放头：按 TUO_SEEK_JIAN_GE_MS 的节拍把最新位置交给定位队列
        # —— 一次只让一发 seek 在飞，落地了才发下一发（见 _fa_tuo_dingwei）
        self.tuo_dingshi = QtCore.QTimer(self)
        self.tuo_dingshi.setInterval(TUO_SEEK_JIAN_GE_MS)
        self.tuo_dingshi.timeout.connect(self._fa_tuo_dingwei)

        # 按住 J 边播边拉范围：播放头一直在往前跑，范围这头得跟着它长
        # （见 _j_qu_genbo）。不播的时候定时器不转，全靠鼠标 / 方向键。
        self._j_qu_dingshi = QtCore.QTimer(self)
        self._j_qu_dingshi.setInterval(33)
        self._j_qu_dingshi.timeout.connect(self._j_qu_genbo)

        # 声音也归 mpv：这里留个代理，外面还是照老样子调 setVolume / play /
        # pause / stop / setPlaybackRate，实际都转到 mpv 上
        self.yinpin = None
        if self.mpv.h is not None:
            self.yinpin = _YinpinDaiLi(self.mpv)
            self.yinpin.setVolume(0 if JINGYIN else int(MO_REN_YINLIANG))

        # 三块（时间轴 / 字幕编辑区 / 字幕列表）从上到下的排列。右键菜单里能
        # 把任意一块挪到最上面 / 最下面，不再是「谁固定在下方」。
        self._ceng_shun = self._du_ceng_shun()
        # 下面这两个老标记跟着排列算出来，别处（分栏高度、标题收起那些）照旧用
        self._liebiao_zai_xia = self._ceng_shun[-1] == "lie"
        self._bianji_huan_zhou = self._ceng_shun[-1] == "bian"
        # 左右大分栏（画面列 / 右边那一套）你亲手拖过没有：拖过就听你的，
        # 不再自动按画面比例贴合画面列的宽度
        self._zuoyou_duoguo = str(
            self._weizhi_peizhi.value(JIEMIAN_ZUOYOU_DUO, "0")
        ) in ("1", "true", "True")
        # 画面是铺满整列，还是只在上栏（时间轴贯穿整个宽度）。上次怎么摆的，
        # 这次就怎么摆 —— 底下那条分栏拖到最底 / 拖上来就能来回切。
        self._huamian_puman = str(
            self._weizhi_peizhi.value(JIEMIAN_PUMAN_JIAN, "0")
        ) in ("1", "true", "True")
        # 视频列靠左还是靠右（右键「布局」里能对调）。跟右栏是同一条左右分栏里的
        # 两块，换的只是先后顺序 —— 不换顶层窗口，mpv 不受影响。
        self._shipin_zai_you = str(
            self._weizhi_peizhi.value(JIEMIAN_SHIPIN_YOU, "0")
        ) in ("1", "true", "True")
        # 田字布局：下方那一格分左右两半（左=时间轴 / 右=字幕编辑区），
        # 中间竖线随便拖；右栏只剩最上面那一块
        self._tianzi = str(
            self._weizhi_peizhi.value(JIEMIAN_TIANZI, "0")
        ) in ("1", "true", "True")
        # 四层布局（只看框选区域）：视频 / 字幕列表 / 字幕编辑区 / 时间轴
        # 竖着摞。只在这次打开里有效，不记进配置（下次开头仍是左右布局）
        self._si_ceng_kai = False
        self._si_ceng_chi = None
        self._si_ceng_mang = False      # 正在切换四层布局（防重入）
        # 田字里「只看框选区域」：只放大画面那一格，田字四块一块都不动
        self._kan_qu_tianzi = False
        # 标签页里面的分栏：那一页藏着的时候摆不准，先记着，等它露出来再摆
        self._ye_bili = {}

        # 「播放头选中」得在 _jian_ui 之前先摆好：搭界面的时候就会刷播放头
        # （_shuaxin_zimu_tiao），那会儿就要读它。默认关、还没自动选过。
        self._bofangtou_xuanzhong = False
        self._bofangtou_xuanzhong_zimu = -1

        self._jian_ui()

        # 两个界面开关（照 AEG / ARC）：
        #   选中字幕时画面跟着跳 = 在字幕列表里点一条，画面要不要跟过去
        #   时间轴实时滚动 = 播放时视图跟着播放头滚，还是播放头自己在轴上走
        self._gen_tiao = self._du_kaiguan(JIEMIAN_GEN_TIAO, True)
        self._shishi_gun = self._du_kaiguan(JIEMIAN_SHISHI_GUN, False)
        #   播放头选中 = 播放头压在哪条字幕里，那条就自动被选中（绿框 + 列表
        #   + 编辑区）；走到没字幕的地方保持上一次，不清空
        self._bofangtou_xuanzhong = self._du_kaiguan(
            JIEMIAN_BOFANGTOU_XUANZHONG, False
        )
        self.shijianzhou.shezhi_shishi_gun(self._shishi_gun)
        for ming in ("bianji_mianban", "zimu_mianban"):
            mian = getattr(self, ming, None)
            if mian is not None and hasattr(mian, "shezhi_zidong_tiao"):
                mian.shezhi_zidong_tiao(self._gen_tiao)
        self.bianji_mianban.gongjulan.shezhi_kaiguan(
            self._gen_tiao, self._shishi_gun, self._bofangtou_xuanzhong
        )

        # 你亲手拖过左右大分栏 -> 记下来，以后不再自动贴合画面比例（听你的）
        self.zuo_you.splitterMoved.connect(self._zuoyou_dong_le)

        # 拖 .srt / .ass 进这个窗口就直接载入（见 dragEnterEvent / dropEvent）
        self.setAcceptDrops(True)
        # 编辑框自己默认吃文件拖放（会把路径当文字插进去），关掉，
        # 这样拖到它身上也照样能落到窗口上载入字幕
        self.bianji_mianban.kuang.setAcceptDrops(False)

        # 按钮 / 勾选框 / 单选框 / 下拉框一律不吃键盘焦点。
        # 焦点一旦停在它们身上，空格就被它们自己吃掉了（按钮被当成"点一下"），
        # 根本冒泡不到本窗口，空格自然不是播放 / 暂停。设成 NoFocus 之后
        # 鼠标点击照常能用，键盘事件会冒泡上来交给下面的 keyPressEvent。
        # 输入框、数值框不在此列（要在里面打字 / 调数值）。
        for w in self.findChildren(QtWidgets.QAbstractButton):
            w.setFocusPolicy(Qt.NoFocus)
        for w in self.findChildren(QtWidgets.QComboBox):
            w.setFocusPolicy(Qt.NoFocus)
        # 样式下拉是唯一的例外：点一下能停在它上面拿焦点，拿住之后直接用
        # 上下方向键换样式（滚轮也能换，见工具排自己的 eventFilter）。
        # 它拿了焦点也不影响空格播放 —— 下面那个窗口级空格快捷键压在它前面。
        self.bianji_mianban.gongjulan.xia_yang.setFocusPolicy(Qt.StrongFocus)
        # 说话人下拉同理：照 AEG 的 actor 框，能直接打字，拿不到焦点打不进去
        self.bianji_mianban.gongjulan.xia_shuo.setFocusPolicy(Qt.StrongFocus)
        # 滑块（音量、时间轴缩放）同理：焦点落在上面，方向键会被它拿去
        # 调滑块，轮不到微调帧。鼠标拖它照样好使。
        for w in self.findChildren(QtWidgets.QAbstractSlider):
            w.setFocusPolicy(Qt.NoFocus)

        # 主界面菜单那批 action 都注册成"应用程序级"快捷键（焦点在子窗口上也响应），
        # 视频工作台里按 Q/W/E/R 会跟主界面一起抢：Qt 打 Ambiguous shortcut overload
        # 警告，两边还可能同时响应。打开本窗口期间把它们临时降成"窗口级"，
        # 主窗口不激活就不响应；关窗口再原样还回去。
        self._beiping_kuangjie = []
        # 按住 J 拉范围建块：{"qi": 起点ms, "zhi": 现在这头ms}；None = 没按着
        self._j_qu = None
        self._biping_zhujiemian_kuangjie()

        # 再补一道保险：空格快捷键。
        # QShortcut 的优先级高于控件的按键处理，万一焦点还是落在上面那些
        # 控件上，空格照样走播放 / 暂停。输入框里空格还是空格。
        self.kongge_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_Space), self
        )
        self.kongge_jian.setContext(Qt.WindowShortcut)
        self.kongge_jian.activated.connect(self._kongge_an_xia)

        # 字幕编辑的时候空格得是空格，播放改用两个键：
        # Tab = 播放 / 暂停；` 或 ~ = 只播当前这一条字幕块（播完就停，再按重播）。
        # 这两个键在视频工作台里是全局的：焦点在字幕编辑框里也一样响应，
        # 而且绝不许落进框里变成 Tab 缩进 / 波浪号。所以不走 QShortcut ——
        # QPlainTextEdit 会先把 Tab、波浪号认成"我自己要用的字"，快捷键轮不上。
        # 改成在应用级拦按键，见 eventFilter。
        _yingyong = QtWidgets.QApplication.instance()
        if _yingyong is not None:
            _yingyong.installEventFilter(self)
            self._yingyong_lan_jian = _yingyong
            # 波浪号还得再挂一道键盘钩子：光标在字幕编辑区里时，输入法会在消息
            # 出队那一刻就把这个键转成符号，Qt 的按键事件、原生消息过滤器都赶不上。
            # 见 _BoLangHao_Gouzi
            self._bolanghao_gouzi = _BoLangHao_Gouzi(self)
            self._bolanghao_gouzi.anzhuang()
        else:
            self._yingyong_lan_jian = None
            self._bolanghao_gouzi = None

        # 左右方向键 = 后退 / 前进一帧，按住不放越走越快。
        # 同样做成整窗口快捷键：焦点在时间轴、按钮、勾选框上都能用；
        # 焦点在输入框 / 数值框里时不抢（它们自己要拿方向键移光标、调数值）。
        self.zuo_fangxiang_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_Left), self
        )
        self.zuo_fangxiang_jian.setContext(Qt.WindowShortcut)
        self.zuo_fangxiang_jian.setAutoRepeat(True)
        self.zuo_fangxiang_jian.activated.connect(
            lambda: self._fangxiangjian_tiaobu(-1)
        )
        self.you_fangxiang_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_Right), self
        )
        self.you_fangxiang_jian.setContext(Qt.WindowShortcut)
        self.you_fangxiang_jian.setAutoRepeat(True)
        self.you_fangxiang_jian.activated.connect(
            lambda: self._fangxiangjian_tiaobu(1)
        )
        # Shift + 左右 = 一次 5 帧。走应用级按键过滤（见 eventFilter），不走
        # QShortcut —— 焦点在字幕编辑框里时那儿 Shift+方向键是选文字，会把
        # 快捷键吃掉，而调轴时人往往正停在编辑框里。

        # Q/W/E/R + A/D/T = 打轴（对选中的块生效，多选就是一批），Aegisub 那套：
        # Q 播放头跳到块开头、W 跳到块结尾、E 把块开头设到播放头、R 把块结尾设到播放头，
        # A 把块尾紧贴下一块的块头、D 把块头紧贴上一块的块尾，
        # T 反过来把下一块的开头拉到本块的结尾。
        # 同样做成本窗口的快捷键（打开本窗口时主界面那批应用级快捷键已被降级，抢不走）。
        self.dazhou_jian = {}
        for jian_ming, dongzuo in (
            (Qt.Key_Q, "Q"), (Qt.Key_W, "W"),
            (Qt.Key_E, "E"), (Qt.Key_R, "R"),
            (Qt.Key_A, "A"), (Qt.Key_D, "D"),
            (Qt.Key_T, "T"),
        ):
            jian = QtWidgets.QShortcut(QtGui.QKeySequence(jian_ming), self)
            jian.setContext(Qt.WindowShortcut)
            jian.setAutoRepeat(True)
            jian.activated.connect(
                lambda d=dongzuo: self._dazhou_an(d)
            )
            self.dazhou_jian[dongzuo] = jian

        # Ctrl+S = 保存字幕：有打开过 / 另存过的文件就直接存回去，没有就弹另存为
        self.cun_zimu_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+S"), self
        )
        self.cun_zimu_jian.setContext(Qt.WindowShortcut)
        self.cun_zimu_jian.activated.connect(self._cun_zimu)

        # Delete = 删掉时间轴上选中的字幕块；Ctrl+M = 把选中的并成一条。
        # 同样是整窗口快捷键，焦点在时间轴 / 列表上都能用；
        # 焦点在输入框里时不抢（那儿 Delete 就该删字符）。
        self.shanchu_zimu_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_Delete), self
        )
        self.shanchu_zimu_jian.setContext(Qt.WindowShortcut)
        self.shanchu_zimu_jian.activated.connect(self._shanchu_xuan_zhong_zimu)
        self.hebing_zimu_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+M"), self
        )
        self.hebing_zimu_jian.setContext(Qt.WindowShortcut)
        self.hebing_zimu_jian.activated.connect(self._hebing_xuan_zhong_zimu)

        # S = 切分字幕块：游标（播放头）停着的那条，从游标位置一分为二，
        # 两条文字一模一样，只是时间被切开（硬字幕提取把两句连成一条时用）。
        # 同样是整窗口快捷键，焦点在输入框里时不抢（那儿 S 就该是字母 s）。
        self.qiefen_zimu_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence(Qt.Key_S), self
        )
        self.qiefen_zimu_jian.setContext(Qt.WindowShortcut)
        self.qiefen_zimu_jian.activated.connect(self._qiefen_zimu_kuai)

        # Alt+S = 开关注释：把当前这条（列表里多选就这一批）在"注释 / 普通"
        # 之间翻一下，跟用鼠标勾那个「注释」勾选框一个效果。同样是整窗口
        # 快捷键，只在本窗口生效；输入框里 Alt+S 本来也没别的用处，不抢。
        self.zhushi_zimu_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Alt+S"), self
        )
        self.zhushi_zimu_jian.setContext(Qt.WindowShortcut)
        self.zhushi_zimu_jian.activated.connect(self._qiehuan_zhushi)

        # F1~F12 = 套槽位（说话人 + 样式）：选中字幕按 F1 就是套「槽位01」，
        # 跟 AEG 那个 Lua 脚本一个手感。槽位在样式编辑器下方「自动化脚本」
        # 里配（存在软件根目录的配置文件里）。同样只在本窗口生效，
        # 主界面没占 F1~F12，不冲突。
        self.caowei_jian = []
        for hao in range(CAOWEI_SHU):
            jian = QtWidgets.QShortcut(
                QtGui.QKeySequence(getattr(Qt, f"Key_F{hao + 1}")), self
            )
            jian.setContext(Qt.WindowShortcut)
            jian.activated.connect(lambda h=hao: self._tao_caowei(h))
            self.caowei_jian.append(jian)

        # Ctrl+R = 选择、Ctrl+F = 查找、Ctrl+H = 替换（照 AEG 那三个窗口）。
        # 都是非模态窗口（show 不是 exec）：开着照样能播放、拖时间轴、改字幕。
        # 同样只在本窗口生效，主界面那批快捷键打开工作台时已经降级了。
        self.sousuo_jian = {}
        for jian_ming, na in (
            ("Ctrl+R", "xuan"),
            ("Ctrl+F", "zhao"),
            ("Ctrl+H", "huan"),
        ):
            jian = QtWidgets.QShortcut(QtGui.QKeySequence(jian_ming), self)
            jian.setContext(Qt.WindowShortcut)
            jian.activated.connect(lambda n=na: self._kai_sousuo(n))
            self.sousuo_jian[na] = jian

        # Ctrl+Z = 撤销、Ctrl+Y = 重做（照 AEG 那套：一步一整版字幕快照）。
        # 焦点在输入框里时让给输入框自己（那儿 Ctrl+Z 该撤文字，不该撤字幕）。
        # 同样只在本窗口生效，主界面那批快捷键打开工作台时已经降级了。
        self.chexiao_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Z"), self
        )
        self.chexiao_jian.setContext(Qt.WindowShortcut)
        self.chexiao_jian.activated.connect(self._chexiao)
        self.chongzuo_jian = QtWidgets.QShortcut(
            QtGui.QKeySequence("Ctrl+Y"), self
        )
        self.chongzuo_jian.setContext(Qt.WindowShortcut)
        self.chongzuo_jian.activated.connect(self._chongzuo)

    # --------------------------------------------------------------
    # 界面
    # --------------------------------------------------------------
    def _jian_ui(self):
        gen = QtWidgets.QVBoxLayout(self)
        gen.setContentsMargins(12, 12, 12, 12)
        gen.setSpacing(0)

        # 画面那一列先建出来：右栏里「硬字幕提取」那块建的时候要拿画面控件
        # 接线（quyu_biangeng -> huamian.shezhi_quyu），画面没建就得报错
        self._jian_yulan_mianban()

        # 右栏那一块 = 上下分栏：上面是右栏选项卡，下面那一格留着 ——
        # 「画面铺满整列」的时候时间轴（或字幕列表）塞这儿，只占右半屏；
        # 平时它在下头，贯穿整个宽度
        self.you_kuang = QtWidgets.QSplitter(Qt.Vertical)
        self.you_kuang.setHandleWidth(9)
        # 允许拖到 0：校对轴的时候把用不上的那几块直接挤没，手一拖就收
        self.you_kuang.setChildrenCollapsible(True)
        self.you_kuang.addWidget(self._jian_canshu_mianban())
        self.you_kuang.setStretchFactor(0, 1)
        self.you_kuang.setStretchFactor(1, 0)

        # 左右分栏：左边整列都是画面，右边是右栏那一块。
        # 照 AEG 的摆法：画面在左、其余的都在右 —— 左边拉宽，右边（连着下面的
        # 时间轴）左边缘就跟着往右缩。
        self.zuo_you = QtWidgets.QSplitter(Qt.Horizontal)
        self.zuo_you.setHandleWidth(9)
        # 允许拖到 0：画面列可以直接挤没（校对轴只要下面那块）
        self.zuo_you.setChildrenCollapsible(True)
        # 视频靠左还是靠右按上次记的来（右键「布局」里能对调）
        if self._shipin_zai_you:
            self.zuo_you.addWidget(self.you_kuang)
            self.zuo_you.addWidget(self._yulan)
            self.zuo_you.setStretchFactor(0, 0)
            self.zuo_you.setStretchFactor(1, 1)
        else:
            self.zuo_you.addWidget(self._yulan)
            self.zuo_you.addWidget(self.you_kuang)
            self.zuo_you.setStretchFactor(0, 1)
            self.zuo_you.setStretchFactor(1, 0)

        # 上下大分栏：上面是「画面列 + 右栏」，下面那一格放时间轴（或字幕列表）。
        # 底下那条分栏拖到最底 = 下面那一格收没 -> 「画面铺满整列」（时间轴挪进
        # 右栏、只占右半屏）；再拖上来 = 「画面回到上栏、时间轴贯穿整个宽度」。
        self.shang_xia = ShangXiaFenlan(Qt.Vertical)
        self.shang_xia.setHandleWidth(9)
        # 允许拖到 0：画面那一栏可以直接挤没
        self.shang_xia.setChildrenCollapsible(True)
        self.shang_xia.addWidget(self.zuo_you)
        self.xia_kuang = QtWidgets.QFrame()
        self.xia_kuang_bu = QtWidgets.QVBoxLayout(self.xia_kuang)
        self.xia_kuang_bu.setContentsMargins(0, 0, 0, 0)
        self.xia_kuang_bu.setSpacing(0)
        # 下方那一格内部再分左右两半：田字布局时左放时间轴、右放字幕编辑区，
        # 中间那条竖线随便拖（见 _bai_weizhi / _sai_xiakou）。平时只有左半有
        # 东西，右半宽度收到 0，看着跟以前一样是一条横贯的格子。
        self.di_fenlan = QtWidgets.QSplitter(Qt.Horizontal)
        self.di_fenlan.setHandleWidth(9)
        self.di_fenlan.setChildrenCollapsible(True)
        self.di_zuo = QtWidgets.QFrame()
        self.di_zuo_bu = QtWidgets.QVBoxLayout(self.di_zuo)
        self.di_zuo_bu.setContentsMargins(0, 0, 0, 0)
        self.di_zuo_bu.setSpacing(0)
        self.di_you = QtWidgets.QFrame()
        self.di_you_bu = QtWidgets.QVBoxLayout(self.di_you)
        self.di_you_bu.setContentsMargins(0, 0, 0, 0)
        self.di_you_bu.setSpacing(0)
        self.di_fenlan.addWidget(self.di_zuo)
        self.di_fenlan.addWidget(self.di_you)
        self.di_fenlan.splitterMoved.connect(self._di_dong_le)
        self.xia_kuang_bu.addWidget(self.di_fenlan, 1)
        self.shang_xia.addWidget(self.xia_kuang)
        self.shang_xia.setStretchFactor(0, 1)
        self.shang_xia.setStretchFactor(1, 0)
        # 把视频拉到底（下面那一格收没）= 画面铺满整列：时间轴塌缩进右栏，
        # 右栏变成「字幕列表 / 字幕编辑区 / 时间轴」三行。再拖上来就还原。
        # （右键「布局」里那条 _qiehuan_puman 是同一个开关的手动版）
        self.shang_xia.zui_di_le.connect(self._shangxia_dao_di)

        # 田字布局用的四宫格：四条分界线各管各的（见 SiXiangGe）
        # 平时它不挂在界面上，田字一开才进去占满
        self.tianzi_ge = SiXiangGe()
        self.tianzi_ge.bian_le.connect(self._tianzi_ge_dong_le)

        # 分栏拖到多小 / 多窄都随你：不这么写死的话，Qt 拿"里面零件算出来的
        # 最小尺寸"当底线，拖到那儿就再也拖不动了（就是"布局被锁死"的来源）
        for kuang in (
            self.shang_xia,
            self.zuo_you,
            self.you_kuang,
            self.xia_kuang,
            self.di_fenlan,
            self.di_zuo,
            self.di_you,
            self._yulan,
        ):
            kuang.setMinimumSize(1, 1)
        self.bianji_mianban.setMinimumSize(1, 1)
        for w in (
            getattr(self.bianji_mianban, "lie_biao_kuang", None),
            getattr(self.bianji_mianban, "bianji_kuang", None),
        ):
            if w is not None:
                w.setMinimumSize(1, 1)

        # 时间轴整块先建出来（摆在哪由 _bai_weizhi 定）
        self._jian_shijianzhou_mianban()
        # 时间轴整块也不许有"最小尺寸"这条底线：田字里它跟画面同列，
        # 左列拉宽拉窄都得跟着走
        self.shijianzhou_kuang.setMinimumSize(1, 1)

        # 「时间轴」和「字幕列表」按上次记住的位置摆好（默认时间轴在下方），
        # 再给这两块挂上右键菜单，随时能对调
        self._bai_weizhi(chi_cun=False)
        self._gua_youjian_caidan()

        gen.addWidget(self.shang_xia, 1)

        # 分栏比例等窗口真正显示出来再定，不然尺寸还没算好
        QtCore.QTimer.singleShot(0, self._shezhi_chushi_bili)
        self._shuaxin_anniu()
        # 上次藏起来的那几块，这次开窗也按原样收着（视频那块等片子载入后再说）
        QtCore.QTimer.singleShot(0, self._ying_ceng_cang)

    def _shezhi_chushi_bili(self):
        try:
            # 下面那一格装的是谁，就按谁给高度：时间轴矮，列表 / 编辑区要高些
            xia_gao = (
                SHIJIANZHOU_GAO + 44
                if self._ceng_shun[-1] == "zhou"
                else ZIMU_LIEBIAO_GAO
            )
            if self._huamian_puman:
                # 画面铺满整列：下面那一格收没，时间轴在右栏下方
                self.shang_xia.setSizes([560, 0])
                self.you_kuang.setSizes([430, xia_gao])
            elif self._tianzi_youxiao():
                # 田字：上排「画面 | 一块」，下排「两块」—— 下排给够高度
                self.shang_xia.setSizes([560, xia_gao])
                self.you_kuang.setSizes([560, 0])
            else:
                # 画面在上栏，下面那一格贯穿整个宽度
                self.shang_xia.setSizes([560, xia_gao])
                self.you_kuang.setSizes([560, 0])
            # 左边画面列 / 右边那一套的初始宽度（之后按画面比例自己贴）
            self.zuo_you.setSizes([520, 700] if self._shipin_zai_you else [700, 520])
            # 右栏里那两层的初始高度：时间轴那层矮一点，列表 / 编辑区给高
            gao = [
                SHIJIANZHOU_GAO + 44 if k == "zhou" else 220
                for k in self._ceng_shun[:2]
            ]
            self.bianji_mianban.setSizes(gao)
        except Exception:  # noqa
            pass
        self._huan_jiemian_bili()       # 上次拖过的分栏位置盖回来
        # 田字布局：下方左右两半按记着的比例（这时候宽度才定下来）
        self._huan_tianzi_bili()
        # 上面刚把比例定死，画面列可能还是宽的（或者一开始就开了视频）：
        # 等这一步的尺寸落到控件上，再按画面比例把画面列调一遍
        QtCore.QTimer.singleShot(0, self._he_huamian_gao)

    # --------------------------------------------------------------
    # 「画面铺满整列」/「画面在上栏」——底下那条分栏拖到头就切
    # --------------------------------------------------------------
    def _xia_fenlan(self):
        """下方那一格现在归谁管：铺满整列时它在右栏里头，平时它是窗口最下面那条"""
        return self.you_kuang if self._huamian_puman else self.shang_xia

    def _sai_xiakou(self, w, wei="zuo"):
        """把某一块塞进下方那一格（wei="zuo" 左半，wei="you" 右半）

        田字时下方那一格就是窗口最下面那排（左 = 最后一块、右 = 第二块），
        平时只往左半塞，右半宽度收成 0。
        """
        if self._huamian_puman:
            # 画面铺满整列：窗口最下面那一格收没了，改塞进右栏下方
            if w.parentWidget() is self.you_kuang:
                return
            self.you_kuang.insertWidget(1, w)
            return
        mubiao = self.di_you if wei == "you" else self.di_zuo
        if w.parentWidget() is mubiao:
            return                      # 已经在这一格里了，别重复塞
        bu = self.di_you_bu if wei == "you" else self.di_zuo_bu
        bu.addWidget(w, 1)

    def _di_dong_le(self, _wei=0, _hao=0):
        """拖下排中间那条竖线：把左右比例记下来（只动下排两块）"""
        if not self._tianzi_youxiao():
            return
        try:
            chi = list(self.di_fenlan.sizes())
            if len(chi) == 2 and sum(chi) > 0:
                self._weizhi_peizhi.setValue(
                    JIEMIAN_TIANZI_BILI,
                    "%d,%d" % (max(0, chi[0]), max(0, chi[1])),
                )
        except Exception:      # noqa
            pass

    def _shangxia_dao_di(self, dao_di):
        """底下那条分栏拖到头了：铺满整列 / 回到上栏 来回切

        拖到最底 -> 画面铺满整列（右栏下方多出时间轴，只占右半屏）；
        再拖上来 -> 画面回到上栏，时间轴贯穿整个宽度（拖上来的高度就给它）。
        """
        if bool(dao_di) == bool(self._huamian_puman):
            return                      # 已经是这个摆法了，不动
        da_xiao = self.shang_xia.sizes()
        zong = sum(da_xiao) if len(da_xiao) >= 2 else 0
        self._huamian_puman = bool(dao_di)
        self._weizhi_peizhi.setValue(
            JIEMIAN_PUMAN_JIAN, "1" if self._huamian_puman else "0"
        )
        self._bai_weizhi(chi_cun=False)
        if self._huamian_puman:
            # 下面那一格收没（里面的东西已经搬进右栏了）
            self.shang_xia.setSizes([zong, 0])
            you = self.you_kuang.sizes()
            if len(you) >= 2:
                chushi = (
                    SHIJIANZHOU_GAO + 44
                    if self._ceng_shun[-1] == "zhou"
                    else ZIMU_LIEBIAO_GAO
                )
                self.you_kuang.setSizes([max(120, sum(you) - chushi), chushi])
        else:
            # 又拖上来了：拖多高就给它多高
            hou = max(60, int(da_xiao[1]))
            self.shang_xia.setSizes([max(1, zong - hou), hou])
        self.shezhi_mianban.zhuangtai_shezhi(
            "画面铺满整列（时间轴收进右栏）"
            if self._huamian_puman
            else "画面回到上栏（时间轴贯穿整个宽度）"
        )

    def _qiehuan_puman(self):
        """右键「布局」：画面铺满整列 / 回到上栏 对调

        以前这条是「把底下那条分栏拖到最底」自动切的 —— 拖一下整个界面就重排，
        看着就是被挤爆。现在改成菜单里点，拖分栏只改分栏本身。
        """
        if not self._huamian_puman and getattr(self, "_tianzi", False):
            self._tianzi = False        # 铺满时四块摞一列，田字先关掉
            try:
                self._weizhi_peizhi.setValue(JIEMIAN_TIANZI, "0")
            except Exception:      # noqa
                pass
        self._shangxia_dao_di(not self._huamian_puman)

    # --------------------------------------------------------------
    # 「时间轴」和「字幕列表」对调位置
    # --------------------------------------------------------------
    # --------------------------------------------------------------
    # 三块区域（时间轴 / 字幕编辑区 / 字幕列表）的排列
    # --------------------------------------------------------------
    def _tianzi_youxiao(self):
        """田字这一套这会儿算不算数

        两个条件：开了田字、没在「画面铺满整列」、没在四层布局。
        （画面藏起来也照旧算 —— 那一格收成 0，剩下的三块位置不动，省得
        一藏一显整个界面重排。）
        """
        if not getattr(self, "_tianzi", False):
            return False
        if self._huamian_puman:
            return False
        if getattr(self, "_si_ceng_kai", False):
            return False            # 四层布局里三块都摞右栏，没画面那一排可挂
        return True

    def _du_xialan_gao(self):
        """田字里时间轴那块的高度（记着的；没记过给 190）"""
        try:
            zhi = int(str(self._weizhi_peizhi.value(JIEMIAN_TIANZI_XIA_GAO, "")).strip())
            if zhi > 0:
                return zhi
        except Exception:      # noqa
            pass
        return 190

    def _xialan_an(self):
        """（旧版田字那套握把已经不用了，留着占位，别删类）"""
        self._xialan_qi = None

    def _xialan_tuo(self, wei_yi):
        """（旧版田字那套握把已经不用了：下排的上边界归整条横线管）"""
        return

    def _xialan_song(self):
        self._xialan_qi = None

    def _huan_tianzi_bili(self, _chong=False):
        """田字四条线的位置：按记着的比例放回去（四条线全独立，各管各的）"""
        if not self._tianzi_youxiao():
            return
        ge = self.tianzi_ge
        W, H = ge.width(), ge.height()
        if W <= 20 or H <= 20:
            # 刚搬进来还没量出尺寸：等这一轮布局落定再放
            if not _chong:
                QtCore.QTimer.singleShot(
                    0, lambda: self._huan_tianzi_bili(True)
                )
            return
        zhi = str(self._weizhi_peizhi.value(JIEMIAN_TIANZI_XIAN, "") or "")
        si = [int(x) for x in zhi.split(",")] if zhi else []
        if len(si) == 4 and min(si) > 0:
            ge.shezhi_xian(
                int(W * si[0] / 1000.0),
                int(W * si[1] / 1000.0),
                int(H * si[2] / 1000.0),
                int(H * si[3] / 1000.0),
            )
        else:
            # 没记过：标准四宫格均分
            ge.shezhi_xian(W // 2, W // 2, H // 2, H // 2)

    def _tianzi_ge_dong_le(self, _na):
        """在四宫格里拖完一条线：把四条线的比例记下来"""
        if not self._tianzi_youxiao():
            return
        bi = getattr(self.tianzi_ge, "bi", None)
        if not bi:
            return
        try:
            self._weizhi_peizhi.setValue(
                JIEMIAN_TIANZI_XIAN,
                "%d,%d,%d,%d"
                % tuple(max(0, min(1000, int(round(x * 1000)))) for x in bi),
            )
        except Exception:      # noqa
            pass

    def _ying_tianzi(self):
        """田字那套的显 / 藏

        田字=四块真·四宫格：左右两列，每列自己一条横线。
        拖某列的横线只压那一列两块，另一列一点不动；
        拖中间那条竖线分两列宽窄。下排那条横贯的格子田字里不用。
        画面列里原来那套「时间轴挂画面底下」的握把 / 格子彻底不用，一直收着。
        """
        self.shipin_xia_gang.setVisible(False)
        self.shipin_xia_qu.setVisible(False)
        if self.shipin_xia_qu.height():
            self.shipin_xia_qu.setFixedHeight(0)
        tianzi = self._tianzi_youxiao()
        self.xia_kuang.setVisible(not tianzi)
        if tianzi:
            self.shang_xia.setSizes([1, 0])
        # 非田字：下排不做左右分栏，时间轴横贯整宽，右边必须跟上面那排对齐。
        # 手柄得连宽度一起收掉（宽度 9 的手柄就算右侧那块是 0 宽，也会一直
        # 占在右边，让时间轴短一截），并且禁用，免得被拖出来把时间轴挤窄。
        self.di_fenlan.setHandleWidth(9 if tianzi else 0)
        for i in range(1, self.di_fenlan.count()):
            shou = self.di_fenlan.handle(i)
            if shou is not None:
                shou.setEnabled(bool(tianzi))
        if not tianzi:
            self.di_fenlan.setSizes([1, 0])

    def _qiehuan_tianzi(self):
        """田字布局开关：四块排成两排，两排各一条竖线（上下沿整条横线对齐）"""
        self._tianzi = not self._tianzi
        # 田字关了，田字里那份「只看框选区域」跟着收掉，画面回整幅
        if (
            not self._tianzi
            and not self._si_ceng_kai
            and getattr(self, "_kan_qu_tianzi", False)
        ):
            self._kan_qu_tianzi = False
            self.huamian.shezhi_kan_qu(None)
        try:
            self._weizhi_peizhi.setValue(
                JIEMIAN_TIANZI, "1" if self._tianzi else "0"
            )
        except Exception:      # noqa
            pass
        if self._si_ceng_kai:
            # 四层布局里三块都摞在右栏，田字先记着：等退出四层再照它摆
            self.shezhi_mianban.zhuangtai_shezhi(
                "田字布局：退出四层布局后生效"
                if self._tianzi
                else "田字布局已关：退出四层布局后生效"
            )
            return
        if self._tianzi:
            self._bai_weizhi()
        else:
            # 关田字：田字里那几块的分栏尺寸全是 0（四宫格把它们盖住了），
            # 照搬回去就会「只剩画面、别的都得手动拖出来」。所以按默认重排。
            self._bai_weizhi(chi_cun=False)
            QtCore.QTimer.singleShot(0, self._shezhi_chushi_bili)
        self.shezhi_mianban.zhuangtai_shezhi(
            "田字布局：上排画面 | 字幕列表，下排时间轴 | 字幕编辑区"
            if self._tianzi
            else "回到默认布局"
        )

    def kan_qu_tianzi_kai(self):
        """田字里现在是不是「只看框选区域」"""
        return bool(getattr(self, "_kan_qu_tianzi", False))

    def _qiehuan_kan_qu_tianzi(self):
        """田字里只看框选区域：画面那一格放大框内，四块的位置一个都不动

        跟「四层布局」是两回事：那个要重排整个界面，这个只改画面显示
        （mpv 裁掉框外），田字照旧四块、四条线随便拖。
        """
        if self._si_ceng_kai:
            self.shezhi_mianban.zhuangtai_shezhi(
                "四层布局开着，先把它关掉再用田字的只看框选区域"
            )
            return
        kai = not bool(getattr(self, "_kan_qu_tianzi", False))
        qu = self.huamian.quyu()
        if kai and not qu:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先在画面上拖一个框（框选区域），再点「只看框选区域」"
            )
            return
        self._kan_qu_tianzi = kai
        self.huamian.shezhi_kan_qu(qu if kai else None)
        self.shezhi_mianban.zhuangtai_shezhi(
            "只看框选区域：画面只显示框内那块（字幕 / 遮罩坐标不变）"
            if kai
            else "画面恢复整幅显示"
        )

    def _bai_weizhi(self, chi_cun=True):
        """按 _ceng_shun 把三块摆好：最后一块进「下方那一格」，前两块摞右栏

        三块都是整块搬（各自带的工具栏 / 标题一起走）。Qt 搬控件只换父级，
        对象本身不动，所以信号连接、选中状态、字体缓存这些全都还在。
        chi_cun=True 时先把两处的尺寸记下来、搬完原样放回去 —— 就是换个位置，
        大小一点都不跟着变。
        """
        ce = self.bianji_mianban             # 「字幕编辑」页里那个上下分栏
        kuai = {
            "lie": ce.lie_biao_kuang,        # 字幕列表整块（标题 + 那张表）
            "bian": getattr(ce, "bianji_kuang", None),   # 字幕编辑区
            "zhou": self.shijianzhou_kuang,  # 时间轴整块（含打开/保存/缩放那排）
        }
        if kuai["bian"] is None:
            return
        shun = list(self._ceng_shun)
        tianzi = self._tianzi_youxiao()
        xia = self._xia_fenlan()             # 下方那一格归谁管
        xia_chi = xia.sizes() if chi_cun else None
        ce_chi = ce.sizes() if chi_cun else None
        if tianzi:
            self._bai_tianzi(kuai[shun[0]], kuai[shun[1]], kuai[shun[-1]])
        else:
            self._che_tianzi()
            self._sai_xiakou(kuai[shun[-1]])
            ce.insertWidget(0, kuai[shun[0]])
            ce.insertWidget(1, kuai[shun[1]])
            # 平时下排只有左半有东西：右半收成 0，别再留着田字时的比例
            self.di_fenlan.setSizes([1, 0])
        if chi_cun:
            if xia_chi and len(xia.sizes()) == len(xia_chi):
                xia.setSizes(xia_chi)
            if ce_chi and len(ce.sizes()) == len(ce_chi):
                ce.setSizes(ce_chi)
        # 田字那一套的显 / 藏 + 那两条竖线的位置
        self._ying_tianzi()
        if tianzi:
            self._huan_tianzi_bili()
        # 列表铺在下方时，把「字幕列表 + 条数」那行收掉（照 AEG 顶格显示）
        ce.shezhi_liebiao_dingge((not tianzi) and shun[-1] == "lie")
        # 搬完位置照旧按「藏起来」的状态显 / 藏（搬控件会让它变隐藏）
        self._ying_ceng_cang()

    def _bai_tianzi(self, shang_you, xia_you, xia_zuo):
        """田字：四块进四宫格，四条分界线各管各的

        视频在左时：A=画面 B=上排那块(列表) C=时间轴 D=编辑区
        视频在右时：A=上排那块 B=画面 C=编辑区 D=时间轴（整排跟着翻）

        拖哪条线只动它挨着的两块，另外两块一点不碰。画面列（_yulan）
        换个父级没风险：mpv 是 vo=libmpv 自己取帧再画，不挂窗口 id。
        """
        if not getattr(self, "_tianzi_qian_zuoyou", None):
            chi0 = list(self.zuo_you.sizes())
            if sum(max(0, x) for x in chi0) > 0:
                self._tianzi_qian_zuoyou = chi0
        # 右栏整块拆掉（田字里用不上，四块各拿各的）
        if self.you_kuang.parentWidget() is self.zuo_you:
            self.you_kuang.setParent(None)
        if self._shipin_zai_you:
            a, b, c, d = shang_you, self._yulan, xia_you, xia_zuo
        else:
            a, b, c, d = self._yulan, shang_you, xia_zuo, xia_you
        ge = self.tianzi_ge
        ge.shezhi_kuai(a, b, c, d)
        # 四宫格占满左右分栏（田字里它就是全部）
        for i in range(self.zuo_you.count() - 1, -1, -1):
            w = self.zuo_you.widget(i)
            if w is not None and w is not ge:
                w.setParent(None)
        if self.zuo_you.widget(0) is not ge:
            self.zuo_you.insertWidget(0, ge)
        self.zuo_you.setHandleWidth(0)
        self.zuo_you.setStretchFactor(0, 1)
        ge.show()
        # 下排那条横贯的格子田字里不用了：四块都在四宫格里
        self.xia_kuang.hide()

    def _che_tianzi(self):
        """退出田字：四宫格拆空，画面 / 右栏搬回左右分栏"""
        zy = getattr(self, "zuo_you", None)
        if zy is None:
            return
        ge = self.tianzi_ge
        for w in ge.blk:
            if w is not None:
                w.setParent(None)
        ge.blk = [None, None, None, None]
        for i in range(zy.count() - 1, -1, -1):
            w = zy.widget(i)
            if w is not None and w is not self._yulan and w is not self.you_kuang:
                w.setParent(None)
        if self.you_kuang.parentWidget() is not zy:
            zy.insertWidget(0 if self._shipin_zai_you else 1, self.you_kuang)
        if self._yulan.parentWidget() is not zy:
            zy.insertWidget(1 if self._shipin_zai_you else 0, self._yulan)
        zy.setHandleWidth(9)
        zy.setStretchFactor(0, 0 if self._shipin_zai_you else 1)
        zy.setStretchFactor(1, 1 if self._shipin_zai_you else 0)
        self.you_kuang.show()
        chi = getattr(self, "_tianzi_qian_zuoyou", None)
        if chi and sum(max(0, x) for x in chi) > 0:
            self._tianzi_qian_zuoyou = None
            QtCore.QTimer.singleShot(
                0, lambda k=zy, d=list(chi): k.setSizes(d)
            )
        self.xia_kuang.show()

    # --------------------------------------------------------------
    # 四块区域各自的「藏起来」开关（视频 / 字幕列表 / 字幕编辑区 / 时间轴）
    # --------------------------------------------------------------
    def _ceng_kuang(self, ming):
        """这块区域对应的控件；对应不上（还没建出来 / 没有这一块）就给 None

        「视频区域」藏的是画面这一整列：画布、字幕条、底下那排播放按钮和
        打开/保存字幕的工具栏一起收走 —— 校对轴的时候这一列都是多余的。
        """
        if ming == "shipin":
            return getattr(self, "_yulan", None)
        if ming == "liebiao":
            return getattr(
                getattr(self, "bianji_mianban", None), "lie_biao_kuang", None
            )
        if ming == "bianji":
            return getattr(
                getattr(self, "bianji_mianban", None), "bianji_kuang", None
            )
        if ming == "zhou":
            return getattr(self, "shijianzhou_kuang", None)
        return None

    def _du_ceng_cang(self):
        """从 gongzuotai.ini 读四块区域各藏没藏（没记录的算没藏）"""
        ji = {}
        for ming, _biao, jian in CENG_CANG_JIAN:
            try:
                zhi = str(self._weizhi_peizhi.value(jian, "") or "").strip().lower()
            except Exception:      # noqa
                zhi = ""
            ji[ming] = zhi in ("1", "true", "yes", "on")
        return ji

    def _ying_ceng_cang(self):
        """照记下的状态，把四块区域藏 / 显出来

        视频那块有个例外：mpv 的渲染上下文还没建好时先别藏 —— 控件没显示
        过，makeCurrent 就建不起上下文，mpv 会自己另开一个窗口去画。等片子
        载入、上下文建好之后（_qidong_duqu 末尾）再藏。
        """
        for ming, _biao, _jian in CENG_CANG_JIAN:
            w = self._ceng_kuang(ming)
            if w is None:
                continue
            cang = bool(self._ceng_cang.get(ming, False))
            if cang and ming == "shipin":
                lujing = str(getattr(self, "lujing", "") or "")
                huan = getattr(getattr(self, "huamian", None), "_render", None)
                if lujing and huan is None:
                    w.show()    # 上下文还没建好，先留着，等 _qidong_duqu 收尾再藏
                    continue
            w.setVisible(not cang)
        self._shou_huamian_lan(self._ceng_cang.get("shipin", False))
        if not self._ceng_cang.get("shipin"):
            try:    # 显回来时让它立刻重画一帧（藏着的时候没画，画面可能是旧的）
                self.huamian.update()
            except Exception:      # noqa
                pass

    def _shou_huamian_lan(self, cang):
        """画面那一栏跟着整列收放

        四层布局里画面占着上栏，整列一藏，分栏里那块自然就占 0 了，不用再挤
        高度；这儿只管把藏之前的分栏比例记下来，显回来照着放回去。
        """
        if not getattr(self, "_si_ceng_kai", False):
            return
        try:
            zong = self.zuo_you.height()
            if zong <= 0:
                return
            if cang:
                chi = list(self.zuo_you.sizes())
                if len(chi) == 2 and chi[0] > 0 and chi[1] > 0:
                    self._huamian_lan_chi = chi
            else:
                chi = getattr(self, "_huamian_lan_chi", None)
                self._huamian_lan_chi = None
                if chi and len(chi) == 2 and sum(chi) > 0:
                    he = float(sum(chi))
                    self.zuo_you.setSizes(
                        [
                            max(80, int(zong * chi[0] / he)),
                            max(80, int(zong * chi[1] / he)),
                        ]
                    )
        except Exception:      # noqa
            pass

    def _qiehuan_ceng_cang(self, ming):
        """菜单点一下：这块区域藏 / 显对调，并记进 gongzuotai.ini"""
        if ming not in self._ceng_cang:
            return
        self._ceng_cang[ming] = not self._ceng_cang[ming]
        for m, _biao, jian in CENG_CANG_JIAN:
            if m != ming:
                continue
            try:
                self._weizhi_peizhi.setValue(jian, 1 if self._ceng_cang[ming] else 0)
            except Exception:      # noqa
                pass
            break
        # 菜单这会儿还开着（exec_ 的嵌套事件循环里），别在里头搬布局：
        # 等菜单关掉、回到主事件循环再动
        QtCore.QTimer.singleShot(0, self._ying_ceng_cang)
        if ming == "shipin":
            # 田字时时间轴挂在画面列底下：画面列一藏一显，时间轴得跟着搬家
            if getattr(self, "_tianzi", False):
                QtCore.QTimer.singleShot(0, self._bai_weizhi)
            if not self._ceng_cang[ming]:
                QtCore.QTimer.singleShot(0, self._he_huamian_gao)

    def _ceng_bei_cang(self, w):
        """这个控件是不是被用户藏起来了（四层布局重排时要照它的意思）"""
        for ming, _biao, _jian in CENG_CANG_JIAN:
            if self._ceng_kuang(ming) is w:
                return bool(self._ceng_cang.get(ming, False))
        return False

    def _ceng_tian_caidan(self, caidan):
        """往右键菜单里挂一个「布局」子菜单，区域显隐和上下排列都在里头

        子菜单分两段：
            四块区域的藏 / 显（勾上 = 这块藏起来）
            「时间轴 / 字幕编辑区 / 字幕列表」各自排最上面 / 最下面
        返回 {action: 区域名 或 ("paixu", 块, 上/下)}，点完拿它对账。
        """
        zi = caidan.addMenu("布局")
        ji = {}
        for ming, biao, _jian in CENG_CANG_JIAN:
            a = zi.addAction(biao)
            a.setCheckable(True)
            a.setChecked(bool(self._ceng_cang.get(ming, False)))
            a.setEnabled(self._ceng_kuang(ming) is not None)
            ji[a] = ming
        # 三块的上下位置（视频那块不掺和，它永远在最上面）
        kuang_ming = {"zhou": "zhou", "bian": "bianji", "lie": "liebiao"}
        zi.addSeparator()
        for wei, biao in (("shang", "排最上面"), ("xia", "排最下面")):
            zai = self._ceng_shun[0 if wei == "shang" else -1]
            for ming, kuai_biao in (
                ("zhou", "时间轴"),
                ("bian", "字幕编辑区"),
                ("lie", "字幕列表"),
            ):
                a = zi.addAction(f"{kuai_biao}{biao}")
                a.setCheckable(True)
                a.setChecked(zai == ming)
                a.setEnabled(self._ceng_kuang(kuang_ming[ming]) is not None)
                ji[a] = ("paixu", ming, wei)
        # 两两互换：点一下这两块就对调，第三块不动
        zi.addSeparator()
        for a_kuai, b_kuai in (("zhou", "lie"), ("zhou", "bian"), ("lie", "bian")):
            a = zi.addAction(
                f"{self.KUAI_BIAOTI[a_kuai]}和{self.KUAI_BIAOTI[b_kuai]}互换"
            )
            a.setEnabled(
                self._ceng_kuang(kuang_ming[a_kuai]) is not None
                and self._ceng_kuang(kuang_ming[b_kuai]) is not None
            )
            ji[a] = ("huan", a_kuai, b_kuai)
        # 视频那一列在左还是在右（跟右栏对调）
        zi.addSeparator()
        a_shipin = zi.addAction("视频和右侧面板互换（靠左 / 靠右）")
        a_shipin.setCheckable(True)
        a_shipin.setChecked(bool(self._shipin_zai_you))
        a_shipin.setEnabled(
            self._yulan is not None
            and self.you_kuang is not None
            and self._duli_chuang is None
        )
        ji[a_shipin] = "shipin_huan"
        # 画面铺满整列（时间轴收进右栏）—— 以前靠拖分栏到底，容易误触
        zi.addSeparator()
        a_puman = zi.addAction("画面铺满整列（时间轴收进右栏）")
        a_puman.setCheckable(True)
        a_puman.setChecked(bool(self._huamian_puman))
        a_puman.setEnabled(self._duli_chuang is None)
        ji[a_puman] = "puman"
        # 田字布局：四块排成两排，两排各一条竖线
        zi.addSeparator()
        a_tianzi = zi.addAction("田字布局（两排，各一条竖线）")
        a_tianzi.setCheckable(True)
        a_tianzi.setChecked(bool(getattr(self, "_tianzi", False)))
        a_tianzi.setEnabled(not self._huamian_puman)
        ji[a_tianzi] = "tianzi"
        return ji

    def _ceng_chuli_caidan(self, dian_le, ji):
        """菜单关掉之后：点中的是那几项之一就照着办"""
        for a, zhi in ji.items():
            if dian_le is not a:
                continue
            if zhi == "shipin_huan":
                self._qiehuan_shipin_zuoyou()
            elif zhi == "puman":
                self._qiehuan_puman()
            elif zhi == "tianzi":
                self._qiehuan_tianzi()
            elif isinstance(zhi, tuple):
                if zhi[0] == "huan":
                    self._jiaohuan_kuai(zhi[1], zhi[2])
                else:
                    _biao, ming, wei = zhi
                    self._shezhi_paixu(ming, wei)
            else:
                self._qiehuan_ceng_cang(zhi)
            return

    def _tan_kongbai_caidan(self, dian):
        """窗口空白处右键：只放「布局」子菜单

        四块全藏起来之后，画面那块没得点了 —— 靠这儿收回来。
        """
        cai = QtWidgets.QMenu(self)
        ji = self._ceng_tian_caidan(cai)
        dian_le = cai.exec_(self.mapToGlobal(dian))
        self._ceng_chuli_caidan(dian_le, ji)

    # --------------------------------------------------------------
    # 四层布局：视频（只看框选区域）/ 字幕列表 / 字幕编辑区 / 时间轴
    # --------------------------------------------------------------
    def si_ceng_kai_zhe(self):
        """现在是不是四层布局"""
        return self._si_ceng_kai

    def qiehuan_si_ceng(self):
        """右键菜单那一项：开 / 关四层布局"""
        if getattr(self, "_si_ceng_mang", False):
            return              # 正在切，别重入（画面搬一半再搬会踩空）
        self._si_ceng_mang = True
        try:
            if self._si_ceng_kai:
                self._guan_si_ceng()
            else:
                self._kai_si_ceng()
        finally:
            self._si_ceng_mang = False

    def _kai_si_ceng(self):
        """开四层布局：画面（只看框选区域）/ 字幕列表 / 字幕编辑区 / 时间轴

        **画面控件一步都不搬**。只改三处结构：
          1. 左右大分栏 zuo_you 由横变竖 —— 画面挪到最上面、占满整个宽度；
          2. 右栏（you_kuang）里的选项卡收起来，换成「字幕列表 + 字幕编辑区」；
          3. 时间轴挪到窗口最下面那一格。
        画面控件的父级始终是 zuo_you，GL 上下文不变，mpv 不用重开内核 ——
        所以既不会黑屏，也不会有搬控件搬崩的风险。
        """
        if self._si_ceng_kai:
            return
        qu = self.huamian.quyu()
        if not qu:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先在画面上拖一个框（框选区域），再开四层布局"
            )
            return
        if self._duli_chuang is not None:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先把「拆分视频」那个独立窗口关掉，再开四层布局"
            )
            return
        ce = self.bianji_mianban
        bian = getattr(ce, "bianji_kuang", None)
        if bian is None:
            return
        if self._huamian_puman:
            # 画面铺满整列时下面那一格是收着的，先回到普通摆法
            self._shangxia_dao_di(False)
        self._si_ceng_chi = (
            list(self.zuo_you.sizes()),
            list(self.shang_xia.sizes()),
            list(ce.sizes()),
            list(self.you_kuang.sizes()),
        )
        self._si_ceng_kai = True
        # 田字开着时右栏会被摘到一边，四层要用它：先把四块归回原位
        self._bai_weizhi(chi_cun=False)
        # ① 左右分栏 -> 上下分栏：画面在上，其余在下
        self.zuo_you.setOrientation(Qt.Vertical)
        # ② 选项卡收起来
        self.you_tabs.hide()
        # ③ 四块按「谁在下面」摆好（第 2 层 / 第 4 层会在列表和时间轴之间换）
        self._bai_si_ceng(chong_zhi=True)
        # 第 1 层只显示框选区域（mpv 真裁掉框外，剩下的放大铺满）
        self.huamian.shezhi_kan_qu(qu)
        zong = max(400, self.height() - 40)
        self.zuo_you.setSizes([
            max(160, int(zong * 0.42)),     # 上：画面（框选区域）
            max(200, int(zong * 0.58)),     # 下：第 2 / 3 层
        ])
        # 上次在这个布局里拖过的高度：等这一轮布局落定再放回去
        QtCore.QTimer.singleShot(0, self._huan_si_ceng_bili)
        self.shezhi_mianban.zhuangtai_shezhi(
            "四层布局：上=框选区域，往下依次是 "
            + " / ".join(self.KUAI_BIAOTI[k] for k in self._ceng_shun)
        )
        # 摆完再照「藏起来」的状态收一遍（刚挂上去的那几块默认都是显的）
        QtCore.QTimer.singleShot(0, self._ying_ceng_cang)

    def _bai_si_ceng(self, chong_zhi=False):
        """四层布局里那三块（第 2 / 3 / 4 层）按「谁在下面」摆好

        三块都塞在同一个竖分栏（you_kuang）里，窗口最下面那一格（xia_kuang）
        直接收起来 —— 这样每两层之间那条分割线都是它们自己的，拖哪条就只改
        那两层，不会连带把上面的画面一起挤掉。
        第 2 层 / 第 4 层按右键菜单里「谁放在下方」来换：
            按 _ceng_shun 从上到下摞（右键菜单里能把任意一块挪到最上面 / 最下面）
        """
        ce = self.bianji_mianban
        kuai = {
            "lie": ce.lie_biao_kuang,
            "bian": getattr(ce, "bianji_kuang", None),
            "zhou": self.shijianzhou_kuang,
        }
        # QSplitter 没有 removeWidget：先都摘下来（换父级就摘掉了），再按顺序挂
        for w in kuai.values():
            if w is not None:
                w.setParent(None)
        ceng = [kuai[k] for k in self._ceng_shun if kuai.get(k) is not None]
        for w in ceng:
            if w is not None:
                self.you_kuang.addWidget(w)
        for i in (1, 2, 3):
            self.you_kuang.setStretchFactor(i, 1)
        # 列表铺在最下面时把它那行标题收掉（照 AEG 顶格显示）
        ce.shezhi_liebiao_dingge(self._ceng_shun[-1] == "lie")
        for w in ceng:
            if w is not None:
                # setParent(None) 会让它变隐藏，挂回来得显出来；
                # 被用户「隐藏」掉的那块除外，别又给它显出来
                w.setVisible(not self._ceng_bei_cang(w))
        # 第三第四层之间那条分割线归竖分栏自己管，最下面那一格整个收起来
        self.xia_kuang.hide()
        if chong_zhi:
            zong = max(400, self.height() - 40)
            xia = max(300, int(zong * 0.58))
            self.you_kuang.setSizes([
                0,                               # 收起来的选项卡
                max(110, int(xia * 0.34)),       # 第 2 层
                max(110, int(xia * 0.42)),       # 第 3 层
                max(80, int(xia * 0.24)),        # 第 4 层
            ])
            self.shang_xia.setSizes([zong, 0])

    def _guan_si_ceng(self):
        """关四层布局：结构改回左右，四块各回原位，尺寸照开之前的放回去"""
        if not self._si_ceng_kai:
            return
        self._cun_si_ceng_bili()        # 先把这次拖成的高度记下来，下次进来接着用
        self._si_ceng_kai = False
        # 画面：田字那份「只看框选区域」还开着就接着裁，否则恢复整幅
        if getattr(self, "_kan_qu_tianzi", False):
            self.huamian.shezhi_kan_qu(self.huamian.quyu())
        else:
            self.huamian.shezhi_kan_qu(None)
        ce = self.bianji_mianban
        bian = getattr(ce, "bianji_kuang", None)
        lie = ce.lie_biao_kuang
        # 列表 / 编辑区搬回「字幕编辑」页（时间轴由 _bai_weizhi 归位）
        if bian is not None:
            ce.insertWidget(0, bian)
        ce.insertWidget(0, lie)
        self.you_kuang.setStretchFactor(0, 1)
        self.you_kuang.setStretchFactor(1, 0)
        self.you_tabs.show()
        self.zuo_you.setOrientation(Qt.Horizontal)
        self.xia_kuang.show()       # 四层时收起来的那一格放出来（时间轴/列表要回这儿）
        self._bai_weizhi(chi_cun=False)
        chi = self._si_ceng_chi or ()
        self._si_ceng_chi = None
        try:
            if len(chi) >= 4:
                for kuang, da in (
                    (self.zuo_you, chi[0]),
                    (self.shang_xia, chi[1]),
                    (ce, chi[2]),
                    (self.you_kuang, chi[3]),
                ):
                    if da and len(da) == len(kuang.sizes()):
                        kuang.setSizes(da)
        except Exception:  # noqa
            pass
        QtCore.QTimer.singleShot(0, self.huamian.update)
        self.shezhi_mianban.zhuangtai_shezhi("回到左右布局（画面整幅显示）")
        QtCore.QTimer.singleShot(0, self._ying_ceng_cang)

    def _cun_si_ceng_bili(self):
        """记住四层布局里两处分栏拖成的高度（退出四层 / 关窗口时存）"""
        try:
            self._weizhi_peizhi.setValue(
                JIEMIAN_SI_CENG_JIAN,
                self._bili_wenben(self.zuo_you.sizes())
                + ";"
                + self._bili_wenben(self.you_kuang.sizes()),
            )
        except Exception:  # noqa
            pass

    def _huan_si_ceng_bili(self):
        """把上次记下的四层高度放回去；没存过 / 对不上就按默认"""
        if not self._si_ceng_kai:
            return
        duan = str(
            self._weizhi_peizhi.value(JIEMIAN_SI_CENG_JIAN, "") or ""
        ).split(";")
        if len(duan) != 2:
            return
        for kuang, zhi in ((self.zuo_you, duan[0]), (self.you_kuang, duan[1])):
            da = self._wenben_bili(zhi)
            if not da or len(da) != len(kuang.sizes()):
                continue
            if kuang is self.you_kuang:
                # 收起来的选项卡那一层是 0，后面三层都得有肉：有一层记成 0
                # （之前拖到底 / 记错了）就整组不还原，按默认来，否则一进来
                # 就是「字幕编辑区不见了」
                if len(da) >= 4 and min(da[1:]) <= 8:
                    continue
            elif min(da) <= 0:
                continue
            kuang.setSizes(da)
        # 兜底：恢复完三层里有谁几乎没高度（别的路数把它挤成 0 的），按默认重排
        try:
            gao = list(self.you_kuang.sizes())
            if len(gao) >= 4 and min(gao[1:]) < 8:
                zong = max(400, self.height() - 40)
                xia = max(300, int(zong * 0.58))
                self.zuo_you.setSizes(
                    [max(160, int(zong * 0.42)), max(200, int(zong * 0.58))]
                )
                self.you_kuang.setSizes([
                    0,
                    max(110, int(xia * 0.34)),
                    max(110, int(xia * 0.42)),
                    max(80, int(xia * 0.24)),
                ])
        except Exception:  # noqa
            pass

    KUAI_BIAOTI = {"zhou": "时间轴", "bian": "字幕编辑区", "lie": "字幕列表"}

    def _du_ceng_shun(self):
        """读三块区域从上到下的排列

        新配置里就是一段 "lie,bian,zhou"；没有就按老配置那两项推算：
        「谁放在下方」+「编辑区和时间轴换没换」。
        """
        mo = ["lie", "bian", "zhou"]        # 打轴的摆法：列表 / 编辑区 / 时间轴
        try:
            zhi = str(self._weizhi_peizhi.value(JIEMIAN_CENG_SHUN, "") or "")
            shun = [x.strip() for x in zhi.split(",") if x.strip()]
            if len(shun) == 3 and set(shun) == set(self.KUAI_BIAOTI):
                return shun
        except Exception:      # noqa
            pass
        try:
            xia = "lie" if str(
                self._weizhi_peizhi.value(WEIZHI_PEIZHI_JIAN, "shijianzhou")
            ) == "liebiao" else "zhou"
            huan = str(
                self._weizhi_peizhi.value(JIEMIAN_BIANJI_HUAN, "0")
            ) in ("1", "true", "True")
        except Exception:      # noqa
            return mo
        if huan:
            return ["lie", "zhou", "bian"] if xia == "lie" else ["zhou", "lie", "bian"]
        return ["zhou", "bian", "lie"] if xia == "lie" else mo

    def _cun_ceng_shun(self):
        """把三块的排列记进 gongzuotai.ini"""
        try:
            self._weizhi_peizhi.setValue(
                JIEMIAN_CENG_SHUN, ",".join(self._ceng_shun)
            )
        except Exception:      # noqa
            pass

    def _shezhi_paixu(self, ming, wei):
        """把某一块挪到最上面 / 最下面（另外两块的先后保持原样）

        重新摆的时候不重算高度：先把两处分栏现在的尺寸记下来，摆完原样放回
        去 —— 就是换个位置，大小不跟着跳。
        """
        if ming not in self.KUAI_BIAOTI:
            return
        shun = [x for x in self._ceng_shun if x != ming]
        if wei == "shang":
            shun.insert(0, ming)
        else:
            shun.append(ming)
        if shun == self._ceng_shun:
            return
        self._ceng_shun = shun
        self._liebiao_zai_xia = shun[-1] == "lie"
        self._bianji_huan_zhou = shun[-1] == "bian"
        self._cun_ceng_shun()
        self._chong_bai()
        self.shezhi_mianban.zhuangtai_shezhi(
            "从上到下：" + " / ".join(self.KUAI_BIAOTI[k] for k in shun)
        )

    def _jiaohuan_kuai(self, a, b):
        """把两块区域的对调一下，第三块留在原来的位置上

        跟「排最上面 / 最下面」是一个路子，只是换法不同：它俩在队列里
        直接换个位，第三块的先后不跟着动。
        """
        if a not in self.KUAI_BIAOTI or b not in self.KUAI_BIAOTI or a == b:
            return
        shun = list(self._ceng_shun)
        i, j = shun.index(a), shun.index(b)
        shun[i], shun[j] = shun[j], shun[i]
        if shun == self._ceng_shun:
            return
        self._ceng_shun = shun
        self._liebiao_zai_xia = shun[-1] == "lie"
        self._bianji_huan_zhou = shun[-1] == "bian"
        self._cun_ceng_shun()
        self._chong_bai()
        self.shezhi_mianban.zhuangtai_shezhi(
            "从上到下：" + " / ".join(self.KUAI_BIAOTI[k] for k in shun)
        )

    def _qiehuan_shipin_zuoyou(self):
        """视频整列和右栏左右对调，并把这次的选择记下来

        视频控件和右栏本来就是同一条左右分栏里的两块，换的只是先后顺序 ——
        它的父级一直是这条分栏，没经过顶层窗口，OpenGL 上下文不变，
        mpv 照旧画在那块画布上，不需要重开内核，也就不会黑屏。
        """
        self._shipin_zai_you = not self._shipin_zai_you
        try:
            self._weizhi_peizhi.setValue(
                JIEMIAN_SHIPIN_YOU, "1" if self._shipin_zai_you else "0"
            )
        except Exception:      # noqa
            pass
        if self._duli_chuang is not None:
            # 画面在独立窗口里：位置记下就行，搬回来时照着摆
            self.shezhi_mianban.zhuangtai_shezhi(
                "视频靠右（画面搬回主窗口后生效）"
                if self._shipin_zai_you
                else "视频靠左（画面搬回主窗口后生效）"
            )
            return
        if self._tianzi_youxiao():
            # 田字里左右那条分栏装的是「画面 | 上排那一块」，整块重摆
            self._bai_weizhi()
        else:
            self._bai_zuoyou()
        self.shezhi_mianban.zhuangtai_shezhi(
            "视频挪到右边" if self._shipin_zai_you else "视频挪回左边"
        )

    def _bai_zuoyou(self, chi_cun=True):
        """把「视频整列」和「右栏」按记着的左右次序摆进左右分栏

        chi_cun=True 时先把现在的宽度记下来，摆完按「跟着块走」放回去
        （视频原来多宽，挪到哪边还是多宽）。
        """
        kuang = getattr(self, "zuo_you", None)
        if kuang is None or getattr(self, "_yulan", None) is None:
            return
        chi = list(kuang.sizes()) if chi_cun else None
        if self._shipin_zai_you:
            a, b = self.you_kuang, self._yulan
        else:
            a, b = self._yulan, self.you_kuang
        dang = [kuang.widget(i) for i in range(kuang.count())]
        if dang == [a, b]:
            return
        # 搬的当口先别让它画：跟「画面搬去独立窗口」一个道理，别在半路上
        # 去建渲染上下文（搬完再显，上下文还是原来那个）
        self._yulan.hide()
        for w in (a, b):
            w.setParent(None)
        kuang.addWidget(a)
        kuang.addWidget(b)
        kuang.setStretchFactor(0, 0 if self._shipin_zai_you else 1)
        kuang.setStretchFactor(1, 1 if self._shipin_zai_you else 0)
        if chi and len(chi) == 2 and sum(chi) > 0:
            # 宽度跟着块走：视频原来占多少，挪过去还占多少
            kuang.setSizes(chi[::-1] if self._shipin_zai_you else chi)
        self._yulan.show()
        self.huamian.update()      # 换位置不重画的话，停着的时候可能一片黑
        QtCore.QTimer.singleShot(0, self._ying_ceng_cang)

    def _chong_bai(self):
        """按当前排列把界面重摆一遍，分栏尺寸照旧原样盖回去

        重摆不重算高度：换的只是位置，大小一点不跟着跳。
        """
        if self._si_ceng_kai:
            chi = (list(self.zuo_you.sizes()), list(self.you_kuang.sizes()))
            self._bai_si_ceng()

            def _fang_chi():
                for kuang, da in ((self.zuo_you, chi[0]),
                                  (self.you_kuang, chi[1])):
                    if da and len(da) == len(kuang.sizes()):
                        kuang.setSizes(da)

            QtCore.QTimer.singleShot(0, _fang_chi)
        else:
            self._bai_weizhi()

    # --------------------------------------------------------------
    # 界面记忆：窗口位置 / 标签页 / 各处分栏 / 时间轴缩放
    # --------------------------------------------------------------
    @staticmethod
    def _bili_wenben(daxiao):
        """分栏尺寸 -> 存进配置的一小段文本（不记的写「-」）"""
        if not daxiao:
            return "-"
        return ",".join(str(int(x)) for x in daxiao)

    @staticmethod
    def _wenben_bili(wenben):
        """配置里那段文本 -> 分栏尺寸（读不出来返回 None，那处就按默认）"""
        wenben = str(wenben or "").strip()
        if not wenben or wenben == "-":
            return None
        try:
            da = [int(x) for x in wenben.split(",")]
        except ValueError:
            return None
        return da if len(da) >= 2 else None

    def _huan_jiemian_bili(self):
        """按上次关窗时记下的分栏位置还原（没存过 / 摆法换过了就什么都不做）

        「画面列 ↔ 右边那一套」「右列上（选项卡） ↔ 右列下（时间轴/列表）」在窗口
        上，直接摆就行；标签页里面那两处分栏（列表 ↔ 编辑框、推理设置 ↔ 字幕列表）
        得等那一页露出来才量得出高度，藏着的时候摆不准，所以先记着，等那页第一次
        显出来再摆。
        """
        duan = str(
            self._weizhi_peizhi.value(JIEMIAN_BILI_JIAN, "") or ""
        ).split(";")
        if len(duan) != 5:
            return
        bai = "-".join(self._ceng_shun)     # 三块的排列，跟上次不一样就按默认
        if duan[0] != bai:
            return              # 摆法跟上次不一样，那套尺寸对不上，按默认来
        tianzi = self._tianzi_youxiao()
        for kuang, zhi in (
            (None if tianzi else self.zuo_you, duan[1]),   # 田字时这条线另有比例
            (None if tianzi else self._xia_fenlan(), duan[2]),
        ):
            if kuang is None:
                continue
            da = self._wenben_bili(zhi)
            if da and min(da) > 0 and len(kuang.sizes()) == len(da):
                kuang.setSizes(da)
        dang_qian = self.you_tabs.currentIndex()
        for ye, kuang, zhi in (
            (0, self.tiqu_ce, duan[4]),
            (1, self.bianji_mianban, duan[3]),
        ):
            da = self._wenben_bili(zhi)
            if not da or min(da) <= 0:
                continue
            if ye == dang_qian:
                # 等这一轮布局落定再摆，不然页面尺寸还是 0，摆不准
                QtCore.QTimer.singleShot(0, lambda k=kuang, d=da: k.setSizes(d))
            else:
                self._ye_bili[ye] = (kuang, da)

    def _tab_huan_le(self, ye):
        """切到某个标签页：把上次记下的、这页里面的分栏位置放回去"""
        zai = self._ye_bili.pop(int(ye), None)
        if zai:
            QtCore.QTimer.singleShot(0, lambda: zai[0].setSizes(zai[1]))

    def _zuoyou_dong_le(self, _wei=0, _hao=0):
        """你亲手拖过左右大分栏：记一笔，以后不再自动贴合画面比例"""
        if getattr(self, "_si_ceng_kai", False):
            return              # 四层布局时它变成上下分栏了，别把这笔记成"左右拖过"
        if self._tianzi_youxiao():
            # 田字里这条竖线分的是「画面 | 上排那一块」，跟平时的左右不同，
            # 单独记（别把平时的左右比例冲掉，也别记成"左右拖过"）
            try:
                chi = list(self.zuo_you.sizes())
                if len(chi) == 2:
                    self._weizhi_peizhi.setValue(
                        JIEMIAN_TIANZI_SHANG, "%d,%d" % (chi[0], chi[1])
                    )
            except Exception:      # noqa
                pass
            return
        self._zuoyou_duoguo = True

    def _cun_jiemian_buju(self):
        """关窗时把窗口位置、标签页、各处分栏位置、时间轴缩放记下来，下次原样还原"""
        try:
            pei = self._weizhi_peizhi
            pei.setValue(JIEMIAN_ZHENGGE_JIAN, self.saveGeometry())
            pei.setValue(JIEMIAN_TAB_JIAN, int(self.you_tabs.currentIndex()))
            pei.setValue(JIEMIAN_ZUOYOU_DUO, "1" if self._zuoyou_duoguo else "0")
            pei.setValue(
                JIEMIAN_PUMAN_JIAN, "1" if self._huamian_puman else "0"
            )
            pei.setValue(
                JIEMIAN_SHIPIN_YOU, "1" if self._shipin_zai_you else "0"
            )
            # 记数值框上的倍数：没打开过视频时时间轴内部倍数还是 1，
            # 直接记它会把默认的 ×15 弄丢
            pei.setValue(
                JIEMIAN_SUOFANG_JIAN,
                float(self.shijianzhou_suofang.value()),
            )
            bai = "-".join(self._ceng_shun)
            # 田字里那几块都塞进四宫格了，分栏尺寸全是 0：记下来会把下次
            # 开机后的布局记成「只剩画面」，所以这几项一律不记（写 "-"）
            tianzi = self._tianzi_youxiao()
            pei.setValue(
                JIEMIAN_BILI_JIAN,
                ";".join((
                    bai,
                    # 左右大分栏只在你亲手拖过时才记：没拖过的话那个宽度是按
                    # 画面比例算出来的，下次开视频它自己会重算
                    self._bili_wenben(self.zuo_you.sizes())
                    if self._zuoyou_duoguo and not tianzi
                    else "-",
                    "-"
                    if tianzi
                    else self._bili_wenben(self._xia_fenlan().sizes()),
                    "-"
                    if tianzi
                    else self._bili_wenben(self.bianji_mianban.sizes()),
                    self._bili_wenben(self.tiqu_ce.sizes()),
                )),
            )
            pei.sync()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：记界面摆放失败 {cuowu}")

    def _jian_hang_caidan(self):
        """字幕列表右键里那批「整行编辑」（照 AEG 的网格右键菜单）

        action 只建一份长住：右键菜单挂一遍，字幕列表控件上也挂一遍 —— 挂
        控件是为了让快捷键只在焦点落在列表上时才生效（挂窗口会跟编辑框自己
        的 Ctrl+C / Ctrl+V 抢键），所以在列表里直接按也一样管用。
        """
        biao = self.bianji_mianban.biao
        ding = [
            ("插入(之前)", "Alt+J", lambda _=False: self._hang_charu(zai_qian=True)),
            ("插入(之后)", "", lambda _=False: self._hang_charu(zai_qian=False)),
            ("以视频时间插入(之前)", "",
             lambda _=False: self._hang_charu_shipin(zai_qian=True)),
            ("以视频时间插入(之后)", "Ctrl+K",
             lambda _=False: self._hang_charu_shipin(zai_qian=False)),
            None,
            ("重复行", "Ctrl+L", lambda _=False: self._hang_fuzhi()),
            ("以当前帧前分割行", "",
             lambda _=False: self._hang_qiege(xiang_hou=False)),
            ("以当前帧后分割行", "Ctrl+D",
             lambda _=False: self._hang_qiege(xiang_hou=True)),
            None,
            ("互换行", "", lambda _=False: self._hang_huhuan()),
            ("合并(连接)", "", lambda _=False: self._shoudao_zimu_hebing()),
            ("合并(保留首行)", "",
             lambda _=False: self._shoudao_zimu_hebing(liu_shou_hang=True)),
            None,
            ("使时间连续(更改开始时间)", "",
             lambda _=False: self._hang_shijian_lianxu(gai_qi=True)),
            ("使时间连续(更改结束时间)", "",
             lambda _=False: self._hang_shijian_lianxu(gai_qi=False)),
            ("重组行", "", lambda _=False: self._hang_chongzu()),
            None,
            ("剪切行", "Ctrl+X", lambda _=False: self._hang_jianqie(shan=True)),
            ("复制行", "Ctrl+C", lambda _=False: self._hang_jianqie(shan=False)),
            ("粘贴行", "Ctrl+V", lambda _=False: self._hang_zhantie()),
            None,
            ("删除行", "Ctrl+Delete", lambda _=False: self._shoudao_zimu_shanchu()),
            ("删除空行", "", lambda _=False: self._shan_kong_zi_mu()),
        ]
        self._hang_actions = []
        for xiang in ding:
            if xiang is None:
                self._hang_actions.append(None)     # None = 菜单里那条分隔线
                continue
            wenzi, jian, dong = xiang
            a = QtWidgets.QAction(wenzi, self)
            if jian:
                a.setShortcut(jian)
                a.setShortcutContext(Qt.WidgetShortcut)
            a.triggered.connect(dong)
            biao.addAction(a)
            self._hang_actions.append(a)

    def _gua_youjian_caidan(self):
        """给这两块挂右键菜单

        字幕列表：批量加「」+ 位置切换
        时间轴：块操作 + 切片两项 + 位置切换（菜单由 ShijianZhou.tan_caidan
        统一出；位置那两项和它们的处理回调进来）。里层那块（列表的表、
        时间轴的画布）也要挂：点在它们身上时，事件不会冒到外框来，只挂
        外框的话点在表上没反应。

        注意：时间轴画布**不能**设 CustomContextMenu —— 设了 Qt 就只发
        customContextMenuRequested，画布自己的 contextMenuEvent 永远不跑。
        所以画布走自己的 contextMenuEvent，外框（工具条 / 滚动条 / 边框）
        右键则转发到画布那个统一菜单。
        """
        for w in (self.bianji_mianban.lie_biao_kuang,
                  self.bianji_mianban.biao):
            w.setContextMenuPolicy(Qt.CustomContextMenu)
            w.customContextMenuRequested.connect(
                lambda pos, x=w: self._tan_liebiao_caidan(x, pos)
            )
        # 时间轴右键里也能把四块区域藏 / 显、把三块上下换（画面收起来之后靠它点回来）
        self.shijianzhou.tian_ceng = self._ceng_tian_caidan
        self.shijianzhou.dian_ceng = self._ceng_chuli_caidan
        # 右键菜单里算「播放头之前 / 之后」时问这里要播放头（毫秒）
        self.shijianzhou.bofangtou_qu = lambda: int(self._bofang_ms)
        self.shijianzhou_kuang.setContextMenuPolicy(Qt.CustomContextMenu)
        self.shijianzhou_kuang.customContextMenuRequested.connect(
            lambda pos: self.shijianzhou.tan_caidan(
                self.shijianzhou_kuang.mapToGlobal(pos), None
            )
        )
        self._jian_hang_caidan()

    def _dian_hang(self, zong):
        """右键点中的是字幕列表第几行；点在表头 / 边上 / 底下空白上给 -1

        表格那块画布（viewport）顶上被表头占掉一截，直接拿事件坐标去找行会
        偏一行（点着某行下手，实际落到上一行去）；用鼠标的屏幕位置换算到画
        布上，再问它那一格是第几行。键盘调出来的右键菜单鼠标不在表上，这儿
        给 -1，回去用列表里选中的行。
        """
        biao = self.bianji_mianban.biao
        try:
            dian = biao.viewport().mapFromGlobal(QtGui.QCursor.pos())
        except (TypeError, RuntimeError):
            return -1
        if not biao.viewport().rect().contains(dian):
            return -1
        hang = biao.indexAt(dian).row()
        return hang if 0 <= hang < zong else -1

    def _tan_liebiao_caidan(self, kuang, pos):
        """字幕列表右键：批量加「」+ 位置切换

        在行上点的时候：这一行要是已经在选中里，就对整批选中的下手（Ctrl+A
        全选后右键 = 一次全处理）；要是点在没选中过的行上，就只对点到的这一
        行下手，界面上已经选好的那几行不动。

        「说话人+样式」不放这儿：F1~F12 直接套，配置在样式编辑器里，
        右键再挂一份是多余的。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        # 点在行上：不管你有没有先选中，这一行就是这轮要处理的对象
        hang = self._dian_hang(len(zimu))
        if hang >= 0 and hang not in mu:
            mu = [hang]
        mu = [i for i in mu if 0 <= i < len(zimu)]
        # 这轮右键要处理哪几行：菜单里的动作触发时来这儿取（快捷键触发时
        # 这儿是 None，回去拿列表里真正选中的那几行）
        self._youjian_mu = list(mu)

        caidan = QtWidgets.QMenu(self)
        if mu:
            kuo = caidan.addAction("【-批量添加方括号】")
            kuo.triggered.connect(
                lambda _=False, h=list(mu): self._zhixing_kuohao(h)
            )
            # ⑨ 取色：选中的行（一或多）重新提取文字颜色
            yan = caidan.addAction(
                "提取字幕颜色" if len(mu) <= 1
                else f"提取这 {len(mu)} 行字幕的颜色"
            )
            yan.triggered.connect(
                lambda _=False, h=list(mu): self._kaishi_yanse_tiqu(True, h, True)
            )
        else:
            wu = caidan.addAction("先选中要处理的字幕")
            wu.setEnabled(False)
        caidan.addSeparator()
        # AEG 那套整行编辑（插入 / 重复 / 分割 / 合并 / 时间 / 剪贴板 …）
        for a in self._hang_actions:
            if a is None:
                caidan.addSeparator()
            else:
                caidan.addAction(a)
        caidan.addSeparator()
        # 列表显示哪几列（开始/结束时间、字秒、样式、说话人、文本 可勾掉）
        caidan.addAction("隐藏项目", self.bianji_mianban._kai_yincang_kuang)
        caidan.addSeparator()
        # 四块区域藏 / 显 + 三块区域上下换，都放这儿一份：
        # 画面收起来之后还得有个地方能点回来
        ji_ceng = self._ceng_tian_caidan(caidan)
        dian = caidan.exec_(QtGui.QCursor.pos())
        self._youjian_mu = None          # 菜单关了，之后只认列表里选中的
        self._ceng_chuli_caidan(dian, ji_ceng)

    def _zimu_zuobiao_mu(self):
        """画面右键「复制字幕坐标」该拿哪几条的坐标

        先认列表里选中 / 正在编辑的那一条；没选中、或者那一条是个空壳（一行
        里一个字都没有）就给空表 —— 菜单里这一项跟着变灰。不去猜播放头停在
        哪条，猜错了复制出来是别的字幕的坐标，比不给还坑。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if not mu:
            try:
                xu = int(self.bianji_mianban.dangqian_xu())
            except (TypeError, ValueError):
                xu = -1
            if xu >= 0:
                mu = [xu]
        chu = []
        for i in mu:
            if not (0 <= i < len(zimu)):
                continue
            if not _zhemo_chun_wen(zimu[i][2]):
                continue        # 这条里一个字都没有，没东西可对
            chu.append(i)
        return chu

    def _fuzhi_zimu_zuobiao(self, mu):
        """复制字幕坐标：把选中那几条的 \\pos 数复制走

        这条自己写着 \\pos / \\move 的，照它写的来；一个字没写的，按它自己的
        对齐方式 + 边距算一个 —— 跟 AEG 排版那套算法一样，所以粘到 AEG 里位置
        对得上。多条就一行一条。算不出（还没视频、没尺寸）就什么都不复制。

        画遮罩时给变色层标的也是这个坐标：两条标在同一个点，AEG 打开才叠在
        一起（只标一条 / 一条标样式一条标 \\pos，就是"两行字幕不重叠"）。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        yuan = []
        for xu in mu:
            xu = int(xu)
            if not (0 <= xu < len(zimu)):
                continue
            jd = self._zimu_maodian(xu, zimu)
            if jd is None:
                continue
            yuan.append(
                "{\\pos(%d,%d)}" % (int(round(jd[0])), int(round(jd[1])))
            )
        if not yuan:
            self.shezhi_mianban.zhuangtai_shezhi("这条字幕算不出坐标")
            return
        QtWidgets.QApplication.clipboard().setText("\n".join(yuan))
        self.shezhi_mianban.zhuangtai_shezhi("字幕坐标已复制：" + " ".join(yuan))

    # ---- 画面右键菜单：复制坐标 / 拆分视频（照 AEG 的视频右键菜单）----
    def _tan_huamian_caidan(self, dian):
        """鼠标在画面上点右键 -> 弹菜单

        照 Aegisub 的视频右键菜单来的：
          复制坐标到剪贴板  （AEG 的 video/copy_coordinates：鼠标落在画面上的那点）
          复制字幕坐标      （选中那条字幕锚在哪 —— 双击 / 画遮罩写的就是这个数）
          画字幕遮罩 / 画遮盖矢量图 / 拆分视频 / 标准模式 / 拖放模式
        dian 是控件坐标，算坐标要用到。
        """
        cai = QtWidgets.QMenu(self.huamian)
        a_zuobiao = cai.addAction("复制坐标到剪贴板")
        a_zuobiao.setEnabled(self.huamian.yuan_chicun() is not None)
        mu_zb = self._zimu_zuobiao_mu()
        a_zimu_zb = cai.addAction("复制字幕坐标")
        a_zimu_zb.setEnabled(bool(mu_zb))
        cai.addSeparator()
        a_zhemo = cai.addAction("画字幕遮罩（框里那段字单独换色）")
        a_zhemo.setEnabled(self.huamian.yuan_chicun() is not None)
        a_shiliang = cai.addAction("画遮盖矢量图（白块盖住漫画原文）")
        a_shiliang.setEnabled(self.huamian.yuan_chicun() is not None)
        cai.addSeparator()
        a_duli = cai.addAction("拆分视频")
        a_duli.setCheckable(True)
        a_duli.setChecked(self._duli_chuang is not None)
        cai.addSeparator()
        # 四层布局：第 1 层只放框选区域，往下是字幕列表 / 字幕编辑区 / 时间轴
        a_si_ceng = cai.addAction("只看框选区域（四层布局）")
        a_si_ceng.setCheckable(True)
        a_si_ceng.setChecked(self._si_ceng_kai)
        a_si_ceng.setEnabled(
            self._duli_chuang is None and bool(self.huamian.quyu())
        )
        # 田字布局里只看框选区域：只放大画面那一格，四块的位置一个都不动
        kai_tianzi_qu = bool(getattr(self, "_kan_qu_tianzi", False))
        a_kan_tianzi = cai.addAction("只看框选区域（田字布局，不重排）")
        a_kan_tianzi.setCheckable(True)
        a_kan_tianzi.setChecked(kai_tianzi_qu)
        a_kan_tianzi.setEnabled(
            self._duli_chuang is None
            and not self._si_ceng_kai
            and (
                kai_tianzi_qu
                or (self._tianzi_youxiao() and bool(self.huamian.quyu()))
            )
        )
        # 选区那条虚线框：不想一直看见就藏起来（区域本身还留着，提取 / 四层照旧）
        a_cang_kuang = cai.addAction("隐藏选区框")
        a_cang_kuang.setCheckable(True)
        a_cang_kuang.setChecked(not self.huamian.quyu_kuang_xian())
        a_cang_kuang.setEnabled(
            self._duli_chuang is None and bool(self.huamian.quyu())
        )
        # 在画面上直接切「整图 / 框选区域」：省得切到硬字幕提取页去按那两个按钮
        a_quan_hua = cai.addAction("恢复全画面（去掉框选）")
        a_quan_hua.setEnabled(
            self._duli_chuang is None and bool(self.huamian.quyu())
        )
        qu_jiu = self.shezhi_mianban.zuijin_quyu()
        a_huifu_kuang = cai.addAction("恢复框选区域（上一次框的）")
        a_huifu_kuang.setEnabled(
            self._duli_chuang is None and bool(qu_jiu)
        )
        cai.addSeparator()
        # 四块区域各自藏 / 显：校对轴的时候把用不上的先收走，画面能铺开
        ji_ceng = self._ceng_tian_caidan(cai)
        cai.addSeparator()
        a_bz = cai.addAction("标准模式（双击画面 = 选中的字幕搬到那儿）")
        a_bz.setCheckable(True)
        a_bz.setChecked(self._shu_biao_mo == "biaozhun")
        a_tf = cai.addAction("拖放模式（拖方块移动字幕 / 拖矢量图改大小）")
        a_tf.setCheckable(True)
        a_tf.setChecked(self._shu_biao_mo == "tuofang")
        dian_le = cai.exec_(QtGui.QCursor.pos())
        if dian_le is a_zuobiao:
            self._fuzhi_huamian_zuobiao(dian)
        elif dian_le is a_zimu_zb:
            self._fuzhi_zimu_zuobiao(mu_zb)
        elif dian_le is a_zhemo:
            self._kaishi_hua_zhemo()
        elif dian_le is a_shiliang:
            self._kaishi_hua_shiliang()
        elif dian_le is a_duli:
            self._qiehuan_huamian_duli()
        elif dian_le is a_si_ceng:
            # 菜单这会儿还开着（exec_ 的嵌套事件循环里），别在里头搬画面：
            # 等菜单关掉、回到主事件循环再切
            QtCore.QTimer.singleShot(0, self.qiehuan_si_ceng)
        elif dian_le is a_kan_tianzi:
            # 只改 mpv 那一块的裁剪，不搬控件；也等菜单关掉再做
            QtCore.QTimer.singleShot(0, self._qiehuan_kan_qu_tianzi)
        elif dian_le is a_cang_kuang:
            # 勾上 = 隐藏选区框（勾选状态是"隐藏"，所以取反给画面）
            kai = not a_cang_kuang.isChecked()
            self.huamian.shezhi_quyu_kuang_xian(kai)
            try:    # 记进 ini：下次开视频还是按这次的选择
                self._weizhi_peizhi.setValue(JIEMIAN_CANG_KUANG, not kai)
            except Exception:      # noqa
                pass
        elif dian_le is a_quan_hua:
            self._huifu_quan_hua()
        elif dian_le is a_huifu_kuang:
            self._huifu_kuang_xuan()
        elif dian_le is a_bz:
            self._qiehuan_shu_biao_mo("biaozhun")
        elif dian_le is a_tf:
            self._qiehuan_shu_biao_mo("tuofang")
        else:
            # 四块区域那四项：点中的那块藏 / 显对调
            self._ceng_chuli_caidan(dian_le, ji_ceng)

    def _kaishi_hua_zhemo(self):
        """进「画字幕遮罩」状态：在画面上拖个矩形，把 \\clip 写进选中那条字幕

        双色字幕就是这么来的：两条文字、位置一模一样，其中一条写
        {\\c&H..&\\clip(左,上,右,下)}，只有遮罩框里那部分字换成另一个颜色。
        Aegisub 里也是画面上拖这个矩形（它管这个叫 vector clip）。
        """
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if len(mu) != 1:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先只选中一条字幕（画遮罩一次只给一条画）"
            )
            return
        self._zhemo_mu = mu[0]
        self.huamian.kaishi_kuang_xuan("zhemo")
        self.shezhi_mianban.zhuangtai_shezhi(
            "在画面上拖一个矩形（橙框）：框里那段字会单独换色，"
            "外面照样是原来的颜色（第一次画要挑一次颜色）"
        )

    def _zhemo_hua_wan(self, ju):
        """遮罩画完了：照 AEG 的两条写法，把 \\clip 落到该落的那条上

        AEG 里双色是两条 Dialogue：一条完整的原色，另一条同样的字、只留
        裁剪框里那截、换成另一个颜色。所以这里绝不拿唯一的原条去挨刀 ——
        那会把整句裁掉一半，框外那半没着落，看着就是"只显示一半"。
        """
        xu = getattr(self, "_zhemo_mu", None)
        self._zhemo_mu = None
        if not ju or xu is None:
            return
        xu = int(xu)
        zimu = self.zimu_mianban.zimu_liebiao()
        if not (0 <= xu < len(zimu)):
            return
        qi, zhi = int(zimu[xu][0]), int(zimu[xu][1])
        jiu = str(zimu[xu][2] or "")
        # 原条那一行的字段（样式 / 说话人 / 层 / 三个边距 / 特效）先抄一份留着。
        # 变色层必须跟原条同一个样式 —— AEG 里双色本来就是复制第二条，两条样式
        # 一样才叠在同一处；样式要是掉了（变成 Default），AEG 按 Default 的左下
        # 对齐去摆，跟原条的底部居中差一大截，看着就是"上下两行"。
        # 取字段得在动手改之前，那会儿 xu 指的还是原条。
        try:
            fu_yuan = dict(self._zimu_fujia(zimu)[xu] or {})
        except (IndexError, TypeError, AttributeError):
            fu_yuan = {}
        # 原条现在锚在哪儿：写了 \pos 就用它写的，没写就照它自己的对齐方式 +
        # 边距算一个（跟 AEG 的排版规则一套算法）。这个坐标等下连 clip 一起
        # 写进变色层 —— 两条标同一个点，AEG 里才叠得上；只写一条，或者一条
        # 写在样式上、一条写在 \pos 上，就成了"两行字幕不重叠"。
        jd = self._zimu_maodian(xu)
        if jd is not None:
            # 坐标先落到这一行的开头：变色层整条是从这儿抄过去的，标签顺序就
            # 是 AEG 手工写的那种 {\pos(...)\c...\clip(...)}；本来有 \pos 的
            # 也在这儿归到同一个值上
            jiu = _pos_xie_ru(jiu, jd[0], jd[1])
        xin_jian = False
        if re.search(r"\\i?clip\(", jiu):
            # 这条自己就带裁剪 —— 它本来就是变色层（AEG 里手工写的第二条那种）
            mu = xu
        else:
            # 这条是原色层。同一句话要是已经有配好的变色层，就直接改那一条
            chun = _zhemo_chun_wen(jiu)
            mu = None
            for i, t in enumerate(zimu):
                if i == xu or int(t[0]) != qi or int(t[1]) != zhi:
                    continue
                if re.search(r"\\i?clip\(", str(t[2] or "")) and _zhemo_chun_wen(t[2]) == chun:
                    mu = i
                    break
            if mu is None:
                # 还没变色层：另起一条克隆当变色层，原条一个字都不动，
                # 框外那半才有原色接着（跟 AEG 里手工复制第二条一个道理）
                se = self._zhemo_tiao_yanse()
                if se is None:
                    return
                mu = self._jia_zimu_kuai(
                    qi, zhi, _zhemo_xie_ru(_zhemo_jia_yanse(jiu, se), ju)
                )
                xin_jian = True
        wenben = str(self.zimu_mianban.zimu_liebiao()[mu][2] or "")
        xin = _zhemo_xie_ru(wenben, ju)
        if jd is not None:
            # 坐标跟 clip 一块儿写进去（同一对花括号）：变色层和原条标同一个
            # 锚点，AEG 打开两条叠在同一处
            xin = _pos_xie_ru(xin, jd[0], jd[1])
        if fu_yuan:
            # 变色层认领原条的字段：写 ASS 时就带上同一个样式 / 边距，
            # AEG 打开才跟原条叠在同一处（不认领就掉成 Default，错行）
            self._fu_wai[(qi, zhi, str(xin))] = dict(fu_yuan)
        if xin != wenben:
            self._huan_zimu_wenben(mu, xin)
        if xin_jian:
            self._shoudao_xuan_zhong_zimu(mu)
        # 遮罩改的就是"这一刻画面上的那一条"，必须当场重画那层字幕。
        # 不能指望上面那两步：新建克隆那条时它本来就是带着 \clip 建出来的，
        # _huan_zimu_wenben 一看文字没变直接 return，结果没人叫画面重画 ——
        # 得把播放头挪走再回来（\fad 让指纹变了）才看得见效果。
        self._zimu_hang_ji = None       # 折行缓存作废（新克隆了一条）
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()

    def _zhemo_tiao_yanse(self):
        """变色层用什么颜色：弹一次调色板，选过就记住，接着画还用这个色

        走的是照 AEG 复刻的那个调色板（widgets/color_dialog.py 的 YsgColorDialog）——
        Windows 上 QtWidgets.QColorDialog 走系统原生那套，原生压根没有 alpha。
        取消且之前没选过 —— 当作放弃这次画遮罩，返回 None。
        """
        jiu = getattr(self, "_zhemo_yanse_cun", None)
        yan, hao = YsgColorDialog.tiao(
            self,
            jiu if jiu is not None else QtGui.QColor("#FF0000"),
            alpha=True,
            biaoti="框里那截字用什么颜色",
        )
        if not hao or yan is None:
            return jiu
        self._zhemo_yanse_cun = yan
        return yan

    # ---- 画面鼠标模式：标准（双击定位）/ 拖放（拖方块移动），照 AEG ----
    def _qiehuan_shu_biao_mo(self, mo):
        """画面右键菜单：标准模式 / 拖放模式（AEG 里就是两种 visual tool）

        以前这里还往设置面板写一句"拖放模式：…"的提示，那半截面板属于「硬字幕
        提取」页，在「字幕编辑」页看不见，等于写进隔壁房间 —— 删了。
        """
        self._shu_biao_mo = "tuofang" if mo == "tuofang" else "biaozhun"
        self.huamian.shezhi_shu_biao_mo(self._shu_biao_mo)
        self._shuaxin_dingwei_kuai()

    def _zimu_maodian(self, xu, zimu=None):
        """第 xu 条字幕锚在哪（脚本坐标）

        写了 \\pos / \\move 就用它写的；一个字没写的，按它自己的对齐方式 +
        边距算一个 —— 跟画面画它时那套算法一模一样，方块才落在字上。
        """
        if zimu is None:
            zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        if not (0 <= xu < len(zimu)):
            return None
        # 取值路径跟 _shuaxin_huamian_zimu 一模一样（样式表、附加字段、用原文
        # 还是列表里这份）—— 两边取的东西不同，算出来的锚点就会对不上
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)
        pei = self._zimu_pei_ji
        if len(pei) != len(zimu):
            pei = self._zimu_pipei(zimu)
        yuan = pei[xu][2] if xu < len(pei) else ""
        wen = (
            str(yuan or "")
            if yuan and _ass_yuan_wen(yuan) == _ass_yuan_wen(zimu[xu][2])
            else str(zimu[xu][2] or "")
        )
        jd = _pos_du(wen)
        if jd is not None:
            return jd
        jizhun, biao = self._ass_geshi_biao()
        fu = fu_men[xu] if xu < len(fu_men) else {}
        ge = dict(_ASS_MOREN_YANGSHI)
        zhao = biao.get(str(fu.get("yang") or "Default").strip().lower())
        if zhao:
            ge = dict(zhao)
        for jian, wei in (("ml", "zuo"), ("mr", "you"), ("mv", "shu")):
            zhi_shu = int(fu.get(wei) or 0)
            if zhi_shu > 0:
                ge[jian] = zhi_shu
        _hang, gs = _jie_ass_tiao(wen, ge, biao)
        an = int(_ass_shuzi(gs.get("an"), 2))
        an = an if 1 <= an <= 9 else 2
        lie = (an - 1) % 3            # 0 左 / 1 中 / 2 右
        pai = (an - 1) // 3           # 0 下 / 1 中 / 2 上
        ml = max(0.0, _ass_shuzi(gs.get("ml"), 0.0))
        mr = max(0.0, _ass_shuzi(gs.get("mr"), 0.0))
        mv = max(0.0, _ass_shuzi(gs.get("mv"), 0.0))
        jw = float(max(1, int(jizhun[0])))
        jh = float(max(1, int(jizhun[1])))
        if lie == 0:
            ax = ml
        elif lie == 1:
            ax = (jw + ml - mr) / 2.0
        else:
            ax = jw - mr
        if pai == 0:
            ay = jh - mv
        elif pai == 1:
            ay = jh / 2.0
        else:
            ay = mv
        return (ax, ay)

    # ---- 遮盖矢量图：画一块白方块盖住漫画原文，之后在画面上拖它改大小 ----
    def _kaishi_hua_shiliang(self):
        """进「画遮盖矢量图」状态：在画面上拖个框，松手就新建一条 \\p1 的方块

        有选中 / 播放头压着的字幕时，写法照原文件那套（{\\fad(300,400)\\p1\\blur4\\
        c&HFFFFFF&\\1a&H00&\\fscx宽\\fscy高\\pos(x,y)}m 0 0 l 100 0 100 100 0 100），
        时间和样式都抄那一条。**一条字幕都没有也能画**：那就没得抄，时间按播放头
        起、长 XINJIAN_ZIMU_MS，样式走 Default（原来这儿直接 return，点了没反应）。
        """
        xu = self._shiliang_yuan_tiao()
        self._shiliang_mu = int(xu) if xu is not None else None
        self.huamian.kaishi_kuang_xuan("shiliang")

    def _shiliang_yuan_tiao(self):
        """画遮盖矢量图时抄哪一条：选中的那条；没选就认播放头压着的那条"""
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if len(mu) == 1:
            return mu[0]
        if not mu:
            try:
                xu = int(self.zimu_mianban.zimu_xu_zai_ms(self._bofang_ms))
            except Exception:      # noqa
                xu = -1
            if xu >= 0:
                return xu
        return None

    def _shiliang_charu_wei(self, qi_ms):
        """没得抄的那条遮罩该插在第几行：同一时刻已有的行**后面**

        整表是按时间排的，插在"第一条开始时间比它晚的行"前面，就等于排在所有开始
        时间 ≤ 它的行后面 —— 先画的那几条遮罩不会被挤到后头（后画的压在上面）。
        用 tianjia_zimu 那条"按时间插"会把新条插到前面，先画的那条就被挤成第二条。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        for i, t in enumerate(zimu):
            try:
                if int(t[0]) > int(qi_ms):
                    return i
            except (IndexError, TypeError, ValueError):
                continue
        return len(zimu)

    def _shiliang_tiao_yanse(self):
        """遮块用什么颜色：画完框先弹调色板，选完才建那条

        也是照 AEG 复刻的那个（带透明度那一栏）。
        选过的颜色记着，下一个遮块默认还是这个色（跟画字幕遮罩那个变色层一个
        套路）。取消：以前选过就用以前那个色；一次都没选过就当作这次不画了。
        """
        jiu = getattr(self, "_shiliang_yanse_cun", None)
        yan, hao = YsgColorDialog.tiao(
            self,
            jiu if jiu is not None else QtGui.QColor("#FFFFFF"),
            alpha=True,
            biaoti="遮块用什么颜色",
        )
        if not hao or yan is None:
            return jiu
        self._shiliang_yanse_cun = yan
        return yan

    def _shiliang_hua_wan(self, ju):
        """框画完了：新建一条遮盖矢量图

        ju = (左,上,右,下) 脚本坐标。时间 / 样式 / 说话人 / 边距 / 特效全抄原条，
        层 = 原条 - 1；\\fscx / \\fscy 就是框的长宽，\\pos 按那条的对齐算（那套
        竖排样式 an=7，\\pos 就是框的左上角）。
        """
        xu = getattr(self, "_shiliang_mu", None)
        self._shiliang_mu = None
        if not ju:
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        if xu is not None and not (0 <= int(xu) < len(zimu)):
            xu = None                   # 画的过程中那条没了：当"没得抄"处理
        xu = int(xu) if xu is not None else None
        if xu is not None:
            qi, zhi = int(zimu[xu][0]), int(zimu[xu][1])
        else:
            # 一条字幕都没有（或者原来那条被删了）：没得抄，时间按播放头起、
            # 长 XINJIAN_ZIMU_MS。跟回车新建空白块一套算法（帧对齐）
            if self.shichang_ms <= 0 or self.fps <= 0:
                return
            zhen = self._bofang_zhen()
            zhen_chang = max(1, int(round(XINJIAN_ZIMU_MS / 1000.0 * self.fps)))
            qi = self._tou_ms(zhen)
            zhi = min(self._wei_ms(zhen + zhen_chang - 1), int(self.shichang_ms))
            if zhi <= qi:
                return
        x0, y0, x1, y1 = [float(v) for v in ju]
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        if x1 - x0 < 3.0 or y1 - y0 < 3.0:
            return
        # 先问颜色：画完框弹调色板，选完才建（取消且一次都没选过 = 这次不画）
        se = self._shiliang_tiao_yanse()
        if se is None:
            return
        # 这条眼下生效的对齐方式和整块角度（行里写了 \an / \frz 就认行里的）；
        # 没得抄就用 Default 样式那份（an 缺省 2、frz 缺省 0）
        if xu is not None:
            gs_yuan = self._hang_gs(xu, zimu, None)
        else:
            _jizhun, biao = self._ass_geshi_biao()
            gs_yuan = dict(biao.get("default") or {})
        an = int(_ass_shuzi(gs_yuan.get("an"), 2) or 2)
        frz = float(_ass_shuzi(gs_yuan.get("frz"), 0.0))
        fscx, fscy, ax, ay = _shiliang_kuang_dao_zi((x0, y0, x1, y1), an, 1.0, frz)
        # 就按你拖出来的那个框写：\fscx/\fscy 是框的长宽（竖排样式整块转了 90°，
        # 所以那两个数跟画面的宽高是拧着的，_shiliang_kuang_dao_zi 已经算好了）、
        # \pos 是框按那条样式对齐该落的锚点。画多大就是多大，不是先写 0 再让你拖。
        # 有原条时插在它**前面**：同一层里先画的在下头，白块正好压在原文上、字幕
        # 还在它上面 —— 用户自己那些行就是这么排的（层都写 0，靠先后分挡次）
        if xu is not None:
            # 抄的那条是**文字行** -> 遮块插它前面：同一层里先画的在下头，文字
            # 正好压在白块上面（这是遮盖漫画原文的正经用法）。
            # 抄的那条**本身就是遮块** -> 插它后面：那会儿没有"文字压在上面"这回事，
            # 插前面会把先画的那条挤成第二条（用户 2026-10-01 报的就是这个）
            chun_tu = bool(_shi_chun_huitu_wen(zimu[xu][2]))
            wei = self._jia_zimu_kuai_zai(
                xu + 1 if chun_tu else xu, qi, zhi,
                _shiliang_wen(fscx, fscy, ax, ay, se),
            )
        else:
            # 落哪一轨先算：_jia_zimu_kuai 会把这条插进去，插完再算就把自己也
            # 数成"那一刻第 1 轨有人了"（跟回车新建一个坑）
            try:
                hang_kong, _die = self._kong_hang_wei(qi, zhi)
            except Exception:            # noqa
                hang_kong = 0
            # 位置**往后插**：同一时刻已经有别的行（先画的那几条遮罩）就排在它们
            # 后面 —— 用 tianjia_zimu 那条"按时间插"会插到前面去，先画的那条被挤
            # 到后头（用户 2026-10-01：第一条遮罩变第二条了）。排在同一时刻已有的
            # 之后，既保住了整表按时间有序，也符合"后画的压在上面"
            wei_zhi = self._shiliang_charu_wei(qi)
            wei = self._jia_zimu_kuai_zai(
                wei_zhi, qi, zhi, _shiliang_wen(fscx, fscy, ax, ay, se)
            )
            try:
                self.shijianzhou.shezhi_hang([(wei, hang_kong)])
            except Exception:            # noqa
                pass
        fu = {}
        if xu is not None:
            try:
                fu = dict(self._zimu_fujia(zimu)[xu] or {})
            except (IndexError, TypeError, AttributeError):
                fu = {}
        if fu:
            # 样式 / 说话人 / 层 / 三个边距 / 特效整个抄过来（层不动：0 就 0，
            # 挡次靠上面那个"插在前面"）
            self._fu_wai[tuple(self.zimu_mianban.zimu_liebiao()[wei])] = fu
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao())
        self._shoudao_xuan_zhong_zimu(wei)
        # 画完就切到拖放模式：这条已经选中了，框和 8 个手柄直接出来，能马上拖
        if self._shu_biao_mo != "tuofang":
            self._qiehuan_shu_biao_mo("tuofang")
        self._shuaxin_huamian_zimu()

    def _dian_shiliang(self, xu):
        """在画面上点了一条遮盖矢量图的框：选中它（框和 8 个手柄就出来了）"""
        try:
            xu = int(xu)
        except (TypeError, ValueError):
            return
        if xu < 0:
            return
        self._shoudao_xuan_zhong_zimu(xu)
        self._shuaxin_shiliang_kuang()

    def _shiliang_kuang_zi_tiao(self, xu):
        """这条矢量图按它自己写的那一份算出来的框（脚本坐标, \\an, \\pN）

        画面上正画着它就用画面那一份（更准）；播放头没压着它、画面上根本没这
        一条的时候，按 \\fscx/\\fscy/\\pos 自己算一个，手柄不至于没处摆。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        if not (0 <= xu < len(zimu)):
            return None
        wen = str(zimu[xu][2] or "")
        p = max(1, _shiliang_p(wen))
        dan = SHILIANG_KUAI * float(1 << (p - 1))
        kuan = dan * max(1.0, _shiliang_shuzi(wen, "fscx", 100.0)) / 100.0
        gao = dan * max(1.0, _shiliang_shuzi(wen, "fscy", 100.0)) / 100.0
        if kuan < 2.0 or gao < 2.0:
            # \fscx0\fscy0 那种占位（或者手写进去的 0）：给个 32×32 的小方块摆手柄，
            # 不然缩成一个点谁也按不着。正方形碰上 ±90° 还是正方形，不用换算。
            kuan = gao = 32.0
        jd = _pos_du(wen)
        if jd is None:
            jd = self._zimu_maodian(xu, zimu)
        if jd is None:
            return None
        gs_yuan = self._hang_gs(xu, zimu, None)
        an = int(_ass_shuzi(gs_yuan.get("an"), 2) or 2)
        frz = float(_ass_shuzi(gs_yuan.get("frz"), 0.0))
        an = an if 1 <= an <= 9 else 2
        lie = (an - 1) % 3
        pai = (an - 1) // 3
        if lie == 0:
            x0 = jd[0]
        elif lie == 1:
            x0 = jd[0] - kuan / 2.0
        else:
            x0 = jd[0] - kuan
        if pai == 0:
            y0 = jd[1] - gao
        elif pai == 1:
            y0 = jd[1] - gao / 2.0
        else:
            y0 = jd[1]
        # 整块还要照角度转一下，画面上看到的才是这个框
        ju = _shiliang_kuang_zhuan((x0, y0, x0 + kuan, y0 + gao), jd[0], jd[1], frz)
        return (ju[0], ju[1], ju[2], ju[3], an, p, frz)

    def _shuaxin_shiliang_kuang(self):
        """拖放模式：把选中那条矢量图的框摆成画面上的框 + 8 个手柄

        只有"整行都是矢量绘图"的那些才画（框就是它自己画出来的那块）；选中的是
        文字行就把框收起来，别在人家身上糊一圈手柄。
        """
        hua = getattr(self, "huamian", None)
        ban = getattr(self, "bianji_mianban", None)
        if hua is None or ban is None:
            return
        if self._shu_biao_mo != "tuofang":
            hua.shezhi_shiliang_kuang(None)
            return
        mu = [int(x) for x in ban.xuan_zhong_hang()]
        if len(mu) != 1:
            hua.shezhi_shiliang_kuang(None)
            return
        xu = mu[0]
        zimu = self.zimu_mianban.zimu_liebiao()
        wen = str(zimu[xu][2] or "") if 0 <= xu < len(zimu) else ""
        if not _shi_chun_huitu_wen(wen):
            hua.shezhi_shiliang_kuang(None)
            return
        # 播放头没压着这条 —— 框收起来：这块遮块这一刻根本没出现在画面上，凭什么
        # 挂个框在那儿（跟字幕一样，只有它真画出来的时候才有得拖）。
        # 拖的过程中不看时间：不然手一抖播放头跑了，正拖着的框当场消失。
        if getattr(self, "_tuo_kuang_qi", None) is None and 0 <= xu < len(zimu):
            try:
                ms = int(self._huamian_ms())
            except Exception:            # noqa
                ms = None
            if ms is not None:
                qi_hang, zhi_hang = int(zimu[xu][0]), int(zimu[xu][1])
                if not (qi_hang <= ms < max(qi_hang + 1, zhi_hang)):
                    hua.shezhi_shiliang_kuang(None)
                    return
        ju = self._shiliang_kuang_you_xiao(xu)
        kuang = None
        if ju is not None and len(ju) >= 4:
            q = hua.kongjian_zuobiao(ju[0], ju[1])
            r = hua.kongjian_zuobiao(ju[2], ju[3])
            if q is not None and r is not None:
                kuang = QtCore.QRectF(
                    QtCore.QPointF(q), QtCore.QPointF(r)
                ).normalized()
        hua.shezhi_shiliang_kuang(kuang, xu)

    def _shiliang_kuang_you_xiao(self, xu):
        """这条遮块该拿哪个框摆手柄 / 当拖拽底账

        优先用画面真画出来的那个框（跟显示必然一致）；播放头没压着这条、画面上
        没它，就按它自己写的 \\fscx/\\fscy/\\pos 算一个。真遇到 \\fscx0\\fscy0
        那种（有人手写进去、或者贴了条占位的进来），算出来是个点，那条路会给
        个 32×32 的默认框，好让你按得着、拖得动。
        """
        xu = int(xu)
        ju = self.huamian.tiao_kuang_juben(xu)
        if ju is not None and len(ju) >= 6:
            if (ju[2] - ju[0]) > 1.5 and (ju[3] - ju[1]) > 1.5:
                return ju
            return ju
        return self._shiliang_kuang_zi_tiao(xu)

    def _tuo_kuang_kaishi(self, xin):
        """按住矢量图的框 / 手柄：记下按下去时的 \\fscx/\\fscy、框和鼠标位置

        xin = (第几条, 哪个手柄, 脚本坐标)。照拖放方块的老规矩：按住谁就是谁。
        底账按 AEG 的缩放工具记：一开始那份 scale（src/visual_tool_scale.cpp 的
        InitializeHold：initial_scale = scale），后面每动一下就照位移重算。
        """
        if not xin:
            self._tuo_kuang_qi = None
            return
        xu, shou, zu = xin
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if mu != [int(xu)]:
            self._shoudao_xuan_zhong_zimu(int(xu))
        ju = self._shiliang_kuang_you_xiao(int(xu))
        if ju is None or len(ju) < 6:
            self._tuo_kuang_qi = None
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        jiu = str(zimu[xu][2] or "") if 0 <= xu < len(zimu) else ""
        gs = self._hang_gs(xu, zimu, None) if jiu else {}
        # 一开始的 scale：标签里有就用标签，没有用样式那两份；AEG 那边也是
        # 读出来至少当 1（GetLineScale：scale = max(tag, 1)）—— 手写进去的
        # \fscx0\fscy0 就从 1 开始往上拖
        init_x = max(1.0, _ass_shuzi(gs.get("fscx"), 100.0))
        init_y = max(1.0, _ass_shuzi(gs.get("fscy"), 100.0))
        # 位置那份底账：挪位置（拖框里）走 \pos，缩放只改 \fscx/\fscy
        jd = _pos_du(jiu) if jiu else None
        self._tuo_kuang_qi = {
            "xu": xu,
            "shou": str(shou),
            "kuang": tuple(float(v) for v in ju[:4]),
            "an": int(ju[4]),
            "p": int(ju[5]),
            "frz": float(ju[6]) if len(ju) > 6 else 0.0,
            "init_x": float(init_x),
            "init_y": float(init_y),
            "pos": (float(jd[0]), float(jd[1])) if jd is not None else None,
            "dian": (float(zu[0]), float(zu[1])),
        }
        self._shuaxin_shiliang_kuang()

    def _tuo_kuang_hua(self, xin, qi=None):
        """拖矢量图：照 AEG 那套算出新的 \\fscx/\\fscy/\\pos，写回这条字幕

        - 手柄（八个角/边）：数值 = 按下去时的 scale + 鼠标位移 × 1.25（AEG 的
          UpdateHold），shift/alt/ctrl 三个修饰键也照它；框按新数值重新摆，
          你抓的那条边跟着鼠标走（顺带挪 \\pos，不然手柄会跟鼠标脱节）。
        - 框里（"nei"）：整条挪位置（照 AEG 的拖放工具，位移 1:1，shift 锁单轴）。
        返回新的画面框（脚本坐标），给画面摆手柄用；没算成给 None。
        """
        if qi is None:
            qi = getattr(self, "_tuo_kuang_qi", None)
        if not qi or not xin:
            return None
        zimu = self.zimu_mianban.zimu_liebiao()
        i = int(qi["xu"])
        if not (0 <= i < len(zimu)):
            return None
        jiu = str(zimu[i][2] or "")
        zu = (float(xin[0]), float(xin[1]))
        xiu = tuple(xin[2] or ()) if len(xin) > 2 else ()
        shou = str(qi["shou"])
        if shou == "nei":
            # 挪位置：位移照脚本坐标 1:1（AEG 的拖放工具就是这么挪 \pos 的）
            dx = zu[0] - qi["dian"][0]
            dy = zu[1] - qi["dian"][1]
            if "shift" in xiu:      # AEG 的 UpdateDrag(..., shift)：锁单轴
                if abs(dx) < abs(dy):
                    dx = 0.0
                else:
                    dy = 0.0
            jd = qi["pos"] or (0.0, 0.0)
            xin_wen = _shiliang_xie_ru(jiu, x=jd[0] + dx, y=jd[1] + dy)
            if xin_wen == jiu:
                return None
            self.zimu_mianban.gai_zimu_wenben(i, xin_wen)
            self._zimu_tiao_wen = None
            return (
                qi["kuang"][0] + dx, qi["kuang"][1] + dy,
                qi["kuang"][2] + dx, qi["kuang"][3] + dy,
            )
        # 缩放：鼠标位移换算成"画面像素"，照 AEG 1 像素 = 1.25 个点
        m = self._kongjian_weiyi(qi["dian"], zu)
        if m is None:
            return None
        p_bi = float(1 << (int(qi["p"]) - 1))
        fscx, fscy = _shiliang_tuo_zhi(
            qi["init_x"], qi["init_y"], m, qi["frz"], shou, xiu
        )
        kuang = _shiliang_kuang_zi_zhi(
            qi["kuang"], p_bi, qi["frz"], fscx, fscy, shou
        )
        ax, ay = _shiliang_kuang_dao_zi(kuang, qi["an"], p_bi, qi["frz"])[2:]
        xin_wen = _shiliang_xie_ru(jiu, kuan=fscx, gao=fscy, x=ax, y=ay)
        if xin_wen == jiu:
            return kuang
        self.zimu_mianban.gai_zimu_wenben(i, xin_wen)
        self._zimu_tiao_wen = None
        return kuang

    def _kongjian_weiyi(self, cong, dao):
        """两个脚本坐标点之间在画面上隔了多少像素（AEG 的 1 像素 = 1.25 个点）

        没视频（映射不出来）就给 None。给不出来的话退回脚本坐标的差 —— 总比
        拖不动强。
        """
        hua = getattr(self, "huamian", None)
        if hua is not None:
            a = hua.kongjian_zuobiao(cong[0], cong[1])
            b = hua.kongjian_zuobiao(dao[0], dao[1])
            if a is not None and b is not None:
                return (float(b.x() - a.x()), float(b.y() - a.y()))
        return (float(dao[0] - cong[0]), float(dao[1] - cong[1]))

    def _shiliang_kuang_huamian(self, kuang, xu=None):
        """把脚本坐标的那个框摆到画面上（手柄跟着它走）"""
        hua = getattr(self, "huamian", None)
        if hua is None or kuang is None:
            return
        a = hua.kongjian_zuobiao(kuang[0], kuang[1])
        b = hua.kongjian_zuobiao(kuang[2], kuang[3])
        if a is None or b is None:
            return
        hua.shezhi_shiliang_kuang(
            QtCore.QRectF(QtCore.QPointF(a), QtCore.QPointF(b)).normalized(), xu
        )

    def _tuo_kuang_zhong(self, xin):
        """正拖着矢量图：实时跟着鼠标变（松手才写进字幕文件）"""
        kuang = self._tuo_kuang_hua(xin)
        if kuang is None:
            return
        qi = getattr(self, "_tuo_kuang_qi", None)
        self._shiliang_kuang_huamian(kuang, qi["xu"] if qi else None)
        self._shuaxin_huamian_zimu()

    def _tuo_kuang_wan(self, xin):
        """松手：这一下才真算数（改完的字幕写回文件）"""
        qi = getattr(self, "_tuo_kuang_qi", None)
        if not qi:
            return
        self._tuo_kuang_qi = None
        kuang = self._tuo_kuang_hua(xin, qi)
        if kuang is None:
            self._shuaxin_huamian_zimu()
            self._shuaxin_shiliang_kuang()
            return
        self._shiliang_kuang_huamian(kuang, qi["xu"])
        self._weizhi_luo_di([int(qi["xu"])])

    def _shuaxin_dingwei_kuai(self):
        """拖放模式：把选中那条字幕的锚点摆成画面上的小方块

        没选 / 选了不止一条 / 还没视频 —— 就不摆（拖一次只认一条，不糊涂账）。
        遮盖矢量图那块（框 + 8 个手柄）顺带一起校准。
        """
        self._shuaxin_shiliang_kuang()
        hua = getattr(self, "huamian", None)
        ban = getattr(self, "bianji_mianban", None)
        if hua is None or ban is None:
            return
        if self._shu_biao_mo != "tuofang":
            hua.shezhi_dingwei_kuai(None)
            return
        mu = [int(x) for x in ban.xuan_zhong_hang()]
        if len(mu) != 1:
            hua.shezhi_dingwei_kuai(None)
            return
        # 播放头没压着这条 —— 黄方块收起来（跟遮块那个框一个规矩：这条此刻根本没
        # 出现在画面上，黄方块却全局挂在那儿，看着像它一直贴在画面上）。
        # 正拖着锚点的时候不看时间：不然播放头一跑，手里拖的方块当场没了。
        if getattr(self, "_tuo_pos_qi", None) is None:
            zimu_hang = self.zimu_mianban.zimu_liebiao()
            if 0 <= mu[0] < len(zimu_hang):
                try:
                    ms_hang = int(self._huamian_ms())
                except Exception:            # noqa
                    ms_hang = None
                if ms_hang is not None:
                    qi_h, zhi_h = int(zimu_hang[mu[0]][0]), int(zimu_hang[mu[0]][1])
                    if not (qi_h <= ms_hang < max(qi_h + 1, zhi_h)):
                        hua.shezhi_dingwei_kuai(None)
                        return
        # 优先用画面真画那一笔算出来的锚点（必然跟画面对得上）；播放头压着它、可
        # 画面这一帧还没画出来的时候，退回按样式算一个
        dian = hua.tiao_maodian(mu[0])
        if dian is None:
            jd = self._zimu_maodian(mu[0])
            dian = hua.kongjian_zuobiao(jd[0], jd[1]) if jd is not None else None
        hua.shezhi_dingwei_kuai(dian, mu[0])

    def _weizhi_luo_di(self, xu_lie):
        """改完位置统一落盘：字幕列表 / 时间轴 / SRT ASS 一起走一遍

        多点一次只写一次文件 —— 逐条调 _huan_zimu_wenben 会一条写一遍。
        """
        xu_lie = [int(i) for i in xu_lie]
        zimu = self.zimu_mianban.zimu_liebiao()
        for i in xu_lie:
            if 0 <= i < len(zimu):
                self.shijianzhou.gai_zimu_wenben(i, str(zimu[i][2] or ""))
        if xu_lie and 0 <= xu_lie[0] < len(zimu):
            self._shezhi_bianji_zimu(zimu, xu_lie[0])
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("移动字幕", "wenben")
        self._shuaxin_dingwei_kuai()
        self.shezhi_mianban.zhuangtai_shezhi(
            "%d 条字幕的位置已改%s"
            % (len(xu_lie), "，SRT / ASS 已重写" if xie else "（Ctrl+S 保存字幕）")
        )

    def _shuangji_huamian(self, dian):
        """标准模式双击画面：把选中的字幕搬到这个点（写 / 改它们的 \\pos）

        照 AEG 的 cross 工具（src/visual_tool_cross.cpp:58）：先认第一条的锚点
        跟目标点的差，其余各条按同一个位移挪 —— 多选时相对位置保持不动。
        """
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if not mu:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先在字幕列表里选中一条，再双击画面定位"
            )
            return
        zu = self.huamian.juben_zuobiao(dian)
        if zu is None:
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        maodian = []
        for i in mu:
            # 同拖放：先问画面这条真画在哪儿，问不到再按样式算
            jd = None
            dian = self.huamian.tiao_maodian(i)
            if dian is not None:
                jd = self.huamian.juben_zuobiao(dian)
            if jd is None:
                jd = self._zimu_maodian(i, zimu)
            if jd is None:
                return
            maodian.append((i, jd))
        dx = float(zu[0]) - maodian[0][1][0]
        dy = float(zu[1]) - maodian[0][1][1]
        gai = []
        for i, jd in maodian:
            jiu = str(zimu[i][2] or "")
            xin = _pos_luo_dao(jiu, jd[0] + dx, jd[1] + dy)
            if xin != jiu:
                self.zimu_mianban.gai_zimu_wenben(i, xin)
                gai.append(i)
        if not gai:
            return
        self._weizhi_luo_di(gai)
        self.shezhi_mianban.zhuangtai_shezhi(
            "%d 条字幕搬到 (%d,%d)"
            % (len(gai), int(round(zu[0])), int(round(zu[1])))
        )

    def _tuo_pos_kaishi(self, xin):
        """按住了画面上的锚点方块：记下这条现在锚在哪，好照位移挪

        xin = (第几条, (x,y) 脚本坐标)。照 AEG 的拖放工具
        （src/visual_tool_drag.cpp 的 OnMouseEvent + SetSelection）：
        按住谁就是谁 —— 按的不是选中的那条，先把选中挪到它身上。
        """
        xu, zu = xin
        mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        if xu is not None and mu != [int(xu)]:
            self._shoudao_xuan_zhong_zimu(int(xu))
            mu = [int(xu)]
        jd = None
        if len(mu) == 1:
            # 先问画面：它真画在哪儿就是哪儿（方块本来就是照它摆的），这样
            # 一按下去不会跳；问不到（这条此刻不在画面里）才按样式算
            dian = self.huamian.tiao_maodian(mu[0])
            if dian is not None:
                jd = self.huamian.juben_zuobiao(dian)
        if jd is None:
            jd = self._zimu_maodian(mu[0]) if mu else None
        if jd is None:
            self._tuo_pos_qi = None
            return
        self._tuo_pos_qi = [(mu[0], jd)]
        self._tuo_pos_dian = (float(zu[0]), float(zu[1]))

    def _tuo_pos_zhong(self, zu):
        """正拖着：字幕实时跟着鼠标走（只改内存 + 画面，松手才落盘）"""
        qi = getattr(self, "_tuo_pos_qi", None)
        if not qi or self._tuo_pos_dian is None:
            return
        dx = float(zu[0]) - self._tuo_pos_dian[0]
        dy = float(zu[1]) - self._tuo_pos_dian[1]
        zimu = self.zimu_mianban.zimu_liebiao()
        for i, jd in qi:
            if not (0 <= i < len(zimu)):
                continue
            jiu = str(zimu[i][2] or "")
            xin = _pos_luo_dao(jiu, jd[0] + dx, jd[1] + dy)
            self.zimu_mianban.gai_zimu_wenben(i, xin)
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()

    def _tuo_pos_wan(self, zu):
        """松手：这一下才真写进字幕（列表 / 时间轴 / SRT ASS）"""
        qi = getattr(self, "_tuo_pos_qi", None)
        self._tuo_pos_qi = None
        self._tuo_pos_dian = None
        if not qi:
            return
        self._weizhi_luo_di([i for i, _jd in qi])

    def _fuzhi_huamian_zuobiao(self, dian):
        """把鼠标在画面上的坐标拷进剪贴板（照 AEG 的 video/copy_coordinates）

        AEG 那边拷的是脚本坐标系里的值，两位小数（`x,y`，见
        src/command/video.cpp:401 + src/vector2d.cpp:90）。
        """
        zu = self.huamian.juben_zuobiao(dian)
        if zu is None:
            return
        wenben = zuobiao_wenben(zu[0], zu[1])
        QtWidgets.QApplication.clipboard().setText(wenben)

    def _qiehuan_huamian_duli(self):
        """拆分视频：画面搬到独立窗口 / 再点一次收回来（照 AEG 的 video/detach）"""
        if self._duli_chuang is not None:
            self._duli_chuang.close()   # 关窗时它自己会把画面搬回来
            return
        if self._si_ceng_kai:
            self.shezhi_mianban.zhuangtai_shezhi(
                "四层布局开着，先把「只看框选区域」关掉再拆分视频"
            )
            return
        self._hua_chu_qu()

    def _jide_huamian_zhuangtai(self):
        """记下现在的播放状态（画面换窗口前后照着接回去）

        换窗口要把 mpv 内核整个重开（见 MpvBofang.chongtou），重开之后片子、
        位置、播没在播都得自己接上。没载片子 / 正在关窗口就不记。
        """
        if self._zhengzai_guan:
            return None
        mpv = self.mpv
        if mpv is None or mpv.h is None or not mpv.lujing:
            return None
        return {
            "lu": mpv.lujing,
            "ms": max(0, int(self._bofang_ms)),
            "bofang": bool(self.zhengzai_bofang),
        }

    def _jie_hui_huamian_zhuangtai(self, zt):
        """把片子、位置、播没在播接回去（新内核已经开好了）"""
        if zt is None:
            return
        self.mpv.fps = float(self.fps or 30.0)
        self.mpv.shezhi_beisu(self.beisu)
        if zt["lu"]:
            self.mpv.dakai(zt["lu"])
            # 位置照旧走定位那条路：片子载入完它会自己补发（见 MpvBofang.pai_shijian）
            zhen = _ms_zhen(zt["ms"], self.fps)
            self._tiaozheng_zhen(zhen, jingque=True)
            # 载入期间 mpv 先报 0：那会儿播放头别跟着跑。守卫按"要的那一帧"
            # 记着，多给几秒（片子大、重新载入慢一些）
            self._mubiao_zhen = (zhen, time.perf_counter() + 3.0)
        self.duqu = self.mpv
        if zt["bofang"]:
            self.mpv.jixu()
            self._shezhi_zai_bofang(True)
        else:
            self.mpv.zanting()
            self._shezhi_zai_bofang(False)

    def _deng_huamian_render(self, zt, ci=0):
        """画面换了窗口：等画布在新 GL 上下文里把渲染上下文建上，再把片子接回去

        控件换顶层窗口时 Qt 会把 OpenGL 上下文整个换掉，所以渲染上下文得在
        新上下文里重建（paintGL 里就在建，这儿催一下）。建上了再载片子 ——
        载入之前 mpv 得先看到渲染上下文。一直建不上就报错并把画面搬回主窗口，
        别让人对着黑屏。
        """
        if self._zhengzai_guan:
            return
        if self.mpv is None or self.mpv.h is None:
            return
        hao = False
        try:
            hao = self.huamian.zhunbei_mpv()
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：画面换窗口后渲染上下文没挂上（{cuowu}）")
        if not hao:
            if ci < 25:
                QtCore.QTimer.singleShot(
                    80, lambda: self._deng_huamian_render(zt, ci + 1)
                )
                return
            logger.error("视频工作台：画面换窗口后渲染上下文一直挂不上，搬回主窗口")
            if self._duli_chuang is not None:
                self._duli_chuang.close()
            else:
                self._jie_hui_huamian_zhuangtai(zt)
            return
        self.huamian.update()       # 立刻重画，不然停着的时候是一片黑
        self._jie_hui_huamian_zhuangtai(zt)

    def _duli_biaoti(self):
        """独立窗口的标题：照 AEG 的 "Video: 文件名"（dialog_detached_video.cpp）"""
        ming = os.path.basename(self.lujing) if self.lujing else ""
        return f"视频: {ming}" if ming else "视频"

    def _hua_chu_qu(self):
        """把整块画面栏搬进独立窗口

        搬的是主窗口那一整块（画面 + 字幕条 + 进度条 / 控制条，照 AEG 的
        Detach Video 搬的是整个 VideoBox），不是光搬画面那一格。控件一换顶层
        窗口就换了 GL 上下文，mpv 的渲染上下文跟 GL 上下文绑死 —— 先用老上下文
        把渲染上下文松掉，再把内核整个重开（见 MpvBofang.chongtou），搬完由画布
        自己在新上下文里把渲染上下文建上，然后把片子接回去接着播。
        主窗口那块整个让出来（不占位），剩下的界面自己重新铺满整个窗口。
        """
        zt = self._jide_huamian_zhuangtai()
        kuang = self._yulan
        hua = self.huamian
        try:
            hua.shifang(yongjiu=False)
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：画面搬出去前松不开渲染上下文（{cuowu}）")
        # 搬的当口先别让它画：一个画面都没画空的它就会去建新的渲染上下文，
        # 那会儿 GL 上下文还是主窗口那一个，建出来搬到新窗口就作废了 ——
        # 必须等它落到新窗口里、新 GL 上下文起来之后再建（paintGL 里自然会建）
        kuang.hide()
        self._zuo_you_chi = self.zuo_you.sizes()    # 记下分栏位置，搬回来照着摆
        if self.mpv is not None and self.mpv.h is not None:
            self.mpv.chongtou()     # 老内核的渲染上下文已经作废，整个换一个
        chuang = DuliHuamianChuang(self, self, self._duli_biaoti())
        self._duli_chuang = chuang
        # 从左右分栏里摘出来：QSplitter 没有 removeWidget，换父级它自己就摘掉了
        # （setParent(None) 会让控件先变隐藏，正好 —— 搬的当口本来就不许它画）
        kuang.setParent(None)
        chuang.zhuang_mianban(kuang)
        chuang.show()
        kuang.show()
        self._deng_huamian_render(zt)

    def _shou_hui_huamian(self):
        """独立窗口关了：整块画面栏搬回主窗口原位，播放状态接回去"""
        chuang = self._duli_chuang
        if chuang is None:
            return
        self._duli_chuang = None
        zt = self._jide_huamian_zhuangtai()
        kuang = chuang.na_mianban() or self._yulan
        hua = self.huamian
        try:
            hua.shifang(yongjiu=bool(self._zhengzai_guan))
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：画面搬回来前松不开渲染上下文（{cuowu}）")
        kuang.hide()      # 同上：搬的当口别让它建上下文
        if self.mpv is not None and self.mpv.h is not None and not self._zhengzai_guan:
            self.mpv.chongtou()
        self.zuo_you.insertWidget(
            1 if self._shipin_zai_you else 0, kuang   # 视频靠右就插在后头
        )
        chi = getattr(self, "_zuo_you_chi", None)
        if chi:
            self.zuo_you.setSizes(chi)      # 搬出去时怎么分的栏，搬回来还怎么分
        chuang.hide()
        chuang.deleteLater()
        kuang.show()
        if self._zhengzai_guan:
            return
        self._deng_huamian_render(zt)

    def _jian_yulan_mianban(self):
        mianban = QtWidgets.QFrame()
        mianban.setObjectName("YsgPreview")
        self._yulan = mianban        # 画面这一列整块（算这一列该多宽要用它）
        # 拖分栏不许被拦：这一栏里头零件多（底下那排按钮），按内容算出来的
        # 最小宽度很大，分栏拖到那儿就再也拖不动了。把最小尺寸明确压到 1，
        # 拖到多窄都随你。
        mianban.setMinimumSize(1, 1)
        bu = QtWidgets.QVBoxLayout(mianban)
        bu.setContentsMargins(0, 0, 0, 0)
        bu.setSpacing(0)

        # ---- 画面（顶上不留标题栏，直接顶格） ----
        self.huamian = HuamianQu()
        # 上次把选区那条虚线框藏起来的话，这次接着藏（藏的是显示，区域还在）
        try:
            _cang = str(
                self._weizhi_peizhi.value(JIEMIAN_CANG_KUANG, "") or ""
            ).strip().lower()
            if _cang in ("1", "true", "yes", "on"):
                self.huamian.shezhi_quyu_kuang_xian(False)
        except Exception:      # noqa
            pass
        self.huamian.shezhi_mpv(self.mpv)      # 视频由 mpv 渲染进这块画布
        # mpv 每真正画出一帧，播放头和字幕才一起跟到那一帧；这样时间轴不会
        # 按 mpv 的时钟先走，而画面还停在上一帧。
        self.huamian.shezhi_huan_zhen_hui(self._mpv_huan_zhen)
        self.huamian.chicun_bian.connect(self._tongbu_suo_dao)
        self.huamian.chicun_bian.connect(self._he_huamian_gao)
        self.huamian.chicun_bian.connect(self._shuaxin_dingwei_kuai)
        # 画面里点右键 -> 主窗口弹菜单（复制坐标到剪贴板 / 拆分视频，照 AEG）
        self.huamian.youjian.connect(self._tan_huamian_caidan)
        # 画面上拖完字幕遮罩 -> 写进那条字幕的 \clip
        self.huamian.zhemo_bian.connect(self._zhemo_hua_wan)
        # 画面上拖完遮盖矢量图的框 -> 新建一条 \p1 的白方块
        self.huamian.shiliang_bian.connect(self._shiliang_hua_wan)
        # 遮盖矢量图：点它的框 = 选中它；拖角/拖边改长宽、拖里面挪位置
        self.huamian.kuang_dian.connect(self._dian_shiliang)
        self.huamian.kuang_tuo_qi.connect(self._tuo_kuang_kaishi)
        self.huamian.kuang_tuo.connect(self._tuo_kuang_zhong)
        self.huamian.kuang_tuo_wan.connect(self._tuo_kuang_wan)
        # 双击画面 = 把选中的字幕搬到那儿；拖放模式 = 拖锚点方块移动字幕
        self.huamian.shuangji.connect(self._shuangji_huamian)
        self.huamian.pos_tuo_qi.connect(self._tuo_pos_kaishi)
        self.huamian.pos_tuo.connect(self._tuo_pos_zhong)
        self.huamian.pos_tuo_wan.connect(self._tuo_pos_wan)
        # 画面里那层字幕重画了 -> 拖放方块按画面真画出来的位置再对一遍
        # （排队走：不然就在画的中途回头改画面，重入）
        self.huamian.zimu_chong_hua.connect(
            self._shuaxin_dingwei_kuai, Qt.QueuedConnection
        )
        bu.addWidget(self.huamian, 1)

        # ---- 画面下方：当前这一段的字幕（跟画面对照用）；底栏有个开关能收起来 ----
        self.zimu_tiao = QtWidgets.QLabel("")
        self.zimu_tiao.setObjectName("YsgZimuTiao")
        self.zimu_tiao.setAlignment(Qt.AlignCenter)
        self.zimu_tiao.setFixedHeight(ZIMU_TIAO_GAO)
        self.zimu_tiao.setTextFormat(Qt.PlainText)
        self.zimu_tiao.setVisible(self._du_zimu_tiao_kai())
        bu.addWidget(self.zimu_tiao, 0)

        # ---- 底栏（进度条 + 播放控制） ----
        di = QtWidgets.QFrame()
        di.setObjectName("YsgPreviewFooter")
        di_zhong = QtWidgets.QVBoxLayout(di)
        di_zhong.setContentsMargins(8, 2, 8, 2)
        di_zhong.setSpacing(0)

        # 上排：整条片子的进度（刻度 + 指针），点 / 拖定位
        self.jindu_tiao = ShipinJinduTiao()
        self.jindu_tiao.dingwei.connect(self._shoudao_tiaozheng)
        self.jindu_tiao.tuo_kaishi.connect(self._tuo_bofangtou_kaishi)
        self.jindu_tiao.tuo_jieshu.connect(self._tuo_bofangtou_wancheng)
        di_zhong.addWidget(self.jindu_tiao)

        # 下排：小按钮 + 当前时间 - 帧号（照 Aegisub：按钮在最左，时间紧跟其后）
        xia_pai = QtWidgets.QWidget()
        di_bu = QtWidgets.QHBoxLayout(xia_pai)
        di_bu.setContentsMargins(0, 0, 0, 0)
        di_bu.setSpacing(2)

        self.a_tui1miao = _tubiao_anniu(
            B.SP_MediaSeekBackward, "后退 1 秒", lambda: self._tiaobu(-1000)
        )
        self.a_shang_yizhen = _tubiao_anniu(
            B.SP_MediaSkipBackward, "上一帧", lambda: self._tiaobu_zhen(-1)
        )
        self.a_bofang = _tubiao_anniu(
            B.SP_MediaPlay, "播放 / 暂停", self._qiehuan_bofang
        )
        self.a_xia_yizhen = _tubiao_anniu(
            B.SP_MediaSkipForward, "下一帧", lambda: self._tiaobu_zhen(1)
        )
        self.a_jin1miao = _tubiao_anniu(
            B.SP_MediaSeekForward, "前进 1 秒", lambda: self._tiaobu(1000)
        )
        self.a_bofang_dangqian = _tubiao_anniu(
            "button_playline_16.png",     # Aegisub 自带的「播放当前行」图标
            "播放当前行（快捷键 ~）：从这条字幕的头上播到末尾就停",
            self._bofang_dangqian_kuai,
        )
        for a in (
            self.a_tui1miao,
            self.a_shang_yizhen,
            self.a_bofang,
            self.a_xia_yizhen,
            self.a_jin1miao,
            self.a_bofang_dangqian,
        ):
            di_bu.addWidget(a)

        di_bu.addSpacing(8)
        self.shijian_dangqian = QtWidgets.QLabel("0:00:00.000 - 0")
        self.shijian_dangqian.setObjectName("YsgTimeNow")
        self.shijian_dangqian.setToolTip("当前时间 - 当前帧号")
        di_bu.addWidget(self.shijian_dangqian)
        di_bu.addStretch(1)

        self.a_dakai_zimu = QtWidgets.QPushButton("打开字幕")
        self.a_dakai_zimu.setStyleSheet(_ys_ci_anniu_xiao())
        self.a_dakai_zimu.setCursor(Qt.PointingHandCursor)
        self.a_dakai_zimu.setToolTip(
            "载入一份 SRT / ASS 字幕到时间轴上（打轴、调轴、看轴）"
        )
        self.a_dakai_zimu.clicked.connect(self._dakai_zimu_wenjian)
        di_bu.addWidget(self.a_dakai_zimu)

        self.a_cun_zimu = QtWidgets.QPushButton("保存字幕")
        self.a_cun_zimu.setStyleSheet(_ys_ci_anniu_xiao())
        self.a_cun_zimu.setCursor(Qt.PointingHandCursor)
        self.a_cun_zimu.setToolTip(
            "另存为（弹框选路径和格式）；Ctrl+S 直接存回打开过的那个文件"
        )
        self.a_cun_zimu.clicked.connect(self._ling_cun_zimu)
        di_bu.addWidget(self.a_cun_zimu)
        di_bu.addSpacing(6)

        self.a_zimu_tiao = QtWidgets.QCheckBox("字幕条")
        self.a_zimu_tiao.setToolTip("显示 / 隐藏画面下方那条独立字幕")
        self.a_zimu_tiao.setChecked(self._du_zimu_tiao_kai())
        self.a_zimu_tiao.toggled.connect(self._qiehuan_zimu_tiao)
        di_bu.addWidget(self.a_zimu_tiao)
        di_bu.addSpacing(6)

        di_bu.addWidget(QtWidgets.QLabel("时间轴缩放"))
        self.shijianzhou_suofang = QtWidgets.QSpinBox()
        self.shijianzhou_suofang.setRange(
            int(SUOFANG_ZUI_XIAO), int(SUOFANG_ZUIDA)
        )
        self.shijianzhou_suofang.blockSignals(True)
        self.shijianzhou_suofang.setValue(int(round(self._suofang_qishi())))
        self.shijianzhou_suofang.blockSignals(False)
        self.shijianzhou_suofang.setStyleSheet(_ys_xiao_xiang())
        self.shijianzhou_suofang.setFixedWidth(52)
        self.shijianzhou_suofang.setToolTip(
            f"时间轴放大倍数（{int(SUOFANG_ZUI_XIAO)} ~ {int(SUOFANG_ZUIDA)}）：\n"
            "直接敲数字，或者点上下箭头 / 把鼠标放框上滚轮调"
        )
        self.shijianzhou_suofang.valueChanged.connect(self._shijianzhou_suofang)
        di_bu.addWidget(self.shijianzhou_suofang)
        di_bu.addSpacing(6)

        self.beisu_kuang = QtWidgets.QComboBox()
        for b in BEISU_LIEBIAO:
            self.beisu_kuang.addItem(f"{b:g}", b)
        # 默认必须停在 MO_REN_BEISU，否则会按列表第一项（0.5x）慢速播放
        if MO_REN_BEISU in BEISU_LIEBIAO:
            self.beisu_kuang.setCurrentIndex(BEISU_LIEBIAO.index(MO_REN_BEISU))
        self.beisu_kuang.setStyleSheet(_ys_xiao_xiang())
        self.beisu_kuang.setFixedWidth(BEISU_KUANG_KUAN)
        self.beisu_kuang.currentIndexChanged.connect(self._qiehuan_beisu)
        di_bu.addWidget(self.beisu_kuang)

        self.a_jingyin = _tubiao_anniu(
            B.SP_MediaVolumeMuted, "静音 / 取消静音", self._qiehuan_jingyin
        )
        di_bu.addWidget(self.a_jingyin)
        self.yinliang_tiao = QtWidgets.QSlider(Qt.Horizontal)
        self.yinliang_tiao.setRange(0, 100)
        self.yinliang_tiao.setValue(0 if JINGYIN else self._du_yinliang())
        self.yinliang_tiao.setFixedWidth(90)
        self.yinliang_tiao.setStyleSheet(_ys_huadong_tiao())
        self.yinliang_tiao.valueChanged.connect(self._qiehuan_yinliang)
        di_bu.addWidget(self.yinliang_tiao)

        self.a_dakai = _tubiao_anniu(
            B.SP_DialogOpenButton, "打开其他视频", self._xuan_video
        )
        di_bu.addWidget(self.a_dakai)

        di_zhong.addWidget(xia_pai)
        bu.addWidget(di, 0)

        # ---- 田字布局：时间轴挪到这一列底下时用的握把 + 格子 ----
        # 平时两样都收起来（高度 0），看起来跟老样子一模一样
        self.shipin_xia_gang = ShangXiaGang()
        self.shipin_xia_gang.hide()
        self.shipin_xia_gang.an_xia.connect(self._xialan_an)
        self.shipin_xia_gang.tuo.connect(self._xialan_tuo)
        self.shipin_xia_gang.song_kai.connect(self._xialan_song)
        bu.addWidget(self.shipin_xia_gang, 0)

        self.shipin_xia_qu = QtWidgets.QFrame()
        self.shipin_xia_qu.setMinimumSize(1, 1)
        self.shipin_xia_bu = QtWidgets.QVBoxLayout(self.shipin_xia_qu)
        self.shipin_xia_bu.setContentsMargins(0, 0, 0, 0)
        self.shipin_xia_bu.setSpacing(0)
        self.shipin_xia_qu.setFixedHeight(0)
        self.shipin_xia_qu.hide()
        bu.addWidget(self.shipin_xia_qu, 0)
        self._xialan_qi = None           # 按握把那一刻底下那块的高度
        return mianban

    def _jian_canshu_mianban(self):
        # 右栏 = 选项卡：一组功能占一个标签页，各管各的，互不干扰。
        # 以后加新功能就往这里 addTab，别往老标签里塞东西。
        tabs = QtWidgets.QTabWidget()
        tabs.setTabBar(_JunfenTabBar(tabs))     # 标签均分整条右栏
        tabs.setObjectName("YsgRightTabs")
        # 拖分栏不许被拦：明确写死最小尺寸 1（不写的话 Qt 会拿"里面零件算出来
        # 的最小宽度"当底线，分栏拖到那儿就卡住了）
        tabs.setMinimumSize(1, 1)
        # 先把「字幕编辑」建出来再挂标签：它要跟着时间轴的选中走，
        # 得赶在别的东西开始发信号之前存在。
        bianji = self._jian_zimubianji_tab()
        tabs.addTab(self._jian_yingzimu_tab(), "硬字幕提取")
        tabs.addTab(bianji, "字幕编辑")
        # 上次关窗时停在哪个标签页，这次打开就停哪个（头一回 = 硬字幕提取）
        try:
            ye = int(self._weizhi_peizhi.value(JIEMIAN_TAB_JIAN, 0) or 0)
        except (TypeError, ValueError):
            ye = 0
        if 0 <= ye < tabs.count():
            tabs.setCurrentIndex(ye)
        # 切页时，把上次记下的、属于那一页的分栏位置摆回去
        tabs.currentChanged.connect(self._tab_huan_le)
        self.you_tabs = tabs
        return tabs

    def _jian_yingzimu_tab(self):
        """「硬字幕提取」标签页：推理 / 提取的全部设置 + 时间轴和字幕列表"""
        # 两块面板之间也能拖着改占比
        ce = QtWidgets.QSplitter(Qt.Vertical)
        ce.setHandleWidth(9)
        ce.setChildrenCollapsible(False)
        self.tiqu_ce = ce         # 留着引用：关窗时要记它的分栏位置

        # 上块：实时推理 / 硬字幕提取的所有设置
        shang = QtWidgets.QFrame()
        shang.setObjectName("YsgPanel")
        shang_bu = QtWidgets.QVBoxLayout(shang)
        shang_bu.setContentsMargins(0, 0, 0, 0)
        shang_bu.setSpacing(0)
        self.shezhi_mianban = ShezhiMianban(self)
        self.shezhi_mianban.kaishi_qingqiu.connect(self._kaishi_yunsuan)
        self.shezhi_mianban.tingzhi_qingqiu.connect(self._tingzhi_yunsuan)
        self.shezhi_mianban.kuang_xuan_qingqiu.connect(self._qiehuan_kuang_xuan)
        self.shezhi_mianban.quyu_biangeng.connect(self._shoudao_quyu_bian)
        # ②「不使用遮罩」：勾上 = 画面不把框外压黑（区域照旧留着）
        self.shezhi_mianban.quyu_zhemo_biangeng.connect(
            self.huamian.shezhi_quyu_zhemo
        )
        try:
            self.huamian.shezhi_quyu_zhemo(
                not self.shezhi_mianban.bu_yong_zhemo()
            )
        except Exception:      # noqa
            pass
        self.shezhi_mianban.huamian_jingzhi.connect(
            self._shoudao_huamian_jingzhi
        )
        # ⑨ 文字颜色提取：独立跑，跟 ①~⑧ 那套流程互不干涉
        self.shezhi_mianban.yanse_qingqiu.connect(self._kaishi_yanse_tiqu)
        self.shezhi_mianban.yanse_xuan_qingqiu.connect(
            lambda: self._kaishi_yanse_tiqu(True)
        )
        # ⑨「用颜色设置样式和说话人」：扫颜色 + 括号 -> 分说话人 / 样式
        self.shezhi_mianban.shuohua_qingqiu.connect(self._kaishi_shuohua_fenpei)
        self.huamian.quyu_bian.connect(self._shoudao_kuang_xuan)
        shang_bu.addWidget(self.shezhi_mianban)
        ce.addWidget(shang)

        # 下块：OCR 的时间轴 + 字幕列表
        xia = QtWidgets.QFrame()
        xia.setObjectName("YsgPanel")
        xia_bu = QtWidgets.QVBoxLayout(xia)
        xia_bu.setContentsMargins(0, 0, 0, 0)
        xia_bu.setSpacing(0)
        self.zimu_mianban = ZimuMianban()
        self.zimu_mianban.tiaozheng.connect(self._shoudao_tiaozheng)
        self.zimu_mianban.zimu_qi_tiao.connect(self._shoudao_zimu_qi_tiao)
        self.zimu_mianban.xuan_zhong.connect(self._shoudao_xuan_zhong_zimu)
        self.zimu_mianban.zimu_xiugai.connect(self._shoudao_zimu_xiugai)
        xia_bu.addWidget(self.zimu_mianban)
        ce.addWidget(xia)

        ce.setSizes([460, 240])
        return ce

    def _jian_zimubianji_tab(self):
        """「字幕编辑」标签页：上面字幕列表，下面字幕编辑区

        面板自己就是上下分栏（中间那条能拖着改占比），不用再套一层。
        """
        self.bianji_mianban = ZimuBianjiMianban()
        self.bianji_mianban.xuan_zhong.connect(self._shoudao_xuan_zhong_zimu)
        self.bianji_mianban.xuan_zhong_duo.connect(
            self._shoudao_xuan_zhong_duo
        )
        self.bianji_mianban.tiaozheng.connect(self._shoudao_tiaozheng)
        self.bianji_mianban.zimu_qi_tiao.connect(self._shoudao_zimu_qi_tiao)
        self.bianji_mianban.wenben_gaile.connect(
            self._shoudao_zimu_zhengzai_gai
        )
        self.bianji_mianban.bianji_wancheng.connect(
            self._shoudao_zimu_bianji_wancheng
        )
        self.bianji_mianban.gongju_gaile.connect(self._shoudao_gongju)
        # 调色板里边拖边看：画面上当场换颜色（不写文件）
        self.bianji_mianban.shishi_yanse.connect(self._shoudao_shishi_yanse)
        # 列表里 Alt+↑ / Alt+↓ = 整批挪字幕行（照 AEG 的 Move line up / down）
        self.bianji_mianban.yao_yidong.connect(self._yidong_zimu_hang)
        # 字体面板里鼠标扫过某支字体：画面当场按「只换 \fn 那段名字」的文本重画
        self.bianji_mianban.ziti_yulan.connect(self._shoudao_ziti_yulan)
        self.bianji_mianban.ziti_yulan_qing.connect(
            self._shoudao_ziti_yulan_qing
        )
        return self.bianji_mianban

    # --------------------------------------------------------------
    # 在画面上框选检测区域
    # --------------------------------------------------------------
    def _qiehuan_kuang_xuan(self):
        """面板点了「框选区域」：进/出框选状态都在这里切"""
        if self.huamian.zai_kuang_xuan():
            self.huamian.tingzhi_kuang_xuan()
            self.shezhi_mianban.kuang_xuan_zhuangtai(False)
            return
        if self.huamian.xianshi_chicun() is None:
            QtWidgets.QMessageBox.warning(self, "提示", "视频画面还没准备好")
            return
        self.huamian.kaishi_kuang_xuan()
        self.shezhi_mianban.kuang_xuan_zhuangtai(True)

    def _shoudao_kuang_xuan(self, quyu):
        """在画面上拖完了"""
        self.shezhi_mianban.kuang_xuan_zhuangtai(False)
        if quyu:
            self.shezhi_mianban.shezhi_quyu(quyu)

    def _shoudao_quyu_bian(self, quyu):
        """检测区域变了（面板里改 / 画面上拖完）：四层 / 田字只看框选就跟着换裁剪"""
        self.huamian.shezhi_quyu(quyu)
        if self._si_ceng_kai:
            self.huamian.shezhi_kan_qu(quyu)
        elif getattr(self, "_kan_qu_tianzi", False):
            self.huamian.shezhi_kan_qu(quyu)

    def _huifu_quan_hua(self):
        """画面右键「恢复全画面」：等于「硬字幕提取」页上点「整图」

        框选区域整个去掉（面板文字、ini 里那条一起清），画面显示整幅。
        不用切标签页，在视频上右键就能点到。
        """
        self.shezhi_mianban.shezhi_quyu(None, ji_lishi=False)
        self.shezhi_mianban.quyu_biangeng.emit(None)
        self.shezhi_mianban.zhuangtai_shezhi("已恢复全画面（框选去掉）")

    def _huifu_kuang_xuan(self):
        """画面右键「恢复框选区域」：把上一次框过的区域重新套上

        取的是区域历史第一条（点「整图」不会把历史擦掉），所以框过就总能找回来。
        换过分辨率不一样的片子时钳到画面范围内，放不下就不动。
        """
        qu = self.shezhi_mianban.zuijin_quyu()
        if not qu:
            self.shezhi_mianban.zhuangtai_shezhi("还没框选过区域")
            return
        vw = int(self.zhen_kuan or 0)
        vh = int(self.zhen_gao or 0)
        x, y, w, h = (int(v) for v in qu)
        if vw > 0 and vh > 0:
            w = max(1, min(w, vw))
            h = max(1, min(h, vh))
            x = max(0, min(x, vw - w))
            y = max(0, min(y, vh - h))
            if w < 8 or h < 8:
                self.shezhi_mianban.zhuangtai_shezhi(
                    "上次那块区域放不进这部片子，先重新框一次"
                )
                return
            qu = (x, y, w, h)
        self.shezhi_mianban.shezhi_quyu(qu, ji_lishi=False)
        self.shezhi_mianban.quyu_biangeng.emit(self.shezhi_mianban.quyu)
        self.shezhi_mianban.zhuangtai_shezhi(
            "已恢复上次的框选区域 (%d,%d) %dx%d" % qu
        )

    def _huifu_quyu(self):
        """开视频后把上次用的检测区域套回面板和画面（尺寸对不上就当没有）

        读的是 ini 里记的那一块，不是面板上那份 —— 打开视频时面板的
        shezhi_video 会先把区域清成"全画面"（它以为换片子了），那份已经没了。
        """
        try:
            qu = self.shezhi_mianban.quyu_baocun()
        except Exception as cuowu:      # noqa
            logger.warning(f"视频工作台：读上次的检测区域失败 {cuowu}")
            return
        if not qu:
            return
        vw = int(self.zhen_kuan or 0)
        vh = int(self.zhen_gao or 0)
        if vw <= 0 or vh <= 0:
            return
        try:
            x, y, w, h = (int(v) for v in qu)
        except (TypeError, ValueError):
            return
        if x < 0 or y < 0 or w < 8 or h < 8 or x + w > vw or y + h > vh:
            # 换了一部分辨率不一样的片子：老区域放不下，这次先当没有
            # （ini 里那条不动，等下次开原来那部片子还能接着用）
            logger.info(
                f"视频工作台：上次的区域 ({x},{y}) {w}x{h} 放不进 {vw}x{vh}，不套用"
            )
            return
        self.shezhi_mianban.shezhi_quyu((x, y, w, h), ji_lishi=False)
        self.huamian.shezhi_quyu((x, y, w, h))
        if getattr(self, "_kan_qu_tianzi", False):
            self.huamian.shezhi_kan_qu((x, y, w, h))
        self.shezhi_mianban.zhuangtai_shezhi(
            f"沿用上次的检测区域 ({x},{y}) {w}x{h}"
        )

    def _jian_shijianzhou_mianban(self):
        kuang = QtWidgets.QFrame()
        kuang.setObjectName("YsgTimeline")
        bu = QtWidgets.QVBoxLayout(kuang)
        bu.setContentsMargins(0, 0, 0, 0)
        bu.setSpacing(0)

        self.shijianzhou = ShijianZhou()
        # 「创建字幕块后选中字幕块」：上次勾没勾（头一回 = 不勾，老样子），
        # 勾了右键菜单里再改会即时写回 ini
        self.shijianzhou.xinjian_xuanzhong = self._du_kaiguan(
            JIEMIAN_XINJIAN_XUANZHONG, False
        )
        self.shijianzhou.xinjian_xuanzhong_gai.connect(self._gai_xinjian_xuanzhong)
        self.shijianzhou.tiaozheng.connect(self._shoudao_tiaozheng)
        self.shijianzhou.tuo_kaishi.connect(self._tuo_bofangtou_kaishi)
        self.shijianzhou.tuo_jieshu.connect(self._tuo_bofangtou_wancheng)
        self.shijianzhou.xuan_zhong.connect(self._shoudao_xuan_zhong_zimu)
        self.shijianzhou.shuangji_zimu.connect(self._shoudao_shuangji_zimu)
        self.shijianzhou.zimu_tuo.connect(self._shoudao_zimu_tuo)
        self.shijianzhou.shanchu_zimu.connect(self._shoudao_zimu_shanchu)
        self.shijianzhou.shanchu_kong.connect(self._shan_kong_zi_mu)
        self.shijianzhou.hebing_zimu.connect(self._shoudao_zimu_hebing)
        self.shijianzhou.shitu_bian.connect(self._shuaxin_shitu_tiao)
        self.shijianzhou.yin_hang_bian.connect(self._shuaxin_huamian_zimu)
        self.shijianzhou.shuohua_fen_gui.connect(self._shoudao_shuohua_fen_gui)
        self.shijianzhou.yangshi_fen_gui.connect(self._shoudao_yangshi_fen_gui)
        self.shijianzhou.meitiao_fen_gui.connect(self._shoudao_meitiao_fen_gui)
        self.shijianzhou.hebing_gui.connect(self._shoudao_hebing_gui)
        self.shijianzhou.hebing_xuan_gui.connect(self._shoudao_hebing_dao_gui)
        self.shijianzhou.hebing_zheng_gui.connect(
            lambda x: self._shoudao_hebing_dao_gui(x, zheng_gui=True)
        )
        self.shijianzhou.jianbian_zi.connect(self._shoudao_jianbian_zi)
        # 右键「保存字幕」子菜单：只存子菜单挑的那条轨（或全部轨道）
        self.shijianzhou.cun_zimu_gui.connect(self._cun_zimu_gui)
        self.shijianzhou.qingkong_wenben.connect(self._qing_kong_wenben)
        self.shijianzhou.fangxiang_jian.connect(self._fangxiangjian_tiaobu)
        self.shijianzhou.j_qu_gai.connect(self._j_qu_gai_ms)
        self.shijianzhou.j_qu_tuo.connect(self._j_qu_yu_biao)
        self.shijianzhou.zimu_nuo.connect(self._shoudao_zimu_nuo)
        self.shijianzhou.xiayitiao.connect(self._shoudao_xiayitiao)
        self.shijianzhou.fuzhi_kuai.connect(self._shoudao_kuai_fuzhi)
        self.shijianzhou.zhantie_kuai.connect(self._shoudao_kuai_zhantie)
        self.shijianzhou.kuang_xuan.connect(self._shoudao_kuang_xuan_kuai)
        self.shijianzhou.qiepian.connect(self._qiepian_yi_shijianzhou)
        self.shijianzhou.qiepian_shezhi.connect(self._qiepian_shezhi_kuang)
        self.shijianzhou.kuai_jiange.connect(self._kai_kuai_jiange)
        # 「锁定代码」：字幕编辑区那边一开关，时间轴上的块跟着只摆台词
        self.bianji_mianban.suoding_gaile.connect(
            self.shijianzhou.shezhi_suoding_daima
        )
        self.shijianzhou.shezhi_suoding_daima(self.bianji_mianban.suoding())
        # ⑨ 取色：点在字幕块上右键 = 提取选中那几块；空白处右键 = 批量
        # 右键进来的都要弹进度框（人没盯面板，得有个框当反馈）
        self.shijianzhou.yanse_xuan.connect(
            lambda mu: self._kaishi_yanse_tiqu(True, mu, True)
        )
        self.shijianzhou.yanse_quan.connect(
            lambda: self._kaishi_yanse_tiqu(False, None, True)
        )
        # 空白处右键「用颜色设置样式和说话人」-> 跟面板⑨那个按钮同一条路
        self.shijianzhou.shuohua_fenpei.connect(self._kaishi_shuohua_fenpei)
        self.shijianzhou.yangshi_kuai_yanse.connect(
            self._yong_yangshi_she_kuai_yanse
        )
        # 上次勾的「预览切片点」状态从 ini 里捡回来（重启后不用重勾）
        _qiepian_jiu = self._qiepian_du_peizhi()
        self.shijianzhou.qiepian_yulan_shezhi(
            bool(_qiepian_jiu.get("yulan")), _qiepian_jiu
        )
        # 时间轴能拿键盘焦点：点它之后空格 / 方向键 / 回车才落到这儿
        self.shijianzhou.setFocusPolicy(Qt.StrongFocus)
        # 时间轴 + 右侧的竖向滚动条（轨道多了往下滚）
        zhou_hang = QtWidgets.QWidget()
        zhou_bu = QtWidgets.QHBoxLayout(zhou_hang)
        zhou_bu.setContentsMargins(0, 0, 0, 0)
        zhou_bu.setSpacing(0)
        zhou_bu.addWidget(self.shijianzhou, 1)
        self.shijianzhou_hang_tiao = QtWidgets.QScrollBar(Qt.Vertical)
        self.shijianzhou_hang_tiao.setObjectName("YsgShijianZhouTiao")
        self.shijianzhou_hang_tiao.setFixedWidth(10)
        # 值 = 第几行：一格一步就是一行，只停在整行上
        self.shijianzhou_hang_tiao.setRange(0, 0)
        self.shijianzhou_hang_tiao.setSingleStep(1)
        self.shijianzhou_hang_tiao.setPageStep(1)
        self.shijianzhou_hang_tiao.setVisible(False)
        self.shijianzhou_hang_tiao.valueChanged.connect(self._gundong_guidao)
        zhou_bu.addWidget(self.shijianzhou_hang_tiao, 0)
        bu.addWidget(zhou_hang, 1)

        self.shijianzhou_tiao = QtWidgets.QScrollBar(Qt.Horizontal)
        self.shijianzhou_tiao.setObjectName("YsgShijianZhouTiao")
        self.shijianzhou_tiao.setFixedHeight(10)
        self.shijianzhou_tiao.setRange(0, 1000)
        self.shijianzhou_tiao.setValue(0)
        self.shijianzhou_tiao.setEnabled(False)
        self.shijianzhou_tiao.valueChanged.connect(self._shijianzhou_pingyi)
        bu.addWidget(self.shijianzhou_tiao, 0)
        # 整块留着给外面搬：默认在窗口最下方，也能跟「字幕列表」换位置
        self.shijianzhou_kuang = kuang
        return kuang

    # --------------------------------------------------------------
    # 打开 / 关闭视频
    # --------------------------------------------------------------
    def _geng_xin_biaoti(self):
        """窗口标题：视频工作台 - 视频名 - 字幕名

        字幕还没打开 / 还没另存过就只显示视频名。
        """
        bu = ["视频工作台"]
        if self.lujing:
            bu.append(osp.basename(self.lujing))
        if self.zimu_wenjian:
            bu.append(osp.basename(self.zimu_wenjian))
        self.setWindowTitle(" - ".join(bu))

    def dakai(self, lujing, bao_liu_zimu=False):
        """换片子

        bao_liu_zimu：换片时把窗口里已经有的字幕留着（"只开了字幕"的窗口
        再把视频挂上来就走这条 —— 字幕是专门配好才拖视频进来的，清掉等于
        白干）。原来就开着片子时不算"加视频"，照老规矩清空。
        """
        if not lujing or not osp.isfile(lujing):
            QtWidgets.QMessageBox.warning(self, "提示", "视频文件不存在")
            return False

        # 换片前把这份字幕整个记住：数据 / 轨位 / 每行样式说话人 / ASS 结构 /
        # 打开的是哪个文件 —— 清空那段过去以后原样挂回来
        jiu_zimu, jiu_gui, jiu_fu = [], [], []
        jiu_ass, jiu_zw, jiu_zg = None, "", ""
        jiu_gai, jiu_shange = False, None
        jiu_ms = 0
        if bao_liu_zimu:
            jiu_ms = int(self._bofang_ms)
            jiu_zimu = [
                (int(q), int(z), str(w))
                for q, z, w in self.zimu_mianban.zimu_liebiao()
            ]
            if jiu_zimu:
                jiu_gui = [
                    int(self.shijianzhou.zimu_hang(i))
                    for i in range(len(jiu_zimu))
                ]
                fu = self._zimu_fu_ji
                if len(fu) != len(jiu_zimu):
                    fu = self._zimu_fujia(jiu_zimu)
                jiu_fu = [dict(x or {}) for x in fu]
                jiu_ass = self._ass_yuan
                jiu_zw = self.zimu_wenjian
                jiu_zg = self.zimu_geshi
                jiu_gai = self._zidong_gai_dong
                jiu_shange = self._zidong_shange

        self._guanbi_video()
        self.lujing = lujing
        self._geng_xin_biaoti()

        cap = cv2.VideoCapture(lujing)
        if not cap.isOpened():
            cap.release()
            QtWidgets.QMessageBox.warning(
                self, "提示", f"打不开这个视频：\n{osp.basename(lujing)}"
            )
            logger.error(f"视频工作台：打不开视频 {lujing}")
            return False
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.zong_zhen = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.zhen_kuan = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.zhen_gao = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        cap.release()
        # 让取帧线程按画面区的实际显示尺寸缩放，主线程就不必每帧做大图缩放
        self.huamian.shezhi_shipin_chicun(self.zhen_kuan, self.zhen_gao)
        # 换视频了：退出框选、先把画面上的旧区域清掉
        self.huamian.tingzhi_kuang_xuan()
        self.huamian.shezhi_quyu(None)
        if getattr(self, "_kan_qu_tianzi", False):
            # 新片子还没套区域，先别拿上一部的裁剪尺寸往上套
            self.huamian.shezhi_kan_qu(None)
        # 上次用的那块检测区域等 shezhi_video 之后才套 —— 它会把区域清成"全画面"
        self.shezhi_mianban.kuang_xuan_zhuangtai(False)

        if self.fps <= 0:
            self.fps = 30.0
        if self.zong_zhen <= 0:
            self.zong_zhen = int(round(self.fps * 1))
        self.shichang_ms = int(round(self.zong_zhen / self.fps * 1000))

        self.jindu_tiao.shezhi_shichang(self.shichang_ms)
        self.jindu_tiao.shezhi_bofangtou(0)
        self.shijianzhou.shezhi_shichang(self.shichang_ms)
        self.shijianzhou.shezhi_fps(self.fps)
        self.shijianzhou.shezhi_shipin_lujing(lujing)   # 缩略图按这一部片子抽
        self.bianji_mianban.shezhi_fps(self.fps)
        self.shijianzhou.shezhi_bofangtou(0)
        self.shijianzhou.qingkong_bofang()
        self.shijianzhou.shezhi_bo_tishi("正在解析音频…")
        # 放大倍数：上次拖到多少就用多少（头一回 ×15，×1 会把整条视频塞进屏里，
        # 字幕块缩成指甲盖大小看不清）
        self.shijianzhou.shezhi_beishu(self._suofang_qishi(), 0)
        self._shuaxin_shitu_tiao()

        if self.yinpin is not None:
            self.yinpin.setVolume(
                0 if JINGYIN else int(self.yinliang_tiao.value())
            )

        self._qidong_duqu()

        # 后台解音轨画波形
        self.shijianzhou.zhunbei_bofang(
            int(self.shichang_ms / max(1, BO_HAO_MIAO)) + 64
        )
        self.bo_xiancheng = _BofangXiancheng(lujing, self)
        self.bo_xiancheng.kuaijie.connect(self._shoudao_bofang)
        self.bo_xiancheng.jieshu.connect(self._bo_jieshu)
        self.bo_xiancheng.start()

        _shezhi_tubiao(self.a_bofang, QtWidgets.QStyle.SP_MediaPlay)
        self._shuaxin_jingyin_tubiao()
        self.zhengzai_bofang = False
        self._shuaxin_anniu()

        # 通知右侧两块面板 + 清掉上一部视频的框和字幕块
        self.shezhi_mianban.shezhi_video(
            lujing, self.fps, self.zhen_kuan, self.zhen_gao, self.zong_zhen
        )
        # 面板"换片子"刚把区域清成全画面（它不知道我们记着上次那块）：
        # 等它清完再把上次的区域套回面板和画面。放不进这部片子就当没有。
        # 这一步必须排在 shezhi_video 后面 —— 排在前面会被它清掉，
        # 重启后右键菜单里「四层布局 / 隐藏选区框」就一直是灰的。
        self._huifu_quyu()
        # 四层布局还开着：跟着新区域重新裁（没区域就回到整幅）
        if self._si_ceng_kai:
            self.huamian.shezhi_kan_qu(self.huamian.quyu())
        self.zimu_mianban.qingkong()
        self._chexiao_qingkong()
        self.zimu_mianban.shezhi_shichang(self.shichang_ms)
        self.shijianzhou.qingkong_zimu()
        self._shezhi_bianji_zimu([])
        self.huamian.qingkong_kuang()
        # 字幕整个换了一批：上一份打开 / 另存过的文件不能再当 Ctrl+S 的目标
        self.zimu_wenjian = ""
        self.zimu_geshi = ""
        self._ass_yuan = None
        self._zidong_gai_dong = False
        self._zidong_shange = None
        # 换片前那份字幕挂回来：数据 / 轨位 / 每行样式说话人 / 原文件全照旧。
        # 时间轴比字幕短就往后撑到字幕结尾（不然超出去那截块看不见）。
        if jiu_zimu:
            jie = max(int(z) for _q, z, _w in jiu_zimu)
            if jie + 1000 > self.shichang_ms:
                self.shichang_ms = jie + 1000
                self.zong_zhen = max(
                    1, int(round(self.shichang_ms / 1000.0 * self.fps))
                )
                self.jindu_tiao.shezhi_shichang(self.shichang_ms)
                self.shijianzhou.shezhi_shichang(self.shichang_ms)
            self.zimu_mianban.shezhi_zimu(jiu_zimu)
            for i, ge in enumerate(jiu_fu):
                self.zimu_mianban.shezhi_hang_fu(i, ge)
            self.zimu_mianban.shezhi_shichang(self.shichang_ms)
            self.zimu_mianban.shezhi_xuan_zhong(-1)
            self.shijianzhou.shezhi_zimu(jiu_zimu)
            self.shijianzhou.shezhi_hang(
                [(i, h) for i, h in enumerate(jiu_gui)]
            )
            self.shijianzhou.shezhi_xuan_zhong(-1)
            self._shezhi_bianji_zimu(jiu_zimu, -1)
            self._shuaxin_zimu_tiao()
            self.zimu_wenjian = jiu_zw
            self.zimu_geshi = jiu_zg
            self._ass_yuan = jiu_ass
            self._zidong_gai_dong = jiu_gai
            self._zidong_shange = jiu_shange
            self._geng_xin_biaoti()
            # 播放头回到挂视频之前那个位置（无痛加载）：界面当场跟过去，
            # 画面等片子载入完自己定位过去 —— 载入期间 mpv 不收 seek，
            # MpvBofang 会把这次定位攒着（_dai_dingwei），载入完立刻发出去
            if jiu_ms > 0:
                self._tiaozheng_zhen(
                    _ms_zhen(jiu_ms, self.fps), jingque=True
                )
            self.shezhi_mianban.zhuangtai_shezhi(
                f"已加上视频 · 原字幕 {len(jiu_zimu)} 条保留"
            )
        logger.info(
            f"视频工作台：已打开 {lujing}  "
            f"{self.zhen_kuan}x{self.zhen_gao} {self.fps:.3f}fps "
            f"{self.zong_zhen}帧"
        )
        return True

    def dakai_zimu_kong(self, zimu_men):
        """只开字幕、不开片子：时间轴按字幕铺开，画面区留黑

        拖进来的全是字幕（没有视频）时走这条。没有片子就没有真实帧率，按
        30 帧算（AEG 新建字幕文件也是 30）；时长取最后一条字幕的结尾再留
        5 秒尾巴、最少 30 秒 —— 够看到整条时间轴，后面想加块也有地方。
        播放那几个键由 _shuaxin_anniu 按 lujing 自动变灰（没片子按不动）。
        """
        men = [lu for lu in (zimu_men or []) if lu and osp.isfile(lu)]
        if not men:
            return False
        # 先量一遍：所有字幕里最晚的那个结尾
        jie_wei = 0
        for lu in men:
            try:
                for _q, z, _w in _du_zimu_wenjian(lu):
                    jie_wei = max(jie_wei, int(z))
            except OSError as cuowu:
                logger.warning(f"视频工作台：读不了字幕 {lu}（{cuowu}）")

        self._guanbi_video()
        self.lujing = ""
        self.fps = 30.0
        # 没片子也得给画面一个"虚拟尺寸"：画面里那层字幕是按这块矩形铺的，
        # 宽高是 0 的话整层直接不画（_zimu_ceng 判 mubiao 太小时就返回），
        # 视频区就只剩一片黑。拿 ASS 的默认基准当虚拟画面，字幕照常叠上去。
        self.zhen_kuan, self.zhen_gao = (
            int(HUA_ZIMU_JIZHUN[0]),
            int(HUA_ZIMU_JIZHUN[1]),
        )
        self.huamian.shezhi_shipin_chicun(self.zhen_kuan, self.zhen_gao)
        self.shichang_ms = max(30000, jie_wei + 5000)
        self.zong_zhen = max(
            1, int(round(self.shichang_ms / 1000.0 * self.fps))
        )

        self.jindu_tiao.shezhi_shichang(self.shichang_ms)
        self.jindu_tiao.shezhi_bofangtou(0)
        self.shijianzhou.shezhi_shichang(self.shichang_ms)
        self.shijianzhou.shezhi_fps(self.fps)
        self.shijianzhou.shezhi_shipin_lujing("")   # 没片子：缩略图条不占地方
        self.bianji_mianban.shezhi_fps(self.fps)
        self.shijianzhou.shezhi_bofangtou(0)
        self.shijianzhou.qingkong_bofang()
        self.shijianzhou.shezhi_bo_tishi("只开了字幕，没有视频 / 波形")
        self.shijianzhou.shezhi_beishu(self._suofang_qishi(), 0)
        self._shuaxin_shitu_tiao()
        self.zhengzai_bofang = False
        self._shuaxin_anniu()
        self.huamian.qingkong()
        self.huamian.qingkong_kuang()
        self.huamian.shezhi_zimu([])
        self._geng_xin_biaoti()

        if not self._jiazai_zimu_lu(men[0]):
            return False
        # 多份一块拖进来：第几份就落第几轨，一份一行分得清
        for k, lu in enumerate(men[1:], start=1):
            self._zhuijia_zimu_lu(lu, gui=k)
        logger.info(
            f"视频工作台：只开字幕（无视频）{len(men)} 份，共 {self.shichang_ms}ms"
        )
        return True

    def _guanbi_video(self):
        self.xianshi_dingshi.stop()
        self.tuo_dingshi.stop()
        self._tuo_bt_zhong = False
        self._tuo_dingwei_zhen = None
        # 模型还在后台加载：标记取消，加载完别再去碰已经清空的界面
        if self._jiazai_xc is not None and self._jiazai_xc.isRunning():
            self._jiazai_quxiao = True
        # 先停推理，再停取帧（顺序反了的话，推理槽位里还会留着一帧没主的图）
        if self.yunsuan is not None:
            self.yunsuan.tingzhi()
            if not self.yunsuan.isRunning():
                self.yunsuan = None
        self.chuliqi = None
        self.yunsuan_moshi = ""
        self._tingzhi_tuili_qu()
        if self.duqu is not None:
            self.duqu.tingzhi()
            self.duqu = None
        if self.bo_xiancheng is not None:
            self.bo_xiancheng.tingzhi()
            self.bo_xiancheng = None
        self.mpv.zanting()
        self.zhengzai_bofang = False
        self.huamian.qingkong()
        self.huamian.qingkong_kuang()
        self.huamian.tingzhi_kuang_xuan()
        self.huamian.shezhi_kan_qu(None)   # 片子关了，裁剪跟着撤掉
        self._kan_qu_tianzi = False        # 片子都关了，「只看框选区域」也归零
        # 换片子 / 关窗口：字幕块和画面下方那条都清掉
        self.zimu_mianban.qingkong()
        self._chexiao_qingkong()
        self.shijianzhou.qingkong_zimu()
        self._shezhi_bianji_zimu([])
        self.zimu_wenjian = ""
        self.zimu_geshi = ""
        self._ass_yuan = None
        self._zidong_gai_dong = False
        self._zidong_shange = None
        self._zimu_hua_ji = None
        self._zimu_pei_ji = []
        self._zimu_fu_ji = []
        self._fu_wai = {}
        self.huamian.shezhi_zimu([])
        self._bofang_ms = 0
        self._mubiao_zhen = None
        self._zimu_tiao_wen = None
        if hasattr(self, "zimu_tiao"):
            self.zimu_tiao.setText("")
            self.zimu_tiao.setToolTip("")
        self.shezhi_mianban._suoding(False)

    def _shoudao_bofang(self, ge_hao, mx, mn):
        """波形解码线程送来的每一段包络"""
        self.shijianzhou.tianjia_bofang(ge_hao, mx, mn)

    def _bo_jieshu(self, cuowu):
        if cuowu:
            logger.warning(f"视频工作台：波形解析失败（{cuowu}）")
            self.shijianzhou.shezhi_bo_tishi(f"没有波形：{cuowu}")
        else:
            logger.info("视频工作台：波形解析完成")
            self.shijianzhou.shezhi_bo_tishi("")

    def _qidong_duqu(self):
        """把片子交给 mpv：解码 / 声音 / 定位 / 时钟全归它"""
        if self.mpv.h is None:
            logger.error(
                f"视频工作台：没有播放内核，播不了（{_MPV_JIAZAI_CUO}）"
            )
            return
        # 渲染上下文必须先建好，不然后面 mpv 会自己去开窗口
        self.huamian.zhunbei_mpv()
        if self.mpv.dakai(self.lujing):
            self.mpv.fps = float(self.fps or 30.0)
            self.mpv.shezhi_beisu(self.beisu)
            self.duqu = self.mpv      # 外面那些 if self.duqu is None 的判断照旧好使
            self._daowei_bao = False
            self.xianshi_dingshi.start()
            # 渲染上下文这会儿建好了：上次要是把视频区域藏着，现在才真的能藏
            QtCore.QTimer.singleShot(0, self._ying_ceng_cang)
        else:
            logger.error(f"视频工作台：播放内核载入失败 {self.lujing}")

    def _tongbu_suo_dao(self):
        """把画面区该显示的尺寸告诉取帧线程（缩放由线程做，主线程只负责贴图）"""
        if self.duqu is None:
            return
        if self._ceng_cang.get("shipin"):
            return              # 画布收起来了：尺寸是 0，别把取帧线程带偏
        self.duqu.suo_dao = self.huamian.xianshi_chicun()

    def _he_huamian_gao(self):
        """画面多大，左边那一列就只留多大 —— 左右不留黑边

        左边整列都是画面（从顶拉到底），画面是等比居中贴的：这一列比画面宽，
        左右就各多出一条黑边。这里按画面自己的比例把「画面列的宽度」收一收，
        省出来的宽度自动落到右边那一套（选项卡 + 时间轴）上。
        只管收窄，从不主动加宽 —— 加宽要占右栏的地方，那得你自己拖。

        只有画面变高 / 换了别的片子（算出来的宽度变了）时才动手；你自己拖过
        左右分栏就再也不自动调（听你的）。这里只算，动手统一交给定时器。
        """
        if self._zuoyou_duoguo:
            return              # 左右大分栏你自己拖过：听你的，不自动贴合
        if self._duli_chuang is not None:
            return              # 画面拆到独立窗口了：这一列的尺寸跟它不搭界
        if self._ceng_cang.get("shipin"):
            return              # 视频区域收起来了：这一列没内容，不用再贴合
        if getattr(self, "_si_ceng_kai", False):
            return              # 四层布局：画面占满整宽，没有左右分栏可收
        if self._tianzi_youxiao():
            # 田字：左边那一列里还摞着时间轴，按画面比例自动收宽会带着时间轴
            # 一起变窄 —— 拖上下握把时看着就是"左边跟着动"，所以这儿不贴
            return
        if getattr(self, "zuo_you", None) is None:
            return
        yuan = self.huamian.yuan_chicun()
        gao = self.huamian.height()
        if not yuan or gao <= 8:
            self._he_dai = None
            return
        hua = max(1, int(round(yuan[0] * float(gao) / float(yuan[1]))))
        da_xiao = self.zuo_you.sizes()
        if len(da_xiao) < 2:
            return
        idx = 1 if self._shipin_zai_you else 0     # 视频那一列在第几格
        if hua >= da_xiao[idx]:
            return                          # 贴合出来不比现在窄：不动
        if self._he_sile == (hua, da_xiao[idx]):
            return                          # 这个宽度收不动也放不动，别白排
        self._he_dai = hua
        self._he_jishi.start(0)

    def _shishi_he_gao(self):
        """真去改画面列的宽度（延到下一轮做，不在 resize 里面直接动分栏）"""
        mubiao = self._he_dai
        self._he_dai = None
        if not mubiao or getattr(self, "zuo_you", None) is None:
            return
        da_xiao = self.zuo_you.sizes()
        idx = 1 if self._shipin_zai_you else 0
        if len(da_xiao) < 2 or da_xiao[idx] == mubiao:
            return
        qi = max(0, sum(da_xiao) - mubiao)
        self.zuo_you.setSizes([qi, mubiao] if idx else [mubiao, qi])
        xian = self.zuo_you.sizes()[idx]
        # 分栏没给这个宽度（被最小宽度顶住了）：记下来，别再反复试
        self._he_sile = (mubiao, xian) if xian == da_xiao[idx] else None

    def _qu_zhen_xianshi(self):
        """定时处理 mpv 事件及片尾检测；播放头由新帧回调更新。"""
        if self.mpv.h is None:
            return
        self.mpv.pai_shijian()
        # 画布藏起来之后不画了，mpv 的「出了新帧」回调也就不会来 —— 播放头
        # 改从这儿跟（不然一播画面没了、播放头也不动）
        if self.zhengzai_bofang and self._ceng_cang.get("shipin"):
            if not self._tuo_bt_zhong:
                ms = self.mpv.shijian_ms()
                self._shang_ci_tiaozheng_zhen = None
                self._geng_xin_bofangtou(ms, _ms_zhen(ms, self.fps), hua=False)
        self._kan_deng_bofang()         # 「播当前块」：跳到位了才开播
        self._kan_bo_dao_kuaiwei()      # 「播当前块」：到终点线了收尾
        # 播到结尾：位置得真在尾巴上才算。刚按播放时要是从结尾跳回开头，
        # mpv 的 eof-reached 会晚一拍才翻过来，那会儿位置已经在开头了 ——
        # 拿位置一起卡住，就不会一按播放又被判成"已经播完"。
        if (
            self.zhengzai_bofang
            and self.mpv.daowei_ma()
            and self.shichang_ms > 0
            and self.mpv.shijian_ms() >= self.shichang_ms - 300
        ):
            self._daowei_bao = True
            self._bofang_daowei()
            return

    # --------------------------------------------------------------
    # 播放控制
    # --------------------------------------------------------------
    def _kongge_an_xia(self):
        """按了空格：播放 / 暂停

        焦点在输入框里的话不抢 —— 那儿空格就该是空格。
        """
        zhu = QtWidgets.QApplication.focusWidget()
        if isinstance(
            zhu,
            (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
             QtWidgets.QPlainTextEdit),
        ):
            return
        self._qiehuan_bofang()

    def _qiehuan_bofang(self):
        if self.duqu is None:
            return
        self._bo_dao_ms = None      # 手动按播放 = 一路播下去，不设终点
        self._deng_luo_bofang = False
        if self.zhengzai_bofang:
            self._zanting()
        else:
            self._bofang()

    # --------------------------------------------------------------
    # 独立字幕条的开关
    # --------------------------------------------------------------
    def _du_zimu_tiao_kai(self):
        """上次把画面下方那条独立字幕条开着没（头一回 = 开着）"""
        zhi = self._weizhi_peizhi.value(JIEMIAN_ZIMU_TIAO_JIAN, None)
        if zhi is None:
            return True
        return str(zhi).strip().lower() in ("1", "true", "yes", "on")

    def _du_kaiguan(self, jian, moren):
        """读一个界面开关（存 gongzuotai.ini，跟字幕条开关一处）；头一回用 moren"""
        try:
            zhi = self._weizhi_peizhi.value(jian, None)
        except Exception:  # noqa
            return bool(moren)
        if zhi is None:
            return bool(moren)
        return str(zhi).strip().lower() in ("1", "true", "yes", "on")

    def _cun_kaiguan(self, jian, kai):
        """存一个界面开关"""
        try:
            self._weizhi_peizhi.setValue(jian, bool(kai))
            self._weizhi_peizhi.sync()
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：记录开关失败 {cuowu}")

    def _gai_xinjian_xuanzhong(self, kai):
        """时间轴空白处右键切了「创建字幕块后选中字幕块」-> 记进 ini

        值已经由 ShijianZhou 自己存着了（菜单里打勾用），这儿只管落盘。
        """
        self._cun_kaiguan(JIEMIAN_XINJIAN_XUANZHONG, bool(kai))

    def _qiehuan_zimu_tiao(self, kai):
        """显示 / 隐藏画面下方那条独立字幕；关了就收掉那块地方，视频直接贴着底栏"""
        self.zimu_tiao.setVisible(bool(kai))
        try:
            self._weizhi_peizhi.setValue(JIEMIAN_ZIMU_TIAO_JIAN, bool(kai))
        except Exception:  # noqa
            pass

    def _tab_an_xia(self):
        """按了 Tab：播放 / 暂停

        视频工作台里哪儿按都好使（在字幕编辑框里打字时也一样），
        按键在 eventFilter 里已经被吃掉了，不会变成 Tab 缩进。
        """
        self._qiehuan_bofang()

    def _dangqian_zimu_kuai(self):
        """现在说的是哪一条字幕 -> (开始 ms, 结束 ms)；没有给 None

        编辑页里选中的那条优先（人正对着它改字），其次看时间轴上选中的。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = self.bianji_mianban.dangqian_xu()
        if not (0 <= xu < len(zimu)):
            xuan = self.shijianzhou.xuan_zhong_liebiao()
            xu = xuan[0] if xuan else -1
        if not (0 <= xu < len(zimu)):
            return None
        self._kuai_xu = xu
        return int(zimu[xu][0]), int(zimu[xu][1])

    def _bofang_dangqian_kuai(self):
        """按 ` 或 ~：只把当前这条字幕块播一遍

        照 Aegisub 的 video/play/line（src/video_controller.cpp 第 164 行
        PlayLine）：从块头那一帧起播，播到块尾停住，再按一次还是从块头重播。

            startFrame = FrameAtTime(块头, START);  start_ms = TimeAtFrame(startFrame);
            end_frame  = FrameAtTime(块尾, END) + 1;
            JumpToFrame(startFrame);  播到 end_frame 之前 Stop()

        AEG 那一下是"先跳过去、再开播"，不跳完不开播 —— 我们照做：先暂停、
        跳块头，等这一跳真落地（画面到块头那一帧）再开播。不等的话 mpv 是
        接着老位置往下播的，跳过去那一下的画面后面才出来，看着就是重播时
        先闪一下上一趟停的地方。

        终点线（播到哪停）交给 mpv 自己（属性 end），见
        shezhi_bofang_zhongdian —— 这样它自己停在块尾那一帧上，不会闪。
        """
        if self.duqu is None or self.fps <= 0:
            return
        kuai = self._dangqian_zimu_kuai()
        if kuai is None:
            return
        self._bo_dao_xu = getattr(self, "_kuai_xu", None)
        qi, zhi = kuai
        self._zanting()
        self._bo_dao_ms = int(zhi)      # AEG 的 End：声音到这儿，画面停在块尾帧
        if self.mpv is not None:
            self.mpv.shezhi_bofang_zhongdian(self._bo_dao_ms / 1000.0)
        # 从块头开播：块头是"中点"，认帧得按块头认（不然起手就落到上一帧）
        self._deng_luo_bofang = True
        # 重播一定真跳回块头：把"上回跳到第几帧"的记录抹了。不抹的话，上一遍
        # 就是从这个块头起播的，目标帧一模一样，_tiaozheng_zhen 会当"同一帧
        # 不用再跳"把这一跳吞掉 —— 结果原地不动、mpv 一开播就撞上还没撤的
        # 终点线，看着就是"播一次就播不了第二次"，狂按还会闪出下一行开头。
        self._shang_ci_tiaozheng_zhen = None
        self._shoudao_zimu_qi_tiao(qi)

    def _kan_deng_bofang(self):
        """「播放当前块」等在飞的那一跳落地了就开播（见 _bofang_dangqian_kuai）

        跟 AEG 的 JumpToFrame(startFrame) 一个意思：跳到位了才开始走。
        """
        if not self._deng_luo_bofang:
            return
        if self.mpv is None or not self.mpv.dingwei_luo_di():
            return
        if not self.zhengzai_bofang:
            self._bofang()
        else:
            self._deng_luo_bofang = False

    def _kan_bo_dao_kuaiwei(self):
        """「只播当前块」收尾：mpv 开到终点线自己停了，把这一趟收干净

        照 Aegisub 的 video/play/line（src/video_controller.cpp 第 164 行）：
        开到 end_frame 就 Stop()，画面留在块尾那一帧，**不往回 seek**。
        终点线是 mpv 自己走的（shezhi_bofang_zhongdian），这儿只做三件事：
        撤线、把「在播」状态收掉、播放头那圈归到块尾那一帧的起点。
        画面一下都不动 —— 往回 seek 才会闪出下一行的字幕。
        """
        zhong = self._bo_dao_ms
        if zhong is None or self._deng_luo_bofang:
            return                      # 没划终点线，或者还在等跳到块头（没开播）
        ms = self.mpv.shijian_ms() if self.mpv is not None else 0
        if ms < zhong and self.zhengzai_bofang and self.mpv.zai_bofang():
            return                      # 还没开到终点线，等 mpv 自己停
        self._bo_dao_ms = None
        if self.mpv is not None:
            self.mpv.shezhi_bofang_zhongdian(None)
        if not self.zhengzai_bofang:
            return
        self._zanting()
        # 记一笔：这一停是"播到块尾自己停的"，mpv 那边很可能已经进了 eof 状态。
        # 下次按播放前得先清掉，不然 pause=no 不管用（见 _bofang）
        self._ting_zai_kuaiwei = True
        dao = ms_tou_zhen(zhong, self.fps, wei=True)    # 块尾那一帧
        if _ms_zhen(ms, self.fps) > dao + 1:
            # 越过一帧还多：终点线没拦住它，才挪回块尾那一帧兜底
            self._tiaozheng_zhen(dao, jingque=True)
        else:
            # 正常：画面本来就是块尾那一帧 —— 只把播放头那圈归到这一帧的起点，
            # 画面一下都不动（一动就闪）
            self._geng_xin_bofangtou(_zhen_ms(dao, self.fps), dao, hua=False)
        # 停稳了再按最终这一帧重算画面那层字幕：不重算的话画面上还挂着停下
        # 之前那一笔缓存，等下一打字才按新时刻算，那会儿就成空的了
        self._shuaxin_huamian_zimu()

    def _shezhi_zai_bofang(self, zai):
        """改「在不在播」并告诉时间轴 —— 实时滚动那个开关只在播的时候生效"""
        self.zhengzai_bofang = bool(zai)
        zhou = getattr(self, "shijianzhou", None)
        if zhou is not None:
            zhou.shezhi_zai_bofang(bool(zai))
        # 刚停下：播放中跳过的那两样（补全候选池、工具排）补刷一次，
        # 暂停后上面那排和候选都跟当前这条对得上
        if not zai:
            ban = getattr(self, "bianji_mianban", None)
            if ban is not None and hasattr(ban, "chong_jian_houxuan"):
                try:
                    ban.chong_jian_houxuan()
                except Exception:      # noqa
                    pass
            self._shuaxin_gongju()

    def _bofang(self):
        if self.duqu is None:
            return
        if self.shichang_ms > 0 and self._dangqian_ms() >= self.shichang_ms - 1:
            self._tiaozheng_zhen(0)
        # 「播当前块」播到块尾时，mpv 是把那条 end 线当"文件到此结束"处理的：
        # keep-open 开着，到点就 eof-reached=yes 并且自己暂停。这时候光设
        # pause=no 它不理 —— 画面不动、声音也没有，非得往回 seek 一次才活过来，
        # 这就是"播完当前行再按 Tab 没声"的根子。开播前发现到过结尾，先往回挪
        # 一帧（画面看不出来）把 eof 清掉，再正常播。
        ting_kuaiwei = self._ting_zai_kuaiwei
        self._ting_zai_kuaiwei = False
        if self.mpv is not None and (ting_kuaiwei or self.mpv.daowei_ma()):
            ms = self._dangqian_ms() or int(self._bofang_ms)
            self._tiaozheng_zhen(max(0, _ms_zhen(ms, self.fps) - 1), jingque=True)
        # 不是「只播当前块」这一趟开的播（没有等跳标记），就把上一趟留下的
        # 终点线撤掉，免得 mpv 到那会儿又自己停一回
        if not self._deng_luo_bofang and self.mpv is not None:
            self._bo_dao_ms = None
            self.mpv.shezhi_bofang_zhongdian(None)
        self._deng_luo_bofang = False
        self._mubiao_zhen = None    # 播放中播放头就该跟着帧走，不设守卫
        self._shezhi_zai_bofang(True)
        self._daowei_bao = False
        _shezhi_tubiao(self.a_bofang, QtWidgets.QStyle.SP_MediaPause)
        self.mpv.jixu()

    def _zanting(self):
        # 谁按的暂停都算：把「播当前块」那套收掉（等跳的标记、mpv 那条终点线），
        # 不然下一次开播会被上一趟的终点线拦住
        self._deng_luo_bofang = False
        if self._bo_dao_ms is not None and self.mpv is not None:
            self._bo_dao_ms = None
            self.mpv.shezhi_bofang_zhongdian(None)
        self._shezhi_zai_bofang(False)
        _shezhi_tubiao(self.a_bofang, QtWidgets.QStyle.SP_MediaPlay)
        self.mpv.zanting()

    def _tiaobu_zhen(self, zhen_shu):
        """按钮上的上一帧 / 下一帧：点一下走一帧"""
        if self.duqu is None:
            return
        self._zanting()
        mubiao = max(0, min(self.zong_zhen - 1, self.duqu.zhen_hao() + zhen_shu))
        self._tiaozheng_zhen(mubiao)

    def _fangxiangjian_tiaobu(self, fangxiang):
        """方向键微调播放位置

        按一下走一帧；按住不放（键盘自动重复）越走越快：
        1 帧 -> 2 帧 -> 5 帧 -> 10 帧 -> 20 帧。
        所以"精确对轴"和"大范围快退快进"用同一个键就行。

        累加的基准不能用"视频当前帧号"——定位是后台异步做的，
        帧号更新会慢半拍，连按十下全从同一个旧帧号加 1，
        结果是原地不动。所以记住这一串走到哪儿了，下一下接着走。
        """
        if self.fps <= 0:
            return
        # 没片子（只开了字幕）也照样按帧挪播放头：那条路上只有界面在走，
        # 没有 mpv 要停，跳过暂停那一步就行
        if self.zhengzai_bofang and self.duqu is not None:
            self._zanting()         # 一动就先停下，免得播放和微调抢播放头
        xian = time.perf_counter()
        if (
            self._shangci_fangxiang != fangxiang
            or xian - self._shangci_shike > FANGXIANG_JIAN_GE_MIAO
        ):
            # 换方向了，或者停顿够久：当成新的一串，从当前位置起步
            self._lianxu_cishu = 0
            self._zou_dao_ms = float(self._bofang_ms)
        self._shangci_fangxiang = fangxiang
        self._shangci_shike = xian
        self._lianxu_cishu += 1

        # 连着按得越多，每下迈的步子越大
        if self._lianxu_cishu <= 4:
            bu = 1
        elif self._lianxu_cishu <= 12:
            bu = 2
        elif self._lianxu_cishu <= 24:
            bu = 5
        elif self._lianxu_cishu <= 40:
            bu = 10
        else:
            bu = 20

        # 方向键永远挪播放头（选中字幕块也一样）：打轴时是"选中块 + 一帧帧挪
        # 播放头看硬字幕对不对齐"，对不上就用 E / R 把块的起止帧拉过来。
        # 挪块那套（nuo_xuan_zhong）在这条路上不用了。
        mubiao = self._zou_dao_ms + fangxiang * bu * (1000.0 / self.fps)
        mubiao = max(0.0, min(float(self.shichang_ms), mubiao))
        zhen = _ms_zhen(mubiao, self.fps)
        zhen = max(0, min(max(0, self.zong_zhen - 1), zhen))
        self._zou_dao_ms = float(self._tiaozheng_zhen(zhen))
        if self._j_qu is not None:
            # 按着 J 的时候方向键是"把范围这头拉过来"（照 ARC）：播放头照旧跟着走，
            # 范围另一头跟着播放头长 / 缩，松开 J 就按这个范围建块。
            self._j_qu_gai_ms(self._tou_ms(zhen))

    def _bofang_zhen(self):
        """播放头现在停在第几帧（照 AEG：帧号才是准的，毫秒只是显示形式）

        mpv 报上来的毫秒按 AEG 的 EXACT 认回帧号（见 _ms_zhen）。
        """
        return _ms_zhen(self._bofang_ms, self.fps)

    def _zhen_kuang(self, zhen, wei=False):
        """第 zhen 帧的块头 / 块尾毫秒（照 AEG 的 TimeAtFrame）

        取的是本帧与邻帧的**中点**，不是本帧的起点：
          · 块尾压在帧起点上时，画面字幕的 [开始, 结束) 半开区间正好把这一帧
            关在外面 —— 界面上写着 1429，画面到 1428 就没了（差一帧的老毛病）。
          · 取中点，块尾跟下一块的块头就是同一个值，接连的块严丝合缝；
          · ASS 文件只存厘秒（10 毫秒），贴在中点上存一次读回来也还是同一帧。
        具体怎么算见 video_infer_panel 的 zhen_tou_ms。

        wei=False 给块头（本帧与上一帧的中点），wei=True 给块尾。
        """
        if zhen is None:
            zhen = self._bofang_zhen()
        ms = zhen_tou_ms(zhen, self.fps, wei)
        return 0 if ms is None else int(ms)

    def _tou_ms(self, zhen=None):
        """第 zhen 帧当块头用的毫秒；zhen 不给就用播放头停的那一帧"""
        return self._zhen_kuang(zhen, wei=False)

    def _wei_ms(self, zhen=None):
        """第 zhen 帧当块尾用的毫秒；zhen 不给就用播放头停的那一帧"""
        return self._zhen_kuang(zhen, wei=True)

    def _dazhou_an(self, dongzuo):
        """Q / W / E / R / A / D / T 打轴：对选中的字幕块生效（多选就是一批）

        Q 播放头 -> 块开始帧（多条时按最早那个块头）；W 播放头 -> 块结束帧
        （多条时按最晚那个块尾）；
        E 块开始 <- 播放头；R 块结束 <- 播放头；
        A 块尾贴下一块块头；D 块头贴上一块块尾；
        T 下一块块头贴到本块块尾（A 的镜像：A 挪本块的尾巴，T 挪下一块的头）。
        """
        if self.duqu is None or self.fps <= 0:
            return
        zimu = self.shijianzhou.zimu_liebiao()
        xuan = [
            x for x in self.shijianzhou.xuan_zhong_liebiao()
            if 0 <= x < len(zimu)
        ]
        if not xuan:
            return
        if dongzuo == "Q":
            self._zanting()
            # 块里的时间是按 AEG 那套"帧的中点"写的，反查帧号也得按那套认
            self._tiaozheng_zhen(
                ms_tou_zhen(min(int(zimu[x][0]) for x in xuan), self.fps, wei=False)
            )
        elif dongzuo == "W":
            self._zanting()
            self._tiaozheng_zhen(
                ms_tou_zhen(max(int(zimu[x][1]) for x in xuan), self.fps, wei=True)
            )
        elif dongzuo == "E":
            self.shijianzhou.shezhi_kuai_bian(qi_ms=self._tou_ms())
        elif dongzuo == "R":
            self.shijianzhou.shezhi_kuai_bian(zhi_ms=self._wei_ms())
        elif dongzuo in ("A", "D", "T"):
            # 贴边对齐前取一次「块间隔帧」：正数让对齐点往左（更早）几帧，负数
            # 往右（更晚），0 就是贴死。窗口开着改数时先照窗口里的临时值来
            ji = getattr(self, "_jiange_dangqian", None) or _du_kuai_jiange()
            if dongzuo == "A":
                self.shijianzhou.jin_tie(1, ji["a"])
            elif dongzuo == "D":
                self.shijianzhou.jin_tie(-1, ji["d"])
            else:
                self.shijianzhou.tie_xiayikuai_tou(ji["t"])

    def _kai_kuai_jiange(self):
        """时间轴右键「块间隔帧设置」：弹非模态小窗，配 A / D / T 各让开几帧

        窗口开着照样能按 A / D / T 试手感；点「确定」才写进 gongzuotai.ini
        （dazhou/jiange_a、jiange_d、jiange_t 三条；0 就把键抹掉）。
        """
        jiu = getattr(self, "_jiange_chuang", None)
        if jiu is not None:
            jiu.showNormal()
            jiu.raise_()
            jiu.activateWindow()
            return
        dlg = KuaiJiangeDialog(_du_kuai_jiange(), self)
        self._jiange_chuang = dlg
        # 窗口里改数：先让 A / D / T 当场照新值对齐（不写盘，点确定才存）
        dlg.gaile.connect(
            lambda ji: setattr(self, "_jiange_dangqian", dict(ji))
        )
        dlg.baocun.connect(_cun_kuai_jiange)
        dlg.finished.connect(
            lambda _=0: self._guan_kuai_jiange()
        )
        dlg.show()

    def _guan_kuai_jiange(self):
        """块间隔帧窗口关了：临时值作废，A / D / T 回到 ini 里存的那份

        点确定的话 _cun_kuai_jiange 已经把新值写进去了（baocun 在 accept 之前
        发），所以这儿清掉临时值正好读到新值；点取消就回到原来的数。
        """
        self._jiange_chuang = None
        self._jiange_dangqian = None

    def _zai_zimu_liebiao(self, duixiang):
        """这一下按键是不是发生在「字幕列表」（下块那个深色列表）里"""
        lie = getattr(self.zimu_mianban, "liebiao", None)
        if lie is None or not isinstance(duixiang, QtWidgets.QWidget):
            return False
        try:
            return duixiang is lie or lie.isAncestorOf(duixiang)
        except (TypeError, RuntimeError):
            return False

    def _dazhou_liebiao_an(self, dongzuo):
        """焦点在字幕列表里按 Q/W/E/R/A/D：拿列表里选中的那一条打轴

        打轴那套（_dazhou_an）认的是时间轴上选中的块。列表里点一条本来就会
        把时间轴选中带过去，正常两边是同一条；万一不一致（时间轴被别处改过），
        先照列表这条把选中对齐，再走同一套动作。
        """
        lie = self.zimu_mianban.liebiao
        xu = int(lie.currentRow())
        if not (0 <= xu < len(self.zimu_mianban.zimu_liebiao())):
            return
        if self.shijianzhou.xuan_zhong_liebiao() != [xu]:
            # 列表这条已经在时间轴的多选里：保住那一批，别打回单选
            if xu not in self.shijianzhou.xuan_zhong_liebiao():
                self._shoudao_xuan_zhong_zimu(xu)
        self._dazhou_an(dongzuo)

    def _tiaobu(self, ms):
        if self.duqu is None:
            return
        self._zanting()
        mubiao_ms = max(0, min(self.shichang_ms, self._dangqian_ms() + ms))
        zhen = _ms_zhen(mubiao_ms, self.fps)
        self._tiaozheng_zhen(max(0, min(self.zong_zhen - 1, zhen)))

    def _tiaobu_kuai(self, fangxiang):
        """Shift+左 / 右：一次走 5 帧（跟旋钮一格对齐，长距离挪不用按几十下）"""
        if self.fps <= 0:
            return
        self._tiaobu(fangxiang * 5 * (1000.0 / self.fps))

    def _tiaozheng_zhen(self, zhen_hao, yinpin=True, jingque=None):
        """定位到第 zhen_hao 帧；返回吸附到该帧后的毫秒数

        jingque 不给（None）就看是不是正拖着播放头：
          · 拖着 -> 只挪界面，定位先攒着，由 _fa_tuo_dingwei 按节拍交给队列；
          · 别的 -> 立刻交给队列（精确的）。
        松手那一下会补一发精确的（见 _tuo_bofangtou_wancheng）。

        yinpin 是老接口留下的：以前画面和声音分开，拖播放头时要单独把声音
        拦住。现在声音也归 mpv，一次 seek 画面和声音一起走，而且拖动时是
        暂停状态本来就不出声，所以这个参数收下不用。
        """
        if self.duqu is None:
            # 没片子（只开了字幕）：没有 mpv 可定位，界面自己走到那一帧
            return self._gen_xin_weizhi(zhen_hao)
        # 手动挪过位置了，"停在块尾"这个状态就作废（eof 早就被这次 seek 清掉）
        self._ting_zai_kuaiwei = False
        zhen_hao = int(zhen_hao)
        if jingque is not None:
            # 点名要精确（松手那一下 / 打轴）：立刻发
            self.duqu.tiaozheng(zhen_hao, dan_bu=True, jingque=jingque)
            self._shang_ci_tiaozheng_zhen = zhen_hao
        elif self._tuo_bt_zhong:
            # 鼠标正拖着：这儿不发，先攒着。等节拍到点由 _fa_tuo_dingwei 把
            # 最新那个交给队列（队列一次只放一发在飞，落地了才发下一个）
            self._tuo_dingwei_zhen = zhen_hao
        elif zhen_hao != self._shang_ci_tiaozheng_zhen or zhen_hao != self.duqu.zhen_hao():
            # 方向键 / 点一下定位：真跳，同一帧不用重复跳。
            # 「上回跳到这一帧了」那条记录**不能单独作数** —— 播过一遍、单帧
            # 步进、或者那一发定位压根没落地，位置早就不在那一帧了，记录还写
            # 着它，再点那儿就会被当成"同一帧不用跳"把这次定位吞掉：画面一动
            # 不动，只有播放头 / 字幕条跟着界面走（点击时间轴、移动播放头、
            # 勾了画面跟随点字幕列表，显示的都是这个毛病）。
            # 所以还得问一句 mpv 现在真停在哪一帧：两个条件都成立才算"不用跳"
            # （mpv 一收到 seek 就报目标位置，所以刚发出去那一下也认）。
            self.duqu.tiaozheng(zhen_hao, dan_bu=True, jingque=True)
            self._shang_ci_tiaozheng_zhen = zhen_hao
        # 记下"我要的是哪一帧"：等它回来之前，报上来的旧位置不许动播放头
        self._mubiao_zhen = (zhen_hao, time.perf_counter())
        # 界面（播放头 / 时间码 / 画面字幕）立刻跟到鼠标位置，不等画面
        return self._gen_xin_weizhi(zhen_hao)

    def _gen_xin_weizhi(self, zhen_hao):
        """光把界面（播放头 / 时间码 / 画面字幕）挪到这一帧，不给 mpv 发定位

        mpv 单帧步进那条路用：那一帧是 mpv 自己走的，位置它已经挪了，我们
        这边跟上就行。
        """
        zhen_hao = max(0, min(max(0, self.zong_zhen - 1), int(zhen_hao)))
        ms = _zhen_ms(zhen_hao, self.fps)
        self._bofang_ms = ms
        self.shijianzhou.shezhi_bofangtou(ms)
        self.jindu_tiao.shezhi_bofangtou(ms)
        self.shijian_dangqian.setText(_shijian_zhen_wenben(ms, zhen_hao))
        # hua=False：画面上那层字幕这次不换 —— 播放头/时间码立刻跟到鼠标位置，
        # 那层等 mpv 真出帧时由 paintGL 换，两边就同一刻出来（见 _shuaxin_zimu_tiao）。
        # 没片子（只开了字幕）时没有那个"真出帧"，就当场换，视频区才跟着播放头
        # 显示字幕 —— 不然画面区永远停在打开那一刻那一行。
        self._shuaxin_zimu_tiao(hua=self.duqu is None)
        return ms

    def _shoudao_tiaozheng(self, ms):
        zhen = _ms_zhen(ms, self.fps)
        zhen = max(0, min(max(0, self.zong_zhen - 1), zhen))
        # 人自己跳走了：把「播当前块」那套撤掉（等跳的标记 + mpv 那条终点线）。
        # 不撤的话，跳到后面会被那条线拦住；等待中跳走还会落地后自己开播。
        if self._bo_dao_ms is not None or self._deng_luo_bofang:
            self._deng_luo_bofang = False
            self._bo_dao_ms = None
            if self.mpv is not None:
                self.mpv.shezhi_bofang_zhongdian(None)
        # 鼠标正拖着播放头：界面立刻跟到鼠标位置（_tiaozheng_zhen 里做），
        # 给 mpv 的定位则压在 TUO_SEEK_JIAN_GE_MS 的节拍上，一次只发最新的
        # 那个位置；松手那一下才补一发精确的落到鼠标指着的那一帧。
        self._tiaozheng_zhen(zhen, yinpin=not self._tuo_bt_zhong)

    def _shoudao_zimu_qi_tiao(self, ms):
        """跳到某条字幕的开头那一帧（点字幕列表的行 / 点时间轴上的字幕块）

        跟上面那条的区别只在「认帧」：字幕里存的开始时间是**块头** —— 本帧与
        上一帧的中点（写进去时见 zhen_tou_ms，读回来就得按 AEG 的 START 认，
        见 ms_tou_zhen）。要是照播放位置那套 EXACT 认，同一个中点毫秒
        （1429.5）START 给 1430、EXACT 给 1429 —— 列表上写着 1430、点下去
        停在 1429，差的那一帧就是这么来的。
        """
        zhen = ms_tou_zhen(ms, self.fps, wei=False)
        zhen = max(0, min(max(0, self.zong_zhen - 1), zhen))
        dao = self._tiaozheng_zhen(zhen, yinpin=not self._tuo_bt_zhong)
        # 画面里那层字幕立刻按"这条开头那一刻"摆出来，不等 mpv 出帧。
        # 不等的原因：mpv 收到 seek 常常先出新画面、time-pos 还停在旧位置，
        # 等它的帧回调按旧位置算，画面上就还是上一条（查找到了、播放头也到了，
        # 可画面上的字不换）；而且那一发帧回调过去以后就不再补刷。等 mpv 真
        # 落到这一帧时还会再刷一次，两次算出来的是同一个时刻，不会闪。
        # 只在这一路（跳到某条字幕去看）这么做 —— 拖播放头那一路照旧等画面，
        # 免得字幕跑到画面前头。
        self._shuaxin_huamian_zimu(dao)

    def _fa_tuo_dingwei(self):
        """拖动中的节拍：把攒着的最新位置交给定位队列

        指针一秒能挪上百个位置，一个个发 seek 会把 mpv 淹了。这里按节拍看一
        眼，每次只把最新那个交出去，中间滑过的位置一律扔掉。交出去之后由
        MpvBofang 排队 —— 上一发没落地就不发新的，只记最新位置，落地立刻
        补上（见 MpvBofang._pai_tiaozheng）。都是精确到帧的定位。
        """
        if self.duqu is None or not self._tuo_bt_zhong:
            return
        zhen_hao = self._tuo_dingwei_zhen
        self._tuo_dingwei_zhen = None
        if zhen_hao is None or zhen_hao == self._shang_ci_tiaozheng_zhen:
            return
        self.duqu.tiaozheng(zhen_hao, dan_bu=False, jingque=True)
        self._shang_ci_tiaozheng_zhen = zhen_hao

    # --------------------------------------------------------------
    # 鼠标拖播放头（时间轴刻度尺 / 视频下方进度条）
    #   照 Arctime：一按下去，正在播的就立刻停播、声音停；
    #   拖动过程只让画面跟着刷新（不出声）；松手停在原地，
    #   要接着看就再按一次播放 —— 不会自动续播。
    # --------------------------------------------------------------
    def _tuo_bofangtou_kaishi(self):
        """鼠标接管播放头：正在播放就立刻停下（画面改由拖动位置驱动）

        拖动期间主线程的活要尽量少：时间轴只画播放头那一小条、字幕列表的
        上色和滚动先停下 —— 不然鼠标一快，播放头就落在鼠标后头。
        """
        self._tuo_bt_zhong = True
        self._tuo_dingwei_zhen = None
        self.tuo_dingshi.start()
        self.shijianzhou.shezhi_kuaisu_hua(True)
        if self.zhengzai_bofang:
            self._zanting()

    def _tuo_bofangtou_wancheng(self):
        """手松了：把最后一发精确落位交给队列，再恢复正常重绘

        松手这一下要落到鼠标指着的那一帧上。队列要是还有一发在飞，就先排
        上（落地后自动补发，见 MpvBofang._pai_tiaozheng）—— 不硬插进去打断
        它，省得白解一次。字幕列表拖动期间一直没刷，也跟着补一次。
        """
        self._tuo_bt_zhong = False
        self.tuo_dingshi.stop()
        self._tuo_dingwei_zhen = None
        self.shijianzhou.shezhi_kuaisu_hua(False)
        if self.duqu is not None:
            zhen = _ms_zhen(self._bofang_ms, self.fps)
            self._tiaozheng_zhen(zhen, jingque=True)
            self.shijianzhou.shezhi_bofangtou(self._bofang_ms, gensui=False)
        self.bianji_mianban.shezhi_bofang_ms(self._bofang_ms, False)
        self.zimu_mianban.shezhi_bofangtou(self._bofang_ms)
        # 拖动期间没跟的「播放头选中」，松手补一次
        self._bofangtou_xuanzhong_genjin()

    def _qiehuan_beisu(self):
        b = self.beisu_kuang.currentData() or 1.0
        self.beisu = float(b)
        if self.duqu is not None:
            self.duqu.shezhi_beisu(self.beisu)
        if self.yinpin is not None:
            try:
                self.yinpin.setPlaybackRate(self.beisu)
            except Exception:  # noqa
                pass

    def _qiehuan_jingyin(self):
        if self.yinpin is None:
            return
        if self.yinpin.volume() > 0:
            self.yinliang_tiao.setValue(0)
        elif self.yinliang_tiao.value() == 0:
            # 取消静音：回到上次拉到的那个量（不是死板的 70）
            self.yinliang_tiao.setValue(self._du_yinliang())
        self._shuaxin_jingyin_tubiao()

    def _du_yinliang(self):
        """上次拉到多少（0-100）：没记过 / 读不出来就给默认值"""
        pei = getattr(self, "_weizhi_peizhi", None)
        if pei is None:
            return MO_REN_YINLIANG
        try:
            zhi = int(pei.value(JIEMIAN_YINLIANG, MO_REN_YINLIANG))
        except (TypeError, ValueError):
            return MO_REN_YINLIANG
        return max(1, min(100, zhi))

    def _qiehuan_yinliang(self, zhi):
        zhi = max(0, min(100, int(zhi)))
        if self.yinpin is not None:
            self.yinpin.setVolume(zhi)
        self._shuaxin_jingyin_tubiao()
        # 记住音量：下次开软件还是这个。静音（0）不记 —— 那是按了静音键的
        # 临时状态，记下来下次一开就没声，容易以为坏了
        if zhi > 0:
            try:
                self._weizhi_peizhi.setValue(JIEMIAN_YINLIANG, zhi)
            except Exception:      # noqa
                pass

    def _shuaxin_jingyin_tubiao(self):
        jing = self.yinliang_tiao.value() == 0
        _shezhi_tubiao(
            self.a_jingyin,
            QtWidgets.QStyle.SP_MediaVolumeMuted
            if jing
            else QtWidgets.QStyle.SP_MediaVolume,
        )

    def _suofang_qishi(self):
        """时间轴的初始放大倍数：上次关窗时多少就多少，头一回 SUOFANG_MOREN"""
        try:
            bei = float(
                self._weizhi_peizhi.value(JIEMIAN_SUOFANG_JIAN, SUOFANG_MOREN)
            )
        except (TypeError, ValueError):
            bei = SUOFANG_MOREN
        return max(1.0, min(float(SUOFANG_ZUIDA), bei))

    def _shijianzhou_suofang(self, beishu):
        """改缩放数值框（敲数字 / 上下箭头 / 滚轮）-> 改时间轴放大倍数"""
        self.shijianzhou.shezhi_beishu(float(beishu))

    def _shuaxin_shitu_tiao(self):
        """时间轴视图变了 -> 刷新缩放数值框（时间轴内部自己缩放时用）"""
        bei = int(round(self.shijianzhou.beishu()))
        if self.shijianzhou_suofang.value() != bei:
            self.shijianzhou_suofang.blockSignals(True)
            self.shijianzhou_suofang.setValue(bei)
            self.shijianzhou_suofang.blockSignals(False)

        you = bei > 1.001
        self.shijianzhou_tiao.setEnabled(you)
        self.shijianzhou_tiao.blockSignals(True)
        self.shijianzhou_tiao.setPageStep(max(1, int(round(1000.0 / bei))))
        self.shijianzhou_tiao.setValue(
            int(round(self.shijianzhou.shitu_bili() * 1000))
        )
        self.shijianzhou_tiao.blockSignals(False)

        # 轨道几条、一屏能放几条、滚到第几行 —— 竖向滚动条跟着一起刷
        self._shuaxin_hang_tiao()

    def _shijianzhou_pingyi(self, zhi):
        """拖底下滚动条 -> 时间轴左右平移"""
        self.shijianzhou.shezhi_shitu_bili(zhi / 1000.0)

    def _gundong_guidao(self, zhi):
        """拖右边竖滚动条 -> 时间轴上下滚轨道（值就是第几行）"""
        self.shijianzhou.shezhi_hang_gun(zhi)
        self._shuaxin_hang_tiao()

    def _shuaxin_hang_tiao(self):
        """刷新右边那条竖向滚动条：只在轨道一屏放不下时才露出来"""
        tiao = getattr(self, "shijianzhou_hang_tiao", None)
        if tiao is None:
            return
        fan = int(self.shijianzhou.gun_fanwei())
        tiao.blockSignals(True)
        tiao.setRange(0, max(0, fan))
        tiao.setPageStep(max(1, int(self.shijianzhou.kejian_hang_shu())))
        tiao.setValue(min(int(self.shijianzhou.hang_gun()), max(0, fan)))
        tiao.setEnabled(fan > 0)
        tiao.blockSignals(False)
        tiao.setVisible(fan > 0)

    # --------------------------------------------------------------
    # 帧回调
    # --------------------------------------------------------------
    def _shoudao_zhen(self, zhen_rgb, zhen_hao):
        """外面把整张图塞进来（全片扫描时那一帧）——直接贴上去，画面归它

        平时画面是 mpv 自己渲染的，走不到这儿。
        """
        tu = _zhen_tu_huan(zhen_rgb)
        self.huamian.shezhi_zhen(tu)
        ms = _zhen_ms(zhen_hao, self.fps)
        self._geng_xin_bofangtou(ms, zhen_hao)

    def _mpv_huan_zhen(self):
        """mpv 已渲染新帧：播放时同步播放头，随后同步画面字幕。"""
        if self.duqu is None:
            return
        ms = self.mpv.shijian_ms()
        if self.zhengzai_bofang and not self._tuo_bt_zhong:
            zhen = _ms_zhen(ms, self.fps)
            # 位置已经在自己往前走了：上回那条"跳到第几帧"的记录作废 ——
            # 它只挡"原地重复跳同一帧"，可现在位置早不在那一帧了。
            # 不作废的话，播完一遍再点同一条字幕（目标帧跟上次一模一样）
            # 会被当成"同一帧不用再跳"，根本不回头，播放当前行就播不了
            # 第二遍。
            self._shang_ci_tiaozheng_zhen = None
            self._geng_xin_bofangtou(ms, zhen, hua=False)
        elif not self._dao_mubiao_le(ms):
            # 手点 / 查找跳过去的那一下还在路上：这会儿 mpv 常常先出新画面、
            # time-pos 还停在旧位置 —— 照它刷画面字幕，就把"跳过去该显示的那
            # 条"又换回上一条了（点查找下一个：播放头到了、画面里的字不换）。
            # 等它落到要的那一帧再刷。
            return
        self._shuaxin_huamian_zimu(ms)

    def _dao_mubiao_le(self, ms):
        """刚才点的定位落到要的那一帧了没有（没在等定位就算到了）

        到了、或者等太久（定位八成失败）都把守卫撤掉；还在等就说"没到" ——
        那会儿 mpv 报上来的是旧位置，别拿它去算画面字幕。
        """
        mu = self._mubiao_zhen
        if mu is None:
            return True
        if abs(int(_ms_zhen(ms, self.fps)) - int(mu[0])) <= 1:
            self._mubiao_zhen = None
            return True
        if time.perf_counter() - mu[1] > DINGWEI_SHOUWEI_MIAO:
            self._mubiao_zhen = None
            return True
        return False

    def _geng_xin_bofangtou(self, ms, zhen_hao, hua=True):
        """播放头那一圈（时间轴 / 进度条 / 时间码 / 字幕条）按这个位置刷一遍

        定位刚发出去那会儿报上来的还是旧位置：那会儿不许动播放头，不然
        播放头会在"新位置"和"旧位置"之间来回蹦，看着就是抖。
        """
        mu = self._mubiao_zhen
        if mu is not None:
            if abs(int(zhen_hao) - int(mu[0])) <= 1:
                self._mubiao_zhen = None          # 要的那一帧到了，守卫解除
            elif time.perf_counter() - mu[1] <= DINGWEI_SHOUWEI_MIAO:
                return                            # 还在等，这次不理会
            else:
                self._mubiao_zhen = None          # 等太久了（定位失败），别再拦着
        self._bofang_ms = ms
        self.shijianzhou.shezhi_bofangtou(ms)
        self.jindu_tiao.shezhi_bofangtou(ms)
        self.shijian_dangqian.setText(_shijian_zhen_wenben(ms, zhen_hao))
        # 拖播放头的时候不动列表（见 _shuaxin_zimu_tiao 里的说明）
        if not self._tuo_bt_zhong:
            self.zimu_mianban.shezhi_bofangtou(ms)
        self._shuaxin_zimu_tiao(hua=hua)

    def _bofang_daowei(self):
        self._shezhi_zai_bofang(False)
        _shezhi_tubiao(self.a_bofang, QtWidgets.QStyle.SP_MediaPlay)
        self.mpv.zanting()
        logger.info("视频工作台：播放到结尾")

    def _dangqian_ms(self):
        if self.duqu is None:
            return 0
        return self.mpv.shijian_ms()

    def _shijian_wenben(self, ms):
        return _shijian_wenben(ms, self.fps)

    # --------------------------------------------------------------
    # 推理 / 硬字幕提取
    # --------------------------------------------------------------
    def _kaishi_yunsuan(self, paofa):
        """面板点了「开始」：先校验、建目录，再把模型加载丢后台"""
        if self._jiazai_xc is not None and self._jiazai_xc.isRunning():
            return                                  # 模型正在加载，别点两下
        if self.yunsuan is not None and self.yunsuan.isRunning():
            QtWidgets.QMessageBox.information(
                self, "提示", "上一次还在收尾，稍等一下再点"
            )
            return
        self.yunsuan = None
        if not self.lujing:
            QtWidgets.QMessageBox.warning(self, "提示", "先打开一个视频")
            return

        canyu = self.shezhi_mianban.canyu()
        shuchu = canyu.get("shuchu") or ""
        if not shuchu:
            return
        try:
            os.makedirs(shuchu, exist_ok=True)
            # 上一轮留下的图和 JSON 先清了，这一轮重新生成 ——
            # 不清就会一轮一轮往上堆（试一次多几百上千个文件）
            qing_kong_shuchu(shuchu)
        except OSError as cuowu:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"建不了输出目录：\n{cuowu}"
            )
            return

        # 模型初始化要好几秒。放主线程会把界面整个冻住，
        # 所以丢后台加载，加载完（_moxing_jiazai_wan）才真正开跑。
        self._kaishi_paofa = paofa
        self._kaishi_canyu = canyu
        self._jiazai_quxiao = False
        self.shezhi_mianban._suoding(True)          # 按钮变「停止」，加载期间能取消
        self.shezhi_mianban.zhuangtai_shezhi("正在加载模型…")
        self._jiazai_xc = _JiazaiMoxingXiancheng(self, canyu, self)
        self._jiazai_xc.jiazai_wan.connect(self._moxing_jiazai_wan)
        self._jiazai_xc.start()

    def _moxing_jiazai_wan(self, moxing, ocr_moxing, leibie_id, leibie_ming,
                           cuowu):
        """模型加载完了（后台线程发回来的）——从这里开始才是真的跑"""
        if self._jiazai_quxiao:
            # 加载期间点了停止 / 关了窗口：东西丢掉，界面别再碰
            self._jiazai_quxiao = False
            return
        if cuowu:
            QtWidgets.QMessageBox.warning(self, "提示", cuowu)
            self.shezhi_mianban._suoding(False)
            self.shezhi_mianban.zhuangtai_shezhi(cuowu)
            return

        canyu = self._kaishi_canyu or {}
        paofa = self._kaishi_paofa
        canyu["moxing"] = moxing
        canyu["ocr_moxing"] = ocr_moxing
        canyu["leibie_id"] = leibie_id
        canyu["leibie_ming"] = leibie_ming

        self.zimu_mianban.qingkong()
        self._chexiao_qingkong()
        self.zimu_mianban.shezhi_shichang(self.shichang_ms)
        self.shijianzhou.qingkong_zimu()
        self._shezhi_bianji_zimu([])
        self.huamian.qingkong_kuang()
        # 字幕整个换了一批：上一份打开 / 另存过的文件不能再当 Ctrl+S 的目标
        self.zimu_wenjian = ""
        self.zimu_geshi = ""
        self._geng_xin_biaoti()
        self._ass_yuan = None
        self._zidong_gai_dong = False
        self._zidong_shange = None
        self.chuliqi = ZhenChuli(canyu)
        self.yunsuan_moshi = paofa

        if paofa == "gensui":
            self.yunsuan = TuiliXiancheng(self.chuliqi, self)
            self.yunsuan.jieguo.connect(self._shoudao_tuili_jieguo)
            self.yunsuan.start()
            self._qidong_tuili_qu()
            self.shezhi_mianban.zhuangtai_shezhi("跟随播放中…")
            if not self.zhengzai_bofang:
                self._bofang()
                # 这一趟的播是我们替用户开的：点停止时一并停掉（见 _tingzhi_yunsuan）
                self._wo_kai_de_bofang = bool(self.zhengzai_bofang)
        else:
            self._zanting()
            self.yunsuan = SaomiaoXiancheng(
                self.lujing, self.chuliqi, bool(canyu.get("ocr")),
                bool(canyu.get("huamian_budong")), self
            )
            self.yunsuan.jindu.connect(self.shezhi_mianban.jindu_gengxin)
            self.yunsuan.huamian.connect(self._shoudao_saomiao_huamian)
            self.yunsuan.jieguo.connect(self._shoudao_tuili_jieguo)
            self.yunsuan.jieshu.connect(self._saomiao_jieshu)
            self.yunsuan.start()
            self.shezhi_mianban.zhuangtai_shezhi("正在扫描…")

        logger.info(
            f"视频工作台：开始（{paofa}），输出 {canyu.get('shuchu')}"
        )

    def _jiazai_moxing(self, canyu):
        """加载检测 / OCR 模型

        这个方法跑在后台线程里，不许弹框，出错就把说明当返回值带出去。
        加载过的模型留着复用（跟主界面一样：除非换 YAML，不然不重新加载）。
        返回 (检测模型, OCR 模型, 类别 id, 类别名, 错误说明)，错误说明空串 = 成功
        """
        from anylabeling.views.labeling.utils.video import PPOCRv6Wrapper

        moxing = None
        leibie_id = []
        leibie_ming = {}

        if canyu.get("yong_yolo"):
            yuan = self._qu_moxing("jiance", canyu.get("moxing_lu") or "")
            if yuan is None:
                return None, None, [], {}, "检测模型加载失败，看看 YAML 选对没有"
            # 直接用模型本身：postprocess 能一次给出框、类别、分数，
            # 借 _OnnxYoloWrapper 的壳反而只剩"框的个数"
            moxing = yuan
            leibie = (yuan.config or {}).get("classes", [])
            if isinstance(leibie, dict):
                leibie = list(leibie.values())
            leibie_ming = {i: str(m) for i, m in enumerate(leibie)}
            yao = str(canyu.get("leibie") or "").strip()
            if yao:
                fan = {
                    str(ming).lower(): xu
                    for xu, ming in leibie_ming.items()
                }
                for yi in re.split(r"[,，\s]+", yao):
                    yi = yi.strip().lower()
                    if yi and yi in fan:
                        leibie_id.append(fan[yi])
                logger.info(f"视频工作台：只检测「{yao}」 -> id {leibie_id}")

        ocr_moxing = None
        if canyu.get("ocr"):
            yuan = self._qu_moxing("ocr", canyu.get("ocr_lu") or "")
            if yuan is not None and hasattr(yuan, "text_system"):
                ocr_moxing = PPOCRv6Wrapper(yuan.text_system)
            elif yuan is not None and hasattr(yuan, "ocr"):
                # Baberu 这类只做识别的模型：自己就带 ocr()，直接拿来用
                ocr_moxing = yuan
            else:
                return None, None, [], {}, "OCR 模型加载失败，看看 YAML 选对没有"

        return moxing, ocr_moxing, leibie_id, leibie_ming, ""

    def _qu_moxing(self, yongtu, yaml_lu):
        """拿模型：加载过就复用，只有换了 YAML 才重新加载

        yongtu 是 "jiance" / "ocr"，同一个 YAML 当检测模型和当 OCR 模型是两回事，
        所以 key 里带上用途。加载失败不进缓存，下次还会重试。
        """
        from anylabeling.views.labeling.utils.video import (
            _load_model_from_yaml,
        )

        yao = (yongtu, osp.abspath(yaml_lu) if yaml_lu else "")
        if yao in self._moxing_huancun:
            logger.info(f"视频工作台：复用已加载的模型 {osp.basename(yaml_lu)}")
            return self._moxing_huancun[yao]
        yuan = _load_model_from_yaml(yaml_lu)
        if yuan is not None:
            self._moxing_huancun[yao] = yuan
        return yuan

    def _qidong_tuili_qu(self):
        """跟随播放做推理：另开一路解码专门喂模型

        画面那一路归 mpv，这一路不掺和：只读原图、不转色、不缩放、不留缓存，
        跟着 mpv 的播放时间往前跟，别跑到画面前面去。
        """
        self._tingzhi_tuili_qu()
        qu = _ZhenDuQu(self.lujing, self.fps, self)
        qu.zhi_tuili = True
        qu.zhen_hook = self._duqu_hook
        qu.pace_hook = self._tuili_pace_miao
        self.tuili_qu = qu
        qu.start()
        qu.tiaozheng(_ms_zhen(self._bofang_ms, self.fps))
        qu.jixu()

    def _tuili_pace_miao(self):
        """mpv 现在播到第几秒（给喂模型那一路上做节拍用）"""
        if self.mpv.h is None:
            return None
        return self.mpv.shijian_ms() / 1000.0

    def _tingzhi_tuili_qu(self):
        if self.tuili_qu is not None:
            self.tuili_qu.zhen_hook = None
            self.tuili_qu.tingzhi()
            self.tuili_qu = None

    def _duqu_hook(self, zhen_bgr, zhen_hao):
        """取帧线程每读一帧就调这里（跟随播放时把原图丢给推理线程）"""
        if self.yunsuan is None or self.yunsuan_moshi != "gensui":
            return
        self.yunsuan.fang_zhen(zhen_bgr, zhen_hao)

    def _shoudao_saomiao_huamian(self, zhen_rgb, zhen_hao, kuang):
        """全片扫描时把当前这一帧贴到画面上，框一起画"""
        self._shoudao_zhen(zhen_rgb, zhen_hao)
        self.huamian.shezhi_kuang(kuang)

    def _saomiao_pingmu_jingzhi(self):
        """全片扫描 + 勾了「扫描时画面静止」：画面上不贴检测框

        扫描线程那边已经不往画面上塞整帧图了，但每收一条字幕段还会单独
        贴一次框、整幅重画。这里把这条也一并关掉，勾上静止就是真静止。
        """
        return isinstance(self.yunsuan, SaomiaoXiancheng) and bool(
            getattr(self.yunsuan, "hua_mian_bu_dong", False)
        )

    def _shoudao_tuili_jieguo(self, zhen_hao, kuang, xin_zimu, jinxing=None):
        """一帧处理完：先记字幕段，再画框

        字幕段抢在最前头记：画框那两步万一出岔子，也不能连累字幕块。
        jinxing = 正在讲的这一段（还没收尾）：拿它在入点把块先画上、出点跟着
        往后长；收尾那条一到，jinxing 变回 None，那条预览就撤掉。
        """
        if xin_zimu is not None:
            self._shou_xin_zimu(xin_zimu)
        try:
            if self._saomiao_pingmu_jingzhi():
                # 勾了「扫描时画面静止」：画面本来就不刷，这条活的块也没处看，撤掉
                self.shijianzhou.shezhi_jinxing(None)
            else:
                self.shijianzhou.shezhi_jinxing(jinxing)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：更新进行中的字幕块失败 {cuowu}")
        try:
            if not self._saomiao_pingmu_jingzhi():
                # 跟随播放：这一帧没检测出框，就接着显示上一次的框，一直显示到
                # 下一次真检测出框才换掉。不这么办的话，没框的那一帧会顺手把
                # 上一次的框擦掉 —— 画面上看着就是「框闪一下就没了」。
                if self.yunsuan_moshi == "gensui" and not kuang:
                    kuang = self.huamian.dangqian_kuang()
                self.huamian.shezhi_kuang(kuang)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：画面上贴检测框失败 {cuowu}")
        if self.chuliqi is None:
            return
        if self.yunsuan_moshi == "gensui":
            shu = 0
            try:
                shu = self.zimu_mianban.zimu_shu()
            except Exception:  # noqa
                pass
            self.shezhi_mianban.zhuangtai_shezhi(
                f"跟随播放中 · 本帧 {len(kuang or [])} 个目标 · "
                f"已存 {self.chuliqi.yi_cun} 张 · 字幕 {shu} 条"
            )

    # ---- 字幕编辑页的列表：样式 / 说话人从打开时那份 ASS 里认 ----
    def _ass_qing_hang(self):
        """打开的那份 ASS 每行拆好留着：
        [（去标签的文字, 起ms, 止ms, 样式, 说话人, 原文, 字段表）]

        整份列表刷一次要认几百行，每行都重新去标签太费，拆一次存着用。
        "原文"是带行内标签（\\pos \\an \\fs …）的原样文字，画画面上的字幕要用；
        "字段表"是那一行的层 / 边距 / 特效 / 注释，编辑区上方那排要显示和改。
        """
        jiegou = self._ass_yuan
        if jiegou is None:
            return []
        jilu = getattr(self, "_ass_qing_jilu", None)
        if jilu is not None and jilu[0] is jiegou:
            return jilu[1]
        hang = [
            (
                _ass_chun_wen(h.get("Text")),
                _ass_hao_ms(h.get("Start")),
                _ass_hao_ms(h.get("End")),
                str(h.get("Style") or ""),
                str(h.get("Name") or ""),
                str(h.get("Text") or ""),
                _ass_hang_fu(h),
            )
            for h in (jiegou.get("hang") or [])
        ]
        self._ass_qing_jilu = (jiegou, hang)
        return hang

    def _zimu_pipei(self, zimu):
        """每条字幕配上原来那份 ASS 里的（样式, 说话人, 原文, 字段表）

        只按**起止时间**认：时间是一对一的，删块 / 挪块 / 排序都不会串。
        早先还按文字认，文字相同的几条（尤其被清空过文字、全是一样的空串）
        会按文件顺序排队领，删掉前面几条之后剩下的就一人往前串一位，样式颜色
        整片换人 —— 所以文字那条路彻底不要了。
        认不到（时间改过 / 新加的行 / 没打开过 ASS）就是 Default / 空 / 空 / 空。
        """
        an_shi = {}
        for _chun, qi, zhi, yang, shuo, yuan, fu in self._ass_qing_hang():
            an_shi.setdefault((qi, zhi), []).append((yang, shuo, yuan, fu))
        jieguo = []
        for qi, zhi, _wenben in zimu:
            dai = an_shi.get((int(qi), int(zhi)))
            jieguo.append(dai.pop(0) if dai else ("Default", "", "", {}))
        return jieguo

    def _zimu_gui_liebiao(self, shu=None):
        """现在每块摆在第几轨（存 ASS 时写进 YsgTrack，下次打开照它摆）"""
        if shu is None:
            shu = self.zimu_mianban.zimu_shu()
        shu = int(shu or 0)
        # 一次拿整份：以前一条一条问（每条都把整表拷一遍再 clamp），几百行
        # 就是几百次全表拷贝，每回写文件都白等几百毫秒
        tao = self.shijianzhou.zimu_hang_quan()
        return [int(tao[i]) if i < len(tao) else 0 for i in range(shu)]

    def _zimu_fujia(self, zimu):
        """每条的字段（样式 / 说话人 / 层 / 边距 / 特效 / 注释）

        照 AEG 的 AssDialogueBase：这些是**行自己的数据**（Style / Actor / Layer /
        Margin / Effect），载入时就存进每一条里，之后改时间、改字、删别的块都
        跟着这一条走，不回头去 ASS 里按时间或文字重找。没设过的行就是 Default。
        粘贴进来时外面直接指定的（_fu_wai）垫在底下。
        （_zimu_pei_ji 只留作取"原文"，画画面要用行内标签，跟样式无关。）
        """
        pei = self._zimu_pipei(zimu)
        self._zimu_pei_ji = pei
        wai = getattr(self, "_fu_wai", None) or {}
        # 同一段起止时间里那条「本体」是哪个（不带 \1fg(hui) 的那条）。
        # 光晕条的样式兜底要用它：光晕条是加发光时插进来的，样式本该跟本体
        # 一模一样，但那份记录是按「起止 + 文字」存的，文字一改（加方括号、
        # 打字机、批量替换）就找不回来，只能回退成 Default + 空说话人。
        ti = {}
        for i, (qi, zhi, wen) in enumerate(zimu):
            if "\\1fg(hui)" not in str(wen or ""):
                ti.setdefault((int(qi), int(zhi)), i)
        fu_men = []
        for i in range(len(zimu)):
            ge = {"yang": "Default", "shuo": ""}
            ge.update(wai.get(tuple(zimu[i])) or {})
            ge.update(self.zimu_mianban.hang_fu(i))
            if (
                "\\1fg(hui)" in str(zimu[i][2] or "")
                and not str(ge.get("shuo") or "").strip()
            ):
                # 这条光晕条没拿到说话人（说明按文字那份记录失配了）：直接照
                # 抄同一时刻本体那条的字段，文字怎么改都不会丢样式
                j = ti.get((int(zimu[i][0]), int(zimu[i][1])))
                if j is not None and j != i:
                    fu_j = self.zimu_mianban.hang_fu(j)
                    if fu_j:
                        ge.update(fu_j)
            if not str(ge.get("yang") or "").strip():
                ge["yang"] = "Default"
            ge["shuo"] = str(ge.get("shuo") or "")
            fu_men.append(ge)
        self._zimu_fu_ji = fu_men
        # 列表那两列（样式 / 说话人）吃的是同一份：以前它自己留着开工时那份
        # _fujia，外面把字段改过它不知道，就会出现"列表显示旁白、上面那排显示
        # 女主"这种两边打架。算完顺手回写一遍，只刷那两格
        ban = getattr(self, "bianji_mianban", None)
        if ban is not None:
            ban.shezhi_fujia_zhi(fu_men)
        return fu_men

    # ---- 样式库 / 样式管理器（照 AEG 的 ass_style_storage + DialogStyleManager）----
    def _ku_zhao_yangshi(self, ming):
        """在样式库里找一条样式，返回字段；找不到给 None"""
        yao = str(ming or "").strip().lower()
        if not yao:
            return None
        for ku in yangshiku_lie():
            for x, zi in _ku_du_hang(yangshiku_du(ku)):
                if x.strip().lower() == yao:
                    return zi
        return None

    def _ku_ming_men(self):
        """样式库里所有样式的名字（库与库之间有重名的只算一个）"""
        ming = []
        for ku in yangshiku_lie():
            for x, _zi in _ku_du_hang(yangshiku_du(ku)):
                if x and x not in ming:
                    ming.append(x)
        return ming

    def _yangshi_you(self, ming):
        """这个名字的样式有没有：本脚本里、或样式库里有，都算有"""
        m = str(ming or "").strip().lower()
        if not m:
            return False
        for x in (self._zimu_yangshi_ming() or []):
            if str(x).strip().lower() == m:
                return True
        for x in (self._ku_ming_men() or []):
            if str(x).strip().lower() == m:
                return True
        return False

    def _zimu_yangshi_ming_xia(self):
        """样式下拉的候选：当前字幕的样式 + 样式库里的样式（库的排后面）"""
        ming = list(self._zimu_yangshi_ming())
        di = {x.strip().lower() for x in ming}
        for x in self._ku_ming_men():
            if x.strip().lower() not in di:
                ming.append(x)
                di.add(x.strip().lower())
        if not ming:
            ming.append("Default")
        return ming

    def _ku_yangshi_bu_jin(self, ming):
        """选了一个只有样式库里才有的样式：把它搬进当前字幕的样式表

        照 AEG 的「复制到当前脚本」。库里也没有就什么都不做（那一行就只留个
        名字，画面上按 Default 显示，跟以前一样）。
        """
        if self._ass_yuan is None or not str(ming or "").strip():
            return False
        if any(
            x.strip().lower() == str(ming).strip().lower()
            for x in self._zimu_yangshi_ming()
        ):
            return False
        zi = self._ku_zhao_yangshi(ming)
        if zi is None:
            return False
        zi = dict(zi)
        zi["name"] = str(ming).strip()
        return self.ym_jiao_cun("", zi)

    def _kai_yangshi_guanli(self):
        """点「样式库」：开样式管理器（全局样式库 + 当前字幕的样式）"""
        jiu = getattr(self, "_yangshi_guanli_chuang", None)
        if jiu is not None:
            jiu.showNormal()
            jiu.raise_()
            jiu.activateWindow()
            return
        jizhun, _biao = self._ass_geshi_biao()
        dlg = YangshiGuanliDialog(
            self, _ku_du_hang, _ku_zuo_hang, self,
            ziti_men=_ziti_ming_men(),
            jizhun=jizhun,
            ziti_gongchang=lambda zs: _hua_ziti(zs, 1.0),
        )
        self._yangshi_guanli_chuang = dlg
        dlg.gaile.connect(self._yangshi_guanli_gai_le)
        dlg.finished.connect(
            lambda _=0: setattr(self, "_yangshi_guanli_chuang", None)
        )
        dlg.show()

    def _yangshi_guanli_gai_le(self):
        """样式管理器动了当前字幕的样式：下拉 / 画面 / 时间轴颜色一起刷"""
        self._shezhi_bianji_zimu(
            self.zimu_mianban.zimu_liebiao(), self.bianji_mianban.dangqian_xu()
        )
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("改样式")
        self.shezhi_mianban.zhuangtai_shezhi(
            "字幕样式已改" + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    # ---- 样式管理器要用的口子（当前字幕这一边的样式表）----
    def ym_jiao_lie(self):
        """当前字幕里的样式名（原大小写，按样式表里的顺序）"""
        return self._zimu_yangshi_ming()

    def ym_jiao_du(self, ming):
        """当前字幕里某个样式的字段（查不到给一份默认的）"""
        _play, biao = self._ass_geshi_biao()
        ge = dict(biao.get(str(ming or "").strip().lower()) or _ASS_MOREN_YANGSHI)
        ge["name"] = str(ming or ge.get("name") or "Default")
        return ge

    def ym_jiao_cun(self, jiu_ming, zi):
        """把一份样式落到当前字幕的样式表上（照 AEG 的 DialogStyleEditor::Apply）

        jiu_ming 是要改的那一条（空 = 新建 / 跟着 zi 里的名字走）；名字跟
        jiu_ming 不一样就当改名，那一行整条按新名字写。
        """
        if self._ass_yuan is None:
            return False
        xin = str((zi or {}).get("name") or "").strip()
        if not xin:
            return False
        tou = list(self._ass_yuan.get("tou") or [])
        if jiu_ming and str(jiu_ming).strip().lower() != xin.lower():
            _shan_yangshi_hang(tou, jiu_ming)
        if not _hui_yangshi_tou(tou, xin, zi, ke_jian=True):
            return False
        self._ass_yuan["tou"] = tou
        self._zimu_hua_ji = None
        # 样式编辑器还开着的话让它重读：左侧「全部样式」要跟着长出新的，
        # 正编那条的字体 / 颜色也要换成刚写进去的 —— 不然框里还是旧值，
        # 一点确定就把旧值又覆盖回去
        self._yangshi_chuang_chong_du()
        return True

    def _yangshi_chuang_chong_du(self):
        """样式编辑器还开着就让它重读一遍样式表

        新建 / 复制进来 / 删除之后都得调：不然左侧「全部样式」还是旧的那几条，
        要等点一下别的样式才刷出来。
        """
        chuang = getattr(self, "_yangshi_chuang", None)
        if chuang is None:
            return
        try:
            chuang.chong_du([
                (m, self.ym_jiao_du(m)) for m in self._zimu_yangshi_ming()
            ])
        except (RuntimeError, AttributeError):
            pass        # 窗口已经关了 / 老版本没有这个方法

    def ym_jiao_shan(self, ming_men):
        """从当前字幕的样式表里删掉这几条（照 AEG 的 OnCurrentDelete）

        样式删了，还挂在这条样式上的字幕行一并改回 Default —— 不然字幕块上
        还顶着那个已经没了的样式名。
        """
        if self._ass_yuan is None:
            return False
        tou = list(self._ass_yuan.get("tou") or [])
        xia = {str(m or "").strip().lower() for m in (ming_men or [])}
        dong = False
        for ming in ming_men or []:
            dong = _shan_yangshi_hang(tou, ming) or dong
        if not dong:
            return False
        self._ass_yuan["tou"] = tou
        # 事件行上挂着被删样式的，改回 Default
        for h in (self._ass_yuan.get("hang") or []):
            if str(h.get("Style") or "").strip().lower() in xia:
                h["Style"] = "Default"
        self._zimu_hua_ji = None
        self._ass_qing_jilu = None      # 行解析缓存重来，不然还是旧样式名
        self._yangshi_chuang_chong_du()
        return True

    def ym_jiao_pai(self, ming_men):
        """按给定顺序重排当前字幕的样式表（照 AEG 的 MoveStyles）"""
        if self._ass_yuan is None:
            return False
        tou = list(self._ass_yuan.get("tou") or [])
        if not _pai_yangshi_hang(tou, ming_men):
            return False
        self._ass_yuan["tou"] = tou
        self._zimu_hua_ji = None
        return True

    def _zimu_yangshi_ming(self):
        """打开的那份 ASS 里所有样式名（原大小写，给样式下拉当候选）"""
        jiegou = self._ass_yuan
        if jiegou is None:
            return []
        return _ass_yangshi_ming(jiegou.get("tou") or [])

    def _zimu_shuo_ming(self):
        """说话人的候选：原 ASS 里出现过的那些"""
        ming = []
        for _chun, _qi, _zhi, _yang, shuo, _yuan, _fu in self._ass_qing_hang():
            shuo = str(shuo or "").strip()
            if shuo and shuo not in ming:
                ming.append(shuo)
        return ming

    def _zimu_yangshi_ming_quan(self):
        """样式名候选：ASS 样式表里的 + 列表里实际用到过的 + 样式库里的

        槽位（F1~F12）配的时候就照这份挑；配了库里的样式，套槽位时会自动
        把它搬进当前字幕。
        """
        ming = list(self._zimu_yangshi_ming())
        for yang, _shuo, _yuan, _fu in self._zimu_pipei(
            self.zimu_mianban.zimu_liebiao()
        ):
            yang = str(yang or "").strip()
            if yang and yang not in ming:
                ming.append(yang)
        di = {x.strip().lower() for x in ming}
        for x in self._ku_ming_men():
            if x.strip().lower() not in di:
                ming.append(x)
                di.add(x.strip().lower())
        if not ming:
            ming.append("Default")
        return ming

    def _ass_geshi_biao(self):
        """打开的那份 ASS 的基准分辨率 + 样式表（读一次存着）"""
        jiegou = self._ass_yuan
        if jiegou is None:
            return HUA_ZIMU_JIZHUN, {}
        ji = self._zimu_hua_ji
        if ji is not None and ji[0] is jiegou:
            return ji[1], ji[2]
        play, biao = _du_ass_yangshi(jiegou.get("tou") or [])
        play = play or HUA_ZIMU_JIZHUN
        self._zimu_hua_ji = (jiegou, play, biao)
        return play, biao

    def _huamian_ms(self):
        """画面上那层字幕按哪个时刻算：一律认 mpv 现在真正显示的那一帧

        拖动 / 左右跳帧的时候画面是 mpv 解出来的，比鼠标位置晚几百毫秒。
        字幕要是按鼠标位置画，就跑到画面前头去了（看着就是"字幕先切、画面
        后到"）。跟画面同一个时刻算，画面和字幕就一块儿出来。
        mpv 还没起来（没开视频）才退回界面上那个位置。
        """
        if self.duqu is not None:
            try:
                return int(self.mpv.shijian_ms())
            except Exception:  # noqa
                pass
        return int(self._bofang_ms)

    def _shuaxin_huamian_zimu(self, ms=None):
        """把播放头这一刻该显示的字幕塞给画面（样式照 ASS 来的）

        画面上该有的就是"播放头现在压着的这几条"，摞在一起的也都画。
        注释行不画；样式 / 边距都认编辑区上方改过的那份。
        ms 不给就按 mpv 现在显示的那一帧算（见 _huamian_ms）。
        """
        hua = getattr(self, "huamian", None)
        if hua is None:
            return
        # 遮块的框 + 拖放模式的黄方块先跟着这一刻走：播放头压着它才摆，滑出去就收
        # （_shuaxin_dingwei_kuai 内部顺带会刷遮块那个框，一次两样都校准）
        self._shuaxin_dingwei_kuai()
        # 整份字幕按版本号缓存：字幕没动过就直接用上一份，不每帧全表拷一遍
        # （几百条时播放中每帧都拷，白等）
        ban = self.zimu_mianban.zimu_ban()
        if self._huamian_ban != ban:
            self._huamian_ban = ban
            self._huamian_zimu = self.zimu_mianban.zimu_liebiao()
        zimu = self._huamian_zimu
        if not zimu:
            hua.shezhi_zimu([])
            return
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)
        pei = self._zimu_pei_ji
        if len(pei) != len(zimu):
            pei = self._zimu_pipei(zimu)
        jizhun, biao = self._ass_geshi_biao()
        ms = int(self._huamian_ms() if ms is None else ms)
        # ASS 标签解析结果缓存：同一条文字 + 同样式 + 同边距，解析出来一模一样，
        # 播放中每帧都重解一遍纯属白费（几百条发光时每帧重解就卡）
        jie_ji, jie_biao = self._jie_ji
        if jie_biao is not biao:
            jie_ji = {}
            self._jie_ji = (jie_ji, biao)
            self._jie_ji_shii += 1      # 样式表换了：解析缓存重建，签名跟着变
        xuan = []
        jian_xin = []      # 这一帧可见集的签名（跟上一帧一样就不发下去）
        for i, (qi, zhi, wenben) in enumerate(zimu):
            # 时间判定：块头起、块尾**不含**（照 libass）。只在一种情况下把
            # 块尾那一刻也算进来 —— 「播放当前行」正好停在块尾，那一停如果不算
            # 这条，画面上的字就没了（在编辑框里一打字每次按键都会重算，当场消失）。
            # 其余一律"块尾不含"：相邻两条在交界那一帧才不会被一起画出来
            # （一起画就会闪一下上一条的颜色）。
            if (
                self._ting_zai_kuaiwei
                and i == getattr(self, "_bo_dao_xu", None)
            ):
                zai = int(qi) <= ms and _ms_zhen(
                    ms, self.fps
                ) <= _ms_zhen(max(int(qi), int(zhi)), self.fps)
            else:
                zai = int(qi) <= ms < max(int(qi) + 1, int(zhi))
            if not zai:
                continue
            if self.shijianzhou.zimu_zai_yin_hang(i):
                continue                    # 这条在关掉的轨道上：画面里也不显示
            fu = fu_men[i] if i < len(fu_men) else {}
            if fu.get("zhushi"):
                continue                    # 注释行不画在画面上
            yang = str(fu.get("yang") or "Default")
            yuan = pei[i][2] if i < len(pei) else ""
            ge = dict(_ASS_MOREN_YANGSHI)
            zhao = biao.get(yang.strip().lower())
            if zhao:
                ge = dict(zhao)
            # 行边距：只有写了数才盖样式的边距（0 就是"照样式来"，跟 libass 一样）
            for jian, wei in (("ml", "zuo"), ("mr", "you"), ("mv", "shu")):
                zhi_shu = int(fu.get(wei) or 0)
                if zhi_shu > 0:
                    ge[jian] = zhi_shu
            # 列表里这份是空的（编辑框被清空）就画空的，不能拿原文顶上 ——
            # 不然清空文字以后画面上还挂着原来的台词，怎么删都删不掉
            wen = str(wenben or "")
            # 字体面板正扫着字体：这一条改用预览那份文本解析（只换了 \fn
            # 后面那段名字），解析结果进指纹，画面当场跟着变
            if self._ziti_yulan_wen and i == self._ziti_yulan_xu:
                wen = self._ziti_yulan_wen
            # 解析结果按（文字, 样式, 边距）缓存：播放中同一条每帧都来一遍，
            # 重解纯属白费；缓存里 hang / gs 只读，不会被人改
            jian_jie = (
                wen,
                yang.strip().lower(),
                ge.get("ml", 0),
                ge.get("mr", 0),
                ge.get("mv", 0),
            )
            jie = jie_ji.get(jian_jie)
            if jie is None:
                jie = _jie_ass_tiao(wen, ge, biao)
                if len(jie_ji) > 3000:
                    jie_ji.clear()
                jie_ji[jian_jie] = jie
            hang, gs = jie
            # qi / zhi / ms 是给 \fad 渐入渐出算这一刻透明度用的
            xuan.append(
                {
                    "xu": i,          # 这是整份字幕里的第几条（拖放方块按它找）
                    "hang": hang,
                    "gs": gs,
                    "qi": int(qi),
                    "zhi": int(zhi),
                    "ms": ms,
                    "ceng": int(fu.get("ceng") or 0),
                }
            )
            # 签名顺手攒：这一帧看得见的有谁、各自长什么样。写了 \fad / \t 的
            # 条目才把 ms 攒进去 —— 别的条目带上它签名每帧都变（ms 是播放
            # 时刻，只要在播它每帧都变），而无动画条目的 ms 对渲染一个像素
            # 都不影响（_fad_bei 没 fad 给 1.0、_dong_jia 没 dong 原样返回）
            jian_xin.append((
                i, int(qi), int(zhi), int(fu.get("ceng") or 0), jian_jie,
                int(ms) if (gs.get("dong") or gs.get("fad")) else 0,
            ))
        # 层大的盖在上面（跟 libass 一个规矩）
        xuan.sort(key=lambda x: x["ceng"])
        # 跟上帧一模一样就不发下去：画面字幕层每帧全量重画（折行、量宽、发光
        # 还要建大模糊图再贴）几十毫秒，400 条设了发光以后每帧都跑就是"播放
        # 卡死"。以前那版早退（shezhi_zimu 里 tiao == self._zimu）命不中，是
        # 因为每条 dict 里带着 ms —— 播放中它每帧都变，列表永远"不一样"。
        # 世代号并进签名：样式表一换解析缓存就重建（_jie_ji_shii +1），这时
        # 内容 / 时间可能一个都没变，光看 jian_xin 会以为"没变"不刷，画面挂旧样式
        jian_xin = (tuple(jian_xin), self._jie_ji_shii)
        if jian_xin == self._huamian_zimu_qian:
            return
        self._huamian_zimu_qian = jian_xin
        hua.shezhi_zimu(xuan, jizhun)

    def _shezhi_bianji_zimu(self, zimu, xuan=None):
        """刷「字幕编辑」页的列表 + 编辑区上方那排

        条数、时间、文字、样式、说话人、字段都一起给过去；画面里那条的缓存
        也跟着作废（_zimu_fu_ji / _zimu_pei_ji 就是缓存本身，这里重算）。
        """
        fu_men = self._zimu_fujia(zimu)
        self._zimu_fu_ji = fu_men
        # 下拉里给的是「当前字幕的样式 + 样式库的样式」：打开一份没样式的 ASS
        # 时下拉也有东西可选（选了库里的那条，会自动搬进字幕的样式表）
        self.bianji_mianban.shezhi_yangshi_ming(self._zimu_yangshi_ming_xia())
        self.bianji_mianban.shezhi_shuo_ming(self._zimu_shuo_ming())
        self.bianji_mianban.shezhi_zimu(zimu, xuan, fu_men)
        self._shuaxin_gongju(zimu, fu_men)
        self._shuaxin_kuai_yanse(zimu, fu_men)
        self._shuaxin_dingwei_kuai()   # 拖放模式：选中换了，锚点方块跟着挪
        # 字幕增删过的话，按说话人藏起来的那批下标会错位，重算一次
        if getattr(self, "_yin_shuo", None) or getattr(self, "_yin_yang", None):
            self._shuaxin_yin_shuo()

    def _shuaxin_kuai_yanse(self, zimu=None, fu_men=None):
        """给时间轴上每块字幕算底色

        两套规矩，看 _yanse_an_yangshi：
          False（默认）= 照说话人 —— 说话人非空才用他那个样式的颜色，空就用
                默认蓝。说话人和样式是一起套的（槽位），按人认就等于按样式认。
          True  = 只照样式 —— 点过右键「用样式设置字幕块颜色」之后一直用这套，
                投稿字幕没有说话人也能分色，改字 / 改时间刷新时不会刷回默认蓝。
        """
        if zimu is None:
            zimu = self.zimu_mianban.zimu_liebiao()
        if fu_men is None:
            fu_men = self._zimu_fu_ji
            if len(fu_men) != len(zimu):
                fu_men = self._zimu_fujia(zimu)
        _jizhun, biao = self._ass_geshi_biao()
        qu = self._yangshi_yise if self._yanse_an_yangshi else self._kuai_yanse_yise
        men = []
        for i in range(len(zimu)):
            fu = fu_men[i] if i < len(fu_men) else {}
            men.append(qu(fu, biao))
        self.shijianzhou.shezhi_kuai_yanse(men)

    def _shoudao_shuohua_fen_gui(self):
        """按说话人分轨道：一个说话人一条轨道

        顺序按第一次出现的先后；没填说话人的块统一放最后一条（"未分配"），
        不去打乱有人的那些。只挪时间轴上的摆放位置，字幕内容 / 时间 / 样式
        一个字都不改，也不写进 srt。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            return
        yin = self.shijianzhou.yin_xu_ji()      # 藏起来的不参与分轨
        fu_men = self._zimu_fujia(zimu)
        shun = []       # 说话人，按第一次出现排
        fen = {}        # 说话人 -> 行号
        you_wu = False
        for i in range(len(zimu)):
            if i in yin:
                continue
            fu = fu_men[i] if i < len(fu_men) else {}
            ming = str((fu or {}).get("shuo") or "").strip()
            if not ming:
                you_wu = True
                continue
            if ming not in fen:
                fen[ming] = len(shun)
                shun.append(ming)
        if you_wu:
            fen[""] = len(shun)
        jiu = {i: self.shijianzhou.zimu_hang(i) for i in range(len(zimu))}
        dui = []
        for i in range(len(zimu)):
            if i in yin:
                dui.append((i, jiu.get(i, 0)))  # 藏起来的留在原来那一行
                continue
            fu = fu_men[i] if i < len(fu_men) else {}
            ming = str((fu or {}).get("shuo") or "").strip()
            dui.append((i, fen.get(ming, 0)))
        self.shijianzhou.shezhi_hang(dui)
        shu = len(shun) + (1 if you_wu else 0)
        self.shezhi_mianban.zhuangtai_shezhi(f"已按说话人分成 {shu} 条轨道")

    def _shoudao_hebing_dao_gui(self, xu_lie=None, zheng_gui=False):
        """把块并到"最上面那条轨"：选中的块 / 选中块所在的整条轨

        目标轨 = 选中块里最靠上的那条（选了 02、03、04 就并到 02）。
        zheng_gui=True：这几条轨上的**全部**块都并过去，不只选中的那些。
        按说话人 / 样式藏起来的块不参与，留在自己原来那一行。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            return
        yin = self.shijianzhou.yin_xu_ji()
        xuan = [
            int(x) for x in (xu_lie or [])
            if 0 <= int(x) < len(zimu) and int(x) not in yin
        ]
        if not xuan:
            return
        hang = {i: self.shijianzhou.zimu_hang(i) for i in range(len(zimu))}
        gui = {hang[i] for i in xuan}
        mu = min(gui)
        if zheng_gui:
            yao = [
                i for i in range(len(zimu))
                if i not in yin and hang[i] in gui
            ]
        else:
            yao = xuan
        dui = [(i, mu) for i in yao if hang[i] != mu]
        if not dui:
            self.shezhi_mianban.zhuangtai_shezhi("这几块已经在同一条轨道上了")
            return
        self.shijianzhou.shezhi_hang(dui)
        # 并走之后那几行空了：收掉空轨，下面的轨依次上提、重新编号
        self.shijianzhou.shou_kong_gui()
        # 收完空轨行号会变，提示里的轨号按收完的算
        dao = self.shijianzhou.zimu_hang(yao[0]) + 1
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已把 {len(dui)} 块并到第 {dao} 轨（空轨已收掉）"
        )

    def _shoudao_yangshi_fen_gui(self):
        """按样式分轨道：一个样式一条轨道（藏起来的不参与）

        投稿的稿子常不说话人、只用样式区别人，按说话人分就全挤一行。
        样式名按第一次出现的先后排，空样式统一叫 Default。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            return
        yin = self.shijianzhou.yin_xu_ji()
        fu_men = self._zimu_fujia(zimu)
        shun = []
        fen = {}
        for i in range(len(zimu)):
            if i in yin:
                continue
            fu = fu_men[i] if i < len(fu_men) else {}
            ming = str((fu or {}).get("yang") or "").strip() or "Default"
            if ming not in fen:
                fen[ming] = len(shun)
                shun.append(ming)
        jiu = {i: self.shijianzhou.zimu_hang(i) for i in range(len(zimu))}
        dui = []
        for i in range(len(zimu)):
            if i in yin:
                dui.append((i, jiu.get(i, 0)))
                continue
            fu = fu_men[i] if i < len(fu_men) else {}
            ming = str((fu or {}).get("yang") or "").strip() or "Default"
            dui.append((i, fen.get(ming, 0)))
        self.shijianzhou.shezhi_hang(dui)
        self.shezhi_mianban.zhuangtai_shezhi(f"已按样式分成 {len(shun)} 条轨道")

    def _shoudao_meitiao_fen_gui(self):
        """每条字幕一个轨道：显示中的块按先后一行一块（藏起来的留在原行）

        逐条核对时用：每块各占一行，时间上挨得再近也不会互相遮住。
        轨数到顶就夹在最后一行，不会把行号撑爆。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            return
        yin = self.shijianzhou.yin_xu_ji()
        jiu = {i: self.shijianzhou.zimu_hang(i) for i in range(len(zimu))}
        zui = self.shijianzhou.ZIMU_HANG_ZUIDA - 1
        dui = []
        hang = 0
        for i in range(len(zimu)):
            if i in yin:
                dui.append((i, jiu.get(i, 0)))
                continue
            dui.append((i, min(hang, zui)))
            hang += 1
        self.shijianzhou.shezhi_hang(dui)
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已把 {hang} 条字幕分开摆到各自的轨道"
        )

    def _shoudao_hebing_gui(self):
        """合并到一条轨道：所有块收回第 1 轨，空轨一并收掉

        跟分轨是反操作：只改摆放位置，字幕内容 / 时间 / 样式不动，
        列表里的说话人那一列照旧，所以在列表里还是能按人分开看。
        """
        if self.shijianzhou.hebing_hang():
            self.shezhi_mianban.zhuangtai_shezhi("已合并到 1 条轨道")
        else:
            self.shezhi_mianban.zhuangtai_shezhi("本来就在一条轨道上")

    def _shoudao_jianbian_zi(self, xuan):
        """给选中的字幕块设渐变发光：渐变 / 描边 / 外发光，三样各管各的

        写的是 \\1vc(四角颜色) + \\bord/\\3c + 工作台自己的 \\1fg(宽,模糊,浓度)。
        外发光在别的播放器里不认，导出 ASS 时会自动拆成两条标准行。
        打开弹框时先把第一条选中字幕现在的设置带出来（改着方便）。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        xuan = [int(x) for x in (xuan or []) if 0 <= int(x) < len(zimu)]
        if not xuan:
            return
        # 回显：拿第一条选中的字幕当样子
        xian = _du_jianbian_wenzi(str(zimu[xuan[0]][2] or ""))
        she_guo = ("si" in xian) or ("fg" in xian)
        if she_guo:
            # 这条以前设过：有 \1vc 就是开了渐变，只有 \1fg 就是特意关了渐变
            you_jianbian = "si" in xian
            fa_guang = "fg" in xian
        else:
            # 新字幕：按出厂默认，渐变和发光都开
            you_jianbian, fa_guang = True, True
        can = {"fa_guang": fa_guang}
        if xian.get("si"):
            si = xian["si"]
            can["se_shang"] = si[0]
            can["se_xia"] = si[2]
            can["fangxiang"] = xian.get("fangxiang", "上下")
        if "bord" in xian:
            can["bi_kuan"] = xian["bord"]
        if xian.get("bian"):
            can["bi_se"] = xian["bian"]
        if xian.get("fg"):
            can["fa_kuan"] = max(1, min(40, int(xian["fg"][0])))
            can["fa_mo"] = max(0, min(60, int(xian["fg"][1])))
            can["fa_nong"] = max(0, min(255, int(xian["fg"][2])))
        kuang = JianbianZiKuang(you_jianbian=you_jianbian, **can, parent=self)
        if kuang.exec_() != QtWidgets.QDialog.Accepted:
            return
        biao = kuang.biaoqian()
        yao_fg = kuang.fa_guang.isChecked()
        fk = int(kuang.fa_kuan.value())
        fm = int(kuang.fa_mo.value())
        fn = int(kuang.fa_nong.value())
        # 锚点和附加字段先一次算齐：循环里文本一改、条一插，缓存就失效要重算，
        # 多选几十条时光这两样就够卡了
        maodian = {}
        if yao_fg:
            for xu in xuan:
                maodian[xu] = self._zimu_maodian(xu, zimu)
        try:
            # 有现成且条数对得上就直接用：改一条时这也是白算一遍的全表重解析
            # （把原 ASS 每一行都过一遍正则）+ 界面回写；对不上才重算
            fu_quan = self._zimu_fu_ji
            if len(fu_quan) != len(zimu):
                fu_quan = self._zimu_fujia(zimu)
        except (TypeError, AttributeError):
            fu_quan = []
        # 已经配好的光晕条先建个索引：(起, 止, 纯文字) -> 第几条。
        # 不然每设一条都要扫一遍全表（400 条 × 900 行 × 正则），窗口会卡死
        guang_jian = {}
        for i, t in enumerate(zimu):
            w = str(t[2] or "")
            if "\\1fg(hui)" in w:
                guang_jian.setdefault(
                    (int(t[0]), int(t[1]), _ass_chun_wen(w)), i
                )
        jian = 0
        # 从后往前处理：每条发光都要往列表里插一条，正着走后面的索引全错位
        for xu in sorted(xuan, reverse=True):
            # 用循环前拍下的那份快照取时间 / 文字：插进来的光晕条都在本体的
            # 右边（下标更大），从后往前办，前面的下标一直对得上。
            # （以前这里每条都重新拷一份整表，400 条就是 400 次全表拷贝）
            if not (0 <= xu < len(zimu)):
                continue
            qi, zhi = int(zimu[xu][0]), int(zimu[xu][1])
            fu_yuan = dict(fu_quan[xu] or {}) if xu < len(fu_quan) else {}
            wen = str(zimu[xu][2] or "")
            # 只摘掉这次要重设的那几样。以前是 \1vc 和 \1fg 无条件一起删，
            # 结果先设渐变再设发光（或者反过来）时，第二次一定把第一次的抹掉 ——
            # 两个功能各自能设、也能一起设，就是不能一前一后设。
            qing = [
                r"\\bord-?\d+(?:\.\d+)?",
                r"\\3c&?H?[0-9A-Fa-f]{6,8}&?",
                # 发光的参数：这次不勾就是要取消它，所以无条件清
                r"\\1fg\([^)]*\)",
            ]
            if kuang.you_jianbian.isChecked():
                qing.append(r"\\1vc\([^)]*\)")
            if yao_fg:
                qing.append(r"\\pos\([^)]*\)")     # 锚点下面跟这次的标签一起重写
            wen = _qu_biaoqian_li(wen, *qing)
            jia = biao
            if yao_fg:
                # 本体的锚点跟这次的标签拼成同一块：光晕那条整串抄过去，两条才标
                # 同一个点（不写 \pos 的话，一条描边 5、一条 5+发光 22，字框一胖
                # 一瘦，AEG 按样式 + 边距摆出来就"分家"）。单独占一块也行，但行首
                # 已经是一串块了，能并就并。
                jd = maodian.get(xu)
                if jd is not None:
                    jia = "\\pos(%d,%d)%s" % (
                        int(round(jd[0])), int(round(jd[1])), biao
                    )
            ben = _jia_biaoqian(wen, jia)
            # 这一步只改数据，界面和文件等整批改完再统一刷一次（多选才不卡）
            # hua=False：列表项不逐条刷（收尾反正整表重建；批量时中间插过条，
            # 逐条刷还会刷错行）；时间轴同理，逐条重画几百次窗口直接卡死
            self.zimu_mianban.gai_zimu_wenben(xu, ben, hua=False)
            self.shijianzhou.gai_zimu_wenben(xu, ben, hua=False)
            jian += 1
            if not yao_fg:
                continue
            # 发光那条照 Aegisub 的写法真生成一条：粗白边 + 大模糊 + 字身全透明。
            # 已经配好的（以前设过）就改它，没有才新建，不会越设越多。
            guang = _faguang_wenben(ben, fk, fm, fn)
            pei = guang_jian.get((qi, zhi, _ass_chun_wen(ben)))
            if pei is not None:
                self.zimu_mianban.gai_zimu_wenben(pei, guang, hua=False)
                self.shijianzhou.gai_zimu_wenben(pei, guang, hua=False)
                continue
            # 发光那条插在本体**前面**：画面是按列表顺序画的，排在前面就先画，
            # 本体后画压在上面 —— 跟 Aegisub 里光晕写在前、本体写在后一个道理。
            # shuaxin=False：左边列表别每插一条就整表重建一次（几百条会卡死）
            xin = self.zimu_mianban.charu_zimu(xu, qi, zhi, guang, shuaxin=False)
            self.shijianzhou.charu_zimu(xin, qi, zhi, guang, hua=False)
            if fu_yuan:
                # 认领本体的样式 / 说话人 / 边距，字体和位置才一致
                self._fu_wai[(qi, zhi, guang)] = dict(fu_yuan)
            hang = self.shijianzhou.kong_hang_gei(xu + 1, tiaoguo=xin)
            self.shijianzhou.shezhi_hang([(xin, hang)], hua=False)
        # 整批改完：界面列表刷一次、字幕条重画一次、SRT / ASS 写一次
        # （时间轴攒了整批的改动，统一重画一次就够）
        self.shijianzhou.update()
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao())
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("设置渐变发光", "wenben")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已给 {jian} 段字幕设置渐变发光" + ("，字幕文件已重写" if xie else "")
        )

    def _zhao_faguang_peidui(self, xu, zimu=None):
        """找这条字幕已经配好的光晕条：同时刻 + 纯文字一样 + 带 \\1fg(hui) 记号

        重设的时候靠它认回来，原地改，不再多插一条。
        """
        if zimu is None:
            zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        if not (0 <= xu < len(zimu)):
            return None
        qi, zhi, wen = zimu[xu][0], zimu[xu][1], zimu[xu][2]
        chun = _ass_chun_wen(wen)
        for i, t in enumerate(zimu):
            if i == xu:
                continue
            if int(t[0]) != int(qi) or int(t[1]) != int(zhi):
                continue
            w = str(t[2] or "")
            if "\\1fg(hui)" in w and _ass_chun_wen(w) == chun:
                return i
        return None

    def _yangshi_yise(self, fu, biao):
        """按这一条自己的样式取块底色（不看说话人）

        取哪个色跟 ⑨ 上那个「提取文字颜色 / 描边颜色」的开关走：默认 c3 描边色
        （那一组真正的代表色），切成文字色就取 c1。样式查不到 / 颜色不是
        #RRGGBB 的给 None（时间轴那边用默认色）。
        """
        ge = biao.get(str(fu.get("yang") or "Default").strip().lower())
        jian = "c3" if self._yanse_qu_bian() else "c1"
        se = str((ge or {}).get(jian) or "").strip()
        if len(se) != 7 or not se.startswith("#"):
            return None
        yanse = QtGui.QColor(se)
        yanse.setAlpha(ZIMU_TOUMING_DU)
        return yanse

    def _kuai_yanse_yise(self, fu, biao):
        """一条字幕该用什么底色：没说话人 / 样式查不到 -> None（用默认蓝）

        取哪个色看 ⑨ 上那个「提取文字颜色 / 描边颜色」的开关：
          取文字色 -> 样式的 c1（文字色）
          取描边色 -> 样式的 c3（描边色）—— 那才是这一组真正的代表色，
                  c1 这时是面板上那个统一色，用它每块都一个样，分不出人
        """
        if not str(fu.get("shuo") or "").strip():
            return None
        return self._yangshi_yise(fu, biao)

    def _yong_yangshi_she_kuai_yanse(self):
        """空白处右键「用样式设置字幕块颜色」：只看样式，不看说话人

        网上投稿的字幕经常没有说话人（大佬们只用样式区分角色），按说话人取色
        会整屏一片默认蓝。这一下直接按每条自己的 Style 查颜色表，并且把
        _yanse_an_yangshi 打开 —— 之后改字、改时间刷新块底色时照样按样式取，
        不会被"按说话人"那套刷回默认色。
        只改块底色，文字 / 时间 / 样式 / 说话人一个都不动。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            self.shezhi_mianban.zhuangtai_shezhi("还没有字幕")
            return
        self._yanse_an_yangshi = True
        self._shuaxin_kuai_yanse(zimu)
        jian = "c3" if self._yanse_qu_bian() else "c1"
        self.shezhi_mianban.zhuangtai_shezhi(
            "已按样式给字幕块上色（取的是"
            + ("描边色" if jian == "c3" else "文字色")
            + "，想换就动 ⑨ 上那个开关再点一次）"
        )

    def _shuaxin_gongju(self, zimu=None, fu_men=None):
        """把当前这条的字段 + 实际生效的样式填进编辑区上方那排"""
        if zimu is None:
            zimu = self.zimu_mianban.zimu_liebiao()
        if fu_men is None:
            fu_men = self._zimu_fu_ji
            if len(fu_men) != len(zimu):
                fu_men = self._zimu_fujia(zimu)
        xu = self.bianji_mianban.dangqian_xu()
        if not (0 <= xu < len(zimu)):
            self.bianji_mianban.shezhi_gongju({}, None)
            return
        fu = dict(fu_men[xu]) if xu < len(fu_men) else {}
        fu["qi"], fu["zhi"] = zimu[xu][0], zimu[xu][1]
        self.bianji_mianban.shezhi_gongju(
            fu, self._hang_gs(xu, zimu, fu_men), str(zimu[xu][2] or "")
        )

    def _hang_gs(self, xu, zimu=None, fu_men=None):
        """第 xu 条实际生效的格式（样式底子 + 行内标签）

        编辑区上方那排的 B/I/U/S 按钮和四个色块显示的就是这个。
        """
        if zimu is None:
            zimu = self.zimu_mianban.zimu_liebiao()
        if fu_men is None:
            fu_men = self._zimu_fu_ji
        if not (0 <= xu < len(zimu)):
            return {}
        _jizhun, biao = self._ass_geshi_biao()
        fu = fu_men[xu] if xu < len(fu_men) else {}
        yang = str(fu.get("yang") or "Default")
        ge = dict(biao.get(yang.strip().lower()) or _ASS_MOREN_YANGSHI)
        pei = self._zimu_pei_ji
        if len(pei) != len(zimu):
            pei = self._zimu_pipei(zimu)
        yuan = pei[xu][2] if xu < len(pei) else ""
        _qi, _zhi, wenben = zimu[xu]
        # 跟画面里一个规矩：整条（文字 + 行内标签）都没动过才照原文来
        wen = (
            str(yuan or "")
            if yuan and _ass_yuan_wen(yuan) == _ass_yuan_wen(wenben)
            else str(wenben or "")
        )
        _hang, gs = _jie_ass_tiao(wen, ge, biao)
        return gs

    def _shou_xin_zimu(self, xin_zimu):
        """一段字幕出来了：新增一条，或者并回上一条

        (起, 止, 文字)        -> 新增
        (起, 止, 文字, True)  -> 提字幕那边说「跟上一段是同一句」（中途断了一下），
                                 改上一条，不新增
        """
        if len(xin_zimu) >= 4 and xin_zimu[3]:
            self._he_dao_shang_yi_tiao(xin_zimu[0], xin_zimu[1], xin_zimu[2])
        else:
            self._jia_zimu_kuai(*xin_zimu[:3])

    def _he_dao_shang_yi_tiao(self, qi_ms, zhi_ms, wenben):
        """把这一段的起止和文字改到上一条字幕上（提取时同一句被拆成两段走这儿）

        不新增行、不写文件 —— 提取还在跑，SRT / ASS 跑完统一定。
        """
        shu = self.zimu_mianban.zimu_shu()
        if shu <= 0:
            self._jia_zimu_kuai(qi_ms, zhi_ms, wenben)
            return
        xu = shu - 1
        self.zimu_mianban.gai_zimu_shijian(xu, qi_ms, zhi_ms)
        self.zimu_mianban.gai_zimu_wenben(xu, wenben)
        self.shijianzhou.shezhi_zimu(self.zimu_mianban.zimu_liebiao())
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao(), xu)

    def _jia_zimu_kuai(self, qi_ms, zhi_ms, wenben):
        """新建一条字幕：三处（硬字幕列表 / 底部时间轴 / 字幕编辑列表）一起加

        返回新的一条插在第几行 —— 是按时间插的，不一定是最后一行。
        """
        wei = self.zimu_mianban.tianjia_zimu(qi_ms, zhi_ms, wenben)
        self.shijianzhou.tianjia_zimu(qi_ms, zhi_ms, wenben)
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao())
        self._ji_chexiao("新建一条", "xinjian")
        return wei

    def _jia_zimu_kuai_zai(self, wei, qi_ms, zhi_ms, wenben):
        """新建一条字幕并插在第 wei 行前面（遮盖矢量图用：要压在它盖的那条前头）"""
        wei = max(0, min(int(wei), self.zimu_mianban.zimu_shu()))
        zai = self.zimu_mianban.charu_zimu(wei, qi_ms, zhi_ms, wenben)
        self.shijianzhou.charu_zimu(wei, qi_ms, zhi_ms, wenben)
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao())
        self._ji_chexiao("新建一条", "xinjian")
        return zai

    def _shoudao_xuan_zhong_zimu(self, xu):
        """字幕列表 ↔ 时间轴 ↔ 字幕编辑：选中同一段，几处高亮对齐，时间轴滚过去"""
        self.shijianzhou.shezhi_xuan_zhong(xu)
        self.zimu_mianban.shezhi_xuan_zhong(xu)
        self.bianji_mianban.shezhi_xuan_zhong(xu)
        self._shuaxin_gongju()
        self.shijianzhou.gundong_dao_zimu(xu)

    def _shoudao_shuangji_zimu(self, xu):
        """时间轴上双击某块字幕 -> 翻到「字幕编辑」页，光标放进编辑框，直接开打

        选中那一步（时间轴描框 / 两个列表高亮 / 编辑区换成这条）已经由紧挨
        着发过来的 xuan_zhong 走完了，这里只剩两件事：把页翻过来、把焦点给
        编辑框。
        """
        xu = int(xu)
        if xu < 0:
            return
        try:
            if self.you_tabs.currentWidget() is not self.bianji_mianban:
                self.you_tabs.setCurrentWidget(self.bianji_mianban)
        except Exception as cuowu:  # noqa
            logger.warning(f"视频工作台：双击字幕块切页失败 {cuowu}")
            return
        kuang = self.bianji_mianban.kuang

        def _kai_da():
            # 等这次双击的尾巴走完再抢焦点：当场 setFocus 会被随后的
            # 鼠标处理（第二次松开）抢回去
            if not kuang.isEnabled():
                return
            kuang.setFocus(Qt.MouseFocusReason)
            # 光标落到末尾：接着敲是往后接，不会把原来的字顶掉
            kuang.moveCursor(QtGui.QTextCursor.End)

        QtCore.QTimer.singleShot(0, _kai_da)

    def _bofangtou_xuanzhong_genjin(self):
        """「播放头选中」：播放头压在哪条字幕里，就把那条设成选中

        跟手动点它一个效果：时间轴描绿框、字幕列表跟着选、编辑区切过去。
        只在"压到的换了一条"时才动手 —— 播放中每帧都重设会把列表和编辑框
        刷个不停，正打着字也会被打断。压在没字幕的地方保持上一次的选中，
        不清空（这是你要的那样）。

        这里不走 _shoudao_xuan_zhong_zimu：那条还带一句"时间轴滚到这条"，
        播放中会跟时间轴自己的滚动（播放头锁中间 / 播放头往前走）打架。
        """
        if not self._bofangtou_xuanzhong or self._chexiao_zhong:
            return          # 撤销摆回存档那会儿不跟 —— 会把选中抢走还滚列表
        xu = self.zimu_mianban.zimu_xu_zai_ms(self._bofang_ms)
        if xu < 0 or xu == self._bofangtou_xuanzhong_zimu:
            return
        self._bofangtou_xuanzhong_zimu = xu
        self.shijianzhou.shezhi_xuan_zhong(xu)
        self.zimu_mianban.shezhi_xuan_zhong(xu)
        # 播放中每跨一条字幕都走到这儿。右键「选中播放头之前 / 之后所有字幕
        # 块」选上几百块之后，下面这两样每跨条都要把整份字幕过一遍（候选池
        # 逐行拆句去重、工具排全表重算）—— 几百行时一次几十毫秒，一秒跨几条
        # 就是持续卡顿。播放时用户不会去点候选，这两样都跳过；暂停 / 手动点
        # 选的时候照旧重建（见 _shezhi_zai_bofang 里补的那一次）。
        zai_bo = bool(self.zhengzai_bofang)
        self.bianji_mianban.shezhi_xuan_zhong(xu, chongjian=not zai_bo)
        if not zai_bo:
            self._shuaxin_gongju()

    def _shoudao_xuan_zhong_duo(self, hang):
        """字幕列表里多选 / 全选：时间轴整批跟着高亮（不动播放头）"""
        if len(hang) < 2:
            return
        self.shijianzhou.shezhi_xuan_zhong_duo(hang)

    def _shoudao_kuang_xuan_kuai(self, hang):
        """时间轴上框选了一批字幕块：字幕列表整批跟着选中（跟列表里多选一回事）"""
        hang = [int(x) for x in (hang or [])]
        if not hang:
            return
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)

    # ---- 改字幕 ----
    def _shoudao_gongju(self, jian, zhi):
        """编辑区上方那排改了东西 -> 落到当前这一条字幕上

        行内标签（B/I/U/S/fn/四个颜色）是直接改进文字里那一对花括号；样式 /
        说话人 / 层 / 边距 / 特效 / 注释是那一行的字段；时间走改时间那条路。
        """
        if jian == "moshi":
            # 上面那排切了「时间 / 帧」：字幕列表的时间两列跟着换
            # （这是全局显示设置，跟有没有选中字幕无关，所以放在最前）
            self.bianji_mianban.shezhi_xianshi_moshi(
                str(zhi or "") == "zhen"
            )
            return
        if jian == "gen_tiao":
            # 「选中字幕时画面跟着跳」：全局开关，跟当前有没有选中哪条无关
            self._gen_tiao = bool(zhi)
            for ming in ("bianji_mianban", "zimu_mianban"):
                mian = getattr(self, ming, None)
                if mian is not None and hasattr(mian, "shezhi_zidong_tiao"):
                    mian.shezhi_zidong_tiao(self._gen_tiao)
            self._cun_kaiguan(JIEMIAN_GEN_TIAO, self._gen_tiao)
            return
        if jian == "shishi_gun":
            # 「时间轴实时滚动」：全局开关
            self._shishi_gun = bool(zhi)
            self.shijianzhou.shezhi_shishi_gun(self._shishi_gun)
            self._cun_kaiguan(JIEMIAN_SHISHI_GUN, self._shishi_gun)
            return
        if jian == "bofangtou_xuanzhong":
            # 「播放头选中」：全局开关。刚勾上就立刻按现在的播放头选一次，
            # 不用等下一次定位
            self._bofangtou_xuanzhong = bool(zhi)
            self._cun_kaiguan(
                JIEMIAN_BOFANGTOU_XUANZHONG, self._bofangtou_xuanzhong
            )
            if self._bofangtou_xuanzhong:
                self._bofangtou_xuanzhong_genjin()
            return
        if jian == "yangku":
            # 「样式库」：开样式管理器（入口在样式编辑器里，这条留着兜底）
            self._kai_yangshi_guanli()
            return
        if jian == "bianji":
            # 「编辑」：不看有没有选中字幕 —— 没选中也能开（载入 Default），
            # 管理器左侧那条列表想编哪个样式点哪个，不用先去列表里选字幕块
            self._kai_yangshi_bianji()
            return
        xu = self.bianji_mianban.dangqian_xu()
        zimu = self.zimu_mianban.zimu_liebiao()
        if jian == "zhushi":
            # 列表里多选着的时候勾「注释」：一次把选中的这几条全设成注释
            # （Ctrl+A 全选再打勾 = 把整屏字幕全藏了）
            duo = self.bianji_mianban.xuan_zhong_hang()
            if len(duo) >= 2:
                self._piliang_zhushi(duo, bool(zhi))
                return
        if jian in ("yang", "shuo"):
            # 多选着的时候挑样式 / 说话人：一次把这批全改（跟注释一个路子）。
            # 单选还是走下面那条老路。
            duo = self.bianji_mianban.xuan_zhong_hang()
            if len(duo) >= 2:
                self._piliang_hang_fu(duo, jian, zhi)
                return
        if not (0 <= xu < len(zimu)):
            return
        if jian == "xiayihang":
            self._tiao_xiayitiao()
            return
        if jian == "tag":
            ming, can = zhi[0], zhi[1]
            xuan = zhi[2] if len(zhi) > 2 else None
            wen = str(zimu[xu][2] or "")
            if xuan and ming in ("fn", "b", "i", "u", "s"):
                # 编辑框里选中了一段：只给这一段插标签（照 AEG）
                # B/I/U/S 尾巴上用反向标签（{\b1}…{\b0}），这样就掀不掉前面
                # 已经打好的颜色；字体用 {\r} 截断。
                kuai = _suo_zai_kuai(wen, xuan)
                if kuai:
                    # 选区落在一个已经存在的标签块里（{\u1} 这种）：并进去，
                    # 别在块中间插一段又补 {\r}，那会把块劈成两半
                    if ming == "fn":
                        biao = "\\fn" + str(can)
                    else:
                        biao = "\\%s%s" % (ming, "1" if can else "0")
                    xin = _jia_jin_kuai(wen, kuai, biao)
                elif ming == "fn":
                    xin = _wei_yiduan(wen, xuan, "{\\fn" + str(can) + "}", "{\\r}")
                else:
                    kai, fan = ("1", "0") if can else ("0", "1")
                    xin = _wei_yiduan(
                        wen, xuan,
                        "{\\%s%s}" % (ming, kai),
                        "{\\%s%s}" % (ming, fan),
                    )
            elif ming == "fn":
                xin = _jia_biaoqian(wen, f"\\fn{can}")
            elif can:
                xin = _jia_biaoqian(wen, f"\\{ming}1")
            else:
                xin = _qu_biaoqian(wen, ming)
            self._huan_zimu_wenben(xu, xin)
            return
        if jian == "yanse":
            wei, se = zhi[0], zhi[1]
            xuan = zhi[2] if len(zhi) > 2 else None
            a = zhi[3] if len(zhi) > 3 else 0
            jiu_a = zhi[4] if len(zhi) > 4 else None
            # 主色写 \c（Aegisub 那四个色块就是这么写的），其它三个照 ASS 写
            bian = {"c1": "\\c", "c2": "\\2c", "c3": "\\3c", "c4": "\\4c"}
            tou = bian.get(wei) or bian["c1"]
            # 透明度跟调之前一样就只写颜色（AEG 不动透明度时只出 \c&H..&，
            # 不会顺带甩一个 \1a&H00& 出来）
            biao = tou + str(se)
            if jiu_a is None or int(a) != int(jiu_a):
                biao += _touming_biaoqian(wei, a)
            wen = str(zimu[xu][2] or "")
            if xuan:
                # 选中的那一段上色，尾巴 {\r} 截断 —— 后面的字还是原来的颜色
                kuai = _suo_zai_kuai(wen, xuan)
                if kuai:
                    # 选区落在已有的标签块里（{\u1}）：并进去，别把块劈开
                    xin = _jia_jin_kuai(wen, kuai, biao)
                else:
                    xin = _wei_yiduan(wen, xuan, "{" + biao + "}", "{\\r}")
            else:
                xin = _qu_biaoqian(wen, wei)
                xin = _jia_biaoqian(xin, biao)
            self._huan_zimu_wenben(xu, xin)
            return
        if jian in ("qi", "zhi"):
            qi, zhi_ms = int(zimu[xu][0]), int(zimu[xu][1])
            if jian == "qi":
                qi = max(0, int(zhi))
            else:
                zhi_ms = max(0, int(zhi))
            if zhi_ms < qi:
                qi, zhi_ms = zhi_ms, qi
            self._shoudao_zimu_tuo(xu, qi, zhi_ms)
            return
        # 剩下的都是那一行的字段
        if jian == "yang":
            # 选了只有样式库里才有的样式：先把它搬进当前字幕的样式表，
            # 不然这一行在 ASS 里查不到样式，画面会退回 Default
            self._ku_yangshi_bu_jin(zhi)
        fu = dict(self.bianji_mianban.hang_fu(xu))
        fu.update(self.zimu_mianban.hang_fu(xu))
        fu[jian] = zhi
        self.zimu_mianban.shezhi_hang_fu(xu, fu)
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao(), xu)
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("改字段", "gongju")
        self.shezhi_mianban.zhuangtai_shezhi(
            "字幕已改" + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _piliang_zhushi(self, hang, kai):
        """把选中的这几条一起设成注释 / 取消注释（等于 AEG 全选后打勾）

        注释行存进 ASS 是 Comment 行，画面上不显示 —— 想整屏藏字幕就
        Ctrl+A 全选再打勾；只藏一条就单选后打勾（走原来那条路）。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        hang = [int(x) for x in (hang or []) if 0 <= int(x) < len(zimu)]
        if not hang:
            return
        for i in hang:
            fu = dict(self.bianji_mianban.hang_fu(i))
            fu.update(self.zimu_mianban.hang_fu(i))
            fu["zhushi"] = bool(kai)
            self.zimu_mianban.shezhi_hang_fu(i, fu)
        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        # 整表重建会把多选冲掉，重新选回原来这一批
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("批量注释")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已把 {len(hang)} 条设成"
            + ("注释（画面上不显示）" if kai else "普通字幕（照常显示）")
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _qing_kong_wenben(self, xu_lie=None):
        """时间轴右键「清空文本」：把字幕块的文字清空，块 / 时间 / 样式 / 说话人全留着

        xu_lie 给 None = 全部字幕块（非选中块菜单里那一项，不用先选中任何块）；
        给一串下标就只清那几个。以前要清空只能"字幕列表全选 + 在编辑框里删字"
        —— 那条路是把同一版文字整批写进选中的每一行，字段跟着内容搬，多行一起
        清空时容易串到别的块上。这条只动文字，别的一个字段都不碰。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if xu_lie is None:
            hang = list(range(len(zimu)))
        else:
            hang = [int(i) for i in (xu_lie or []) if 0 <= int(i) < len(zimu)]
        if not hang:
            return
        qing = 0
        for i in hang:
            if not str(zimu[i][2] or ""):
                continue                    # 本来就是空的，不用动
            self.zimu_mianban.gai_zimu_wenben(i, "")
            self.shijianzhou.gai_zimu_wenben(i, "")
            self.bianji_mianban.gai_wenben_ji(i, "")
            qing += 1
        zimu = self.zimu_mianban.zimu_liebiao()
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)   # 整表重建会把多选冲掉
        self._shuaxin_huamian_zimu()
        if qing:
            self._ji_chexiao("清空文本", "wenben")
            xie = self._chong_xie_zimu_wenjian("清空文本", "wenben")
        else:
            xie = False
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已清空 {qing} 段字幕的文字（块、时间、样式、说话人都留着）"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _piliang_hang_fu(self, hang, jian, zhi):
        """把选中的这几条一起改同一行的字段（样式 / 说话人）

        多选着的时候在上面挑样式，等于给这批全换样式（Ctrl+A 全选再挑 =
        整屏换一个样式）；说话人同理。只改这一样，别的字段原样留着。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        hang = [int(x) for x in (hang or []) if 0 <= int(x) < len(zimu)]
        if not hang:
            return
        if jian == "yang":
            # 选了只有样式库里才有的样式：先搬进当前字幕的样式表，
            # 不然这几行在 ASS 里查不到样式，画面会退回 Default
            self._ku_yangshi_bu_jin(zhi)
        for i in hang:
            fu = dict(self.bianji_mianban.hang_fu(i))
            fu.update(self.zimu_mianban.hang_fu(i))
            fu[jian] = zhi
            self.zimu_mianban.shezhi_hang_fu(i, fu)
        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        # 整表重建会把多选冲掉，重新选回原来这一批
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("批量改字段", "gongju")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已把 {len(hang)} 条的"
            + ("样式" if jian == "yang" else "说话人")
            + f"改成「{zhi}」"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shuohua_ji_zhun_yangshi(self):
        """分说话人时建新样式用的模板：优先 Default，其次第一条

        返回编辑器那套字段（跟 ym_jiao_cun 吃的一样）。
        """
        tou = (self._ass_yuan or {}).get("tou") or []
        di = None
        for yuan in tou:
            hang = _ass_yangshi_tiao(yuan)
            if not hang:
                continue
            zi = _ass_geshi(hang)
            if di is None:
                di = zi
            if str(hang.get("Name") or "").strip().lower() == "default":
                return zi
        return di

    def _yanse_qu_bian(self):
        """面板 ⑨ 现在取的是不是描边色（"wen" 文字内部 / "bian" 外圈描边）"""
        try:
            return self.shezhi_mianban.yanse_mubiao() == "bian"
        except Exception:      # noqa
            return False

    def _kaishi_shuohua_fenpei(self):
        """⑨「用颜色设置样式和说话人」：按提取到的文字颜色分说话人 / 样式

        行里带括号（「」（）() 这些，不管在开头还是前头挂了角色名）的算对话，
        整行没括号的算旁白。对话按颜色聚类分成 说话人1 / 说话人2 …（每种颜色
        一个，主色就是这组的代表色）；没抠到颜色的那些单独一组。
        每组当场建一个同名样式；同名样式已经存在就整条替换，不留旧的。
        新建 / 替换的样式一律照面板 ⑨ 的提取设置走：描边颜色、描边宽度用面板
        上的值，阴影 0；文字位置（边距 + 对齐）照预览框右键设的那一套，所有
        样式共用。
        分组先在预览框里过目，点确定才写进去。
        """
        # 走这条路就是"我要按说话人上色"：把「用样式设置字幕块颜色」那个
        # 标记关掉，之后刷新块底色恢复成按说话人取（不然切不回去，得重开程序）
        self._yanse_an_yangshi = False
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "时间轴上没有字幕块。\n"
                "先跑一遍硬字幕提取，或者拖一份 ASS / SRT 进来。",
            )
            return
        if self._ass_yuan is None:
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "这份字幕还没读进样式表，分不了说话人 / 样式。\n"
                "先把 ASS 字幕拖进来（或先跑一遍硬字幕提取），再点这个。",
            )
            return
        # 按哪种颜色分组：跟着面板 ⑨ 那个开关走。取的是描边色就按 \3c 分，
        # 取的是文字色就按 \c 分（否则描边模式下行行文字色都一样，会全并成一组）
        qu_bian = self._yanse_qu_bian()
        tiao = [
            (_shuohua_qu_se(wen, qu_bian), _shi_duihua(wen))
            for _qi, _zhi, wen in zimu
        ]
        # 非阻塞（跟「切片设置」一个规矩）：开着预览框照样能操作时间轴。
        # 已经开着一个就把它抬到前头，不开第二个。
        kuang = getattr(self, "_fenpei_kuang", None)
        if kuang is not None:
            kuang.show()
            kuang.raise_()
            kuang.activateWindow()
            return
        # 预览框里那套「边距 / 对齐」的出场值照基准样式（Default）来 —— 不去
        # 动它，建出来的样式位置就跟原来一模一样
        ji_zhun = self._shuohua_ji_zhun_yangshi() or {}
        bianju = {
            k: ji_zhun[k]
            for k in ("an", "ml", "mr", "mv")
            if ji_zhun.get(k) is not None
        }
        dlg = ShuohuaFenpeiDialog(tiao, self._zimu_yangshi_ming(), bianju, self)
        dlg.accepted.connect(lambda: self._shuohua_fenpei_ding(dlg))
        dlg.finished.connect(lambda _=0: self._wang_fenpei_kuang(dlg))
        dlg.tiao_dao.connect(self._fenpei_kuang_tiao_dao)
        self._fenpei_kuang = dlg
        dlg.show()

    def _fenpei_kuang_tiao_dao(self, xu):
        """预览框里点了个行号：选中那条字幕，播放头也挪到它的开头

        预览框是非阻塞的，点完照旧停在屏幕上（还能接着点别的行号），这边直接
        把时间轴、字幕列表、编辑区一起拨到那一条上，画面上也就看到它了。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        if not (0 <= xu < len(zimu)):
            return
        self._shoudao_xuan_zhong_zimu(xu)
        self._shoudao_zimu_qi_tiao(zimu[xu][0])

    def _wang_fenpei_kuang(self, dlg):
        """预览框关了：把引用放掉（不然下次点这个按钮只会把旧框再抬起来）"""
        if getattr(self, "_fenpei_kuang", None) is dlg:
            self._fenpei_kuang = None
        dlg.deleteLater()

    def _shuohua_fenpei_ding(self, dlg):
        """预览框点了确定：照这份分组把样式建出来，再逐条套上说话人 + 样式

        框是非阻塞的，点确定时时间轴可能已经被动过了 —— 先对一下字幕条数，
        对不上就直接收手（下标全乱，硬套会串行）。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if len(zimu) != dlg.tiao_shu():
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "字幕条数跟开框那会儿不一样了（框开着的时候动过时间轴？）。\n"
                "这次分组对不上号，把预览框关掉重新点一次吧。",
            )
            return
        fen = dlg.fen_zu()
        if not fen:
            return
        # 按哪种颜色分的组（面板 ⑨ 那个开关）：取描边色就把主色落到描边上
        qu_bian = self._yanse_qu_bian()
        # 这份分组反过来写回「设置说话人+样式」那 12 个槽位（槽位1 旁白、
        # 槽位2 说话人1…），没占到的槽位原样留着
        self._xie_hui_caowei(dlg.caowei_pei())
        ji_zhun = self._shuohua_ji_zhun_yangshi()

        # 预览框里那套「边距 / 对齐」（右键设的）——所有样式共用这一个，建每个
        # 样式都照它写位置，不再照抄基准样式的位置
        bianju = dlg.bianju()

        # 1) 每行（对话组 / 旁白 / 没取到色的）都照这次的设置建一个样式：
        #    同名样式已经存在就整条替换掉 —— 每部片子都要重新提取一遍，样式
        #    必须跟着这次的色和提取设置走，留着上一部留下的旧的会对不上
        jian_le = 0
        for zu in fen:
            ming = str(zu["yang"] or zu["ming"] or "").strip()
            if not ming or ji_zhun is None:
                continue
            zi = dict(ji_zhun)
            zi["name"] = ming
            zi.update(bianju)               # 文字位置：左 / 右 / 垂直边距 + 对齐
            # 先照面板 ⑨ 把描边色 / 描边宽写进去，再按"这次取的是哪种颜色"
            # 落主色：取文字色 -> 主色进文字（c1）；取描边色 -> 主色进描边（c3），
            # 文字内部用面板上那个色
            self._tiqu_bian_ru(zi)
            if zu["se"] is not None:
                if qu_bian:
                    zi["c3"] = _se_hao(zu["se"])    # 主色 = 这组的代表色（描边）
                    zi["c1"] = self._mianban_se_hao()
                else:
                    zi["c1"] = _se_hao(zu["se"])    # 主色 = 这组的代表色
                                                    # （旁白 = 旁白里最多的那个色）
            # 只有「没取到色」的那种没代表色，主色沿用基准样式
            if self.ym_jiao_cun("", zi):
                jian_le += 1

        # 2) 每条套上说话人 + 样式（照套槽位那套写法）
        gai = 0
        for zu in fen:
            shuo = str(zu["ming"] or "").strip()
            yang = str(zu["yang"] or "").strip() or "Default"
            self._ku_yangshi_bu_jin(yang)
            for i in zu["xu"]:
                if not (0 <= i < len(zimu)):
                    continue
                fu = dict(self.bianji_mianban.hang_fu(i))
                fu.update(self.zimu_mianban.hang_fu(i))
                fu["shuo"] = shuo
                fu["yang"] = yang
                self.zimu_mianban.shezhi_hang_fu(i, fu)
                gai += 1

        # 3) 说话人 + 样式都套好了，行首那段 ⑨ 提取时写进去的颜色 / 描边代码
        #    就完成使命了 —— 清掉，留着只会跟样式的颜色 / 描边打架
        #    （逐条改字：整表重塞是按"内容"搬字段的，字一变字段就找不回来了）
        tao = [self.shijianzhou.zimu_hang(i) for i in range(len(zimu))]
        for i, (_qi, _zhi, wen) in enumerate(zimu):
            self.zimu_mianban.gai_zimu_wenben(i, _qing_tiqu_yanse(wen))
        zimu = self.zimu_mianban.zimu_liebiao()
        # 时间轴上那些块也得换成清完的文本，不然块上还挂着旧的颜色代码
        self.shijianzhou.shezhi_zimu(zimu)
        self.shijianzhou.shezhi_hang([(i, tao[i]) for i in range(len(zimu))])

        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("分说话人")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"分好 {len(fen)} 组（样式 {jian_le} 个，同名的已替换），共 {gai} 条"
            f"，边距对齐 {_duiqi_ming(bianju)}"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _mianban_se_hao(self):
        """面板 ⑨ 上那个颜色按钮的色号（#RRGGBB）—— 取描边色时当文字内部色用"""
        se = getattr(self.shezhi_mianban, "yanse_bian_se", None)
        try:
            return QtGui.QColor(se if se is not None else "#FFFFFF").name().upper()
        except Exception:      # noqa
            return "#FFFFFF"

    def _tiqu_bian_ru(self, zi):
        """把面板 ⑨「提取颜色」那套设置写进这份样式

        描边颜色 / 描边宽度用面板上填的值，阴影一律 0 —— 每部片子都要重新
        提取一遍，样式得跟着这次面板上的设置走；基准样式自带的那条黑描边
        + 2.0 阴影不能带上。
        """
        mian_bian = getattr(self.shezhi_mianban, "yanse_bian_se", None)
        if mian_bian is not None:
            se_bian = QtGui.QColor(mian_bian)
            zi["c3"] = se_bian.name().upper()
            zi["a3"] = max(0, min(255, se_bian.alpha()))
        try:
            zi["bord"] = float(
                max(0, int(self.shezhi_mianban.yanse_bian_kuan.value()))
            )
        except Exception:      # noqa
            pass
        zi["shad"] = 0.0

    def _caowei_kuang(self):
        """现在开着的「设置说话人+样式」槽位窗口（没开给 None）

        这个窗口是样式编辑器弹出来的，实例挂在样式编辑器上 —— 不是挂在
        shezhi_mianban 上（那边去拿永远拿不到，窗口就不会跟着刷新）。
        """
        bianji = getattr(self, "_yangshi_chuang", None)
        if bianji is None:
            return None
        return getattr(bianji, "_caowei_chuang", None)

    def _duqu_shuohua_caowei(self):
        """槽位窗口点了「读取颜色和样式」：从字幕里把绑定读回那 12 个槽位

        跑完一遍「用颜色设置样式和说话人」，颜色代码就清掉了，没法照着颜色
        再分第二轮；但每条字幕上已经写着说话人（shuo）和样式（yang）。这儿按
        字幕顺序扫一遍，同一个「说话人 + 样式」只占一个槽位，谁先出现谁排在
        前面，最多 12 个（第 13 个往后本来就没有快捷键）。
        读到的只填进开着的那个窗口，不写盘 —— 那边点「确定」才存。
        """
        chuang = self._caowei_kuang()
        if chuang is None:
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)
        cao = []
        jian = set()
        for i in range(len(zimu)):
            fu = fu_men[i] if i < len(fu_men) else {}
            shuo = str(fu.get("shuo") or "").strip()
            yang = str(fu.get("yang") or "").strip() or "Default"
            if not shuo and yang == "Default":
                continue                # 还没绑过的行：不算
            k = (shuo, yang)
            if k in jian:
                continue                # 同一个人 + 同一个样式：只占一个槽位
            jian.add(k)
            cao.append({"shuohua": shuo, "yangshi": yang})
            if len(cao) >= SHUOHUA_CAOWEI:
                break
        if not cao:
            self.shezhi_mianban.zhuangtai_shezhi(
                "字幕里还没绑过说话人 / 样式 —— 先跑一遍「用颜色设置样式和说话人」"
            )
            return
        chuang.chong_tian(cao)          # 不足 12 个它自己补空
        self.shezhi_mianban.zhuangtai_shezhi(
            f"从字幕读到 {len(cao)} 组说话人 + 样式，点「确定」才保存"
        )

    def _xie_hui_caowei(self, xin):
        """把分组结果写回「设置说话人+样式」那 12 个槽位

        xin = [{"shuohua":…, "yangshi":…}, …]，从槽位1 往后排。12 个槽位整份重写：
        本次没占到的（组数不到 12）一律清空 —— 「设置说话人+样式」那边显示的
        永远就是最近这一次分组的结果，不留上一部片子的旧值。
        样式编辑器那个槽位窗口要是开着，同步刷新一遍。
        """
        try:
            pei = du_zidonghua_peizhi()
            cao = [
                {
                    "shuohua": str((x or {}).get("shuohua") or ""),
                    "yangshi": str((x or {}).get("yangshi") or "Default"),
                }
                for x in list(xin or [])[:SHUOHUA_CAOWEI]
            ]
            # 组数不到 12：后面几个槽位清空（不留上一次的旧名字 / 旧样式）
            while len(cao) < SHUOHUA_CAOWEI:
                cao.append({"shuohua": "", "yangshi": "Default"})
            pei["caowei"] = cao[:SHUOHUA_CAOWEI]
            if not xie_zidonghua_peizhi(pei):
                self.shezhi_mianban.zhuangtai_shezhi("槽位配置写不进去")
                return
        except Exception as cuowu:  # noqa
            logger.error(f"槽位配置写不回去：{cuowu}")
            return
        chuang = self._caowei_kuang()
        if chuang is not None:
            try:
                chuang.chong_tian(pei["caowei"])
            except Exception:  # noqa
                pass

    def _tao_caowei(self, hao, hang=None):
        """套槽位：把选中的字幕的「说话人 + 样式」设成第 hao 个槽位

        F1~F12 和字幕列表右键菜单都走这里；槽位在样式编辑器的
        「自动化脚本 ▸ 设置说话人+样式 配置管理」里配。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if hang is None:
            hang = self.bianji_mianban.xuan_zhong_hang()
        hang = [int(x) for x in (hang or []) if 0 <= int(x) < len(zimu)]
        if not hang:
            self.shezhi_mianban.zhuangtai_shezhi("先选中要套槽位的字幕")
            return
        cao = du_zidonghua_peizhi().get("caowei") or []
        if not (0 <= hao < len(cao)):
            return
        shuo = str(cao[hao].get("shuohua") or "")
        yang = str(cao[hao].get("yangshi") or "Default")
        if not shuo and yang == "Default":
            self.shezhi_mianban.zhuangtai_shezhi(
                f"槽位{hao + 1:02d} 还没配"
                "（样式编辑器 ▸ 自动化脚本 ▸ 设置说话人+样式）"
            )
            return
        # 槽位配的是样式库里的样式：先搬进当前字幕的样式表
        self._ku_yangshi_bu_jin(yang)
        for i in hang:
            fu = dict(self.bianji_mianban.hang_fu(i))
            fu.update(self.zimu_mianban.hang_fu(i))
            fu["shuo"] = shuo
            fu["yang"] = yang
            self.zimu_mianban.shezhi_hang_fu(i, fu)
        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        # 整表重建会把多选冲掉，重新选回原来这一批
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self._zimu_tiao_wen = None
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("套槽位")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"槽位{hao + 1:02d} 套到 {len(hang)} 条："
            f"说话人「{shuo or '（空）'}」样式「{yang}」"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _zhixing_kuohao(self, hang):
        """【-批量添加方括号】：给选中字幕的文字套上「」

        照 AEG 那个 Lua 脚本的规矩，这三种跳过：
          说话人 / 样式里含排除关键词的
          文本本身已经是（…）/ (…) 的
          文本里已经有排除符号的（「」『』（）() …）
        开头的特效标签（花括号包起来那种）留在引号外面，标签原样不动。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        hang = [int(x) for x in (hang or []) if 0 <= int(x) < len(zimu)]
        if not hang:
            self.shezhi_mianban.zhuangtai_shezhi("先选中要套括号的字幕")
            return
        pei = du_zidonghua_peizhi()
        guan = [str(x) for x in (pei.get("paichu_ci") or []) if str(x)]
        fuhao = [str(x) for x in (pei.get("paichu_fuhao") or []) if str(x)]
        # 外面套什么：配置里那两栏（默认就是「 和 」），可以写代码
        zuo = str(pei.get("kuohao_zuo") or "「")
        you = str(pei.get("kuohao_you") or "」")
        # 套在哪儿：zhengwen = 正文开头（标签块之后，老行为）
        #           hangtou  = 行最开头（标签块之前）
        # 行首那串渐变 / 发光代码里带 \r 的话，插在它后面会被 \r 重置掉，
        # 这种情况就得用 hangtou
        fang = "hangtou" if str(pei.get("kuohao_weizhi") or "") == "hangtou" \
            else "zhengwen"
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)

        gai = 0
        for i in hang:
            fu = fu_men[i] if i < len(fu_men) else {}
            shuo = str(fu.get("shuo") or "")
            yang = str(fu.get("yang") or "")
            if any(k in shuo or k in yang for k in guan):
                continue        # 旁白之类的：不套
            jiu = str(zimu[i][2] or "")
            # 开头连着好几个标签块（{\fad(..)}{\pos(..)} 这种）都算标签，
            # 括号只套在正文外面，标签原样留在前头
            tou = re.match(r"^((?:\{[^}]*\})+)", jiu)
            biaoqian = tou.group(1) if tou else ""
            zhengwen = jiu[len(biaoqian):]
            chun = re.sub(r"\{[^}]*\}", "", zhengwen)
            if not chun.strip():
                continue        # 只有标签 / 空行
            if re.match(r"^（.+）$", chun) or re.match(r"^\(.+\)$", chun):
                continue        # 已经是括号了
            # 排除分两类：带 \ 或以 { 开头的是「代码」，只在整条原文里找；
            # 其它是「符号」，只看剥掉标签的正文 —— 不然 {\pos(75,705)} 里的
            # 括号会被当成"正文里已经有括号了"，一条都加不上
            if any(
                (h in jiu) if ("\\" in h or h.startswith("{")) else (h in chun)
                for h in fuhao
            ):
                continue
            if fang == "hangtou":
                # 套的东西排在最前：{\fn..}「{\r} 里的 \r 先重置，后面那串
                # 渐变 / 发光标签再生效 —— 不然 \r 会把它们全打回样式默认值
                xin = zuo + biaoqian + zhengwen + you
            else:
                xin = biaoqian + zuo + zhengwen + you
            # 文字一改，_fu_wai 里按「起止 + 文字」记的那份样式就再也找不回来
            # 了（加发光插进来的光晕条是这么记的，一加括号就掉回 Default、说话
            # 人也空）。所以改字之前先抓一份字段，改完显式写回面板，旧键也搬到
            # 新文字上。
            fu_dang = fu_men[i] if i < len(fu_men) else {}
            jiu_yao = tuple(zimu[i])
            self.zimu_mianban.gai_zimu_wenben(i, xin)
            self.shijianzhou.gai_zimu_wenben(i, xin)
            if fu_dang:
                wai = getattr(self, "_fu_wai", None)
                if wai and jiu_yao in wai:
                    wai[(int(jiu_yao[0]), int(jiu_yao[1]), xin)] = wai.pop(jiu_yao)
                try:
                    self.zimu_mianban.gai_hang_fu(i, dict(fu_dang))
                except AttributeError:
                    pass
            gai += 1

        if not gai:
            self.shezhi_mianban.zhuangtai_shezhi(
                f"这 {len(hang)} 条都不用加（旁白 / 已是括号 / 已有那些符号）"
            )
            return
        self._shezhi_bianji_zimu(
            self.zimu_mianban.zimu_liebiao(), self.bianji_mianban.dangqian_xu()
        )
        # 整表重建会把多选冲掉，重新选回原来这一批
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("括号排除")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已给 {gai} 条套上「」"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _daziji_tao(self, she):
        """样式编辑器里点了「打字机」的确定：给字幕逐字加淡入标签

        自选 = 列表里选中的那几条；全部 = 整份都来。行里已有的特效标签原样
        留着（不会被拆坏），已经加过打字机的不再叠一层；加完 Ctrl+Z 能退回来。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            self.shezhi_mianban.zhuangtai_shezhi("还没有字幕")
            return
        if str((she or {}).get("fanwei")) == "quanbu":
            mu = list(range(len(zimu)))
        else:
            mu = [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]
        mu = [i for i in mu if 0 <= i < len(zimu)]
        if not mu:
            self.shezhi_mianban.zhuangtai_shezhi(
                "先选中要加打字机的字幕（或者把范围改成「全部」）"
            )
            return
        gai = 0
        yi = 0
        for i in mu:
            qi, zhi, jiu = int(zimu[i][0]), int(zimu[i][1]), str(zimu[i][2] or "")
            if re.search(r"\\alphaFF\\t\(", jiu):
                yi += 1             # 这条已经有打字机了，再套一遍会叠两层
                continue
            xin = _daziji(jiu, zhi - qi, she)
            if not xin or xin == jiu:
                continue
            self.zimu_mianban.gai_zimu_wenben(i, xin)
            self.shijianzhou.gai_zimu_wenben(i, xin)
            gai += 1
        if not gai:
            self.shezhi_mianban.zhuangtai_shezhi(
                f"这 {len(mu)} 条都没加成"
                + (f"（{yi} 条已经有打字机了）" if yi else "（空行 / 没有可加的字）")
            )
            return
        self._shezhi_bianji_zimu(
            self.zimu_mianban.zimu_liebiao(), self.bianji_mianban.dangqian_xu()
        )
        # 整表重建会把多选冲掉，重新选回原来这一批
        self.bianji_mianban.shezhi_xuan_zhong_duo(mu)
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        self._shuaxin_huamian_zimu()        # 画面这一刻的字幕按新标签重画
        xie = self._chong_xie_zimu_wenjian("打字机")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已给 {gai} 条加上打字机"
            + (f"，另有 {yi} 条本来就加过" if yi else "")
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _qiehuan_zhushi(self):
        """Alt+S：把当前这条（列表里多选就这一批）在「注释 / 普通」之间翻一下

        直接翻那个「注释」勾选框 —— 它的 toggled 早连着整条链路（单选改一条、
        多选整批改、刷列表和画面、重写 SRT / ASS），不用再走一遍。
        """
        self.bianji_mianban.gongjulan.gou_zhushi.toggle()

    def _huan_zimu_wenben(self, xu, xin):
        """点按钮改出来的文字（加了 / 去了行内标签）：几处一起同步再写回"""
        zimu = self.zimu_mianban.zimu_liebiao()
        if not (0 <= xu < len(zimu)) or str(zimu[xu][2]) == str(xin):
            return
        # 重填编辑框会把选中冲掉：先记下选的是哪几个字，填完再圈回去 ——
        # 连着改颜色 / 字号 / 字体的时候不该每改一次就丢一次选中
        kuang = getattr(self.bianji_mianban, "kuang", None)
        jiu_qi, jiu_zhi, jiu_xuan = -1, -1, ""
        if kuang is not None:
            cur = kuang.textCursor()
            if cur.hasSelection():
                jiu_qi = int(cur.selectionStart())
                jiu_zhi = int(cur.selectionEnd())
                jiu_xuan = kuang.toPlainText()[jiu_qi:jiu_zhi]
        self.zimu_mianban.gai_zimu_wenben(xu, xin)
        self.shijianzhou.gai_zimu_wenben(xu, xin)
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao(), xu)
        if kuang is not None and jiu_xuan:
            # 新文本里同一段字多半还在原位附近（前面可能多插了个标签）
            quanwen = kuang.toPlainText()
            zhao = quanwen.find(jiu_xuan, max(0, jiu_qi - 8))
            if zhao < 0:
                zhao = quanwen.find(jiu_xuan)
            if zhao >= 0:
                ze = kuang.textCursor()
                ze.setPosition(zhao)
                ze.setPosition(zhao + len(jiu_xuan),
                                QtGui.QTextCursor.KeepAnchor)
                kuang.setTextCursor(ze)
        # 文字 / 标签都动了：折行缓存作废，画面和时间轴上的块立刻重画
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("改文字", "wenben")
        self.shezhi_mianban.zhuangtai_shezhi(
            "字幕已改" + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shoudao_shishi_yanse(self, dong):
        """调色板里拖动：画面上当场换颜色，一个字都不写进文件

        dong = (哪个色, ASS 色值, 选区)；None = 这一轮调完了，预览撤掉。
        预览永远拿「调色前那份原文」算，所以拖来拖去不会一层层叠标签。
        """
        if dong is None:
            yuan = getattr(self, "_yulan_yuan", None)
            self._yulan_yuan = None
            if yuan is not None:
                self._hua_yulan(yuan[0], yuan[1])
            return
        wei, se, xuan = dong[0], dong[1], dong[2]
        a = dong[3] if len(dong) > 3 else 0
        jiu_a = dong[4] if len(dong) > 4 else None
        xu = self.bianji_mianban.dangqian_xu()
        zimu = self.zimu_mianban.zimu_liebiao()
        if not (0 <= xu < len(zimu)):
            return
        yuan = getattr(self, "_yulan_yuan", None)
        if yuan is None or yuan[0] != xu:
            yuan = (xu, str(zimu[xu][2] or ""))
            self._yulan_yuan = yuan
        wen = yuan[1]
        # 主色写 \c（Aegisub 那四个色块就是这么写的），其它三个照 ASS 写
        bian = {"c1": "\\c", "c2": "\\2c", "c3": "\\3c", "c4": "\\4c"}
        tou = bian.get(wei) or bian["c1"]
        biao = tou + str(se)
        if jiu_a is None or int(a) != int(jiu_a):
            biao += _touming_biaoqian(wei, a)
        if xuan:
            kuai = _suo_zai_kuai(wen, xuan)
            if kuai:
                xin = _jia_jin_kuai(wen, kuai, biao)
            else:
                xin = _wei_yiduan(wen, xuan, "{" + biao + "}", "{\\r}")
        else:
            xin = _qu_biaoqian(wen, wei)
            xin = _jia_biaoqian(xin, biao)
        self._hua_yulan(xu, xin)

    def _hua_yulan(self, xu, wen):
        """预览：只换内存里的文字 + 重画画面上的字幕（不写文件、不刷列表）

        编辑区也当场换成这份 —— AEG 调颜色时那串 {\\c…\\1a…} 是边调边在编辑区
        里长出来的，不是等点了确定才冒出来。
        """
        self.zimu_mianban.gai_zimu_wenben(xu, wen)
        self.shijianzhou.gai_zimu_wenben(xu, wen)
        if xu == self.bianji_mianban.dangqian_xu():
            kuang = getattr(self.bianji_mianban, "kuang", None)
            huan = getattr(kuang, "gengxin_wenben", None)
            if huan is not None:
                huan(wen)
        self._zimu_hang_ji = None          # 折行缓存作废，按新标签重算
        self._shuaxin_huamian_zimu()

    def _shoudao_xiayitiao(self):
        """焦点在时间轴上按 Ins：换到下一条字幕（跟字幕列表回车一个走法）"""
        self.bianji_mianban.xia_yi_tiao()

    def _tiao_xiayitiao(self):
        """工具栏那个 ✓：跳到下一条；已经是最后一条就在它后面接一条新的"""
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = self.bianji_mianban.dangqian_xu()
        if not (0 <= xu < len(zimu)):
            return
        if xu + 1 < len(zimu):
            self._shoudao_xuan_zhong_zimu(xu + 1)
            return
        qi = int(zimu[xu][1])
        chang = max(300, int(zimu[xu][1]) - int(zimu[xu][0]))
        xin = self._jia_zimu_kuai(qi, qi + chang, "")
        self._shoudao_xuan_zhong_zimu(xin)
        self.shezhi_mianban.zhuangtai_shezhi(
            f"末尾新加一条 · {self._shijian_wenben(qi)} → "
            f"{self._shijian_wenben(qi + chang)}"
        )

    def _kai_yangshi_bianji(self):
        """点了「编辑」：弹样式编辑管理器

        选中了字幕就编它用的那个样式；没选中就编 Default —— 有没有选中都能开
        （管理器左侧那份「全部样式」列表，想编哪条点哪条）。
        改的时候先只改内存里的样式表，画面立刻能看到效果；点「确定 / 应用」
        才写回 ASS。点「取消」就把这次改的退回去，文件也跟着退回去。
        """
        xu = self.bianji_mianban.dangqian_xu()
        zimu = self.zimu_mianban.zimu_liebiao()
        you = 0 <= xu < len(zimu)
        jiu_chuang = getattr(self, "_yangshi_chuang", None)
        if jiu_chuang is not None:
            jiu_chuang.showNormal()
            jiu_chuang.raise_()
            jiu_chuang.activateWindow()
            return
        yang = "Default"
        if you:
            fu_men = self._zimu_fu_ji
            if len(fu_men) != len(zimu):
                fu_men = self._zimu_fujia(zimu)
            fu = fu_men[xu] if xu < len(fu_men) else {}
            yang = str(fu.get("yang") or "Default")
        _jizhun, biao = self._ass_geshi_biao()
        ge = dict(biao.get(yang.strip().lower()) or _ASS_MOREN_YANGSHI)
        ge["name"] = yang
        jiu = dict(ge)
        # 管理器左侧那份「全部样式」：当前字幕样式表里的每一条
        zi_biao = [
            (m, self.ym_jiao_du(m)) for m in self._zimu_yangshi_ming()
        ]
        dlg = YangshiBianjiDialog(
            ge, self, _ziti_ming_men(), _jizhun,
            # 预览里造字体跟画面里同一个函数：字号 / 粗档 / 字距全都一样
            lambda zs: _hua_ziti(zs, 1.0),
            # 下面「自动化脚本」里的槽位配置要拿样式名当候选
            yang_men=self._zimu_yangshi_ming_quan(),
            # 编辑器底下那个「样式库」按钮 -> 开样式管理器
            kai_ku=self._kai_yangshi_guanli,
            # 左侧「全部样式」列表（点了就切过去编它）
            yang_biao=zi_biao,
        )
        self._yangshi_chuang = dlg
        # 正编的那条会随左侧切换变，预览跟着走 —— 别钉在开窗时那条名字上
        dlg.gaile.connect(lambda z: self._yulan_yangshi(z, dlg.yuan_ming()))
        # 「自动化脚本 ▸ 打字机」点了确定：拿参数去给字幕加逐字淡入标签
        dlg.daziji.connect(self._daziji_tao)
        # 编辑器底部「删除样式」：把这一个样式从 [V4+ Styles] 里拿掉
        dlg.shanchu.connect(self._yangshi_shan_le)
        # 这个窗口开着时按 Ctrl+Z / Ctrl+Y：转过来撤字幕（照 AEG 自动化跑完
        # 还能接着撤销那个行为）
        dlg.chexiao.connect(self._chexiao)
        dlg.chongzuo.connect(self._chongzuo)
        # 槽位窗口「读取颜色和样式」：转过来从字幕里读（窗口自己拿不到字幕）
        dlg.caowei_duqu.connect(self._duqu_shuohua_caowei)
        dlg.queren.connect(
            # 名字每一趟都现取：点过「应用」之后这条就叫新名字了，接着点
            # 「确定」是改它，不是又新建一条
            lambda z: self._luo_yangshi(
                z, dlg.yuan_ming(), quan_xin=dlg.quan_xin()
            )
        )

        def _guan_le(jieguo):
            # 非模态窗口：确定之外（取消 / 点 X 关掉）都把这次改的样式退回去
            self._yangshi_chuang = None
            if jieguo != QtWidgets.QDialog.Accepted:
                self._luo_yangshi(jiu, yang, tui=True)

        dlg.finished.connect(_guan_le)
        dlg.show()

    def _yangshi_shan_le(self, ming):
        """样式编辑管理器里点了「删除样式」：从 [V4+ Styles] 里拿掉那一条

        还挂着这条样式的字幕行一并改回 Default（编辑区上方手动设过的那份也算），
        不然字幕块上还顶着已经没了的样式名。
        """
        ming = str(ming or "").strip()
        if not ming or self._ass_yuan is None:
            return
        if not self.ym_jiao_shan([ming]):
            self.shezhi_mianban.zhuangtai_shezhi(f"样式「{ming}」没删掉")
            return
        self._zimu_hua_ji = None
        # 字幕面板里手动设过这条样式的行，也改回 Default
        yao = ming.lower()
        for i, fu in enumerate(self.zimu_mianban.hang_fu_liebiao()):
            if str((fu or {}).get("yang") or "").strip().lower() != yao:
                continue
            xin = dict(fu or {})
            xin["yang"] = "Default"
            self.zimu_mianban.shezhi_hang_fu(i, xin)
        # 字段缓存重算：长度跟字幕条数一样的话不会自己重算，得手动作废
        self._zimu_fu_ji = []
        self._zimu_pei_ji = []
        self._zimu_fujia(self.zimu_mianban.zimu_liebiao())
        self._shuaxin_huamian_zimu()
        # 下拉候选跟着更新，别让刚删掉的名字还留在选单里
        self.bianji_mianban.shezhi_yangshi_ming(self._zimu_yangshi_ming_xia())
        self._shuaxin_gongju()
        self._shuaxin_kuai_yanse()
        xie = self._chong_xie_zimu_wenjian("删样式")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"样式「{ming}」已删除"
            + ("，SRT / ASS 已重写" if xie else "")
        )

    def _yulan_yangshi(self, zi, yang):
        """样式编辑器里改一下：先只改内存里的样式表，画面上立刻能看到"""
        if self._ass_yuan is None:
            return
        tou = list(self._ass_yuan.get("tou") or [])
        if not _hui_yangshi_tou(tou, yang, zi):
            return
        self._ass_yuan["tou"] = tou
        self._zimu_hua_ji = None
        self._shuaxin_huamian_zimu()
        self._shuaxin_kuai_yanse()   # 颜色实时改就实时换，时间轴上的块跟着变

    def _yangshi_ming_huan(self, jiu, xin):
        """样式改了名：问一句要不要把用到旧名字的字幕行一起改

        照 AEG 的 StyleRenamer：有行在用旧名字才问，问完「是」就整批换掉。
        返回 None = 用户点了取消，这一趟什么都别动；
        返回 True = 整批换名字；返回 False = 不整批换，只把当前选中的换成新样式。
        """
        fu_men = self.zimu_mianban.hang_fu_liebiao()
        yong = [
            i for i, fu in enumerate(fu_men)
            if str((fu or {}).get("yang") or "Default").strip().lower()
            == jiu.lower()
        ]
        if not yong:
            return True
        ju = wen_shi_fou(
            self, "要不要一起改",
            f"这份字幕里有 {len(yong)} 条在用样式「{jiu}」。",
            f"把它们一起换到新的样式「{xin}」吗？\n"
            "点「否」就只把当前选中的字幕块换成新样式，其它行照旧。",
            qu_xiao="取消",
        )
        if ju is None:
            return None
        if not ju:
            return False
        self._yangshi_ming_huan_hang(yong, xin)
        return True

    def _yangshi_ming_huan_hang(self, hang, xin):
        """把这几行的样式名改成 xin：整份字段表重算，列表「样式」列和块颜色一起换"""
        hang = sorted({int(i) for i in (hang or [])})
        if not hang:
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        for i in hang:
            fu = dict(self.bianji_mianban.hang_fu(i))
            fu.update(self.zimu_mianban.hang_fu(i))
            fu["yang"] = xin
            self.zimu_mianban.shezhi_hang_fu(i, fu)
        self._shezhi_bianji_zimu(zimu, self.bianji_mianban.dangqian_xu())
        self._zimu_tiao_wen = None
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self._shuaxin_huamian_zimu()

    def _yangshi_ming_huan_xuan(self, xin):
        """「要不要一起改」点了「否」：不整批换名，只把当前选中的那几行换过去"""
        hang = self.bianji_mianban.xuan_zhong_hang()
        if not hang:
            xu = self.bianji_mianban.dangqian_xu()
            hang = [xu] if 0 <= xu < len(self.zimu_mianban.zimu_liebiao()) else []
        self._yangshi_ming_huan_hang(hang, xin)

    def _luo_yangshi(self, zi, yang, tui=False, quan_xin=False):
        """「确定 / 应用」或「取消」：写回 [V4+ Styles]，重画 + 重写文件

        照 AEG 的 DialogStyleEditor::Apply：样式名跟表里对得上的就改那一条，
        对不上就当新建一条；新名字跟别的样式撞了就不写，让用户换个名字。
        quan_xin=True = 编辑器里点过「新建 / 复制样式」，这一趟就是来加一条新的，
        不问他「要不要把用旧名字的字幕行一起改名」。
        """
        if self._ass_yuan is None:
            return
        jiu = str(yang or "").strip() or "Default"
        xin = str(zi.get("name") or "").strip() or jiu
        yi_you = any(
            x.strip().lower() == xin.lower()
            for x in self._zimu_yangshi_ming()
        )
        zhi_xuan = False
        if xin.lower() != jiu.lower() and not tui:
            zhan = [
                x for x in self._zimu_yangshi_ming()
                if x.strip().lower() == xin.lower()
            ]
            if zhan:
                QtWidgets.QMessageBox.warning(
                    self, "样式名重了",
                    f"这份字幕里已经有叫「{zhan[0]}」的样式了，换个名字吧。",
                )
                return
            if not quan_xin:
                ju = self._yangshi_ming_huan(jiu, xin)
                if ju is None:
                    return
                # 点「否」：那几百条不动，只把当前选中的那几块换到新样式上
                zhi_xuan = ju is False
        tou = list(self._ass_yuan.get("tou") or [])
        if not _hui_yangshi_tou(tou, xin, zi, ke_jian=True):
            self.shezhi_mianban.zhuangtai_shezhi("样式名是空的，没写回去")
            return
        self._ass_yuan["tou"] = tou
        if zhi_xuan:
            self._yangshi_ming_huan_xuan(xin)
        if not tui:
            # 已经写进去了：编辑器里这条以后就叫新名字 —— 再点「确定 / 应用」
            # 就是改它，不再当新名字（不然连点两下会弹「样式名重复」）
            chuang = getattr(self, "_yangshi_chuang", None)
            if chuang is not None:
                chuang.she_zhi_le(xin)
        self._zimu_hua_ji = None
        self._shuaxin_huamian_zimu()
        # 新建 / 改名之后下拉候选也跟着更新，不然刚建的这条要等下次才出现在选单里
        self.bianji_mianban.shezhi_yangshi_ming(self._zimu_yangshi_ming_xia())
        self._shuaxin_gongju()
        self._shuaxin_kuai_yanse()   # 样式颜色改了就换过去，时间轴上的块跟着变色
        xie = self._chong_xie_zimu_wenjian("改样式")
        if tui:
            hua = f"样式「{jiu}」已还原"
        else:
            hua = f"样式「{xin}」已" + ("改" if yi_you else "新建")
        self.shezhi_mianban.zhuangtai_shezhi(
            hua + ("，SRT / ASS 已重写" if xie else "")
        )

    def _shoudao_ziti_yulan(self, xu, ming, xin_wen):
        """字体面板扫过某支字体：第 xu 条临时按 xin_wen 这份文本画一遍

        文本是编辑框那边算好的「只把 \\fn 后面那段名字换掉」的整行字幕，
        不是整条都换字体 —— 标签管到哪儿、就只变到哪儿（跟真换掉一模一样）。
        """
        xin_wen = str(xin_wen or "")
        if not xin_wen:
            self._shoudao_ziti_yulan_qing()
            return
        self._ziti_yulan_xu = int(xu)
        self._ziti_yulan_wen = xin_wen
        self._shuaxin_huamian_zimu()

    def _shoudao_ziti_yulan_qing(self):
        """鼠标离开字体面板 / 面板关掉：预览撤掉，画面回到原来的字体"""
        if self._ziti_yulan_wen is None:
            return
        self._ziti_yulan_xu = -1
        self._ziti_yulan_wen = None
        self._shuaxin_huamian_zimu()

    def _shoudao_zimu_zhengzai_gai(self, xu, wenben):
        """字幕编辑区正在打字：把这一版文字落到选中的每一行，不重建列表、不写盘

        跟 AEG 一样：选了多行（或 Ctrl+A 全选）时，在编辑区里改这一版文字，
        选中的每一行都跟着改成同一版；把文字全删了，选中的行就一起清空。
        每敲一个字就刷整个列表 + 重写一遍 SRT / ASS 会卡得没法打字，所以这里
        只动内存里的那几行和它们画出来的样子；落盘留给编辑框失焦那次。
        """
        mu = self.bianji_mianban.xuan_zhong_hang()
        xu = int(xu)
        if len(mu) <= 1 or xu not in mu:
            mu = [xu]
        for i in mu:
            self.zimu_mianban.gai_zimu_wenben(i, wenben)
            self.shijianzhou.gai_zimu_wenben(i, wenben)
            self.bianji_mianban.gai_wenben_ji(i, wenben)
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        # 照 AEG：编辑区里敲的每个字都进字幕、也进撤销栈。连着敲算一笔
        # （_ji_chexiao 那个 lei 合并），停一下再敲才另起一笔。
        self._ji_chexiao("改文字", "wenben")

    def _shoudao_zimu_bianji_wancheng(self, xu, _wenben):
        """编辑框失焦：这一版文字改完了 —— 把 SRT / ASS 重写一遍

        编辑区里的改动是整批落到选中行上的，这里报一下这次改了几行。
        """
        mu = self.bianji_mianban.xuan_zhong_hang()
        ji = f"{len(mu)} 行" if len(mu) > 1 else f"第 {int(xu) + 1} 条"
        xie = self._chong_xie_zimu_wenjian("改文字", "wenben")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"字幕已改 · {ji}"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shoudao_zimu_xiugai(self, xu, _wenben):
        """某条字幕的文字改了（弹框改 / 编辑区改完）：时间轴、列表一起刷，
        SRT / ASS 重写一遍"""
        self.shijianzhou.shezhi_zimu(self.zimu_mianban.zimu_liebiao())
        self.shijianzhou.shezhi_xuan_zhong(int(xu))
        self.zimu_mianban.shezhi_xuan_zhong(int(xu))
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao(), int(xu))
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("改文字", "wenben")
        self.shezhi_mianban.zhuangtai_shezhi(
            "字幕已改" + ("，SRT / ASS 已重写" if xie else "")
        )

    def _yidong_zimu_hang(self, bu):
        """Alt+↑ / Alt+↓：把选中的字幕行整批往上 / 往下挪一格

        照 AEG 的 grid/move/up（src/command/grid.cpp 里的 move_one）：整批选中
        的行一起走一格，到顶 / 到底就不动。

        挪的是行里的东西（文字、样式、说话人、注释这些），开始结束时间钉在行上
        不动 —— 时间是从视频里认出来的、跟画面是一对，不能跟着文字跑。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        n = len(zimu)
        if not n:
            return
        xuan = self.bianji_mianban.xuan_zhong_hang()
        if not xuan:
            xu = self.bianji_mianban.dangqian_xu()
            xuan = [xu] if 0 <= xu < n else []
        shun, zai = zimu_yidong_hang(zimu, xuan, bu)
        if shun == list(range(n)):
            return                      # 到顶 / 到底了，这一下不用动弹
        # 时间不动：第 i 行还是它自己的起止时间，装的东西换成原来 shun[i] 行的
        xin = [(zimu[i][0], zimu[i][1], zimu[shun[i]][2]) for i in range(n)]
        # 字段表（样式 / 说话人 / 注释…）跟着文字一块搬，别留在原来那一行上
        fu_jiu = self.zimu_mianban.fujia_biao()
        fu_xin = {}
        huan_nei = {}
        for i in range(n):
            huan_nei[tuple(zimu[shun[i]])] = tuple(xin[i])
            fu = fu_jiu.get(tuple(zimu[shun[i]]))
            if fu:
                fu_xin[tuple(xin[i])] = dict(fu)
        if self._fu_wai:                # 粘贴 / 复制进来的行，字段也一起搬
            self._fu_wai = {
                huan_nei.get(k, k): dict(v) for k, v in self._fu_wai.items()
            }
        tao = [self.shijianzhou.zimu_hang(i) for i in range(n)]
        dang = zai[0] if zai else -1
        self.zimu_mianban.shezhi_zimu(xin)
        self.zimu_mianban.shezhi_fujia_biao(fu_xin)
        self.shijianzhou.shezhi_zimu(xin)
        self.shijianzhou.shezhi_hang([(i, tao[i]) for i in range(n)])
        self.shijianzhou.shezhi_xuan_zhong(dang)
        self.zimu_mianban.shezhi_xuan_zhong(dang)
        self._shezhi_bianji_zimu(xin, dang)
        self.bianji_mianban.shezhi_xuan_zhong_duo(zai)
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("移动行")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"{len(zai)} 条字幕行已" + ("上移" if bu < 0 else "下移")
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shoudao_zimu_tuo(self, xu, qi_ms, zhi_ms):
        """底部时间轴上把字幕块拖完了 -> 同步右侧列表 / 迷你轴，重写提取目录的字幕"""
        self.zimu_mianban.gai_zimu_shijian(xu, qi_ms, zhi_ms)
        self.shijianzhou.shezhi_zimu(self.zimu_mianban.zimu_liebiao())
        self.shijianzhou.shezhi_xuan_zhong(int(xu))
        self.zimu_mianban.shezhi_xuan_zhong(int(xu))
        self._shezhi_bianji_zimu(self.zimu_mianban.zimu_liebiao(), int(xu))
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("改时间", "tuo")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"字幕时间已改 · {self._shijian_wenben(qi_ms)} → "
            f"{self._shijian_wenben(zhi_ms)}"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shoudao_zimu_nuo(self, gai):
        """方向键挪了选中的字幕块 -> 批量改内容，一次同步、一次重写文件

        跟上面拖块那条路不一样：拖块一次只动一条，这里是整组一起挪，
        逐条发信号会重写好几次文件，白白卡顿。
        """
        if not gai:
            return
        bao = self.shijianzhou.xuan_zhong_liebiao()
        # 一条一条改，但列表只在最后刷一次：几十块一起按 E/R 时，逐条 _shuaxin
        # 就是几十次整表重建（几百行），看着像卡死
        for xu, qi_ms, zhi_ms in gai:
            self.zimu_mianban.gai_zimu_shijian(
                int(xu), int(qi_ms), int(zhi_ms), shuaxin=False
            )
        self.zimu_mianban._shuaxin()
        # 时间轴自己的块在 shezhi_kuai_bian 里已经改好了，不用再整表重塞
        self._shezhi_bianji_zimu(
            self.zimu_mianban.zimu_liebiao(), bao[0] if bao else -1
        )
        # 整表重建会把多选冲掉：按原来的那批重新选回来（不然按完 E 就只剩一块）
        if len(bao) >= 2:
            self.bianji_mianban.shezhi_xuan_zhong_duo(bao)
            self.shijianzhou.shezhi_xuan_zhong_duo(bao)
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        xie = self._chong_xie_zimu_wenjian("改时间", "nuo")
        qi = min(x[1] for x in gai)
        zhi = max(x[2] for x in gai)
        self.shezhi_mianban.zhuangtai_shezhi(
            f"字幕时间已改 · {self._shijian_wenben(qi)} → "
            f"{self._shijian_wenben(zhi)}"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    # ---- 多选：删除 / 合并 ----
    def _shanchu_xuan_zhong_zimu(self):
        """按了 Delete：删掉时间轴上选中的字幕块

        焦点在输入框里时不抢 —— 那儿 Delete 就该删字符。
        """
        zhu = QtWidgets.QApplication.focusWidget()
        if isinstance(
            zhu,
            (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
             QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox),
        ):
            return
        xu = self.shijianzhou.xuan_zhong_liebiao()
        if xu:
            self._shoudao_zimu_shanchu(xu)

    def _hebing_xuan_zhong_zimu(self):
        """按了 Ctrl+M：把时间轴上选中的字幕块并成一条"""
        xu = self.shijianzhou.xuan_zhong_liebiao()
        if len(xu) >= 2:
            self._shoudao_zimu_hebing(xu)

    def _qiefen_zimu_kuai(self):
        """按了 S：把游标（播放头）停着的那条字幕块，从游标位置切成两块

        切出来两条文字一模一样，只是时间一分为二 —— 硬字幕提取把两句
        连成一条、时间没分开时，用它手动断开。焦点在输入框里时不抢。
        """
        zhu = QtWidgets.QApplication.focusWidget()
        if isinstance(
            zhu,
            (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
             QtWidgets.QPlainTextEdit, QtWidgets.QAbstractSpinBox),
        ):
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            return
        # 切点照 AEG 的 edit/line/split/video：TimeAtFrame(当前帧, END)，
        # 本帧与下一帧的中点（见 _zhen_kuang）—— 当前帧留在前半段，
        # 后半段从下一帧起。
        dao = self._wei_ms()
        xu = None
        for i, (qi, zhi, _wenben) in enumerate(zimu):
            if int(qi) <= dao <= int(zhi):
                xu = i
                break
        if xu is None:
            self.shezhi_mianban.zhuangtai_shezhi(
                "切分：游标不在任何字幕块上"
            )
            return
        qi, zhi, wenben = zimu[xu]
        qi, zhi = int(qi), int(zhi)
        if not (qi < dao < zhi):
            # 游标正好压在块头或块尾上：再切就会切出一条 0 长度的块
            self.shezhi_mianban.zhuangtai_shezhi(
                "切分：游标贴着字幕块的头 / 尾，把游标挪开一点再切"
            )
            return
        sheng = list(zimu)
        sheng[xu:xu + 1] = [(qi, dao, wenben), (dao, zhi, wenben)]
        # 切之前先照下原块的字段（样式 / 说话人 / 层 / 边距 / 特效 / 注释）：
        # 字段表是按「起止 + 文字」认的，切开后两条的键都是新的，不手动抄一遍
        # 就全掉回 Default
        fu = self.zimu_mianban.hang_fu(xu)
        if fu:
            self.zimu_mianban.shezhi_zimu(sheng)
            self.zimu_mianban.shezhi_hang_fu(xu, fu)
            self.zimu_mianban.shezhi_hang_fu(xu + 1, fu)
        # 轨位照原块：两块都落回原来那一行，不会掉到第一轨
        tao = self.shijianzhou.zimu_hang_quan()
        gui = int(tao[xu]) if 0 <= xu < len(tao) else 0
        # 切完就地留在切出来的前半段上（后半段不选）
        xie = self._ying_yong_zimu(
            sheng, xu, "切分", "qiefen", [(xu, gui), (xu + 1, gui)]
        )
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已在 {self._shijian_wenben(dao)} 把这条字幕切成两块"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    # ---- 字幕列表右键：整行编辑（照 AEG 的网格右键菜单） ----
    def _hang_mu(self, mu=None):
        """这次动作处理哪几行：右键点过的用它，没有就用列表里当前选中的

        返回 (整份字幕, 排好序的行号表)。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if mu is None:
            mu = getattr(self, "_youjian_mu", None)
        if mu is None:
            mu = self.bianji_mianban.xuan_zhong_hang()
        return zimu, sorted(
            {int(x) for x in (mu or []) if 0 <= int(x) < len(zimu)}
        )

    def _hang_paixu(self, zimu):
        """按时间重排一遍：整份列表是按时间排的，插完 / 粘完得摆回去"""
        return sorted(zimu, key=lambda z: (int(z[0]), int(z[1])))

    def _hang_shoudao(self, xin, xuan, shuo, hang=None):
        """整行编辑类动作统一收尾：刷三处 + 重写 SRT / ASS + 状态栏说一句

        hang：[(第几条, 第几轨), ...] 新块的轨位（粘贴 / 追加字幕用）——
        行号得在重写文件之前摆好，ASS 里记的 YsgTrack 才是眼睛看到的摆位。
        """
        xie = self._ying_yong_zimu(
            xin, int(xuan), str(shuo).lstrip("已"), "hang", hang
        )
        self.shezhi_mianban.zhuangtai_shezhi(
            shuo
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _hang_mei_xuan(self, dongzuo):
        """没选中行时的统一提示"""
        self.shezhi_mianban.zhuangtai_shezhi(
            f"{dongzuo}：先在字幕列表里点一行"
        )

    def _hang_charu(self, mu=None, zai_qian=True):
        """插入(之前 / 之后)：在当前行前 / 后插一条空行（照 AEG）

        新行紧贴着当前行，长 XINJIAN_ZIMU_MS。旁边那条已经占满整段（硬字幕
        常常一段挨一段、中间一点空都没有）时，就让新行跟它叠一帧 —— 不能因为
        旁边挤就插不进去（时间轴能摞好几行，叠着也看得见）。

        但当前行本身已经顶到片头 / 片尾时，前面 / 后面是真没地方了：这一下
        什么都不做，也不弹提示。
        """
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("插入行")
            return
        i = mu[0]
        qi, zhi = int(zimu[i][0]), int(zimu[i][1])
        pian_chang = int(self.shichang_ms)
        # 让不开也得给一帧的长度，不然这条是零长、谁都看不见
        yi_zhen = max(1, int(round(1000.0 / self.fps))) if self.fps > 0 else 40
        if zai_qian:
            if qi <= 0:
                return              # 当前行就在片头第一帧，前面没地方：什么都不做
            z = qi
            q = max(0, z - XINJIAN_ZIMU_MS)
            if i - 1 >= 0:
                q = max(q, int(zimu[i - 1][1]))      # 前一条占到这里了
            wei = i
        else:
            if pian_chang > 0 and zhi >= pian_chang:
                return              # 当前行就在片尾最后一帧，后面没地方：什么都不做
            q = zhi
            z = q + XINJIAN_ZIMU_MS
            if i + 1 < len(zimu):
                z = min(z, int(zimu[i + 1][0]))      # 后一条从这儿开始
            wei = i + 1
        if z <= q:
            # 被旁边那条顶死了（不是片头 / 片尾）就叠一帧上去，照样插
            if zai_qian:
                q = max(0, qi - yi_zhen)
                z = qi
            else:
                q = zhi
                z = zhi + yi_zhen
                if pian_chang > 0:
                    z = min(z, pian_chang)
        tiao = (q, z, "")
        xin = list(zimu)
        xin.insert(wei, tiao)
        xin = self._hang_paixu(xin)
        xuan = xin.index(tiao) if tiao in xin else -1
        self._hang_shoudao(
            xin, xuan,
            f"已{'前' if zai_qian else '后'}插一条空字幕（第 {xuan + 1} 条）",
        )

    def _hang_charu_shipin(self, mu=None, zai_qian=True):
        """以视频时间插入(之前 / 之后)：新行从播放头那一帧开始（照 AEG）

        播放头已经贴在片头第一帧（前插）/ 片尾最后一帧（后插）时，前面 /
        后面真没地方：这一下什么都不做，也不弹提示。
        """
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("以视频时间插入")
            return
        chang = int(self.shichang_ms)
        if chang <= 0:
            self.shezhi_mianban.zhuangtai_shezhi("以视频时间插入：还没打开视频")
            return
        yi_zhen = max(1, int(round(1000.0 / self.fps))) if self.fps > 0 else 40
        i = mu[0]
        # 新块从播放头那一帧起、长 XINJIAN_ZIMU_MS（折算成帧数）：块头、块尾
        # 都按帧里头写（见 _zhen_kuang），不然末帧会不显示
        zhen = self._bofang_zhen()
        zhen_chang = max(1, int(round(XINJIAN_ZIMU_MS / 1000.0 * self.fps)))
        q = self._tou_ms(zhen)
        if zai_qian:
            if q <= 0:
                return          # 播放头就在片头第一帧，前面没地方：什么都不做
        else:
            if q >= chang - yi_zhen:
                return          # 播放头就在片尾最后一帧，后面没地方：什么都不做
        z = min(self._wei_ms(zhen + zhen_chang - 1), chang)
        if z <= q:
            return
        wei = i if zai_qian else i + 1
        tiao = (q, z, "")
        xin = list(zimu)
        xin.insert(wei, tiao)
        # 不按时间重排：这两项的新行都是从播放头起、时间一模一样，重排一遍
        # 前/后就分不出来了 —— 点"之前"和点"之后"会是一个结果
        self._hang_shoudao(
            xin, wei,
            f"已从 {self._shijian_wenben(q)} 插一条空字幕"
            f"（第 {wei + 1} 条）",
        )

    def _hang_fuzhi(self, mu=None):
        """重复行：复制一份落在原块的**下面一行**（时间原样）

        我们时间轴能摞好几行字幕块；副本要是跟原件时间一样、还摆同一行，两条
        就完全压在一起，看着像没生效。所以副本沉到原件下面那一行。
        """
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("重复行")
            return
        self._xiayi_hang_tian(zimu, mu, [tuple(zimu[i]) for i in mu], "已重复")

    def _xiayi_hang_tian(self, zimu, mu, kuai, shuo):
        """把 kuai 这些块插在选中行后面，并让它们落到原块的下一行

        索引那边插完就完事；行号得单独再喊时间轴摆一次 —— 整份 shezhi_zimu
        是按"内容"认行号的，副本跟原件内容一样，认不到旧行号会掉回第一行。
        """
        mu = sorted({int(x) for x in (mu or []) if 0 <= int(x) < len(zimu)})
        kuai = [tuple(k) for k in (kuai or [])]
        if not mu or not kuai:
            return
        hang_jiu = [self.shijianzhou.zimu_hang(i) for i in mu]
        # 每条副本落在它那条原件的下一行；条数对不上（粘贴来的）都跟着最后那条走
        hang_xin = hang_jiu if len(kuai) == len(mu) else [hang_jiu[-1]] * len(kuai)
        wei = mu[-1] + 1
        xin = list(zimu)
        # 不重排：副本跟原件时间一样，插在它后面本来就在对的时间位置上；
        # 重排一遍的话副本索引会飘，行号对不上了（其它动作那边仍是重排的）。
        xin[wei:wei] = kuai
        # 选中还留在原件上（跟 AEG 一样：重复完不动选择）
        self._hang_shoudao(xin, mu[0], shuo + f" {len(kuai)} 条，落在原块的下一行")
        # 行号必须放在 shezhi_zimu 后面摆，不然会被挤回第一行
        self.shijianzhou.shezhi_hang(
            [
                (
                    wei + n,
                    min(
                        self.shijianzhou.ZIMU_HANG_ZUIDA - 1, hang_xin[n] + 1
                    ),
                )
                for n in range(len(kuai))
            ]
        )

    def _hang_qiege(self, mu=None, xiang_hou=False):
        """以当前帧前 / 后分割行：在播放头那一帧把一条切成两条（照 AEG）

        切出来两条文字一样、时间一分为二。播放头不在这条里就跳过这一条。
        """
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("分割行")
            return
        if self.fps <= 0:
            self.shezhi_mianban.zhuangtai_shezhi("分割行：还没读到视频帧率")
            return
        # 切点照 AEG 的 edit/line/split/video：n1->End = n2->Start =
        # TimeAtFrame(当前帧, END)（就是 _wei_ms，本帧与下一帧的中点）——
        # 当前帧归前半段，后半段从下一帧起。要当前帧归后半段（前分割），
        # 就退一帧，取上一帧的块尾。
        zhen = self._bofang_zhen()
        if xiang_hou:
            dian = self._wei_ms(zhen)
        else:
            dian = 0 if zhen <= 0 else self._wei_ms(zhen - 1)
        xin = list(zimu)
        tiao = None
        qie = 0
        for i in reversed(mu):
            qi, zhi, wenben = int(zimu[i][0]), int(zimu[i][1]), zimu[i][2]
            if not (qi < dian < zhi):
                continue
            xin[i:i + 1] = [(qi, dian, wenben), (dian, zhi, wenben)]
            tiao = xin[i]
            qie += 1
        if not qie:
            self.shezhi_mianban.zhuangtai_shezhi(
                "分割行：播放头不在选中的字幕行里"
            )
            return
        xin = self._hang_paixu(xin)
        xuan = xin.index(tiao) if tiao in xin else -1
        self._hang_shoudao(
            xin, xuan,
            f"已在 {self._shijian_wenben(dian)} 把 {qie} 条切成两段",
        )

    def _hang_huhuan(self, mu=None):
        """互换行：把选中的两条的内容对调（时间不动）

        AEG 那个是交换两行在网格里的先后位置；我们这份列表是按时间排的，
        位置由时间说了算，能对调的只有内容（点错行时用它换回来）。样式 /
        说话人那套字段跟着一起换。
        """
        zimu, mu = self._hang_mu(mu)
        if len(mu) != 2:
            self.shezhi_mianban.zhuangtai_shezhi("互换行：先正好选中两条")
            return
        a, b = mu
        xin = list(zimu)
        xin[a] = (zimu[a][0], zimu[a][1], zimu[b][2])
        xin[b] = (zimu[b][0], zimu[b][1], zimu[a][2])
        # 字段是按"内容"存着的，内容一换就对不上了，得手动搬过去
        fu_a = self.zimu_mianban.hang_fu(a)
        fu_b = self.zimu_mianban.hang_fu(b)
        self.zimu_mianban.shezhi_zimu(xin)
        if fu_b:
            self.zimu_mianban.shezhi_hang_fu(a, fu_b)
        if fu_a:
            self.zimu_mianban.shezhi_hang_fu(b, fu_a)
        self._hang_shoudao(xin, a, "已把这两条的内容对调")

    def _hang_shijian_lianxu(self, mu=None, gai_qi=True):
        """使时间连续：本行的起点接到上一行的终点（改开始时间），
        本行的终点接到下一行的起点（改结束时间）"""
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("使时间连续")
            return
        xin = list(zimu)
        gai = 0
        for i in mu:
            qi, zhi, wenben = (int(zimu[i][0]), int(zimu[i][1]), zimu[i][2])
            if gai_qi:
                if i - 1 < 0:
                    continue
                q = int(xin[i - 1][1])          # 前面那条刚改过就用新值
                if q >= zhi:
                    continue                    # 接上去会把行倒过来，跳过
                xin[i] = (q, zhi, wenben)
            else:
                if i + 1 >= len(xin):
                    continue
                z = int(xin[i + 1][0])
                if z <= qi:
                    continue
                xin[i] = (qi, z, wenben)
            gai += 1
        if not gai:
            self.shezhi_mianban.zhuangtai_shezhi("使时间连续：这几行没有可接的邻居")
            return
        self._hang_shoudao(
            xin, mu[0],
            f"已让 {gai} 条的{'开始' if gai_qi else '结束'}时间跟邻居接上",
        )

    def _hang_chongzu(self, mu=None):
        """重组行：把被拆开的相邻行按文本对回去（照 AEG 的 recombine）

        硬字幕提取常把一句话拆成相邻两条、文字互相咬着一截。这条命令把选中
        的行按时间捋一遍，文本完全相同、或一条是另一条的开头 / 结尾，就并
        成一条（时间取并集）；对不上的原样留着不动。
        """
        zimu, mu = self._hang_mu(mu)
        if len(mu) < 2:
            self.shezhi_mianban.zhuangtai_shezhi("重组行：先选中两条以上")
            return
        xuan = sorted(
            (zimu[i] for i in mu), key=lambda z: (int(z[0]), int(z[1]))
        )
        he = []
        dang = xuan[0]
        for hou in xuan[1:]:
            a = str(dang[2] or "").strip()
            b = str(hou[2] or "").strip()
            wen = None
            if a and b:
                if a == b or b.startswith(a) or b.endswith(a):
                    wen = b
                elif a.startswith(b) or a.endswith(b):
                    wen = a
            elif a:
                wen = a
            elif b:
                wen = b
            if wen is None:                     # 咬不上：各留各的
                he.append(dang)
                dang = hou
                continue
            dang = (
                min(int(dang[0]), int(hou[0])),
                max(int(dang[1]), int(hou[1])),
                wen,
            )
        he.append(dang)
        if len(he) == len(xuan):
            self.shezhi_mianban.zhuangtai_shezhi("重组行：这几条咬不上，没动")
            return
        pao = set(mu)
        xin = self._hang_paixu(
            [zimu[i] for i in range(len(zimu)) if i not in pao] + he
        )
        tiao = he[0]
        xuan_hang = xin.index(tiao) if tiao in xin else -1
        self._hang_shoudao(
            xin, xuan_hang,
            f"已把 {len(xuan)} 条重组回 {len(he)} 条",
        )

    def _ass_hang_wenben(self, zimu, fu_men, xu):
        """第 xu 条拼成一行 ASS 文本（AEG 网格里复制出来的就是这个格式）

        Dialogue: 层,起,止,样式,说话人,左边距,右边距,垂直边距,特效,文字

        Text 优先沿用原 ASS 里那一串（\\pos 这些行内标签原样留着）；文字真改
        过才用现在这份（换行换成 \\N）。认原来那一行的规矩跟写 ASS 时一样。
        """
        from anylabeling.views.labeling.utils.video import format_ass_time

        qi, zhi, wenben = zimu[xu]
        fu = dict(fu_men[xu]) if xu < len(fu_men) else {}
        qing = self._ass_qing_hang()
        chun = _ass_chun_wen(wenben)
        yuan = next((y for c, _q, _z, _y, _s, y, _f in qing if c == chun), "")
        if not yuan:
            yuan = next(
                (
                    y for _c, q, z, _y, _s, y, _f in qing
                    if q == int(qi) and z == int(zhi)
                ),
                "",
            )
        if yuan and _ass_yuan_wen(yuan) == _ass_yuan_wen(wenben):
            wen = str(yuan)
        else:
            wen = str(wenben or "").replace("\n", "\\N")
        return (
            ("Comment" if fu.get("zhushi") else "Dialogue")
            + ": "
            + ",".join(
                (
                    str(max(0, int(fu.get("ceng") or 0))),
                    format_ass_time(int(qi)),
                    format_ass_time(int(zhi)),
                    str(fu.get("yang") or "Default"),
                    str(fu.get("shuo") or ""),
                    f"{max(0, int(fu.get('zuo') or 0)):04d}",
                    f"{max(0, int(fu.get('you') or 0)):04d}",
                    f"{max(0, int(fu.get('shu') or 0)):04d}",
                    str(fu.get("texiao") or ""),
                    wen,
                )
            )
        )

    def _hang_jianqie(self, mu=None, shan=True):
        """剪切行 / 复制行：写成 ASS 的 Dialogue 行，放**系统**剪贴板

        AEG 网格里 Ctrl+C / Ctrl+X 出来的就是这一串（一段一行），所以粘到
        AEG、记事本、剪贴板记录工具里都是现成能用的。
        """
        zimu, mu = self._hang_mu(mu)
        if not mu:
            self._hang_mei_xuan("剪切行" if shan else "复制行")
            return
        fu_men = self._zimu_fujia(zimu)
        QtWidgets.QApplication.clipboard().setText(
            "\n".join(self._ass_hang_wenben(zimu, fu_men, i) for i in mu)
        )
        if shan:
            self._shoudao_zimu_shanchu(mu)
            return
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已复制 {len(mu)} 条到剪贴板（ASS 的 Dialogue 行）"
        )

    def _du_zhantie_hang(self, wen):
        """剪贴板文本 -> [(起ms, 止ms, 文字, 字段表), ...]

        只认 ASS 的 Dialogue / Comment 行（一段一行），别的内容跳过；一段都
        没认出来就返回空表。认出来的行把样式 / 说话人 / 层 / 边距 / 特效 /
        注释一起带上，粘进来不掉东西。
        """
        ming = list(_ASS_ZIDUAN)
        chu = []
        for hang in str(wen or "").splitlines():
            tiao = hang.strip()
            di = tiao.lower()
            if not di.startswith(("dialogue:", "comment:")):
                continue
            # Text 是最后一个字段、里面可以有逗号：只切前面那几个
            bu = tiao.split(":", 1)[1].strip().split(",", len(ming) - 1)
            bu += [""] * (len(ming) - len(bu))
            h = dict(zip(ming, bu))
            qi = _ass_hao_ms(h.get("Start"))
            zhi = _ass_hao_ms(h.get("End"))
            if qi is None or zhi is None or int(zhi) <= int(qi):
                continue
            h["_lei"] = "Comment" if di.startswith("comment:") else "Dialogue"
            fu = _ass_hang_fu(h)
            fu["yang"] = str(h.get("Style") or "Default")
            fu["shuo"] = str(h.get("Name") or "")
            chu.append(
                (
                    int(qi),
                    int(zhi),
                    str(h.get("Text") or "")
                    .replace("\\N", "\n")
                    .replace("\\n", "\n"),
                    fu,
                )
            )
        return chu

    def _xin_kuai_tiao_hang(self, dai, qi_hang=None):
        """给新块挑轨：整批新块尽量摆在同一条轨上（第 2 轨起挑一条放得下的）

        放得下 = 这条轨上现有的块跟新块没有真正重叠。首尾相接不算重叠
        （台词常常一条接一条：上一条的止就是下一条的起，按重叠算就会
        一条一行、奇数轨偶数轨轮流换，一批字幕散成一片）。
        挑中的轨放整批；一批里自己撞车的（同时开口那种），撞的往下沉，
        剩下的还留在这一条。现有的轨都放不下整批（老块太密）就新开一条，
        摆在所有老块下面 —— 老块轨位不动，新块不跟老块叠在一行里。

        qi_hang 给定了就从这条轨起挑（多份字幕一起拖进来时，第几份就落第
        几轨，一份一行分得清清楚楚）；不给就照老规矩从第 2 轨起找。
        """
        zui_da = int(getattr(self.shijianzhou, "ZIMU_HANG_ZUIDA", 8) or 8)
        if qi_hang is None:
            qi_hang = 1 if any(h is not None for _j, h, _x in dai) else 0
        qi_hang = max(0, min(int(qi_hang), zui_da - 1))
        zhan = {}                   # 第几轨 -> 已经被占的时段
        for jin, hang, _xin in dai:
            if hang is not None:
                zhan.setdefault(hang, []).append((jin[0], jin[1]))
        xin = [jin for jin, _h, shi_xin in dai if shi_xin]
        # 整批挑一条轨：第 qi_hang 轨起，找一条"整批都放得下"的
        zhu = None
        for k in range(qi_hang, zui_da):
            if not any(
                jin[0] < e and b < jin[1]
                for b, e in zhan.get(k, ())
                for jin in xin
            ):
                zhu = k
                break
        if zhu is None:
            # 老块把每条轨都占着了：新开一条，摆在最下面那条老块底下
            zui = max([h for _j, h, _x in dai if h is not None] or [-1])
            zhu = min(max(zui + 1, qi_hang), zui_da - 1)
        bai = []
        for i, (jin, _hang, shi_xin) in enumerate(dai):
            if not shi_xin:
                continue
            hang = zhu
            for k in range(zhu, zui_da):
                if not any(
                    jin[0] < e and b < jin[1] for b, e in zhan.get(k, ())
                ):
                    hang = k
                    break
            zhan.setdefault(hang, []).append((jin[0], jin[1]))
            bai.append((i, hang))
        return bai

    def _hang_zhantie(self, mu=None):
        """粘贴行：认系统剪贴板里的 ASS 行，按时间并进列表，新块挑一条新轨

        AEG（或剪贴板记录工具）里复制出来的 Dialogue 行都能粘；粘进来的行
        样式 / 说话人 / 层 / 边距 / 特效 / 注释一起带过来。时间轴上跟
        「再拖一份字幕文件进来」一个逻辑（_xin_kuai_tiao_hang）：老块轨位
        不动，整批新块落在同一条轨上（第 2 轨起挑一条放得下整批的，放不下
        就新开一条摆老块底下）—— 不跟老块叠在一行里，块块都点得着。
        """
        tiao = self._du_zhantie_hang(
            QtWidgets.QApplication.clipboard().text()
        )
        if not tiao:
            self.shezhi_mianban.zhuangtai_shezhi(
                "粘贴行：剪贴板里没有 ASS 行（「Dialogue: …」那种）"
            )
            return
        # 带过来的字段记在 _fu_wai 上：算「每条字段」时按行内容认领
        for qi, zhi, wb, fu in tiao:
            self._fu_wai[(qi, zhi, wb)] = dict(fu)
        # 老块带着自己原来的轨，新块空着；整表按开始时间排一遍（跟追加
        # 字幕文件一个摆法，顺序也照它来，行号跟列表才对得上）
        dai = [
            (
                (int(jin[0]), int(jin[1]), str(jin[2])),
                int(self.shijianzhou.zimu_hang(i)),
                False,
            )
            for i, jin in enumerate(self.zimu_mianban.zimu_liebiao())
        ]
        dai += [
            ((int(qi), int(zhi), str(wb)), None, True)
            for qi, zhi, wb, _fu in tiao
        ]
        dai.sort(key=lambda p: (int(p[0][0]), int(p[0][1])))
        xin = [jin for jin, _h, _x in dai]
        bai = self._xin_kuai_tiao_hang(dai)
        xuan = bai[0][0] if bai else -1
        hang_men = sorted({h + 1 for _i, h in bai})
        piao = (
            f"第 {hang_men[0]} 轨"
            if len(hang_men) == 1
            else f"第 {hang_men[0]}~{hang_men[-1]} 轨"
        )
        self._hang_shoudao(
            xin,
            xuan,
            f"已粘贴 {len(tiao)} 条字幕（{piao}）",
            hang=bai,
        )

    def _shoudao_kuai_fuzhi(self):
        """时间轴上按了 Ctrl+C：把选中的块写成 ASS 行放**系统**剪贴板

        跟字幕列表里的 Ctrl+C 完全一条路 —— 剪贴板记录工具里能看到
        「Dialogue: …」，粘到 AEG / 记事本里也是现成能用的。
        """
        self._hang_jianqie(
            self.shijianzhou.xuan_zhong_liebiao() or None, shan=False
        )

    def _shoudao_kuai_zhantie(self):
        """时间轴上按了 Ctrl+V：在选中块的**下面一行**造一条重复块

        剪贴板里是 ASS 行就用它的时间（从别处复制来的也认）；剪贴板里没有
        ASS 行，就当"把选中的这块复制一份到下面"，等于重复行。
        """
        zimu, mu = self._hang_mu(self.shijianzhou.xuan_zhong_liebiao() or None)
        if not mu:
            self._hang_mei_xuan("粘贴到下一行")
            return
        tiao = self._du_zhantie_hang(QtWidgets.QApplication.clipboard().text())
        # 带过来的字段记在 _fu_wai 上：算「每条字段」时按行内容认领
        for qi, zhi, wb, fu in tiao:
            self._fu_wai[(qi, zhi, wb)] = dict(fu)
        self._xiayi_hang_tian(
            zimu,
            mu,
            [t[:3] for t in tiao] if tiao else [tuple(zimu[i]) for i in mu],
            "已粘贴" if tiao else "已复制",
        )

    # --------------------------------------------------------------
    # 查找 / 替换 / 选择（Ctrl+R / Ctrl+F / Ctrl+H 那三个窗口）
    # --------------------------------------------------------------
    def _kai_sousuo(self, na):
        """打开（或叫回）选择 / 查找 / 替换窗口

        na："xuan" 选择、"zhao" 查找、"huan" 替换。三个都是非模态窗口，
        开着照样能操作工作台，而且可以同时开着：各留一个实例，互不顶掉。
        收进最小化了再按一次快捷键就能叫回来。
        """
        ming = {"xuan": "_ss_xuan", "zhao": "_ss_zhao", "huan": "_ss_huan"}[na]
        chuang = getattr(self, ming, None)
        if chuang is None:
            if na == "xuan":
                chuang = XuanZeDialog(self)
            else:
                chuang = SuoSuoDialog(self, na == "huan")
            setattr(self, ming, chuang)
            # 头一回开：摆在窗口偏上居中的位置，三个依次往右下错开一点，
            # 不然同时开着会全叠在一块儿，还得自己一个个拖
            chuang.adjustSize()
            cuo = {"xuan": 0, "zhao": 26, "huan": 52}[na]
            wo = self.frameGeometry()
            chuang.move(
                wo.center().x() - chuang.width() // 2 + cuo,
                wo.top() + 70 + cuo,
            )
        if chuang.isMinimized():
            chuang.showNormal()          # 最小化收进去了：叫回来
        chuang.show()
        chuang.raise_()
        chuang.activateWindow()
        chuang.qing_jiaodian()

    def ss_hang_men(self):
        """给那三个窗口的整份字幕：一条一个字典（文字 / 样式 / 说话人 / 特效 / 注释）"""
        zimu = self.zimu_mianban.zimu_liebiao()
        fu_men = self._zimu_fujia(zimu)
        men = []
        for i, (_qi, _zhi, wen) in enumerate(zimu):
            fu = dict(fu_men[i]) if i < len(fu_men) else {}
            men.append({
                "wenben": str(wen or ""),
                "yang": str(fu.get("yang") or "Default"),
                "shuo": str(fu.get("shuo") or ""),
                "texiao": str(fu.get("texiao") or ""),
                "zhushi": bool(fu.get("zhushi")),
            })
        return men

    def ss_shuo_ming(self):
        """整份字幕里出现过的说话人（按头一次出现的先后，空的不算）"""
        chu = []
        for yi in self.ss_hang_men():
            ming = str(yi["shuo"] or "").strip()
            if ming and ming not in chu:
                chu.append(ming)
        return chu

    def ss_yang_ming(self):
        """整份字幕里用到的样式名（按头一次出现的先后）"""
        chu = []
        for yi in self.ss_hang_men():
            ming = str(yi["yang"] or "").strip()
            if ming and ming not in chu:
                chu.append(ming)
        return chu

    def ss_yin_shuo(self):
        """现在被藏起来的说话人（「选择」窗口里那些没勾的）"""
        return set(getattr(self, "_yin_shuo", set()))

    def ss_yin_yang(self):
        """现在被藏起来的样式"""
        return set(getattr(self, "_yin_yang", set()))

    def ss_set_yin_ji(self, shuo_ji, yang_ji):
        """整批设置「哪些说话人 / 样式被藏了」（选择窗那几个全选按钮一次算完）"""
        self._yin_shuo = {str(x).strip() for x in (shuo_ji or ()) if str(x).strip()}
        self._yin_yang = {str(x).strip() for x in (yang_ji or ()) if str(x).strip()}
        self._shuaxin_yin_shuo()

    def ss_set_yin_yang(self, ming, yin):
        """开关一个样式的显示：藏起来的块在时间轴变灰、画面不画，数据不动"""
        ming = str(ming or "").strip()
        if not ming:
            return
        yin_ji = set(getattr(self, "_yin_yang", set()))
        if yin:
            yin_ji.add(ming)
        else:
            yin_ji.discard(ming)
        self._yin_yang = yin_ji
        self._shuaxin_yin_shuo()

    def ss_set_yin_shuo(self, ming, yin):
        """开关一个说话人的显示：藏起来的块在时间轴变灰、画面不画，数据不动"""
        ming = str(ming or "").strip()
        if not ming:
            return
        yin_ji = set(getattr(self, "_yin_shuo", set()))
        if yin:
            yin_ji.add(ming)
        else:
            yin_ji.discard(ming)
        self._yin_shuo = yin_ji
        self._shuaxin_yin_shuo()

    def _shuaxin_yin_shuo(self):
        """按「哪些说话人 / 样式被藏了」重算下标，交给时间轴（增删后也要重算）"""
        shuo_ji = set(getattr(self, "_yin_shuo", set()))
        yang_ji = set(getattr(self, "_yin_yang", set()))
        if not shuo_ji and not yang_ji:
            self.shijianzhou.shezhi_yin_xu(())
            self._shuaxin_huamian_zimu()
            return
        xu_ji = [
            i for i, yi in enumerate(self.ss_hang_men())
            if str(yi["shuo"] or "").strip() in shuo_ji
            or str(yi["yang"] or "").strip() in yang_ji
        ]
        self.shijianzhou.shezhi_yin_xu(xu_ji)
        self._shuaxin_huamian_zimu()

    def ss_xuan_hang(self):
        """列表里现在选中了哪几行"""
        return [int(x) for x in self.bianji_mianban.xuan_zhong_hang()]

    def ss_dangqian(self):
        """现在编辑的是第几条（没选中给 -1）"""
        return int(self.bianji_mianban.dangqian_xu())

    def ss_she_xuan(self, hang):
        """把选中的设成这几行（列表 + 时间轴一起高亮，不动播放头）"""
        zimu = self.zimu_mianban.zimu_liebiao()
        hang = sorted({int(x) for x in (hang or []) if 0 <= int(x) < len(zimu)})
        if len(hang) == 1:
            self._shoudao_xuan_zhong_zimu(hang[0])
            return
        if not hang:
            self._shoudao_xuan_zhong_zimu(-1)
            return
        self.bianji_mianban.shezhi_xuan_zhong_duo(hang)
        self.shijianzhou.shezhi_xuan_zhong_duo(hang)

    def ss_dingwei(self, xu, qi=None, zhi=None):
        """定位到第 xu 条（列表 / 时间轴 / 编辑区一起跟上，播放头也挪过去）

        文本栏给 qi / zhi 就在编辑框里把匹配的那一段圈出来。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        xu = int(xu)
        if not (0 <= xu < len(zimu)):
            return
        self._shoudao_xuan_zhong_zimu(xu)
        # 播放头跟着挪到这一条的开头：查找下一个的时候光标可能在别处，不跳的
        # 话只是选中了块、画面还停在老地方，看着像没找着（跟点字幕列表 /
        # 预览框点行号一个规矩）
        self._shoudao_zimu_qi_tiao(zimu[xu][0])
        if qi is None or zhi is None:
            return
        kuang = getattr(self.bianji_mianban, "kuang", None)
        if kuang is None:
            return
        wen = str(zimu[xu][2] or "")
        qi = max(0, min(int(qi), len(wen)))
        zhi = max(qi, min(int(zhi), len(wen)))
        # 编辑框里是带 \N 标记的显示写法（位置对不上字幕文本），交给它自己换算
        ding = getattr(kuang, "dingwei_shuju", None)
        if ding is not None:
            ding(qi, zhi)
            return
        guang = QtGui.QTextCursor(kuang.document())
        guang.setPosition(qi)
        guang.setPosition(zhi, QtGui.QTextCursor.KeepAnchor)
        kuang.setTextCursor(guang)

    def ss_gai(self, jian, xiugai):
        """批量改某一栏：jian 见那三个窗口里的 LAN_JIAN，xiugai = [(行号, 新内容)]

        一次改完再刷列表 / 重写文件 —— 一条一条走全套流程会卡。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not xiugai or not zimu:
            return 0
        gai = 0
        jiu_di = jian == "wenben"      # 只是改文字：就地刷，不重建列表
        if jiu_di:
            for xu, xin in xiugai:
                xu = int(xu)
                if not (0 <= xu < len(zimu)):
                    continue
                if str(zimu[xu][2]) == str(xin):
                    continue
                self.zimu_mianban.gai_zimu_wenben(xu, str(xin))
                self.shijianzhou.gai_zimu_wenben(xu, str(xin))
                self.bianji_mianban.gai_wenben_ji(xu, str(xin))
                gai += 1
        else:
            for xu, xin in xiugai:
                xu = int(xu)
                if not (0 <= xu < len(zimu)):
                    continue
                fu = dict(self.bianji_mianban.hang_fu(xu))
                fu.update(self.zimu_mianban.hang_fu(xu))
                if str(fu.get(jian) or "") == str(xin or ""):
                    continue
                fu[jian] = xin
                self.zimu_mianban.shezhi_hang_fu(xu, fu)
                self.bianji_mianban.gai_hang_fu(xu, fu)
                gai += 1
        if not gai:
            return 0
        if not jiu_di:
            # 样式 / 说话人变了：画面用的字段缓存得作废，不然还照旧样式画
            self._zimu_fu_ji = []
            self._zimu_pei_ji = []
        self._zimu_hang_ji = None
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        self._shuaxin_huamian_zimu()
        xie = self._chong_xie_zimu_wenjian("批量改字幕")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"改了 {gai} 条字幕" + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )
        return gai

    def ss_zhuangtai(self, wen):
        """底部状态栏说一句"""
        self.shezhi_mianban.zhuangtai_shezhi(str(wen))

    def ss_tishi(self, biaoti, wen):
        """弹个提示框（只有"一条都没匹配上"这种才弹，照 AEG）"""
        QtWidgets.QMessageBox.information(self, str(biaoti), str(wen))

    def _shoudao_zimu_shanchu(self, xu_liebiao=None):
        """删掉这几条：右侧列表、时间轴、SRT / ASS 一起改"""
        zimu, shan = self._hang_mu(xu_liebiao)
        if not shan:
            self._hang_mei_xuan("删除行")
            return
        pao = set(shan)
        sheng = [z for i, z in enumerate(zimu) if i not in pao]
        xie = self._ying_yong_zimu(sheng, -1, f"删除 {len(shan)} 行", "shan")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已删除 {len(shan)} 段字幕"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shan_kong_zi_mu(self):
        """一口气删掉所有没有文字的字幕块（只剩标签代码 / 什么都没有的）

        做完字幕常剩下不少建了却没写字的空壳，一个个点太麻烦。文字 /
        时间 / 样式这些判定跟「清空文本」一套口径：去掉 {...} 和 \\N 之后
        一个字不剩就算空。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        kong = [i for i, z in enumerate(zimu) if _zi_mu_kong(z[2])]
        if not kong:
            self.shezhi_mianban.zhuangtai_shezhi("没有空字幕块")
            return
        pao = set(kong)
        sheng = [z for i, z in enumerate(zimu) if i not in pao]
        xie = self._ying_yong_zimu(
            sheng, -1, f"删除 {len(kong)} 条空字幕", "shan"
        )
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已删除 {len(kong)} 条空字幕"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _shoudao_zimu_hebing(self, xu_liebiao=None, liu_shou_hang=False):
        """并成一条：起 = 最早那条的起，止 = 最晚那条的止

        文字默认按顺序换行接上；liu_shou_hang=True（AEG 的"合并（保留首
        行）"）就只留第一条的文字。
        """
        zimu, bing = self._hang_mu(xu_liebiao)
        if len(bing) < 2:
            self.shezhi_mianban.zhuangtai_shezhi("合并：先选中两条以上")
            return
        pao = set(bing)
        xuan = [zimu[i] for i in bing]
        qi = min(int(x[0]) for x in xuan)
        zhi = max(int(x[1]) for x in xuan)
        if liu_shou_hang:
            wenben = str(xuan[0][2] or "").strip()
        else:
            wenben = "\n".join(t for t in (str(x[2]).strip() for x in xuan) if t)
        # 没选中的照旧 + 合并出来的那一条，按时间重新排一遍：
        # 隔着几段合并时，并出来的那条可能不在原来的位置
        dai = [(i, zimu[i]) for i in range(len(zimu)) if i not in pao]
        dai.append((-1, (qi, zhi, wenben)))
        dai.sort(key=lambda p: (int(p[1][0]), int(p[1][1])))
        xhao = next(i for i, (biao, _z) in enumerate(dai) if biao == -1)
        sheng = [z for _biao, z in dai]
        xie = self._ying_yong_zimu(sheng, xhao, "合并", "hebing")
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已合并 {len(bing)} 段字幕（{self._shijian_wenben(qi)} → "
            f"{self._shijian_wenben(zhi)}）"
            + ("，SRT / ASS 已重写" if xie else "")
            + "（Ctrl+S 保存字幕）"
        )

    def _ying_yong_zimu(self, zimu, xuan=-1, shuo=None, lei=None, hang=None):
        """改完字幕统一收尾：右侧列表 / 迷你轴 / 底部时间轴一起刷，
        再重写提取目录里的 SRT / ASS。返回写出的文件列表（空 = 没写）。

        hang：[(第几条, 第几轨), ...] 新块的轨位。shezhi_zimu 是按"内容"
        认行号的，新块会掉回第一行；所以行号要在重写文件之前单独摆一次
        （ASS 里的 YsgTrack 照这时刻的摆位写，下次打开才回得来）。
        """
        self.zimu_mianban.shezhi_zimu(zimu)
        self.shijianzhou.shezhi_zimu(zimu)
        if hang:
            self.shijianzhou.shezhi_hang(hang)
        self.shijianzhou.shezhi_xuan_zhong(int(xuan))
        self.zimu_mianban.shezhi_xuan_zhong(int(xuan))
        self._shezhi_bianji_zimu(zimu, int(xuan))
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        return self._chong_xie_zimu_wenjian(shuo, lei)

    def _shuaxin_zimu_tiao(self, hua=True):
        """画面下方那条 + 画面里叠的那层字幕（都跟着播放头走）

        hua=False（点击 / 拖播放头那一路）时不去碰画面里叠的那层：那会儿 mpv
        的 time-pos 已经跳到目标了，可画面还得等解码 —— 跟着它换就是"字幕先
        切、画面后到"。那层由 paintGL 在"mpv 真出新视频帧"那一刻换。
        """
        if hua:
            self._shuaxin_huamian_zimu()
        # 字幕列表里"正播到"的那一行跟着上色 / 滚动（跟手动选中的行互不干扰）
        # 拖播放头的时候不刷它：几千条要扫一遍、还要滚动列表，一卡播放头就
        # 跟不上鼠标；松手那一下会补刷（见 _tuo_bofangtou_wancheng）。
        if not self._tuo_bt_zhong:
            # 正播着才让列表跟着播放行滚；暂停着只涂色不滚 —— 打注释 / 改字段
            # 会整表重建，紧接着这次刷新拿的是还没动的播放头位置，一滚列表就
            # "啪"跳回最顶上，等定位回来再滚下去，看着就是闪。撤销摆回存档那
            # 会儿也别滚：列表得停在存档记的那一行上。
            self.bianji_mianban.shezhi_bofang_ms(
                self._bofang_ms,
                self.zhengzai_bofang and not self._chexiao_zhong,
            )
        # 「播放头选中」：播放头压到哪条就选哪条。拖播放头的时候先不跟 ——
        # 拖动中一跨条就要滚列表 / 切编辑区，会把播放头拖慢；松手那一下补上
        # （见 _tuo_bofangtou_wancheng）
        if not self._tuo_bt_zhong:
            self._bofangtou_xuanzhong_genjin()
        zai = self.zimu_mianban.zimu_zai_ms(self._bofang_ms)
        wenben = _ass_chun_wen(zai[2]) if zai else ""
        if wenben == self._zimu_tiao_wen:
            return
        self._zimu_tiao_wen = wenben
        self.zimu_tiao.setToolTip(wenben)
        kuan = max(60, self.zimu_tiao.width() - 28)
        zi = QtGui.QFontMetrics(self.zimu_tiao.font()).elidedText(
            wenben, Qt.ElideRight, kuan
        )
        self.zimu_tiao.setText(zi)

    # ---- 自动保存 / 自动备份（照 AEG 那套） ----
    def _zimu_mulu(self):
        """字幕文件放在哪一层：存的哪个文件就在它旁边，还没存过就按输出目录 / 视频目录"""
        if self.zimu_wenjian:
            return osp.dirname(self.zimu_wenjian)
        shuchu = self.shezhi_mianban.shuchu_shuru.text().strip()
        if shuchu:
            return osp.dirname(shuchu)
        if self.lujing:
            return osp.dirname(self.lujing)
        return ""

    def _zidong_beifen(self, lu):
        """要动这份字幕之前，先把磁盘上的原件抄一份进「自动备份」

        照 AEG：只在"打开 / 第一次写"这个动作前做一次，同名覆盖 —— 一个文件
        永远只留一份原件。它救的是"越改越烂"：不管后面怎么改，打开时长什么样
        随时能拿回来。文件还不存在（头一回生成）就不用备。
        """
        if not lu or lu in self._zidong_beifen_guo or not osp.isfile(lu):
            return ""
        self._zidong_beifen_guo.add(lu)
        gen, kuo = osp.splitext(lu)
        shuo = osp.join(
            osp.dirname(lu),
            ZIDONG_BEIFEN_JIA,
            osp.basename(gen) + ".ORIGINAL" + kuo,
        )
        try:
            os.makedirs(osp.dirname(shuo), exist_ok=True)
            shutil.copy2(lu, shuo)
        except OSError as cuowu:
            logger.error(f"视频工作台：自动备份失败 {cuowu}")
            return ""
        logger.info(f"视频工作台：已自动备份 {shuo}")
        return shuo

    def _zidong_baocun(self):
        """到点了：字幕跟上次自动保存时不一样，就再存一份带时间戳的

        照 AEG：文件名是「原名(连扩展名).年月日-时分秒.AUTOSAVE.ass」，一次
        一份、从不覆盖，攒成一串历史版本。没改过就一份都不写。
        """
        if not self._zidong_gai_dong:
            return ""
        zimu = self.zimu_mianban.zimu_liebiao()
        mulu = self._zimu_mulu()
        if not zimu or not mulu or not osp.isdir(mulu):
            return ""
        xian = [(int(q), int(z), str(w)) for q, z, w in zimu]
        if xian == self._zidong_shange:
            self._zidong_gai_dong = False
            return ""
        ming = osp.basename(self.zimu_wenjian) or (
            osp.basename(self.lujing) or "未命名"
        )
        shuo = osp.join(
            mulu,
            ZIDONG_BAOCUN_JIA,
            ming + "." + time.strftime("%Y-%m-%d-%H-%M-%S") + ".AUTOSAVE.ass",
        )
        try:
            os.makedirs(osp.dirname(shuo), exist_ok=True)
            _xie_zimu_dao_wenjian(
                shuo, zimu, self._ass_yuan, self._zimu_fujia(zimu),
                self._ass_jilu_dangqian(), self._zimu_gui_liebiao(len(zimu)),
            )
        except OSError as cuowu:
            logger.error(f"视频工作台：自动保存失败 {cuowu}")
            return ""
        self._zidong_gai_dong = False
        self._zidong_shange = xian
        self.shezhi_mianban.zhuangtai_shezhi(f"已自动保存 · {osp.basename(shuo)}")
        logger.info(f"视频工作台：已自动保存 {shuo}")
        return shuo

    def _chong_xie_zimu_wenjian(self, shuo=None, lei=None):
        """改完字幕把 SRT / ASS 重写一遍（规矩跟跑完时一样，写在输出文件夹同级）

        shuo / lei：这一下算哪门子动作（撤销栈里显示的名字 / 合并用的类别）。
        改完刷完就顺手记一笔快照，Ctrl+Z 能退回来。
        """
        # 标记放最前：改没改过跟"这次有没有写出去"没关系。
        # 输出目录没设好时下面会直接返回，标记要是放在它后面就永远置不上，
        # 自动保存一次都不会触发。
        self._zidong_gai_dong = True    # 字幕变过了：下一轮到点就自动存一份
        self._ji_chexiao(shuo or "改字幕", lei)
        zimu = self.zimu_mianban.zimu_liebiao()
        shuchu = self.shezhi_mianban.shuchu_shuru.text().strip()
        if not zimu or not shuchu or not osp.isdir(shuchu):
            return []
        from anylabeling.views.labeling.utils.video import format_srt_time

        ming = osp.basename(shuchu)
        xie = []
        srt_lu = osp.join(osp.dirname(shuchu), f"{ming}.srt")
        self._zidong_beifen(srt_lu)     # 覆盖前先把原来那份抄进「自动备份」
        try:
            with open(srt_lu, "w", encoding="utf-8") as f:
                for xu, (qi, zhi, wenben) in enumerate(zimu, 1):
                    f.write(f"{xu}\n")
                    f.write(
                        f"{format_srt_time(qi)} --> {format_srt_time(zhi)}\n"
                    )
                    f.write(f"{_ass_chun_wen(wenben)}\n\n")
            xie.append(srt_lu)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：重写 SRT 失败 {cuowu}")

        ass_lu = osp.join(osp.dirname(shuchu), f"{ming}.ass")
        self._zidong_beifen(ass_lu)     # 同上
        # 字段表复用刚算好的那份（前脚 _shezhi_bianji_zimu 才重算过，存进了
        # self._zimu_fu_ji）：以前这儿再全量算一遍（顺带把界面列表那两列也
        # 回写一次），几百行每回写文件都白等几百毫秒
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)
        try:
            _xie_zimu_dao_wenjian(
                ass_lu, zimu, self._ass_yuan, fu_men,
                self._ass_jilu_dangqian(), self._zimu_gui_liebiao(len(zimu)),
            )
            xie.append(ass_lu)
        except Exception as cuowu:  # noqa
            logger.error(f"视频工作台：重写 ASS 失败 {cuowu}")
        return xie

    # ---- 撤销 / 重做（照 AEG 的 SubsController：一步一整版快照） ----
    def _chexiao_kuazhao(self):
        """把当前这一版字幕整个拷一份（撤销 / 重做都拿它当存档）"""
        return (
            self.zimu_mianban.zimu_liebiao(),
            self.zimu_mianban.fujia_biao(),
            int(self.bianji_mianban.dangqian_xu()),
        )

    def _chexiao_jiemian(self):
        """现在眼睛看在哪：两份列表各自选中的行、各自滚到哪个像素

        撤销**不**恢复历史某一刻的界面，而是"摆完字幕照原样放回来" —— 照
        Aegisub：它的网格（列表）不重建，滚动天然不动；选中又是实时记在栈顶
        那笔上的（subs_controller.cpp 的 OnSelectionChanged），撤销后还是你
        刚才选的那几行。所以这儿取的是撤销**前**这一瞬间的界面。
        编辑框里的光标位置也一起记（AEG 的 UndoInfo 里就有 pos / sel）。
        """
        return (
            self.bianji_mianban.xuan_zhong_hang(),
            self.zimu_mianban.liebiao.currentRow(),
            self.zimu_mianban.liebiao.verticalScrollBar().value(),
            self.bianji_mianban.biao.verticalScrollBar().value(),
            self._bianji_guangbiao(),
            self.shijianzhou.xuan_zhong_liebiao(),
        )

    def _bianji_guangbiao(self):
        """字幕编辑框里光标在第几个字（取不到给 -1）"""
        try:
            return int(self.bianji_mianban.kuang.cursorPosition())
        except (AttributeError, TypeError, RuntimeError):
            return -1

    def _she_bianji_guangbiao(self, wei):
        """把字幕编辑框的光标放回第 wei 个字上（超出去就贴到末尾）"""
        try:
            wei = int(wei)
        except (TypeError, ValueError):
            return
        if wei < 0:
            return
        try:
            kuang = self.bianji_mianban.kuang
            zi = kuang.textCursor()
            # 记的是框里的位置，就按框里的字符数收边（框里带 \N 的显示写法，
            # 跟字幕文本不是一个长度）
            zi.setPosition(min(wei, len(kuang.toPlainText())))
            kuang.setTextCursor(zi)
        except (AttributeError, TypeError, RuntimeError):
            pass

    def _chexiao_ba_jiemian(self, jie):
        """把刚才那一瞬间的选中 / 滚动位置放回来（字幕本身不动）

        摆选中全程 blockSignals：不能顺带把时间轴滚过去、把播放头带走 ——
        那样看着就成了"撤销还附带滚动"。
        """
        if not jie:
            return
        duo = [int(x) for x in (jie[0] or [])]
        dan_l = jie[1] if len(jie) > 1 else -1
        gun_l = jie[2] if len(jie) > 2 else 0
        gun_b = jie[3] if len(jie) > 3 else 0
        guang = jie[4] if len(jie) > 4 else -1
        shi_xuan = [int(x) for x in (jie[5] or [])] if len(jie) > 5 else []
        lie = self.zimu_mianban.liebiao
        biao = self.bianji_mianban.biao
        # 多选（Ctrl+A / Shift 连选那一批）：整批高亮放回去
        if len(duo) >= 2:
            self.bianji_mianban.shezhi_xuan_zhong_duo(duo)
        if len(shi_xuan) > 1:
            self.shijianzhou.shezhi_xuan_zhong_duo(shi_xuan)
        try:
            dan = int(dan_l)
        except (TypeError, ValueError):
            dan = -1
        jiu = lie.blockSignals(True)
        try:
            if 0 <= dan < lie.count():
                lie.setCurrentRow(dan)
            lie.verticalScrollBar().setValue(int(gun_l or 0))
        finally:
            lie.blockSignals(jiu)
        try:
            biao.verticalScrollBar().setValue(int(gun_b or 0))
        except (TypeError, ValueError):
            pass
        self._she_bianji_guangbiao(guang)      # 光标也回到刚才那个字上

    def _ji_chexiao(self, shuo, lei=None):
        """一个动作做完了：把现在这一版记一笔，供 Ctrl+Z 回退

        lei 是动作类别：同一类动作在 CHEXIAO_HEBING_MIAO 秒内连着做算一笔
        （长按方向键挪块、连着敲字不该刷出几十笔撤销）。跟上一笔一模一样
        也不重复记。
        """
        if self._chexiao_zhong:
            return
        kuai = self._chexiao_kuazhao()
        shike = time.monotonic()
        if self._chexiao_zhan:
            jshuo, jkuai, jlei, jshike = self._chexiao_zhan[-1]
            if jkuai == kuai:
                return
            if lei and lei == jlei and shike - jshike <= CHEXIAO_HEBING_MIAO:
                self._chexiao_zhan[-1] = (jshuo, kuai, lei, shike)
                self._chongzuo_zhan.clear()
                return
        self._chexiao_zhan.append((str(shuo), kuai, lei, shike))
        while len(self._chexiao_zhan) > CHEXIAO_ZUIDA:
            self._chexiao_zhan.pop(0)
        self._chongzuo_zhan.clear()

    def _chexiao_qingkong(self, shuo="载入字幕"):
        """换了一份字幕：撤销栈从头来（照 AEG：打开文件就把撤销栈清空）"""
        self._chexiao_zhan = []
        self._chongzuo_zhan = []
        self._chexiao_zhong = False
        if self.zimu_mianban.zimu_liebiao():
            self._ji_chexiao(shuo, "zairu")

    def _chexiao_huifu(self, kuai):
        """把存档里的那一版字幕整个摆回来（列表 / 时间轴 / 文件一起回去）

        只管字幕内容：摆之前先记下"现在看在哪"，摆完照原样放回来 —— 撤销
        不该顺带把你选的行、列表滚到的位置一起挪走（AEG 就是这样：网格不
        重建、滚动天然不动，选中又是实时记在栈顶那笔上的）。
        """
        zimu, fu_biao, _xuan = kuai
        jie = self._chexiao_jiemian()
        # 摆哪儿算"当前这条"：还是你刚才编辑的那条；它没了就退到多选的第一条、
        # 再退到列表里选中的那条（不给 -1 —— 那样编辑框会被清空禁用）
        xuan = int(self.bianji_mianban.dangqian_xu())
        if xuan < 0:
            mu = self.bianji_mianban.xuan_zhong_hang()
            xuan = int(mu[0]) if mu else int(self.zimu_mianban.liebiao.currentRow())
        # 两份列表先停重绘：整表重建会把滚动条甩回顶上、再滚到选中那条，中间
        # 这些位置都不该让人看见（不然就是"撤销时列表闪一下 / 滚一下"）。摆完
        # 选中和滚动位置再一起放出来，只画最终这一帧。
        lie = self.zimu_mianban.liebiao
        biao = self.bianji_mianban.biao
        lie.setUpdatesEnabled(False)
        biao.setUpdatesEnabled(False)
        self._chexiao_zhong = True
        try:
            # 字段表得先摆好：_ying_yong_zimu 一路会把「样式 / 说话人」重算出来
            self.zimu_mianban.shezhi_fujia_biao(fu_biao)
            self._ying_yong_zimu(
                [(int(q), int(z), str(w)) for q, z, w in zimu], xuan
            )
            self._chexiao_ba_jiemian(jie)
            # 「播放头选中」这会儿别插一脚 —— 它会把选中抢成播放头压着的那条，
            # 顺带把列表滚过去，看着就像"撤销还附带了滚动"。等播放头真的移到
            # 别的条上再照常跟进。
            self._bofangtou_xuanzhong_zimu = self.zimu_mianban.zimu_xu_zai_ms(
                self._bofang_ms
            )
        finally:
            self._chexiao_zhong = False
            biao.setUpdatesEnabled(True)     # 放出来，只画最终这一帧
            lie.setUpdatesEnabled(True)

    def _chexiao(self):
        """Ctrl+Z：退回到上一版

        照 Aegisub：整个程序只有这一个撤销栈（内存里的整版快照），输入框没有
        自己那套"撤销打字"。字幕编辑框里的字跟字幕就是同一份 —— 敲一个字就
        进字幕、就记一笔撤销，所以撤字幕等于把刚敲的字一起撤了，不用分家。
        焦点在哪儿（编辑框里、列表上、时间轴上）都是这一条路。
        """
        if len(self._chexiao_zhan) <= 1:
            self.ss_zhuangtai("没有可撤销的了")
            return
        # 栈里每笔存的是「那个动作做完之后的整版字幕」，所以栈顶就是现在这一版。
        # 撤销 = 把栈顶（现在这版）挪进重做栈，再退回新的栈顶（上一版）。
        shuo, kuai, _lei, _shike = self._chexiao_zhan.pop()
        self._chongzuo_zhan.append((shuo, kuai, "", 0.0))
        self._chexiao_huifu(self._chexiao_zhan[-1][1])
        self.ss_zhuangtai(f"已撤销：{shuo}")

    def _chongzuo(self):
        """Ctrl+Y：把撤销掉的那一步再做回来（同样走这一个撤销栈）"""
        if not self._chongzuo_zhan:
            self.ss_zhuangtai("没有可重做的了")
            return
        # 重做栈里那笔就是要回去的那一版：放回撤销栈顶（栈顶=现在这一版），
        # 再把它摆回来。
        shuo, kuai, _lei, _shike = self._chongzuo_zhan.pop()
        self._chexiao_zhan.append((shuo, kuai, "", 0.0))
        self._chexiao_huifu(kuai)
        self.ss_zhuangtai(f"已重做：{shuo}")

    # ---- 拖放：视频拖进来就换片，字幕拖进来就载入 / 追加 ----
    def _tuo_de_dongxi(self, event):
        """拖进来的东西 -> (视频路径, 字幕路径)，认不出来的给空串

        一次拖一堆也行：各挑里头第一个视频、第一个字幕。
        """
        if not event.mimeData().hasUrls():
            return "", ""
        shipin, zimu = "", ""
        for i in event.mimeData().urls():
            lu = i.toLocalFile()
            if not lu or not osp.isfile(lu):
                continue
            di = lu.lower()
            if not shipin and di.endswith(SHIPIN_HOUZHUI):
                shipin = lu
            elif not zimu and di.endswith(ZIMU_HOUZHUI):
                zimu = lu
        return shipin, zimu

    def dragEnterEvent(self, event):
        if any(self._tuo_de_dongxi(event)):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        shipin, zimu = self._tuo_de_dongxi(event)
        if shipin:
            # 拖视频进来 = 换片：本来没片子（只开着字幕）就只把视频挂上去，
            # 字幕留着；已经有片子就照老规矩整份换掉
            event.acceptProposedAction()
            self.dakai(shipin, bao_liu_zimu=not self.lujing)
            return
        if zimu:
            event.acceptProposedAction()
            if self.zimu_mianban.zimu_shu() > 0:
                self._zhuijia_zimu_lu(zimu)     # 已经有字幕了：并到后面
            else:
                self._jiazai_zimu_lu(zimu)
            return
        event.ignore()

    # ---- 字幕文件的打开 / 保存 ----
    def _dakai_zimu_wenjian(self):
        """（弹框选文件）载入一份 SRT / ASS 到时间轴上"""
        if not self.lujing:
            QtWidgets.QMessageBox.warning(self, "提示", "先打开一个视频")
            return
        qi_lu = self.zimu_wenjian or osp.dirname(self.lujing)
        lu, _guolv = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "打开字幕",
            qi_lu,
            "字幕文件 (*.srt *.ass *.ssa);;SRT 字幕 (*.srt);;"
            "ASS 字幕 (*.ass);;所有文件 (*)",
        )
        if not lu:
            return
        self._jiazai_zimu_lu(lu)

    def _jiazai_zimu_lu(self, lu):
        """按路径载入字幕：弹框选的、拖进来的、跟视频一块拖进来的都走这儿"""
        if not lu or not osp.isfile(lu):
            return False
        try:
            zimu = _du_zimu_wenjian(lu)
        except OSError as cuowu:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"读不了这个字幕：\n{cuowu}"
            )
            return False
        if not zimu:
            QtWidgets.QMessageBox.warning(
                self, "提示", "这份字幕里没读出字幕行"
            )
            return False

        geshi = osp.splitext(lu)[1].lower().lstrip(".")
        # 打开的是 ASS / SSA：把原结构留着，保存时按它写（样式之类不丢）。
        # 打开的是 SRT：也给它一份 ASS 骨架（拿模板拆的，样式表就是模板那套）——
        # SRT 自己没地方放样式，给了骨架样式编辑器才改得动，存出来就是带样式的
        # ASS。得赶在刷列表之前拆好 —— 列表里的「样式 / 说话人」两列从这儿认。
        srt_jin_lai = geshi not in ("ass", "ssa")
        if srt_jin_lai:
            from anylabeling.views.labeling.utils.video import ASS_TEMPLATE

            self._ass_yuan = _chai_ass(ASS_TEMPLATE)
            jilu = None
        else:
            yuan_wen = _du_wenben(lu)
            self._ass_yuan = _chai_ass(yuan_wen)
            jilu = _ass_jilu_du(yuan_wen)   # 上次编辑到哪儿（AEG 那个记录段）
        self._ass_qing_jilu = None

        jiu = self.zimu_mianban.zimu_shu()
        self.zimu_mianban.shezhi_zimu(zimu)
        # 每行的样式 / 说话人当场写进这一条自己的字段表：样式名本来就在 ASS 每一行
        # 上写着（Style / Name），存进来就固定了，删块 / 挪块 / 排序时按内容带着
        # 走，不用每次再回头去 ASS 里重算。重算才会因为配对错位而整片换色。
        for i, (_y, _s, _yuan, fu) in enumerate(self._zimu_pipei(zimu)):
            ge = dict(fu or {})
            ge["yang"] = str(_y or "Default")
            ge["shuo"] = str(_s or "")
            self.zimu_mianban.shezhi_hang_fu(i, ge)
        self.zimu_mianban.shezhi_shichang(self.shichang_ms)
        self.zimu_mianban.shezhi_xuan_zhong(-1)
        self.shijianzhou.shezhi_zimu(zimu)
        # 这份文件里记过每块摆在第几轨就照它摆回去；没记过 / 条数对不上 = 全落第一轨
        gui = _du_ass_gui((self._ass_yuan or {}).get("tou") or [])
        if gui is not None and len(gui) == len(zimu):
            self.shijianzhou.shezhi_hang(list(enumerate(gui)))
        else:
            self.shijianzhou.shezhi_hang([(i, 0) for i in range(len(zimu))])
        self.shijianzhou.shezhi_xuan_zhong(-1)
        self._shezhi_bianji_zimu(zimu, -1)
        # 导入字幕不再把时间轴滚回开头：视图停在你看的地方，换一份字幕只是把
        # 块换掉，眼睛不用跟着往回跑（真要回开头自己拖一下滚动条）
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        self.zimu_wenjian = lu
        self.zimu_geshi = geshi
        self._geng_xin_biaoti()
        self._zidong_beifen(lu)     # 打开就先把它抄一份进「自动备份」（没改过之前）
        self._zidong_gai_dong = False
        self._zidong_shange = [(int(q), int(z), str(w)) for q, z, w in zimu]
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已载入字幕 {len(zimu)} 条 · {osp.basename(lu)}"
            + (f"（替换原有 {jiu} 条）" if jiu else "")
        )
        logger.info(f"视频工作台：载入字幕 {lu}，{len(zimu)} 条")
        # 照 AEG：这份字幕里记了上次编辑到哪儿，就接着那儿 —— 选中那一行 +
        # 播放头跳回去（AEG 是打开文件时读 [Aegisub Project Garbage] 恢复）
        if jilu and jilu.get("you"):
            x = int(jilu.get("xuan", -1))
            if 0 <= x < len(zimu):
                self._shoudao_xuan_zhong_zimu(x)
            zhen = int(jilu.get("zhen", -1))
            if zhen >= 0 and self.duqu is not None:
                self._shoudao_tiaozheng(_zhen_ms(zhen, self.fps))
        self._chexiao_qingkong(f"载入 {osp.basename(lu)}")
        return True

    def _zhuijia_zimu_lu(self, lu, gui=None):
        """已经开着字幕时又拖进来一份：并到后面，新块整批摆第 2 轨，整表按时间排

        样式不丢：新那份的样式表和每行的字段一起并进当前这份 ASS 结构里，
        写出去的时候照旧带样式 / 说话人 / 边距。老块的轨位不动，新块从第 2 轨
        起挑一条「放得下整批」的轨（放不下就新开一条，摆在老块底下）。

        gui 给了就按这个轨号落（多份字幕一块拖进来时，第几份就落第几轨）：
        那一轨放不下整批，才往下顺延。
        """
        if not lu or not osp.isfile(lu):
            return False
        try:
            xin = _du_zimu_wenjian(lu)
        except OSError as cuowu:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"读不了这个字幕：\n{cuowu}"
            )
            return False
        if not xin:
            QtWidgets.QMessageBox.warning(
                self, "提示", "这份字幕里没读出字幕行"
            )
            return False
        xin = [(int(q), int(z), str(w)) for q, z, w in xin]

        # 新那份的样式表 + 每行字段并进当前这份 ASS 结构
        if osp.splitext(lu)[1].lower() in (".ass", ".ssa") and self._ass_yuan:
            jiegou = _chai_ass(_du_wenben(lu))
            if jiegou:
                self._ass_yuan["hang"] = (
                    list(self._ass_yuan.get("hang") or [])
                    + list(jiegou.get("hang") or [])
                )
                self._ass_yuan["tou"] = _bing_yangshi_hang(
                    self._ass_yuan.get("tou") or [], jiegou.get("tou") or []
                )
                self._ass_qing_jilu = None      # 行表变了，配匹缓存作废
                self._zimu_hua_ji = None        # 样式表变了，画面那层缓存作废

        # 老块带着自己原来的轨，新块先空着；整表按开始时间排一遍
        jiu = [
            (int(q), int(z), str(w))
            for q, z, w in self.zimu_mianban.zimu_liebiao()
        ]
        dai = [
            (jin, int(self.shijianzhou.zimu_hang(i)), False)
            for i, jin in enumerate(jiu)
        ]
        dai += [(jin, None, True) for jin in xin]
        dai.sort(key=lambda p: (p[0][0], p[0][1]))

        # 新块挑轨（跟字幕列表里粘贴 ASS 行一个摆法，见 _xin_kuai_tiao_hang）
        bai = self._xin_kuai_tiao_hang(dai, gui)
        xin_xu = [i for i, _hang in bai]

        he = [jin for jin, _h, _x in dai]
        xuan = xin_xu[0] if xin_xu else -1
        self.zimu_mianban.shezhi_zimu(he)
        self.shijianzhou.shezhi_zimu(he)
        self.shijianzhou.shezhi_hang(bai)
        self.zimu_mianban.shezhi_xuan_zhong(xuan)
        self.shijianzhou.shezhi_xuan_zhong(xuan)
        self._shezhi_bianji_zimu(he, xuan)
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()
        self._zidong_gai_dong = True
        self._ji_chexiao(f"追加字幕 {osp.basename(lu)}", "zhuijia")
        hang_men = sorted({h + 1 for _i, h in bai})
        piao = (
            f"第 {hang_men[0]} 轨"
            if len(hang_men) == 1
            else f"第 {hang_men[0]}~{hang_men[-1]} 轨"
        )
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已追加 {len(xin)} 条（{piao}）· 合计 {len(he)} 条 · "
            f"{osp.basename(lu)}"
        )
        logger.info(f"视频工作台：追加字幕 {lu}，{len(xin)} 条")
        return True

    def _srt_cun_bu_liao(self):
        """这份字幕还能不能存回 SRT（照 AEG 的 SRTSubtitleFormat::CanSave）

        SRT 里没地方放样式：只要有哪一条用的样式不是 Default，或者样式表里
        已经多出来别的样式，存回 SRT 就得把这些丢掉。AEG 这时会让保存变成
        「另存为」，我们照抄 —— 让用户存一份 ASS，之后 Ctrl+S 就写那份 ASS。
        """
        if self.zimu_geshi != "srt":
            return False
        if any(
            x.strip().lower() != "default"
            for x in self._zimu_yangshi_ming()
        ):
            return True
        zimu = self.zimu_mianban.zimu_liebiao()
        fu_men = self._zimu_fu_ji
        if len(fu_men) != len(zimu):
            fu_men = self._zimu_fujia(zimu)
        for fu in fu_men:
            if (
                str((fu or {}).get("yang") or "Default").strip().lower()
                != "default"
            ):
                return True
        return False

    def _tishi_fudong(self, wen, miao=1.6):
        """在画面上飘一条小提示（画面还没建起来就只留状态栏那句）"""
        hua = getattr(self, "huamian", None)
        if hua is not None:
            hua.xianshi_tishi(wen, miao)

    def _cun_zimu(self):
        """保存字幕（按钮 / Ctrl+S）：有目标文件就直接存回去，没有就弹另存为"""
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            self.shezhi_mianban.zhuangtai_shezhi("还没有字幕可保存")
            self._tishi_fudong("还没有字幕可保存")
            return
        if self.zimu_wenjian and not self._srt_cun_bu_liao():
            self._xie_zimu_dao(self.zimu_wenjian, zimu)
            return
        if self.zimu_wenjian:
            self.shezhi_mianban.zhuangtai_shezhi(
                "样式改过了，SRT 装不下 —— 另存一份 ASS"
            )
        self._ling_cun_zimu()

    def _ling_cun_zimu(self):
        """另存为：让用户选路径和格式

        打开的是 SRT 又改过样式：默认就让用户存一份 ASS（照 AEG：SRT 存不下
        这些样式），存完 Ctrl+S 的目标换成这份 ASS，之后都写它。
        """
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            self.shezhi_mianban.zhuangtai_shezhi("还没有字幕可保存")
            return
        huan_ge = self._srt_cun_bu_liao()
        biao = self.zimu_wenjian
        if biao and huan_ge:
            biao = osp.splitext(biao)[0] + ".ass"
        if not biao:
            mo = osp.splitext(osp.basename(self.lujing or "字幕"))[0] or "字幕"
            biao = osp.join(
                osp.dirname(self.lujing or ""),
                f"{mo}.ass" if huan_ge else f"{mo}.srt",
            )
        guolv_men = (
            "ASS 字幕 (*.ass);;SRT 字幕 (*.srt)"
            if huan_ge
            else "SRT 字幕 (*.srt);;ASS 字幕 (*.ass)"
        )
        lu, guolv = QtWidgets.QFileDialog.getSaveFileName(
            self, "保存字幕", biao, guolv_men
        )
        if not lu:
            return
        if not osp.splitext(lu)[1]:
            lu += ".srt" if "SRT" in (guolv or "") else ".ass"
        if huan_ge and osp.splitext(lu)[1].lower() == ".srt":
            if wen_shi_fou(
                self, "存成 SRT 会丢样式",
                "样式改过了，SRT 里没地方放样式，存成 SRT 这些样式就没了。",
                "改成存 ASS 吗？",
            ):
                lu = osp.splitext(lu)[0] + ".ass"
        self._xie_zimu_dao(lu, zimu)

    def _liebiao_ding_hang(self):
        """现在看的那份字幕列表，最顶上露着第几行（AEG 的 Scroll Position 就是它）

        两个列表（字幕编辑那张表 / 字幕列表）哪个摆在眼前就取哪个；都看不见
        就给 -1（写文件时不写这一行）。
        """
        for mian, kong in (
            (getattr(self, "bianji_mianban", None), "biao"),
            (getattr(self, "zimu_mianban", None), "liebiao"),
        ):
            if mian is None:
                continue
            try:
                if not mian.isVisible():
                    continue
            except AttributeError:
                continue
            lie = getattr(mian, kong, None)
            if lie is None:
                continue
            try:
                xiang = lie.itemAt(1, 1)     # 视口左上角那一格露着的行
            except (TypeError, AttributeError):
                xiang = None
            if xiang is None:
                return 0
            try:
                return int(xiang.row())
            except (TypeError, AttributeError):
                return 0
        return -1

    def _ass_jilu_dangqian(self):
        """现在这一版要写进 ASS 的编辑位置（照 AEG）

        跟 AEG 一样记三样：列表顶上第几行（Scroll Position，AEG 打开靠它滚到
        位）、选中第几行（Active Line，AEG 靠它高亮）、播放头第几帧（Video
        Position）。行号都是 0 起；没记的给 -1，写文件时不写那一行。
        """
        gun = self._liebiao_ding_hang()
        xuan = -1
        try:
            xuan = int(self.bianji_mianban.dangqian_xu())
        except (TypeError, ValueError):
            xuan = -1
        if xuan < 0:
            try:
                hang = self.bianji_mianban.xuan_zhong_hang()
                xuan = int(hang[-1]) if hang else -1
            except (TypeError, ValueError, IndexError):
                xuan = -1
        zhen = -1
        try:
            if float(self.fps or 0) > 0:
                zhen = int(_ms_zhen(int(self._bofang_ms or 0), self.fps))
        except (TypeError, ValueError):
            zhen = -1
        return {"gun": gun, "xuan": xuan, "zhen": zhen}

    def _xie_zimu_dao(self, lu, zimu):
        """把字幕写到指定文件，并把它记成之后 Ctrl+S 的目标"""
        self._zidong_beifen(lu)     # 覆盖前先把原来那份抄进「自动备份」
        try:
            _xie_zimu_dao_wenjian(
                lu, zimu, self._ass_yuan, self._zimu_fujia(zimu),
                self._ass_jilu_dangqian(), self._zimu_gui_liebiao(len(zimu)),
            )
        except OSError as cuowu:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"写不了这个文件：\n{cuowu}"
            )
            return False
        self.zimu_wenjian = lu
        self.zimu_geshi = osp.splitext(lu)[1].lower().lstrip(".")
        self._geng_xin_biaoti()
        self._zidong_gai_dong = False
        self._zidong_shange = [(int(q), int(z), str(w)) for q, z, w in zimu]
        self.shezhi_mianban.zhuangtai_shezhi(
            f"字幕已保存 · {osp.basename(lu)}（{len(zimu)} 条）"
        )
        self._tishi_fudong(
            "字幕保存成功 · " + time.strftime("%Y-%m-%d %H:%M:%S")
        )
        logger.info(f"视频工作台：字幕已保存 {lu}，{len(zimu)} 条")
        return True

    def _cun_zimu_gui(self, gui_liebiao):
        """右键「保存字幕」子菜单：把挑的那条轨单独存一份

        gui_liebiao = [轨号]（0 起）；None = 全部轨道。
        跟 Ctrl+S 分开走：这里只往新文件写，**不改** Ctrl+S 的目标文件，
        也不动自动保存的比对基准 —— 不然存完一条轨再按 Ctrl+S，整份字幕
        就会被写进这份只剩一轨的文件，别的轨全没了。
        """
        quan = self.zimu_mianban.zimu_liebiao()
        if not quan:
            self.shezhi_mianban.zhuangtai_shezhi("还没有字幕可保存")
            return False
        tao = self.shijianzhou.zimu_hang_quan()

        def hang_zhi(i):
            return int(tao[i]) if i < len(tao) else 0

        if gui_liebiao is None:
            xu_lie = list(range(len(quan)))
            ming_wei = "全部轨道"
        else:
            yao = {int(g) for g in gui_liebiao}
            xu_lie = [i for i in range(len(quan)) if hang_zhi(i) in yao]
            ming_wei = "第 %s 轨" % "、".join(str(g + 1) for g in sorted(yao))
        if not xu_lie:
            self.shezhi_mianban.zhuangtai_shezhi(f"{ming_wei}上没有字幕")
            return False

        zimu = [quan[i] for i in xu_lie]
        # 轨号压成 0 起连续：只存第 3 轨的话，打开就落在第 1 轨，上面不留空轨
        gui_jiu = sorted({hang_zhi(i) for i in xu_lie})
        gui_dui = {g: n for n, g in enumerate(gui_jiu)}
        gui_xin = [gui_dui[hang_zhi(i)] for i in xu_lie]
        # 字段（样式 / 说话人 / 层 / 边距 / 特效 / 注释）跟着各自那一条走
        fu_quan = self._zimu_fujia(quan)
        fu = [fu_quan[i] if i < len(fu_quan) else {} for i in xu_lie]

        # 默认名：当前字幕名 + _第N轨；没打开过字幕就拿视频名
        yuan_lu = self.zimu_wenjian or ""
        if yuan_lu:
            gen = osp.splitext(yuan_lu)[0]
            kuo = osp.splitext(yuan_lu)[1] or ".ass"
        else:
            mo = osp.splitext(osp.basename(self.lujing or "字幕"))[0] or "字幕"
            gen = osp.join(osp.dirname(self.lujing or ""), mo)
            kuo = ".ass"
        biao = f"{gen}_{ming_wei.replace(' ', '')}{kuo}"
        ass_you = bool(self._ass_yuan)
        guolv_men = (
            "ASS 字幕 (*.ass);;SRT 字幕 (*.srt)"
            if ass_you
            else "SRT 字幕 (*.srt);;ASS 字幕 (*.ass)"
        )
        lu, guolv = QtWidgets.QFileDialog.getSaveFileName(
            self, f"保存字幕 · {ming_wei}", biao, guolv_men
        )
        if not lu:
            return False
        if not osp.splitext(lu)[1]:
            lu += ".ass" if "ASS" in (guolv or "") else ".srt"
        self._zidong_beifen(lu)     # 覆盖前先把目标文件原来那份抄进「自动备份」
        try:
            _xie_zimu_dao_wenjian(lu, zimu, self._ass_yuan, fu, None, gui_xin)
        except OSError as cuowu:
            QtWidgets.QMessageBox.critical(
                self, "错误", f"写不了这个文件：\n{cuowu}"
            )
            return False
        self.shezhi_mianban.zhuangtai_shezhi(
            f"{ming_wei}已保存 · {osp.basename(lu)}（{len(zimu)} 条）"
        )
        self._tishi_fudong(
            f"{ming_wei}字幕保存成功 · " + time.strftime("%Y-%m-%d %H:%M:%S")
        )
        logger.info(
            f"视频工作台：按轨道保存字幕 {ming_wei} -> {lu}，{len(zimu)} 条"
        )
        return True

    def _tingzhi_yunsuan(self):
        """面板点了「停止」"""
        if self.yunsuan is None and self.chuliqi is None:
            # 模型还在后台加载：标记取消，加载完那边会自己丢掉
            if self._jiazai_xc is not None and self._jiazai_xc.isRunning():
                self._jiazai_quxiao = True
                self.shezhi_mianban.zhuangtai_shezhi("已取消（模型加载中）")
            self.shezhi_mianban._suoding(False)
            return

        if self.yunsuan is not None:
            self.yunsuan.tingzhi()
            # 线程真停了才丢引用：还在跑就被回收，Qt 会直接崩
            if not self.yunsuan.isRunning():
                self.yunsuan = None

        # 跟随播放：这一趟的播是开始提取时我们自己替用户开的，停止就一并停掉。
        # 用户按开始前视频本来就在播的（不是我们开的），不动它。
        if (
            self.yunsuan_moshi == "gensui"
            and self._wo_kai_de_bofang
            and self.mpv is not None
        ):
            try:
                self._zanting()
            except Exception as cuowu:  # noqa
                logger.error(f"视频工作台：停止时暂停播放失败 {cuowu}")
        self._wo_kai_de_bofang = False

        self._tingzhi_tuili_qu()
        # 扫描时画面是一帧帧贴上去的（老路）；停了交还给 mpv
        self.huamian.qingkong()
        self.shijianzhou.shezhi_jinxing(None)   # 停了：那条「正在长的块」撤掉

        # 跟随播放这一路的最后一段要在停止时补收尾
        if self.chuliqi is not None and self.yunsuan_moshi == "gensui":
            try:
                xin = self.chuliqi.jie_shu()
                if xin is not None:
                    self._shou_xin_zimu(xin)
                if self.chuliqi.yong_ocr and self.chuliqi.shuchu_mulu:
                    self.chuliqi.xie_zimu_wenjian(self.chuliqi.shuchu_mulu)
            except Exception as cuowu:  # noqa
                logger.error(f"视频工作台：收尾失败 {cuowu}")

        yi_cun = self.chuliqi.yi_cun if self.chuliqi is not None else 0
        self.chuliqi = None
        self.yunsuan_moshi = ""
        self.shezhi_mianban._suoding(False)
        self.shezhi_mianban.zhuangtai_shezhi(
            f"已停止 · 已存 {yi_cun} 张 · 字幕 {self.zimu_mianban.zimu_shu()} 条"
        )
        logger.info(f"视频工作台：已停止，存图 {yi_cun} 张")

    def _shoudao_huamian_jingzhi(self, jingzhi):
        """面板改了「扫描时画面静止」

        扫描线程每帧都会读这个开关，所以扫描途中也能随时改：勾上马上不刷
        画面，取消马上恢复跟着刷，不用停下重来。
        """
        jingzhi = bool(jingzhi)
        if isinstance(self.yunsuan, SaomiaoXiancheng):
            self.yunsuan.hua_mian_bu_dong = jingzhi
            logger.info(f"视频工作台：扫描时画面静止 = {jingzhi}")

    def _saomiao_jieshu(self, chenggong, shuoming, wenjian):
        """全片扫描跑完了"""
        self.shezhi_mianban._suoding(False)
        self._tingzhi_tuili_qu()
        # 扫描时画面是一帧帧贴上去的（老路）；扫完交还给 mpv
        self.huamian.qingkong()
        self.shijianzhou.shezhi_jinxing(None)   # 扫完：那条「正在长的块」撤掉
        yi_cun = self.chuliqi.yi_cun if self.chuliqi is not None else 0
        zimu = self.zimu_mianban.zimu_shu()
        chu = f"{shuoming} · 已存 {yi_cun} 张 · 字幕 {zimu} 条"
        if wenjian:
            chu += f" · 已写出 {len(wenjian)} 个字幕文件"
        yong = self.shezhi_mianban.tiqu_yongshi()
        if yong:
            chu += f" · 用时 {yong}"
        self.shezhi_mianban.zhuangtai_shezhi(chu)
        if chenggong:
            # 跑完了响一声（开关和 WAV 路径都在设置面板「⑧ 提取完提示音」那块）
            self.shezhi_mianban.bo_wancheng_tishiyin()
        else:
            QtWidgets.QMessageBox.warning(self, "提示", shuoming)
        logger.info(f"视频工作台：{chu}")

    # --------------------------------------------------------------
    # 其它
    # --------------------------------------------------------------
    def _xuan_video(self):
        lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "打开视频文件", "", SHIPIN_FILTER
        )
        if lujing:
            # 只开着字幕（没片子）时打开视频 = 把片子挂上去，字幕留着
            self.dakai(lujing, bao_liu_zimu=not self.lujing)

    def _shuaxin_anniu(self):
        you = bool(self.lujing)
        for a in (
            self.a_bofang,
            self.a_tui1miao,
            self.a_jin1miao,
            self.a_shang_yizhen,
            self.a_xia_yizhen,
            self.a_jingyin,
        ):
            a.setEnabled(you)
        self.yinliang_tiao.setEnabled(you)
        self.beisu_kuang.setEnabled(you)

    def _zai_dazi_kuang(self, duixiang):
        """这一下按键是不是发生在"能打字的地方"（字幕编辑框 / 查找框 / 数值框）

        J 是全局建块键，但字幕编辑框里 j 就是个字母 —— 在那儿不许抢。
        """
        if not isinstance(duixiang, QtWidgets.QWidget):
            return False
        return isinstance(
            duixiang,
            (
                QtWidgets.QLineEdit,
                QtWidgets.QPlainTextEdit,
                QtWidgets.QTextEdit,
                QtWidgets.QAbstractSpinBox,
            ),
        )

    def _j_qu_kai(self):
        """按住 J：先把播放头这一帧记成范围起点（照 ArcTime）

        之后拖鼠标 / 按方向键 / 让视频接着播，都是在拉这头，松开 J 才真建块
        （见 _j_qu_song）。播放中按 J 不打断播放 —— 范围这头由定时器跟着
        播放头长（见 _j_qu_genbo），播到哪儿松手就建到哪儿。
        """
        if self.duqu is None or self.shichang_ms <= 0 or self.fps <= 0:
            return
        if self._j_qu is not None:
            # 上一把的"松开 J"没收到（比如切了窗口）：清掉重来，别拿半个旧范围建块
            self._j_qu = None
            self.shijianzhou.shezhi_jian_qu(None, None)
        qi = self._tou_ms(self._bofang_zhen())
        self._j_qu = {"qi": int(qi), "zhi": int(qi)}
        self.shijianzhou.shezhi_jian_qu(qi, qi)
        if self.zhengzai_bofang:
            self._j_qu_dingshi.start()
            self.shezhi_mianban.zhuangtai_shezhi(
                "按住 J：跟着播放头走，松开 J 建字幕块"
            )
        else:
            self._j_qu_dingshi.stop()
            self.shezhi_mianban.zhuangtai_shezhi(
                "按住 J：拖鼠标 / 按方向键拉范围，松开 J 建字幕块"
            )

    def _j_qu_genbo(self):
        """播放中按着 J：范围这头跟着播放头往前长（33ms 看一眼）

        只在真播着的时候动：中途按了方向键 / 拖了鼠标会暂停播放，
        这时候范围那头该由鼠标 / 方向键说了算，别被这里拽回去。
        """
        if self._j_qu is None:
            self._j_qu_dingshi.stop()
            return
        if not self.zhengzai_bofang:
            return
        self._j_qu_gai_ms(self._tou_ms(self._bofang_zhen()))

    def _j_qu_yu_biao(self):
        """按着 J 又去时间轴上拖鼠标：播放先停下，这头改由鼠标说了算"""
        self._j_qu_dingshi.stop()
        if self.zhengzai_bofang:
            self._zanting()

    def _j_qu_gai_ms(self, ms):
        """时间轴上鼠标拖到哪 -> 范围这头跟到哪（起点不动）"""
        if self._j_qu is None:
            return
        self._j_qu["zhi"] = int(ms)
        self.shijianzhou.shezhi_jian_qu(self._j_qu["qi"], self._j_qu["zhi"])

    def _j_qu_song(self):
        """松开 J：把拉出来的范围建成一条字幕块

        只按了一下 J、没拉开（一头是同一个位置）就啥也不做 —— 想建一条
        固定长度的空白块还是回车那套，别在这儿硬塞一条 0 帧的。
        """
        qu = self._j_qu
        self._j_qu = None
        self._j_qu_dingshi.stop()
        self.shijianzhou.shezhi_jian_qu(None, None)
        if not qu:
            return
        qi, zhi = int(qu["qi"]), int(qu["zhi"])
        if zhi < qi:
            qi, zhi = zhi, qi
        if zhi - qi < 1:
            return
        self._xinjian_zimu_qujian(qi, zhi)

    def _xinjian_zimu_qujian(self, qi_ms, zhi_ms):
        """按给定的一段范围建一条空白字幕块（J 键拉出来的那个范围）

        块头 / 块尾都按帧的"中点"重新算一遍（见 _zhen_kuang）：拖鼠标拿到的
        毫秒是随便落在帧中间的，不重新算，块尾就会离下一帧差半帧。
        落在第几轨、要不要顺手选中，跟回车建块是同一套（见 _xinjian_zimu_kongbai）。
        """
        if self.shichang_ms <= 0 or self.fps <= 0:
            return False
        qi_zhen = ms_tou_zhen(int(qi_ms), self.fps, wei=False)
        zhi_zhen = ms_tou_zhen(int(zhi_ms), self.fps, wei=True)
        qi = self._tou_ms(qi_zhen)
        zhi = self._wei_ms(zhi_zhen)
        zhi = min(zhi, int(self.shichang_ms))
        if zhi <= qi:
            return False
        # 行号必须先算：_jia_zimu_kuai 会把自己插进去，插完再算就把自己数成占轨
        hang, _die = self._kong_hang_wei(qi, zhi)
        wei = self._jia_zimu_kuai(qi, zhi, "")
        self.shijianzhou.shezhi_hang([(wei, hang)])
        self._chong_xie_zimu_wenjian("按住 J 拉出一条字幕块", "xinjian")
        if getattr(self.shijianzhou, "xinjian_xuanzhong", False):
            self._shoudao_xuan_zhong_zimu(wei)
        return True

    def _xinjian_zimu_kongbai(self):
        """回车：以播放头为起点，建一条 XINJIAN_ZIMU_MS 的空白字幕块（选中着块也照建）

        新块建完选不选中看时间轴右键那个开关「创建字幕块后选中字幕块」：
        没勾（默认）就不选中 —— 接着按回车就是接着往后建，不用先取消选择；
        勾了就顺手选中它，三处（时间轴 / 字幕列表 / 编辑区）一起高亮，可以直接打字。
        落在第几轨按"那一刻哪一轨空着"挑（见 _kong_hang_wei）：以前一律落第 1 轨，
        第 1 轨那个位置已经有块了就叠在它上面，看着就是"糊成一坨"。
        """
        if self.shichang_ms <= 0 or self.fps <= 0:
            return False
        # 新块从播放头那一帧起、长 XINJIAN_ZIMU_MS（折成帧数）：块头、块尾
        # 都按帧里头写（见 _zhen_kuang），末帧才显示得出来
        zhen = self._bofang_zhen()
        zhen_chang = max(1, int(round(XINJIAN_ZIMU_MS / 1000.0 * self.fps)))
        qi = self._tou_ms(zhen)
        zhi = min(self._wei_ms(zhen + zhen_chang - 1), int(self.shichang_ms))
        if zhi <= qi:
            return False
        # 行号必须**先算**：_jia_zimu_kuai 会把这条插进去，插完再算就把自己也数
        # 成"那一刻第 1 轨有人了"，于是新块被平白往后挤一轨
        hang, _die = self._kong_hang_wei(qi, zhi)
        wei = self._jia_zimu_kuai(qi, zhi, "")
        # 摆行号必须放在 _jia_zimu_kuai 之后，而且**第 1 轨也要显式摆一遍**：
        # shezhi_zimu 是"按内容认行号"的，空文字的新块内容跟别的空块一样，不显式
        # 摆就会去继承上一条空块的行
        self.shijianzhou.shezhi_hang([(wei, hang)])
        # 新行跟别的改动一样要落到 SRT / ASS 上（空文字就是一条空行，写出去长这样：
        # Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,）。lei 跟上面那次
        # _ji_chexiao 一样是 "xinjian"，同一类动作会并成一笔，撤销不会多出一步。
        # 不说话：块直接出现在时间轴上，看得见，不用再提示一句
        self._chong_xie_zimu_wenjian("新建一条空白字幕块", "xinjian")
        # 开关勾着才顺手选中（右键菜单里那个「创建字幕块后选中字幕块」）。
        # 摆在三处都建好、文件也写完之后 —— 选中会刷工具条和列表，早做会被覆盖。
        if getattr(self.shijianzhou, "xinjian_xuanzhong", False):
            self._shoudao_xuan_zhong_zimu(wei)
        return True

    def _kong_hang_wei(self, qi_ms, zhi_ms):
        """新建的块该摆第几轨：-> (行号 0 起, 是不是回卷叠罗汉)

        1→2→…→8 顺次找第一条"那一刻没有块"的轨；8 条都占着就回卷叠罗汉 ——
        第 9 个叠第 1 轨、第 10 个叠第 2 轨（按"那一刻已经压着几个块"取模）。
        """
        zui_da = int(getattr(self.shijianzhou, "ZIMU_HANG_ZUIDA", 8) or 8)
        zimu = self.zimu_mianban.zimu_liebiao()
        zhan = set()
        chong = 0
        for i, hang_zi in enumerate(zimu):
            try:
                qi, zhi = int(hang_zi[0]), int(hang_zi[1])
            except (IndexError, TypeError, ValueError):
                continue
            if zhi <= int(qi_ms) or qi >= int(zhi_ms):
                continue                        # 挨着 / 完全错开都不算占
            chong += 1
            try:
                zhan.add(int(self.shijianzhou.zimu_hang(i)))
            except Exception:            # noqa
                zhan.add(0)
        yin = set()
        try:
            yin = set(self.shijianzhou.yin_hang_liebiao())
        except Exception:            # noqa
            yin = set()
        for hang in range(zui_da):
            if hang in yin:
                continue            # 关掉的轨道不往里落
            if hang not in zhan:
                return hang, False
        # 八条都占着：回卷（第 9 个 -> 第 1 轨，第 10 个 -> 第 2 轨…）
        return chong % zui_da, True

    def resizeEvent(self, event):
        """窗口尺寸变了，字幕条那行省略号得按新宽度重算"""
        super().resizeEvent(event)
        if getattr(self, "zimu_mianban", None) is None:
            return
        self._zimu_tiao_wen = None
        self._shuaxin_zimu_tiao()

    def _biping_zhujiemian_kuangjie(self):
        """把主界面那批"应用程序级"快捷键临时降成"窗口级"

        主界面菜单 action 是在 utils.qt.new_action 里统一建的，那里把上下文写死成
        ApplicationShortcut —— 焦点落在视频工作台（主窗口的子窗口）上也照样触发。
        结果 Q/W/E/R 这种单键跟主界面撞车，Qt 打歧义警告。降成窗口级之后，
        只有主窗口自己是活动窗口时才响应，视频工作台里就归本窗口独占了。

        还有一类不是 QAction 而是 QShortcut：主界面按钮的快捷键
        （label_widget._set_button_application_shortcut，比如"取消"按钮 = Alt+S）
        也是 ApplicationShortcut，一样全局抢键，上面那遍 QAction 收不到它。
        不一起降下来，本窗口的 Alt+S 就跟它撞成歧义，Qt 两个都不响应 ——
        也就是按了没反应。所以这里连 QShortcut 一起收。

        扫描范围：从直接父级（标注面板）一路往上扫到主窗口，两级都收 ——
        menu 那批 action 挂在主窗口上、按钮那批 QShortcut 挂在标注面板上，
        只扫一级会漏掉另一级。同一个对象被扫到两遍也没事，按 id 去重。

        往上走用 parentWidget() 而不是 parent()：标注面板（LabelingWrapper）
        自己存了个叫 parent 的属性，把 QObject.parent() 顶掉了，调它直接报错。
        """
        gen = []
        shang = QtWidgets.QWidget.parentWidget(self)
        while shang is not None:
            gen.append(shang)
            shang = QtWidgets.QWidget.parentWidget(shang)
        yikan = set()
        for yi in gen:
            for dongzuo in yi.findChildren(QtWidgets.QAction):
                if dongzuo.shortcutContext() != Qt.ApplicationShortcut:
                    continue
                if id(dongzuo) in yikan:
                    continue
                yikan.add(id(dongzuo))
                self._beiping_kuangjie.append(dongzuo)
                dongzuo.setShortcutContext(Qt.WindowShortcut)
            for jian in yi.findChildren(QtWidgets.QShortcut):
                if jian.context() != Qt.ApplicationShortcut:
                    continue
                # 本窗口自己那批别动（它们挂在 self 底下，也在扫描范围里）
                fu = jian.parent()
                if fu is self or (
                    isinstance(fu, QtWidgets.QWidget)
                    and self.isAncestorOf(fu)
                ):
                    continue
                if id(jian) in yikan:
                    continue
                yikan.add(id(jian))
                self._beiping_kuangjie.append(jian)
                jian.setContext(Qt.WindowShortcut)

    def _huanyuan_zhujiemian_kuangjie(self):
        """关窗口时把主界面快捷键的上下文还回去"""
        for dongzuo in self._beiping_kuangjie:
            if isinstance(dongzuo, QtWidgets.QShortcut):
                dongzuo.setContext(Qt.ApplicationShortcut)
            else:
                dongzuo.setShortcutContext(Qt.ApplicationShortcut)
        self._beiping_kuangjie = []

    def eventFilter(self, duixiang, shijian):
        """视频工作台的全局按键：Tab / ` / ~ / Alt+Ins / Ctrl+Z / Ctrl+Y
        / Alt+←→ / Shift+←→ / Alt+Q/W/E/R/A/D/T / J

        这几个键在视频工作台里哪儿按都好使（焦点在字幕编辑框里照样），而且
        Tab、波浪号不许落进输入框变成缩进 / 字符。J 是"按住拉范围建块"，
        松开那一半也得接住（KeyRelease），所以这里两种事件都过一遍。

        不走 QShortcut 的原因：焦点在 QPlainTextEdit（字幕编辑框）里时，它会
        把 Tab、波浪号当成自己要输入的字符，还会抢先声明"这键归我"，快捷键
        就轮不上了；Ctrl+Z 更霸道，框里有没有字可撤都归它。在应用级把按键拦
        下来最稳：是这几个键就直接办功能，事件吃掉、不再往下送。
        """
        if (
            shijian.type() not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease)
            or not self.isVisible()
        ):
            return super().eventFilter(duixiang, shijian)
        # 只拦本窗口里的按键：别去抢主界面或别处的 Tab / 波浪号。
        # 查找 / 替换 / 选择那几个小窗口是独立的顶层窗口（它们自己要用 Tab
        # 切焦点、要能正常打字），所以按"顶层窗口是不是自己"来判，
        # 不能按血缘关系 —— 它们挂在工作台底下，血缘上一路都是自己人。
        if isinstance(duixiang, QtWidgets.QWidget):
            if duixiang is not self and duixiang.window() is not self:
                return super().eventFilter(duixiang, shijian)
        # 松开 J = 把刚才拉的范围建成一条字幕块（按下时记的起点 -> 现在这头）。
        # 只认"松开"这一下，长按时的自动重复不管；范围没拉开就啥也不做。
        if shijian.type() == QtCore.QEvent.KeyRelease:
            if shijian.key() == Qt.Key_J and self._j_qu is not None:
                if not shijian.isAutoRepeat():
                    self._j_qu_song()
                return True
            return super().eventFilter(duixiang, shijian)
        # Alt + ↑/↓：选中的字幕块整批往上 / 往下挪一条轨道。焦点在哪儿都算数
        # （字幕列表 / 编辑框 / 时间轴），跟时间轴自己那份一起用 —— 应用级的
        # 过滤器先收到，那边就轮不上了。没选中块就放行，别吃掉别的 Alt 组合。
        if (
            shijian.modifiers() == Qt.AltModifier
            and shijian.key() in (Qt.Key_Up, Qt.Key_Down)
        ):
            if self.shijianzhou.xuan_zhong_liebiao():
                self.shijianzhou._yi_zimu_hang(
                    -1 if shijian.key() == Qt.Key_Up else 1
                )
                return True
        # Alt+←/→：全局上一帧 / 下一帧。以前能按出来是时间轴那段按键处理漏了
        # 判断修饰键（Key_Left/Right 那两行没排除 Alt），纯属巧合、而且只在焦点
        # 落在时间轴上时有效。这里正式注册成全局的：焦点在时间轴 / 字幕列表 /
        # 编辑框里都一样，跟 Ctrl+←/→ 一个道理。
        if (
            shijian.modifiers() == Qt.AltModifier
            and shijian.key() in (Qt.Key_Left, Qt.Key_Right)
        ):
            self._fangxiangjian_tiaobu(
                -1 if shijian.key() == Qt.Key_Left else 1
            )
            return True
        # Alt+Q/W/E/R/A/D/T：打轴那几个键的全局版。不带 Alt 的字母在字幕编辑框
        # 里就是正文，写台词的时候按不了；带 Alt 的不影响打字，焦点在时间轴 /
        # 列表 / 编辑框里都一样，走的是同一套 _dazhou_an。
        if (
            shijian.modifiers() == Qt.AltModifier
            and shijian.key() in (
                Qt.Key_Q, Qt.Key_W, Qt.Key_E, Qt.Key_R, Qt.Key_A, Qt.Key_D,
                Qt.Key_T,
            )
        ):
            self._dazhou_an(chr(shijian.key()))
            return True
        # Alt+Ins：全局换到下一条字幕。原来的 Ins 不动 —— 焦点在时间轴上由它
        # 自己那份 keyPressEvent 接，编辑框里还是它自己的"插入 / 覆盖模式"。
        # 这颗加出来专门给"写完淡入淡出、焦点还在编辑框里"的时候用。
        if (
            shijian.key() == Qt.Key_Insert
            and shijian.modifiers() == Qt.AltModifier
        ):
            self._shoudao_xiayitiao()
            return True
        # Shift+←/→：一次走 5 帧。焦点在字幕编辑框里也照走 —— 那儿 Shift+方向键
        # 本来是"选文字"，调轴时人往往正停在框里，只能抢掉。
        if (
            shijian.modifiers() == Qt.ShiftModifier
            and shijian.key() in (Qt.Key_Left, Qt.Key_Right)
        ):
            self._tiaobu_kuai(-1 if shijian.key() == Qt.Key_Left else 1)
            return True
        if shijian.modifiers() & (
            Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier
        ):
            # Ctrl+Z / Ctrl+Y 除外：焦点在字幕编辑框（QPlainTextEdit）里时，
            # 那个控件会把 Ctrl+Z 当自家的"撤销打字"无条件吃掉（框里有没有字
            # 可撤都吃），窗口级那份快捷键根本收不到 —— 这就是"焦点在字幕
            # 编辑区里撤不了字幕"的根子。跟 Tab 一个道理，在应用级拦下来自己办。
            if shijian.modifiers() == Qt.ControlModifier:
                if shijian.key() == Qt.Key_Z:
                    self._chexiao()
                    return True
                if shijian.key() == Qt.Key_Y:
                    self._chongzuo()
                    return True
            return super().eventFilter(duixiang, shijian)
        jian = shijian.key()
        # 按住 J + 拖鼠标（或按方向键）= 从播放头拉出一个范围，松开 J 就建成一条
        # 字幕块（照 ArcTime 那套）。焦点在能打字的地方时不抢：字幕编辑框里
        # j 就是个字母，得让人正常打；也不能带修饰键（Shift+J 是打字）。
        if (
            jian == Qt.Key_J
            and not shijian.modifiers()
            and not self._zai_dazi_kuang(duixiang)
        ):
            if not shijian.isAutoRepeat():
                self._j_qu_kai()
            return True
        if jian == Qt.Key_Tab:
            self._tab_an_xia()
            return True
        if jian in (Qt.Key_QuoteLeft, Qt.Key_AsciiTilde):
            # 单独按 `（波浪号键，不按 Shift）= 播放当前字幕块当前行；
            # Shift+~ 是打字（真实的波浪号字符）：放行，字幕编辑区 /
            # 查找替换选择这些能打字的地方照常输入（照 AEG：按键带 Shift
            # 就是字符，不是快捷键）。
            if not (shijian.modifiers() & Qt.ShiftModifier):
                self._bofang_dangqian_kuai()
                return True
            return super().eventFilter(duixiang, shijian)
        # 焦点在「字幕列表」里时，Q/W/E/R/A/D 跟时间轴上一样好使：对象就是
        # 列表里选中的那一条。QListWidget 会把这些字母当成它自己的"键盘
        # 搜索"抢先吃掉，窗口级那份打轴快捷键根本收不到，所以在应用级拦。
        if jian in (
            Qt.Key_Q, Qt.Key_W, Qt.Key_E, Qt.Key_R, Qt.Key_A, Qt.Key_D,
            Qt.Key_T,
        ) and self._zai_zimu_liebiao(duixiang):
            self._dazhou_liebiao_an(chr(jian))
            return True
        return super().eventFilter(duixiang, shijian)

    # --------------------------------------------------------------
    # ⑨ 文字颜色提取（独立功能：拿时间轴上的字幕块 + 检测区域取文字色）
    #   取图跟切片的「中间值」一个走法；取色范围跟硬字幕的检测区域走。
    #   跟硬字幕提取没有关系：不勾 OCR 也能单独跑。
    # --------------------------------------------------------------
    def _kaishi_yanse_tiqu(self, zhi_xuan=False, xu_lie=None, tan_kua=None):
        """面板 ⑨ / 右键菜单：起后台线程，一条字幕取一帧的颜色

        zhi_xuan=True 时只跑选中的那几条（单步试一小段用）。
        xu_lie 给定时就用它当下标表（右键菜单点「提取字幕颜色」直接传进来
        的），不给就从时间轴选中里拿。zhi_xuan=False = 全量（空白处右键那
        个「批量提取字幕颜色」）。
        tan_kua=True 强制弹进度框。不给（None）时按老规矩：面板上「提取全
        部」弹、「提取选中」不弹。右键进来的一律给 True —— 那会儿人没盯着
        面板，得有框告诉他正在跑。
        """
        if self._yanse_xiancheng is not None and self._yanse_xiancheng.isRunning():
            return
        if not self.lujing:
            self.shezhi_mianban.zhuangtai_shezhi("先打开一个视频")
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "时间轴上没有字幕块。\n"
                "先跑一遍硬字幕提取，或者拖一份 ASS / SRT 进来。",
            )
            return
        # 只跑选中：拿选中的下标（右键菜单直接给的那份，否则取时间轴选中的）
        xu_biao = None
        if zhi_xuan:
            lai = xu_lie if xu_lie is not None else self.shijianzhou.xuan_zhong_liebiao()
            xu_biao = [xu for xu in lai if 0 <= xu < len(zimu)]
            if not xu_biao:
                QtWidgets.QMessageBox.warning(
                    self, "提示",
                    "先在时间轴上选中要试的那几条字幕块（可多选），再点「提取选中」。",
                )
                return
        yaml_lu = str(getattr(self.shezhi_mianban, "yanse_moxing_lu", "") or "")
        if not yaml_lu or not osp.isfile(yaml_lu):
            QtWidgets.QMessageBox.warning(
                self, "提示",
                "先在「⑨ 文字颜色提取」里选模型 YAML（Manga-OCR 那个）。",
            )
            return
        # 取图时刻 = 切片「中间值」那一帧（连中间值的时间微调一起照抄）
        p = self._qiepian_du_peizhi()
        if xu_biao is None:
            mu = [
                _qiepian_wei_tiao(
                    (int(a) + int(b)) // 2,
                    p.get("zhong_moshi"), p.get("zhong_zhi"), self.fps,
                )
                for a, b, *_ in zimu
            ]
        else:
            mu = [
                _qiepian_wei_tiao(
                    (int(zimu[xu][0]) + int(zimu[xu][1])) // 2,
                    p.get("zhong_moshi"), p.get("zhong_zhi"), self.fps,
                )
                for xu in xu_biao
            ]
        self._yanse_xu_biao = xu_biao      # None = 全量，索引就是原索引
        # 描边颜色 / 宽度按面板 ⑨ 上的设置走（这会儿拍个快照，跑起来再改不算这次的）
        se_bian = getattr(self.shezhi_mianban, "yanse_bian_se", None)
        self._yanse_bian_se = (
            QtGui.QColor(se_bian) if se_bian is not None
            else QtGui.QColor(255, 255, 255)
        )
        # 这次取的是哪种颜色：文字内部 / 外圈描边（面板 ⑨ 上那个开关，拍快照）
        try:
            self._yanse_mubiao = str(
                self.shezhi_mianban.yanse_mubiao() or "wen"
            )
        except Exception:      # noqa
            self._yanse_mubiao = "wen"
        try:
            self._yanse_bian_kuan = int(
                self.shezhi_mianban.yanse_bian_kuan.value()
            )
        except Exception:      # noqa
            self._yanse_bian_kuan = 5
        # 模型已经加载过、YAML 也没换 -> 直接把那份交下去复用，不再重新加载
        yanse_moxing = None
        if self._yanse_moxing is not None and self._yanse_moxing_lu == yaml_lu:
            yanse_moxing = self._yanse_moxing
        xc = _YanseXiancheng(
            self.lujing, mu, self.shezhi_mianban.quyu, self.fps, yaml_lu,
            yanse_moxing, self
        )
        xc.zhuangtai.connect(self.shezhi_mianban.zhuangtai_shezhi)
        xc.jindu.connect(self._shoudao_yanse_jindu)
        xc.jieguo.connect(self._shoudao_yanse)
        xc.wancheng.connect(self._yanse_wan)
        xc.moxing_hao.connect(self._shoudao_yanse_moxing)
        self._yanse_xiancheng = xc
        self._yanse_gai_le = False
        self._yanse_ting_le_guo = False
        # 进度框：面板上「提取全部」弹、「提取选中」不弹（人正盯着面板看）；
        # 右键进来的一律强制弹（那会儿人没看面板，得有框给反馈）。
        if tan_kua is None:
            tan_kua = not zhi_xuan
        self._yanse_tiao = None
        self._yanse_tiao_kai = time.time()   # 框是什么时候弹的（跑太快时让它多露一会儿）
        if tan_kua:
            tiao = QtWidgets.QProgressDialog(
                self._yanse_jindu_wen(0, len(mu)), "取消", 0, max(1, len(mu)), self
            )
            tiao.setWindowTitle("文字颜色提取")
            tiao.setWindowModality(Qt.WindowModal)
            tiao.setMinimumDuration(0)
            # 别让它跑到最后一格自己就关了：让它停在「全取完」那格上，由 _yanse_wan 关，
            # 那时那行字才是完整的一句话
            tiao.setAutoClose(False)
            tiao.setAutoReset(False)
            tiao.setValue(0)
            tiao.canceled.connect(self._yanse_quxiao)
            self._yanse_tiao = tiao
            tiao.show()
        self.shezhi_mianban.zhuangtai_shezhi("文字颜色提取：准备中…")
        xc.start()

    def _yanse_jindu_wen(self, wan, zong):
        """进度框上那行字：一共几条 + 正取第几条（一行说完，不重复报数）"""
        zong = max(1, int(zong or 0))
        try:
            wan = max(0, min(int(wan or 0), zong))
        except (TypeError, ValueError):
            wan = 0
        if wan <= 0:
            return f"共 {zong} 条字幕　准备开始"
        return f"共 {zong} 条字幕　正在取第 {wan} / {zong} 条的颜色"

    def _yanse_quxiao(self):
        """进度框上按了取消 / 右上角关掉：让后台把手头这条取完就收手"""
        if self._yanse_ting_le_guo:
            return
        self._yanse_ting_le_guo = True
        if self._yanse_xiancheng is not None:
            self._yanse_xiancheng.ting()
        tiao = self._yanse_tiao
        self._yanse_tiao = None
        if tiao is not None:
            tiao.close()

    def _shoudao_yanse_moxing(self, lu, moxing):
        """文字颜色模型加载好了 -> 存起来，下次点按钮直接用"""
        self._yanse_moxing = moxing
        self._yanse_moxing_lu = str(lu or "")

    def _shoudao_yanse_jindu(self, wan, zong):
        hang = self._yanse_jindu_wen(wan, zong)
        tiao = self._yanse_tiao
        if tiao is not None:
            tiao.setMaximum(max(1, int(zong or 1)))
            # setValue 会转一圈事件循环：这一圈里要是刚好收到「跑完了」，那个槽
            # 会把 self._yanse_tiao 清成 None。所以转完必须重看一眼。
            tiao.setValue(int(wan))
            if self._yanse_tiao is not None:
                tiao.setLabelText(hang)
        self.shezhi_mianban.zhuangtai_shezhi(f"文字颜色提取中… {wan}/{zong}")

    def _shoudao_yanse(self, xu, se):
        """某一条的颜色回来了 -> 写到这一条的开头 {\\c&H......&}

        一条一条只改本地的文字，等整套跑完再统一刷列表 / 写文件 —— 几百条
        要是每来一条就整表重刷 + 重写一次字幕文件，那就卡死了。
        """
        if not se:
            return
        # 只跑选中时，xu 是「本次跑的第几条」，得换回它在整表里的原下标
        biao = self._yanse_xu_biao
        if biao is not None:
            if not (0 <= xu < len(biao)):
                return
            xu = biao[xu]
        zimu = self.zimu_mianban.zimu_liebiao()
        if not (0 <= xu < len(zimu)):
            return
        jiu = str(zimu[xu][2] or "")
        # 模型一次给两个色：(文字内部色, 外圈描边色)。按面板 ⑨ 那个「提取
        # 文字颜色 / 描边颜色」的开关挑一个用，另一个用面板上那个按钮的色
        wen_se, qu_bian_se = None, None
        try:
            if isinstance(se[0], (tuple, list)):
                wen_se, qu_bian_se = se[0], se[1]
            else:
                wen_se = se
        except (TypeError, IndexError):
            wen_se = se
        mubiao = getattr(self, "_yanse_mubiao", "wen")
        se_ban = getattr(self, "_yanse_bian_se", None) or QtGui.QColor(
            255, 255, 255
        )
        if mubiao == "bian" and qu_bian_se:
            # 取的是描边色：\c 用面板上那个色，\3c 用取到的描边色
            se_tian = QtGui.QColor(se_ban)
            bian_tian = QtGui.QColor(*[int(v) for v in qu_bian_se])
        else:
            # 取文字色（默认）：\c 用取到的，描边用面板上那个色
            if not wen_se:
                return
            se_tian = QtGui.QColor(*[int(v) for v in wen_se])
            bian_tian = QtGui.QColor(se_ban)
        xin = _zhemo_jia_yanse(
            jiu, se_tian, True,
            bian_tian,
            getattr(self, "_yanse_bian_kuan", 5),
            True,     # fu_gai：重复提取时盖掉上次写的颜色 / 描边
        )
        if xin == jiu:
            return
        self.zimu_mianban.gai_zimu_wenben(xu, xin)
        self.shijianzhou.gai_zimu_wenben(xu, xin)
        self._yanse_gai_le = True

    def _yanse_wan(self, cheng_gong, shuo):
        """跑完了（跑完 / 中途停 / 出错都走这儿）：统一刷一遍 + 写文件"""
        # 先清账再 close：close 也可能转事件循环，账清早了后面就不会踩空
        tiao = self._yanse_tiao
        self._yanse_tiao = None
        if tiao is not None:
            # 就一两条的时候跑得飞快，框会一闪而过看不清 —— 至少让它露 700ms
            # 再收，好让人看见「确实是提取过了」。账已经清了，这时候按取消不会
            # 再动线程。
            jing = time.time() - float(getattr(self, "_yanse_tiao_kai", 0) or 0)
            if 0 < jing < 0.7:
                QtCore.QTimer.singleShot(
                    int((0.7 - jing) * 1000),
                    lambda t=tiao: self._yanse_guan_tiao(t),
                )
            else:
                tiao.close()
        xc = self._yanse_xiancheng
        self._yanse_xiancheng = None
        if xc is not None:
            xc.wait(3000)
        if self._yanse_gai_le:
            self._yanse_gai_le = False
            try:
                self._shezhi_bianji_zimu(
                    self.zimu_mianban.zimu_liebiao(),
                    self.bianji_mianban.dangqian_xu(),
                )
            except Exception as cuowu:      # noqa
                logger.error(f"视频工作台：取色后刷字幕编辑区失败 {cuowu}")
            self._zimu_hang_ji = None
            self._zimu_tiao_wen = None
            self._shuaxin_zimu_tiao()
            self._chong_xie_zimu_wenjian("文字颜色", "wenben")
            shuo = (shuo or "") + "（字幕已改，Ctrl+S 保存字幕）"
        self.shezhi_mianban.zhuangtai_shezhi(shuo or "文字颜色提取完成")

    def _yanse_guan_tiao(self, tiao):
        """迟到的收摊：单条跑太快时让进度框多露一会儿再关

        等的那几百毫秒里窗口可能已经被关掉了（框跟着一起没），这种就直接算。
        """
        try:
            tiao.close()
        except RuntimeError:
            pass

    # --------------------------------------------------------------
    # 时间轴切片（右键菜单：以时间轴切片 / 切片设置）
    # --------------------------------------------------------------
    def _qiepian_du_peizhi(self):
        """从 gongzuotai.ini 读切片设置；缺的项按出厂默认补"""
        p = _qiepian_moren()
        try:
            for jian in list(p):
                zhi = self._weizhi_peizhi.value(QIEPIAN_PEI + jian, None)
                if zhi is None:
                    continue
                if jian == "yulan":
                    p[jian] = str(zhi).strip().lower() in ("1", "true", "yes", "on")
                elif jian in ("zhong_zhi", "qian_zhi", "hou_zhi"):
                    p[jian] = int(zhi)
                else:
                    p[jian] = str(zhi)
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：读切片设置失败 {cuowu}")
        return p

    def _cun_qiepian_peizhi(self, p):
        """把切片设置写进 gongzuotai.ini"""
        try:
            for jian, zhi in dict(p).items():
                self._weizhi_peizhi.setValue(QIEPIAN_PEI + jian, zhi)
            self._weizhi_peizhi.sync()
        except Exception as cuowu:      # noqa
            logger.error(f"视频工作台：存切片设置失败 {cuowu}")

    def _qiepian_shipin_mulu(self):
        """默认输出目录：视频所在目录"""
        return osp.dirname(self.lujing) if self.lujing else ""

    def _qiepian_shezhi_kuang(self):
        """右键「切片设置」：非阻塞地弹设置框

        开着它照样能操作时间轴；框里改一下，设置马上存下来，时间轴上的
        切片点预览立刻跟着变。「确定」= 保留现在的设置关掉，「取消」= 把
        打开前的设置放回去。
        """
        kuang = getattr(self, "_qiepian_shezhi_tiao", None)
        if kuang is not None:
            kuang.show()
            kuang.raise_()
            kuang.activateWindow()
            return
        self._qiepian_chushi_peizhi = self._qiepian_du_peizhi()
        kuang = QiepianShezhiKuang(
            self._qiepian_chushi_peizhi, self._qiepian_shipin_mulu(), self
        )
        kuang.peizhi_bian.connect(self._qiepian_shezhi_bian)
        kuang.finished.connect(self._qiepian_shezhi_guan)
        self._qiepian_shezhi_tiao = kuang
        kuang.show()

    def _qiepian_shezhi_bian(self, p):
        """设置框里改一下：马上存，并让时间轴按新设置重画切片点"""
        self._cun_qiepian_peizhi(p)
        self.shijianzhou.qiepian_yulan_shezhi(bool(p.get("yulan")), p)

    def _qiepian_shezhi_guan(self, jieguo):
        """设置框关上：不是按「确定」关的（取消 / 右上角叉）就把设置放回去"""
        kuang = getattr(self, "_qiepian_shezhi_tiao", None)
        self._qiepian_shezhi_tiao = None
        if kuang is None:
            return
        if jieguo != QtWidgets.QDialog.Accepted:
            p = dict(getattr(self, "_qiepian_chushi_peizhi", {}) or {})
            if p:
                self._cun_qiepian_peizhi(p)
                self.shijianzhou.qiepian_yulan_shezhi(bool(p.get("yulan")), p)
        else:
            self.shezhi_mianban.zhuangtai_shezhi("切片设置已保存")
        kuang.deleteLater()

    def _qiepian_yi_shijianzhou(self):
        """右键「以时间轴切片」：按现在的块 + 框选区域截图"""
        if not self.lujing or not osp.isfile(self.lujing):
            QtWidgets.QMessageBox.warning(self, "提示", "先打开一个视频")
            return
        if self._qiepian_xiancheng is not None:
            QtWidgets.QMessageBox.information(
                self, "提示", "上一轮切片还在跑，等它跑完再切"
            )
            return
        zimu = self.zimu_mianban.zimu_liebiao()
        if not zimu:
            QtWidgets.QMessageBox.information(self, "提示", "时间轴上还没有字幕块")
            return

        # 裁切范围直接跟硬字幕的「检测区域」走：有框选就裁那一块，整图就整幅，
        # 不用在这儿再勾一遍。
        p = self._qiepian_du_peizhi()
        quyu = getattr(self.shezhi_mianban, "quyu", None)
        shuchu = p.get("shuchu") or self._qiepian_shipin_mulu()
        if not shuchu:
            QtWidgets.QMessageBox.warning(self, "提示", "定不了输出目录")
            return

        tiao = [(int(a), int(b)) for a, b, *_ in zimu]
        zhong = str(p.get("moshi")) != QIEPIAN_MOSHI_QIANHOU
        mei = 1 if zhong else 2
        zong = len(tiao) * mei
        self._qiepian_kuai_shu = len(tiao)
        self._qiepian_mei_kuai = mei
        self._qiepian_ting_le_guo = False

        self._qiepian_xiancheng = _QiepianXiancheng(
            self.lujing, tiao, p, quyu, shuchu, self
        )
        self._qiepian_xiancheng.jindu.connect(self._qiepian_jindu)
        self._qiepian_xiancheng.wancheng.connect(self._qiepian_wan)
        self._qiepian_xiancheng.quxiao.connect(self._qiepian_ting_le)

        self._qiepian_tiao = QtWidgets.QProgressDialog(
            self._qiepian_jindu_wen(0, zong), "取消", 0, zong, self
        )
        self._qiepian_tiao.setWindowTitle("以时间轴切片")
        self._qiepian_tiao.setWindowModality(Qt.WindowModal)
        self._qiepian_tiao.setMinimumDuration(0)
        # 别切到最后一张自己就没了：让它停在「全部出完」那一格上，
        # 由 _qiepian_wan 来关，这时候那行字是完整的一句话
        self._qiepian_tiao.setAutoClose(False)
        self._qiepian_tiao.setAutoReset(False)
        self._qiepian_tiao.setValue(0)
        self._qiepian_tiao.canceled.connect(self._qiepian_quxiao)

        self.shezhi_mianban.zhuangtai_shezhi(
            "正在切片…" + ("（只存框选区域）" if quyu else "（整幅画面）")
        )
        self._qiepian_xiancheng.start()

    def _qiepian_quxiao(self):
        """进度框上按了取消 / 右上角关掉：让后台线程手上这张一存完就收手

        取消是用户自己按的，不用再回报什么，静悄悄停掉就行。
        """
        if self._qiepian_ting_le_guo:
            return
        self._qiepian_ting_le_guo = True
        if self._qiepian_xiancheng is not None:
            self._qiepian_xiancheng.ting()
        tiao = self._qiepian_tiao
        self._qiepian_tiao = None
        if tiao is not None:
            tiao.close()

    def _qiepian_ting_le(self, shuo):
        """线程收手了：只收摊，不弹框、不留话"""
        tiao = self._qiepian_tiao
        self._qiepian_tiao = None
        self._qiepian_xiancheng = None
        if tiao is not None:
            tiao.close()
        self.shezhi_mianban.zhuangtai_shezhi("")

    def _qiepian_dang_kuai(self, wan):
        """已经出了 wan 张图 → 现在是第几个块

        前后轴模式一个块出两张（头、尾各一张），但进度按「块」算，一块算一张，
        所以张数得折回块数。
        """
        kuai = max(1, int(self._qiepian_kuai_shu or 0))
        mei = max(1, int(self._qiepian_mei_kuai or 1))
        if wan <= 0:
            return 0
        return min(kuai, (int(wan) + mei - 1) // mei)

    def _qiepian_jindu_wen(self, wan, zong):
        """进度框上那行字：一共多少块 + 正出第几块（一行说完，不重复报数）"""
        kuai = max(1, int(self._qiepian_kuai_shu or 0))
        # 说清楚这一轮按哪种取的：中间值 1 张 / 前后轴 2 张
        na = "前后" if max(1, int(self._qiepian_mei_kuai or 1)) > 1 else "中间"
        dang = self._qiepian_dang_kuai(wan)
        if dang <= 0:
            return f"共 {kuai} 个字幕块　准备开始"
        return f"共 {kuai} 个字幕块　正在生成{na}第 {dang} / {kuai} 张"

    def _qiepian_jindu(self, wan, zong):
        hang = self._qiepian_jindu_wen(wan, zong)
        kuai = max(1, int(self._qiepian_kuai_shu or 0))
        dang = self._qiepian_dang_kuai(wan)
        tiao = self._qiepian_tiao
        if tiao is not None:
            # 进度条也按块走：前后轴一块只前进一格
            tiao.setMaximum(kuai)
            # setValue 会转一圈事件循环：这一圈里要是刚好收到「跑完了」，
            # 那个槽会把 self._qiepian_tiao 清成 None。所以转完必须重看一眼，
            # 不然就是「切到最后一张才崩」。
            tiao.setValue(dang)
            if self._qiepian_tiao is not None:
                tiao.setLabelText(hang)
        # 已经收工了就别再拿进度盖掉那句「切片完成」
        if self._qiepian_xiancheng is not None:
            self.shezhi_mianban.zhuangtai_shezhi(hang)

    def _qiepian_wan(self, cheng, shuo):
        # 先清账再 close：close 也可能转事件循环，账清早了后面就不会踩空
        tiao = self._qiepian_tiao
        self._qiepian_tiao = None
        self._qiepian_xiancheng = None
        if tiao is not None:
            tiao.close()
        self.shezhi_mianban.zhuangtai_shezhi(shuo)
        if cheng:
            QtWidgets.QMessageBox.information(self, "切片完成", shuo)
        else:
            QtWidgets.QMessageBox.warning(self, "切片中断", shuo)

    def closeEvent(self, event):
        # 画面还拆在独立窗口里就先收回来（不然那块控件的 GL 上下文跟着窗口一起
        # 没了，下面松渲染上下文 / 关内核那两步会踩空）
        self._zhengzai_guan = True
        # 四层布局还开着：先关回去，让左右分栏的尺寸回到正常布局（关窗要记比例）
        if getattr(self, "_si_ceng_kai", False):
            try:
                self._guan_si_ceng()
            except Exception:  # noqa
                pass
        # 关窗口时要是还按着 J（拉着范围）：做个了断，别把半截范围留到下次
        if self._j_qu is not None:
            self._j_qu = None
            self._j_qu_dingshi.stop()
            self.shijianzhou.shezhi_jian_qu(None, None)
        # 切片还在跑就让它收手，等它把手上这张存完再走（别硬杀线程）
        if self._qiepian_xiancheng is not None:
            self._qiepian_xiancheng.ting()
            self._qiepian_xiancheng.wait(5000)
            self._qiepian_xiancheng = None
        # 时间轴的缩略图抽帧线程同理：先叫停再关窗（它背后带着一路解码器）
        self.shijianzhou.suolvetu_ting()
        # ⑨ 文字颜色提取还在跑也一样：让它收手再关
        if self._yanse_xiancheng is not None:
            self._yanse_xiancheng.ting()
            self._yanse_xiancheng.wait(5000)
            self._yanse_xiancheng = None
        # 存着的那份文字颜色模型（几百兆）跟着窗口一起放掉
        self._yanse_moxing = None
        self._yanse_moxing_lu = ""
        if self._qiepian_tiao is not None:
            self._qiepian_tiao.close()
            self._qiepian_tiao = None
        if self._yanse_tiao is not None:
            self._yanse_tiao.close()
            self._yanse_tiao = None
        if self._duli_chuang is not None:
            self._duli_chuang.close()
        # 查找 / 替换 / 选择那几个小窗口跟着一起收掉（样式编辑器连同它上面
        # 打开的那两个自动化配置窗口一并收掉）
        for na in ("_ss_zhao", "_ss_huan", "_ss_xuan", "_yangshi_chuang"):
            chuang = getattr(self, na, None)
            if chuang is not None:
                chuang.close()
                setattr(self, na, None)
        if self._yingyong_lan_jian is not None:
            self._yingyong_lan_jian.removeEventFilter(self)
            self._yingyong_lan_jian = None
        gouzi = getattr(self, "_bolanghao_gouzi", None)
        if gouzi is not None:
            gouzi.xiezai()
        self._bolanghao_gouzi = None
        self._zidong_jishi.stop()
        self._cun_jiemian_buju()          # 记下窗口位置 / 标签页 / 分栏 / 缩放
        try:                              # 当场落盘：音量这类改动不能等进程退出
            self._weizhi_peizhi.sync()
        except Exception:      # noqa
            pass
        self._huanyuan_zhujiemian_kuangjie()
        self._guanbi_video()
        # 先松开 mpv 的渲染上下文，再把内核整个关掉（顺序反了会崩）
        self.huamian.shifang()
        self.mpv.guan()
        super().closeEvent(event)

    def keyPressEvent(self, event):
        jian = event.key()
        if jian in (Qt.Key_Return, Qt.Key_Enter):
            # 回车 = 在播放头位置建一条空白字幕块，选没选中块都一样。
            # 以前是"只有没选中字幕块时才建"，选中着按回车屁事没有，很别扭；
            # 现在不管选没选中都建（建完选不选中看时间轴右键那个开关）。
            if self._xinjian_zimu_kongbai():
                return
        if jian == Qt.Key_Space:
            self._qiehuan_bofang()
            return
        if jian == Qt.Key_Left:
            self._fangxiangjian_tiaobu(-1)
            return
        if jian == Qt.Key_Right:
            self._fangxiangjian_tiaobu(1)
            return
        if jian == Qt.Key_Escape:
            self.close()
            return
        super().keyPressEvent(event)


def _zimu_men(zi):
    """字幕路径统一成列表：一个是字符串 / 一串都给，去掉空的和不存在的，保序"""
    if not zi:
        return []
    men = [zi] if isinstance(zi, str) else list(zi)
    chu = []
    for lu in men:
        if lu and osp.isfile(lu) and lu not in chu:
            chu.append(lu)
    return chu


def dakai_video_gongzuotai(parent=None, video_lujing=None, zimu_lujing=None):
    """入口：没给路径就弹框选；打开视频工作台窗口并返回它

    zimu_lujing 给了就顺手把字幕载进来（主界面同时拖视频 + 字幕时走这条）。
    可以是一份，也可以是一串：第一份照常载入，其余按顺序往下追加，
    第几份就落第几轨（一份一行）。
    """
    if not video_lujing or not osp.isfile(video_lujing):
        video_lujing, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent, "打开视频文件", "", SHIPIN_FILTER
        )
        if not video_lujing or not osp.isfile(video_lujing):
            return None

    chuang = VideoWorkDialog(parent)
    chuang.setAttribute(Qt.WA_DeleteOnClose, True)
    chuang.show()
    chuang.raise_()
    chuang.activateWindow()
    if not chuang.dakai(video_lujing):
        chuang.close()
        return None
    men = _zimu_men(zimu_lujing)
    if men:
        chuang._jiazai_zimu_lu(men[0])
        for k, lu in enumerate(men[1:], start=1):
            chuang._zhuijia_zimu_lu(lu, gui=k)
    # 记进"最近打开的视频"，下次直接从菜单点开，不用再翻目录
    if parent is not None and hasattr(parent, "add_recent_video"):
        parent.add_recent_video(video_lujing)
    return chuang


def dakai_zimu_gongzuotai(parent=None, zimu_lujing=None):
    """入口：只开字幕、不开片子（主界面「打开字幕」/ 只拖字幕进来时走这条）

    给了路径就直接开，没给就弹框选（能多选，选几份就开几份，一份一轨）。
    """
    men = _zimu_men(zimu_lujing)
    if not men:
        men, _guolv = QtWidgets.QFileDialog.getOpenFileNames(
            parent,
            "打开字幕",
            "",
            "字幕文件 (*.srt *.ass *.ssa);;SRT 字幕 (*.srt);;"
            "ASS 字幕 (*.ass);;所有文件 (*)",
        )
        men = _zimu_men(men)
        if not men:
            return None

    chuang = VideoWorkDialog(parent)
    chuang.setAttribute(Qt.WA_DeleteOnClose, True)
    chuang.show()
    chuang.raise_()
    chuang.activateWindow()
    if not chuang.dakai_zimu_kong(men):
        chuang.close()
        return None
    return chuang
