# -*- coding: utf-8 -*-
"""视频工作台的查找 / 替换 / 选择（照 Aegisub 那三个窗口）

Ctrl+R 选择、Ctrl+F 查找、Ctrl+H 替换。三个都是非模态窗口：开着照样能操作
视频工作台（播放、拖时间轴、改字幕都不耽误）。

匹配规则照 Aegisub 的 search_replace_engine.cpp：
    精确匹配     = 整栏内容跟查找目标完全一样
    包含         = 在栏里找子串
    正则表达式   = 按正则找（"区分大小写"不勾就忽略大小写）
    忽略特效标签 = 先在正文里找（跳过 {...} 那种标签），找到再映回原文，
                   替换时不会伤到标签

查找和替换是同一个窗口类（照 AEG 的 dialog_search_replace.cpp）：替换模式
多一行「替换为」和多两个按钮；打开一个就把另一个关掉。

窗口里的数据都是问宿主（视频工作台）要的，就这几个方法：
    ss_hang_men()                   整份字幕，一条一个字典
    ss_xuan_hang()                  列表里现在选中了哪几行
    ss_dangqian()                   现在编辑的是第几条（没选中给 -1）
    ss_she_xuan(hang)               把选中的设成这几行（列表 / 时间轴跟着高亮）
    ss_dingwei(xu, qi, zhi)         定位到第几条，文本栏还能圈出匹配的那一段
    ss_gai(jian, xiugai)            批量改某一栏：jian 见 LAN_JIAN，xiugai 是
                                    [(行号, 新内容), ...]
    ss_zhuangtai(wen)               底部状态栏说一句
    ss_tishi(biaoti, wen)           弹个提示框（只有"一条都没匹配上"这种才弹）

下面文件里那几个 _ys_* 样式函数是从 video_infer_panel 借来的（它们就是那个
模块里的模块级函数）：这样这几个窗口的配色跟工作台其它地方是同一套，以后改
主题色只改一处。
"""

import re
import time

from PyQt5 import QtGui, QtWidgets
from PyQt5.QtCore import Qt

from anylabeling.views.labeling.widgets.video_infer_panel import (
    _ys,
    _ys_ci_anniu,
    _ys_shuru,
    _ys_xuanxiang,
    _ys_zhu_anniu,
    buju_qsettings,
)


# =====================================================================
# 存在 gongzuotai.ini 里的配置项名（跟界面记忆那些放一起）
# =====================================================================
# 存进 gongzuotai.ini 的配置项。三个窗口的勾选/选项/历史各记各的：
# 键名 = 窗口前缀 + 下面的后半截（查找 sousuo/zhao_*、替换 sousuo/huan_*、
# 选择 sousuo/xuan_*）。只有「查找目标」的下拉历史是查找和替换公用一份。
QIAN_ZHUI = {
    "zhao": "sousuo/zhao_",
    "huan": "sousuo/huan_",
    "xuan": "sousuo/xuan_",
}
PEI_CHAZHAO = "sousuo/chazhao"      # 查找目标的历史（查找 / 替换公用这一份）
PEI_TIHUAN = "tihuan"               # 替换为的历史
PEI_XUAN_WEN = "wen"                # 「选择」窗口里那个文本框
PEI_QUFEN = "qufen"                 # 区分大小写
PEI_ZHENGZE = "zhengze"             # 使用正则表达式
PEI_HULVE_ZHUSHI = "hulve_zhushi"   # 忽略注释
PEI_HULVE_TEXIAO = "hulve_texiao"   # 忽略特效标签
PEI_LAN = "lan"                     # 在哪一栏里找：0 文本 1 样式 2 说话人
PEI_FANWEI = "fanwei"               # 0 所有行 / 1 所选行 / 2 所选行及其后续
PEI_XUAN_PIPEI = "pipei"            # 0 匹配项 / 1 不匹配
PEI_XUAN_MOSHI = "moshi"            # 0 精确匹配 / 1 包含 / 2 正则表达式
PEI_XUAN_DONGZUO = "dongzuo"        # 0 设为所选 / 1 加入 / 2 移出 / 3 取交集
                                    # 4 所选行及其后续
PEI_XUAN_DUIHUA = "duihua"          # 「选择」：匹配对话行
PEI_XUAN_ZHUSHI = "zhushi"          # 「选择」：匹配注释行
LISHI_ZUIDA = 20                    # 查找 / 替换的历史最多记几条（多了挤掉最早的）

LAN_MING = ("文本", "样式", "说话人")
LAN_JIAN = ("wenben", "yang", "shuo")   # 对应宿主那边一条字幕的字段名


# =====================================================================
# 配置读写
# =====================================================================
def _du_zhi(jian, moren=None):
    """读一个配置值（读不出来就给默认）"""
    try:
        zhi = buju_qsettings().value(jian, moren)
    except Exception:  # noqa
        return moren
    return moren if zhi is None else zhi


def _du_kai(jian, moren=False):
    """读一个开关

    坑：QSettings 从 ini 读回来的布尔值是**字符串**（"true" / "false" /
    "1" / "0"），直接 bool("false") 会得 True —— 所以这儿自己认一遍。
    """
    zhi = _du_zhi(jian, moren)
    if isinstance(zhi, str):
        return zhi.strip().lower() in ("1", "true", "yes", "on")
    return bool(zhi)


def _cun_zhi(jian, zhi):
    """写一个配置值（写不进去就算了，不影响用）"""
    try:
        pei = buju_qsettings()
        pei.setValue(jian, zhi)
        pei.sync()
    except Exception:  # noqa
        pass


def _jie_jing(wen):
    r"""历史项里的换行写法折叠：\N 后跟的真换行 / 字面 \n 都算一个 \N"""
    wen = str(wen or "").replace("\r\n", "\n").replace("\r", "\n")
    return wen.replace("\\N\n", "\\N").replace("\\N\\n", "\\N")


def _du_lishi(jian):
    """读历史列表（存的时候是一条一条写的，读回来可能是张表，也可能就一条）"""
    zhi = _du_zhi(jian, [])
    if zhi is None:
        return []
    if isinstance(zhi, str):
        zhi = [zhi]
    try:
        wen = [_jie_jing(x) for x in zhi if str(x)]
    except TypeError:
        wen = [_jie_jing(zhi)]
    # 折叠后可能有重复（\N\n 和 \N 变成同一条），去重保序
    jian_seen = set()
    chu = []
    for x in wen:
        if x not in jian_seen:
            jian_seen.add(x)
            chu.append(x)
    return chu


def _jia_lishi(jian, wen):
    r"""把一个新词插到历史最前面（已有的先挪走，最多留 LISHI_ZUIDA 条）

    历史里只留干净的写法：\N 后头不管跟的是真换行还是字面 \n，一律折叠成一个
    \N。从编辑区复制来的词带换行，不折在这里下拉里就会反复冒出 \N\n。
    """
    wen = _jie_jing(wen)
    if not wen:
        return
    jiu = [x for x in _du_lishi(jian) if x != wen]
    _cun_zhi(jian, [wen] + jiu[: LISHI_ZUIDA - 1])


# =====================================================================
# 匹配（照 Aegisub 的 search_replace_engine.cpp）
# =====================================================================
def _bo_biaoqian(wenben):
    """把 {...} 花括号块剥掉，给出「剥完的正文 ↔ 原串下标」的对照表

    返回 (正文, dui_zhao)：dui_zhao[i] 是正文第 i 个字在原串里的下标。
    忽略特效标签时按正文找，找到的范围再映回原文，替换就不会伤到标签。
    """
    wen = str(wenben or "")
    zheng = []
    dui = []
    shen = 0
    for i, zi in enumerate(wen):
        if zi == "{":
            shen += 1
            continue
        if shen > 0:
            if zi == "}":
                shen -= 1
            continue
        zheng.append(zi)
        dui.append(i)
    return "".join(zheng), dui


def _zheng_dao_bo(dui, wei):
    """把原串里的下标 wei 换成剥完串里的下标（找不到就给末尾）"""
    for i, y in enumerate(dui):
        if y >= wei:
            return i
    return len(dui)


def _xie_ru(wen):
    r"""「替换为」落进字幕的样子：字幕里只有 \N 一种换行

    \N 原样写进去。外面粘来的换行归成 \N；\N 后头跟的 \n 或换行符都是同一处
    换行的旧写法，合并掉 —— 不然替换一个「\N + 空白」会叠成两个换行。
    """
    wen = str(wen or "").replace("\r\n", "\n").replace("\r", "\n")
    wen = wen.replace("\\N\\n", "\\N")
    wen = wen.replace("\\N\n", "\\N")
    wen = wen.replace("\\n", "\\N")
    return wen.replace("\n", "\\N")


def zhao_pipei(wenben, chazhao, qufen=False, zhengze=False, jingque=False,
               hulve_texiao=False, congyi=0):
    """在 wenben 里从 congyi 往后找一个匹配；返回 (开始, 结束) 或 None

    范围一律是"原串里的下标"（跳过标签时会映回去）。
    正则写错了会抛 re.error，调用那边接住弹提示。
    能匹配空串的正则当没找到 —— 不然"全部替换"会原地死循环。
    """
    wen = str(wenben or "")
    zhao = str(chazhao or "")
    if zhao == "":
        return None
    ying = None
    if hulve_texiao:
        wen, ying = _bo_biaoqian(wen)
        congyi = _zheng_dao_bo(ying, congyi)
    if congyi > len(wen):
        return None

    if zhengze:
        biao = re.compile(zhao, 0 if qufen else re.IGNORECASE)
        m = biao.search(wen, congyi)
        if m is None or m.start() == m.end():
            return None
        qi, zhi = m.start(), m.end()
    elif jingque:
        # 精确匹配：整栏内容跟查找目标一样才算（从头比，不接在上次后头找）
        if congyi > 0:
            return None
        if qufen:
            if wen != zhao:
                return None
        elif wen.lower() != zhao.lower():
            return None
        qi, zhi = 0, len(wen)
    else:
        # 普通文本查找：字幕里 \N 就是字面两个字符，直接找（照 AEG）
        if qufen:
            k = wen.find(zhao, congyi)
        else:
            k = wen.lower().find(zhao.lower(), congyi)
        if k < 0:
            return None
        qi, zhi = k, k + len(zhao)

    if ying is not None:
        if qi >= len(ying):
            return None
        zhi = min(zhi, len(ying))
        if zhi <= qi:
            return None
        return ying[qi], ying[zhi - 1] + 1
    return qi, zhi


def huan_yiduan(wenben, qi, zhi, xin):
    """把 [qi, zhi) 这一段换成 xin"""
    wen = str(wenben or "")
    return wen[:qi] + str(xin) + wen[zhi:]


def _tihuan_moban(wen):
    r"""「替换为」那一栏 -> re.sub 能吃的模板

    勾了「使用正则表达式」时，替换串会被当成模板解析，反斜杠后面跟错东西就算
    非法转义 —— 写 {\pos(75,705)} 直接报 bad escape。字幕里这种写法满地都是，
    而 \\1 \\2 在 ASS 里又恰恰是颜色 / 透明标签，不能当"第几个括号组"用。
    所以：除 \\g<名字> 之外，一律按普通反斜杠本身处理。
    """
    wen = str(wen or "")
    return re.sub(r"\\(?!g<)", lambda _m: "\\\\", wen)


# =====================================================================
# 窗口通用样式
# =====================================================================
def _ys_kuang():
    """窗口底色 / 小字 / 分组框 / 下拉框（其余控件各自套 _ys_* 那几套）"""
    c = _ys()
    return f"""
    QDialog {{ background-color: {c['beijing']}; }}
    QLabel {{ color: {c['wenzi']}; font-size: 12px; }}
    QGroupBox {{
        color: {c['wenzi_ci']};
        border: 1px solid {c['biankuang']};
        border-radius: 6px;
        margin-top: 9px;
        padding: 9px 8px 7px 8px;
        font-size: 12px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 8px;
        padding: 0 4px;
    }}
    QComboBox {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        border: 1px solid {c['biankuang_liang']};
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        min-height: 22px;
    }}
    QComboBox QLineEdit {{
        background: transparent;
        color: {c['wenzi']};
        border: none;
        padding: 0;
        min-height: 0;
    }}
    QComboBox QAbstractItemView {{
        background-color: {c['beijing2']};
        color: {c['wenzi']};
        selection-background-color: {c['zhuse']};
        selection-color: #ffffff;
    }}
    QToolTip {{
        background-color: {c['wenzi']};
        color: {c['beijing2']};
        border: none;
        padding: 3px 6px;
    }}
    """


def _zuo_biaoqian(wenben):
    """窗口里的小标签"""
    ti = QtWidgets.QLabel(wenben)
    ti.setStyleSheet(f"color: {_ys()['wenzi']}; font-size: 12px;")
    return ti


def _ys_xuan_tishi():
    """选择窗口底下那行「选中了 N 行」（照 AEG 底部状态栏那句，挪进来）"""
    c = _ys()
    return f"color: {c['wenzi']}; font-size: 12px;"


def _danxuan_zu(mingzi, xiang_men, pai=1):
    """一个单选分组（照 AEG 的 wxRadioBox）：pai = 排几列"""
    he = QtWidgets.QGroupBox(mingzi)
    # 分组框自己那圈边线在 _ys_kuang 里，选项文字在 _ys_xuanxiang 里，
    # 两套都得带上（控件自己的样式表会盖掉窗口那份）
    he.setStyleSheet(_ys_kuang() + _ys_xuanxiang())
    wang = QtWidgets.QGridLayout(he)
    wang.setContentsMargins(8, 6, 8, 6)
    wang.setHorizontalSpacing(14)
    wang.setVerticalSpacing(4)
    an_men = []
    for i, xiang in enumerate(xiang_men):
        an = QtWidgets.QRadioButton(xiang)
        an_men.append(an)
        wang.addWidget(an, i // pai, i % pai)
    if an_men:
        an_men[0].setChecked(True)
    he.an_men = an_men
    return he


def _gou_zu(mingzi, xiang_men):
    """一个勾选分组"""
    he = QtWidgets.QGroupBox(mingzi)
    he.setStyleSheet(_ys_kuang() + _ys_xuanxiang())
    wang = QtWidgets.QHBoxLayout(he)
    wang.setContentsMargins(8, 6, 8, 6)
    wang.setSpacing(14)
    an_men = []
    for xiang in xiang_men:
        an = QtWidgets.QCheckBox(xiang)
        an_men.append(an)
        wang.addWidget(an)
    he.an_men = an_men
    return he


def _zhi_zhong(an_men):
    """单选组现在选的是第几个（一个都没选给 0）"""
    for i, an in enumerate(an_men):
        if an.isChecked():
            return i
    return 0


def _gua_chexiao(chuang):
    """给这三个窗口各挂一份 Ctrl+Z / Ctrl+Y，转发给视频工作台

    这三个窗口是独立顶层窗口，焦点落在它们身上时工作台那份快捷键不响应
    （窗口级快捷键只认自己这个窗口），所以在这儿补一份。撤的是工作台那边
    的字幕 —— 跟 AEG 一样，撤销栈是整个字幕的，不分窗口。
    焦点在本窗口输入框里、且那框里确实有字可撤时，让输入框自己撤。
    """
    for an, na in (("Ctrl+Z", "_chexiao"), ("Ctrl+Y", "_chongzuo")):
        jian = QtWidgets.QShortcut(QtGui.QKeySequence(an), chuang)
        jian.setContext(Qt.WindowShortcut)
        jian.activated.connect(
            lambda c=chuang, n=na: _zhuansong_chexiao(c, n)
        )


def _zhuansong_chexiao(chuang, na):
    """窗口里按了 Ctrl+Z / Ctrl+Y：该谁办谁办"""
    zhu = QtWidgets.QApplication.focusWidget()
    shuru = isinstance(
        zhu, (QtWidgets.QLineEdit, QtWidgets.QTextEdit,
              QtWidgets.QPlainTextEdit),
    )
    if shuru and chuang.isAncestorOf(zhu):
        # 本窗口的输入框里还有字可撤 / 可重做：这一下给它
        if (zhu.isRedoAvailable() if na == "_chongzuo"
                else zhu.isUndoAvailable()):
            zhu.redo() if na == "_chongzuo" else zhu.undo()
            return
    zhuren = getattr(chuang, "_zhuren", None)
    if zhuren is not None:
        getattr(zhuren, na)()


# =====================================================================
# 查找 / 替换窗口（Ctrl+F / Ctrl+H）
# =====================================================================
class SuoSuoDialog(QtWidgets.QDialog):
    """查找（Ctrl+F）和替换（Ctrl+H）：同一个窗口，替换模式多一行「替换为」

    照 AEG：查找和替换共用一个类，互相打开时把另一个关掉（宿主那边管）。
    """

    def __init__(self, zhuren, huan=False):
        super().__init__(zhuren)
        self._zhuren = zhuren
        self._huan = bool(huan)
        # 自己的配置键前缀：查找和替换各存各的（改一个不影响另一个）
        self._q = QIAN_ZHUI["huan" if self._huan else "zhao"]
        self._pipei = None      # 上次命中的 (行号, 开始, 结束)；"替换下一个"靠它
        self._huan_le = 0       # 替换模式：这个窗口里已经换掉几处（底部提示行用）
        self._zui_hou = None     # 上次按的是「查找」还是「替换」：提示行说哪一句
        self.setWindowTitle("替换" if self._huan else "查找")
        self.setModal(False)    # 非模态：开着照样能操作视频工作台
        # 三个窗口要能同时开着：给个最小化按钮，用不上的时候收走
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        self.setStyleSheet(_ys_kuang())

        wai = QtWidgets.QVBoxLayout(self)
        wai.setContentsMargins(12, 12, 12, 12)
        wai.setSpacing(8)

        ding = QtWidgets.QHBoxLayout()
        ding.setSpacing(12)
        zuo = QtWidgets.QVBoxLayout()
        zuo.setSpacing(8)

        # ---- 查找目标 / 替换为 ----
        ge = QtWidgets.QGridLayout()
        ge.setHorizontalSpacing(8)
        ge.setVerticalSpacing(6)
        ge.addWidget(_zuo_biaoqian("查找目标："), 0, 0)
        self.chazhao_kuang = self._jian_xialakuang(PEI_CHAZHAO)
        ge.addWidget(self.chazhao_kuang, 0, 1)
        self.tihuan_kuang = None
        if self._huan:
            ge.addWidget(_zuo_biaoqian("替换为："), 1, 0)
            self.tihuan_kuang = self._jian_xialakuang(self._q + PEI_TIHUAN)
            ge.addWidget(self.tihuan_kuang, 1, 1)
        zuo.addLayout(ge)

        # ---- 几个勾 ----
        gou = QtWidgets.QVBoxLayout()
        gou.setSpacing(4)
        self.gou_qufen = QtWidgets.QCheckBox("区分大小写")
        self.gou_zhengze = QtWidgets.QCheckBox("使用正则表达式")
        self.gou_zhushi = QtWidgets.QCheckBox("忽略注释")
        self.gou_texiao = QtWidgets.QCheckBox("忽略特效标签")
        self.gou_qufen.setChecked(_du_kai(self._q + PEI_QUFEN, False))
        self.gou_zhengze.setChecked(_du_kai(self._q + PEI_ZHENGZE, False))
        self.gou_zhushi.setChecked(_du_kai(self._q + PEI_HULVE_ZHUSHI, False))
        self.gou_texiao.setChecked(_du_kai(self._q + PEI_HULVE_TEXIAO, False))
        self.gou_qufen.setStyleSheet(_ys_xuanxiang())
        self.gou_zhengze.setStyleSheet(_ys_xuanxiang())
        self.gou_zhushi.setStyleSheet(_ys_xuanxiang())
        self.gou_texiao.setStyleSheet(_ys_xuanxiang())
        for an in (self.gou_qufen, self.gou_zhengze,
                   self.gou_zhushi, self.gou_texiao):
            gou.addWidget(an)
        zuo.addLayout(gou)
        zuo.addStretch(1)

        # ---- 在下列栏中搜索 ----
        self.he_lan = _danxuan_zu(
            "在下列栏中搜索", LAN_MING, pai=3
        )
        zuo.addWidget(self.he_lan)

        # ---- 限制 ----
        self.he_fanwei = _danxuan_zu(
            "限制", ("所有行", "所选行", "所选行及其后续"), pai=2
        )
        zuo.addWidget(self.he_fanwei)

        # ---- 右边那排按钮 ----
        you = QtWidgets.QVBoxLayout()
        you.setSpacing(6)
        self.an_zhao = QtWidgets.QPushButton("查找下一个")
        self.an_zhao.setStyleSheet(_ys_zhu_anniu())
        self.an_zhao.clicked.connect(self._zhao_xiayige)
        you.addWidget(self.an_zhao)
        if self._huan:
            self.an_huan = QtWidgets.QPushButton("替换下一个")
            self.an_huan.setStyleSheet(_ys_ci_anniu())
            self.an_huan.clicked.connect(self._huan_xiayige)
            you.addWidget(self.an_huan)
            self.an_quanbu = QtWidgets.QPushButton("全部替换")
            self.an_quanbu.setStyleSheet(_ys_ci_anniu())
            self.an_quanbu.clicked.connect(self._quanbu_huan)
            you.addWidget(self.an_quanbu)
        self.an_guan = QtWidgets.QPushButton("关闭")
        self.an_guan.setStyleSheet(_ys_ci_anniu())
        self.an_guan.clicked.connect(self.close)
        you.addWidget(self.an_guan)
        you.addStretch(1)

        ding.addLayout(zuo, 1)
        ding.addLayout(you)
        wai.addLayout(ding)

        # ---- 底部提示行：找到几条 / 当前第几（照 AEG 底部状态栏那句，挪进来）----
        self.ti_shi = QtWidgets.QLabel("")
        self.ti_shi.setStyleSheet(_ys_xuan_tishi())
        wai.addWidget(self.ti_shi)

        # ---- 取值 / 还原 ----
        lan = int(_du_zhi(self._q + PEI_LAN, 0) or 0)
        # 旧配置里存过"特效"（3）那栏，现在没这栏了：越界就不勾，留默认的「文本」
        if 0 <= lan < len(self.he_lan.an_men):
            self.he_lan.an_men[lan].setChecked(True)
        fan = int(_du_zhi(self._q + PEI_FANWEI, 0) or 0)
        if 0 <= fan < len(self.he_fanwei.an_men):
            self.he_fanwei.an_men[fan].setChecked(True)

        # 输入框里回车 = 往下找一个 / 替换这一处（跟 AEG 一样）
        yiyang = self.chazhao_kuang.lineEdit()
        if yiyang is not None:
            yiyang.returnPressed.connect(self._zhao_xiayige)
        if self._huan and self.tihuan_kuang is not None:
            yiyang = self.tihuan_kuang.lineEdit()
            if yiyang is not None:
                yiyang.returnPressed.connect(self._huan_xiayige)

        self._shuaxin_tishi()
        # 「已替换几处」只在用户真改了查找条件时清零：挂到鼠标键盘这些操作上。
        # 以前是每次刷新拿整套条件比对，内部重填下拉、重建字幕列表都可能让它
        # 短暂对不上，把刚换出来的数字又清成 0 —— 提示行就成了死的。
        for an in (self.gou_qufen, self.gou_zhengze,
                   self.gou_zhushi, self.gou_texiao):
            an.toggled.connect(self._tiao_jian_gai_le)
        for zu in (self.he_lan, self.he_fanwei):
            for an in zu.an_men:
                an.toggled.connect(self._tiao_jian_gai_le)
        yiyang_kuang = self.chazhao_kuang.lineEdit()
        if yiyang_kuang is not None:
            # textEdited 只认手打的字，程序里 setText 不算
            yiyang_kuang.textEdited.connect(self._tiao_jian_gai_le)
        _gua_chexiao(self)      # 焦点在这个窗口里也能 Ctrl+Z 撤工作台的字幕

    def _tiao_jian_gai_le(self, *_):
        """查找条件被改了：已替换那个计数从头算"""
        self._huan_le = 0
        self._zui_hou = None
        self._shuaxin_tishi()

    def _ti_shi_cuo(self, wen, xiang=""):
        """出错就说在窗口底部那行 + 工作台状态栏，不弹框（连着换不打断）"""
        self.ti_shi.setText(str(wen))
        self._zhuren.ss_zhuangtai(
            f"{wen}：{xiang}" if xiang else str(wen)
        )

    # ----------------------------------------------------------------
    def yi_tihuan(self):
        """这个窗口是替换模式还是查找模式（宿主靠它决定要不要换窗口）"""
        return self._huan

    def closeEvent(self, event):
        """关窗口时把这一套设置和输入框里的词再存一遍

        光改勾选、没按按钮就把窗口关了也不丢；顺手把现在框里的词记进历史。
        """
        pei = self._qu_peizhi()
        self._ji_peizhi(pei)
        _jia_lishi(PEI_CHAZHAO, pei["chazhao"])
        _jia_lishi(self._q + PEI_TIHUAN, pei["tihuan"])
        super().closeEvent(event)

    def qing_jiaodian(self):
        """从快捷键叫回来时：焦点落到「查找目标」上并全选（照 AEG）"""
        self.chazhao_kuang.setFocus(Qt.OtherFocusReason)
        yiyang = self.chazhao_kuang.lineEdit()
        if yiyang is not None:
            yiyang.selectAll()

    def _jian_xialakuang(self, jian):
        """一个能打字、带历史记录的下拉框"""
        kuang = QtWidgets.QComboBox()
        kuang.setEditable(True)
        kuang.setMinimumWidth(320)
        kuang.setStyleSheet(_ys_kuang())
        kuang.addItems(_du_lishi(jian))
        return kuang

    def _shuaxin_lishi(self):
        """执行过一次以后：把刚用的词记进历史（顺手更新下拉里的候选）"""
        for kuang, jian in ((self.chazhao_kuang, PEI_CHAZHAO),
                            (self.tihuan_kuang, self._q + PEI_TIHUAN)):
            if kuang is None:
                continue
            jiu = str(kuang.currentText() or "")
            kuang.blockSignals(True)
            kuang.clear()
            kuang.addItems(_du_lishi(jian))
            kuang.setCurrentText(jiu)
            kuang.blockSignals(False)

    def _qu_peizhi(self):
        """把界面上现在这一套收成一个字典"""
        chazhao = str(self.chazhao_kuang.currentText() or "")
        # 查找串跟替换串一个口径：\N 后面跟的真换行 / 小写 \n 都是同一处换行的
        # 旧写法，归成一个 \N。历史项、从编辑区复制来的都带这个，不归一会 0 条。
        # 正则里 \n 有自己的意思，不动。
        tihuan = ("" if self.tihuan_kuang is None
                  else str(self.tihuan_kuang.currentText() or ""))
        # 替换串同一口径：\N 后跟的真换行 / 小写 \n 并成一个 \N。取配置时就归一，
        # 存历史才不会把带换行的旧值又写回去（下拉里选旧项也会当场归一）。
        if not self.gou_zhengze.isChecked():
            chazhao = _xie_ru(chazhao)
            tihuan = _xie_ru(tihuan)
        return {
            "chazhao": chazhao,
            "tihuan": tihuan,
            "qufen": self.gou_qufen.isChecked(),
            "zhengze": self.gou_zhengze.isChecked(),
            "hulve_zhushi": self.gou_zhushi.isChecked(),
            "hulve_texiao": self.gou_texiao.isChecked(),
            "lan": _zhi_zhong(self.he_lan.an_men),
            "fanwei": _zhi_zhong(self.he_fanwei.an_men),
        }

    def _ji_peizhi(self, pei):
        """下次开窗口还是这一套"""
        _cun_zhi(self._q + PEI_QUFEN, pei["qufen"])
        _cun_zhi(self._q + PEI_ZHENGZE, pei["zhengze"])
        _cun_zhi(self._q + PEI_HULVE_ZHUSHI, pei["hulve_zhushi"])
        _cun_zhi(self._q + PEI_HULVE_TEXIAO, pei["hulve_texiao"])
        _cun_zhi(self._q + PEI_LAN, pei["lan"])
        _cun_zhi(self._q + PEI_FANWEI, pei["fanwei"])

    def _jian_bi_you(self, pei):
        """按"限制"算出来的那一批行号；不限就是 None

        fanwei=1「所选行」：只认选中两条以上（照 AEG）。
        fanwei=2「所选行及其后续」：从所选里最靠前那条起，一直到末尾；一条都
        没选就拿现在编辑的那条当起点（跟时间平移里的「所选行及其后续」一个意思）。
        """
        if pei["fanwei"] == 1:
            xuan = self._zhuren.ss_xuan_hang()
            if len(xuan) < 2:
                return None         # 只选中一条不算"所选行"（照 AEG）
            return set(int(x) for x in xuan)
        if pei["fanwei"] == 2:
            zong = len(self._zhuren.ss_hang_men())
            xuan = [int(x) for x in self._zhuren.ss_xuan_hang()]
            if not xuan:
                dang = int(self._zhuren.ss_dangqian())
                if dang < 0:
                    return None
                xuan = [dang]
            qi = max(0, min(xuan))
            return set(range(qi, zong))
        return None

    def _suan_pipei(self, pei):
        """照现在这套条件把整份字幕数一遍，返回命中的行号表（按顺序）"""
        hang = self._zhuren.ss_hang_men()
        jian = LAN_JIAN[pei["lan"]]
        suoding = self._jian_bi_you(pei)
        hao = []
        for i, yi in enumerate(hang):
            if suoding is not None and i not in suoding:
                continue
            if pei["hulve_zhushi"] and yi["zhushi"]:
                continue
            m = zhao_pipei(
                yi[jian], pei["chazhao"],
                qufen=pei["qufen"], zhengze=pei["zhengze"],
                hulve_texiao=pei["hulve_texiao"], congyi=0,
            )
            if m is not None:
                hao.append(i)
        return hao

    def _shuaxin_tishi(self, dangqian=None):
        """底部提示行：刚按的查找就报「找到几条 / 当前第几」，刚按的替换就报「已替换几处」

        两种话不能拼在一起 —— 「找到 0 条，已替换 91 处」读起来像自相矛盾
        （其实是一个换完就没了、另一个是累计换过的）。替换窗口里也有「查找
        下一个」，所以按上一步干的活儿决定说哪一句。
        """
        pei = self._qu_peizhi()
        if not pei["chazhao"]:
            self.ti_shi.setText("")
            return
        try:
            hao = self._suan_pipei(pei)
        except re.error:
            self.ti_shi.setText("正则表达式写错了")
            return
        if self._huan and self._zui_hou == "huan":
            # 替换模式：只报换了几处；一处还没换时先说能换多少
            if self._huan_le:
                self.ti_shi.setText(f"已替换 {self._huan_le} 处")
            else:
                self.ti_shi.setText(f"可以替换 {len(hao)} 条")
            return
        if dangqian is None:
            dangqian = self._zhuren.ss_dangqian()
        di = 0
        if dangqian is not None and int(dangqian) in hao:
            di = hao.index(int(dangqian)) + 1
        shuo = f"找到 {len(hao)} 条"
        if di:
            shuo += f"，当前第 {di} 条"
        self.ti_shi.setText(shuo)

    # ----------------------------------------------------------------
    def _zhao_yige(self):
        """往下找一个匹配；返回 (行号, 开始, 结束) 或 None

        从"现在编辑的那一条"接着上次的位置往下找，绕一圈回到它自己就停
        （照 AEG 的 circular_next）。
        """
        hang = self._zhuren.ss_hang_men()
        if not hang:
            return None
        pei = self._qu_peizhi()
        if not pei["chazhao"]:
            return None
        jian = LAN_JIAN[pei["lan"]]
        suoding = self._jian_bi_you(pei)

        kai = int(self._zhuren.ss_dangqian())
        if not (0 <= kai < len(hang)):
            kai = 0
        qi = 0
        # 光标还停在上次命中的那一条上，就接着它后面往下找；
        # 用户中途自己点了别的行，就从那一行重新找（照 AEG 的"从选区尾巴往后"）
        if self._pipei is not None and int(self._pipei[0]) == kai:
            qi = int(self._pipei[2])

        for bu in range(len(hang)):
            i = (kai + bu) % len(hang)
            if suoding is not None and i not in suoding:
                continue
            if pei["hulve_zhushi"] and hang[i]["zhushi"]:
                continue
            m = zhao_pipei(
                hang[i][jian], pei["chazhao"],
                qufen=pei["qufen"], zhengze=pei["zhengze"],
                hulve_texiao=pei["hulve_texiao"],
                congyi=(qi if i == kai else 0),
            )
            if m is not None:
                return (i, m[0], m[1])
        return None

    def _dingwei(self, jieguo):
        """命中：选中那一条，文本栏的话把匹配的那一段圈出来"""
        xu, qi, zhi = jieguo
        self._pipei = (int(xu), int(qi), int(zhi))
        pei = self._qu_peizhi()
        if LAN_JIAN[pei["lan"]] == "wenben":
            self._zhuren.ss_dingwei(int(xu), int(qi), int(zhi))
        else:
            self._zhuren.ss_dingwei(int(xu))

    def _shou_shang_mingzhong(self, pei):
        """手上是不是正握着一个匹配（上次查找 / 替换定位到的那一处）

        按「替换下一个」时，画面上如果正显示着一个匹配，就该换它 ——
        不能再跑去查下一个（那样「替换下一个」就变成「查找下一个」了）。
        得拿当前文本重新验一遍：那一处可能已经被改掉，那就不能瞎换。
        """
        if self._pipei is None:
            return None
        if pei["hulve_texiao"]:
            return None         # 带 {...} 标签时下标会漂，干脆重新找
        xu, qi, zhi = (int(x) for x in self._pipei)
        hang = self._zhuren.ss_hang_men()
        if not (0 <= xu < len(hang)):
            return None
        wen = str(hang[xu][LAN_JIAN[pei["lan"]]] or "")
        if not (0 <= qi < zhi <= len(wen)):
            return None
        # \N 就是字面两个字符，直接比；正则也原样比
        yi = wen[qi:zhi]
        if pei["zhengze"]:
            biao = re.compile(
                pei["chazhao"], 0 if pei["qufen"] else re.IGNORECASE
            )
            if biao.fullmatch(yi) is None:
                return None
        else:
            if pei["qufen"]:
                if yi != pei["chazhao"]:
                    return None
            elif yi.lower() != pei["chazhao"].lower():
                return None
        return (xu, qi, zhi)

    def _zhao_xiayige(self):
        pei = self._qu_peizhi()
        if not pei["chazhao"]:
            self._zhuren.ss_zhuangtai("先写上要查找的内容")
            return
        try:
            jieguo = self._zhao_yige()
        except re.error as cuowu:
            self._ti_shi_cuo("正则表达式写错了", str(cuowu))
            return
        if jieguo is None:
            self._zhuren.ss_zhuangtai(f"没找到「{pei['chazhao']}」")
            return
        self._dingwei(jieguo)
        self._ji_peizhi(pei)
        _jia_lishi(PEI_CHAZHAO, pei["chazhao"])
        self._shuaxin_lishi()
        self._zui_hou = "zhao"
        self._shuaxin_tishi(jieguo[0])
        self._zhuren.ss_zhuangtai(
            f"第 {jieguo[0] + 1} 条：找到「{pei['chazhao']}」"
        )

    # ----------------------------------------------------------------
    def _huan_yichu(self, jieguo, pei):
        """把命中的这一处换掉；返回换完之后这一段的结尾位置"""
        xu, qi, zhi = jieguo
        hang = self._zhuren.ss_hang_men()
        if not (0 <= xu < len(hang)):
            return qi
        jian = LAN_JIAN[pei["lan"]]
        jiu = str(hang[xu][jian] or "")
        zhao = pei["chazhao"]
        if pei["zhengze"]:
            biao = re.compile(zhao, 0 if pei["qufen"] else re.IGNORECASE)
            m = biao.search(jiu, max(0, qi))
            if m is None:
                return qi
            qi, zhi = m.start(), m.end()
            xin = m.expand(_tihuan_moban(_xie_ru(pei["tihuan"])))
        else:
            # 从这一处往后重新找一遍（换行也当 \N 算），找到就换掉
            m = zhao_pipei(
                jiu, zhao, qufen=pei["qufen"],
                hulve_texiao=pei["hulve_texiao"], congyi=max(0, qi),
            )
            if m is None:
                m = zhao_pipei(
                    jiu, zhao, qufen=pei["qufen"],
                    hulve_texiao=pei["hulve_texiao"],
                )
            if m is None:
                return qi
            qi, zhi = m
            xin = _xie_ru(pei["tihuan"])
        self._zhuren.ss_gai(jian, [(xu, jiu[:qi] + xin + jiu[zhi:])])
        return qi + len(xin)

    def _huan_xiayige(self):
        """替换一个：手上握着匹配就换它，否则先找一个再换 —— 点一下换一处"""
        pei = self._qu_peizhi()
        if not pei["chazhao"]:
            self._zhuren.ss_zhuangtai("先写上要查找的内容")
            return
        try:
            jieguo = self._shou_shang_mingzhong(pei)
            if jieguo is None:
                jieguo = self._zhao_yige()
        except re.error as cuowu:
            self._ti_shi_cuo("正则表达式写错了", str(cuowu))
            return
        if jieguo is None:
            self._zhuren.ss_zhuangtai(f"没找到「{pei['chazhao']}」")
            return
        jiewei = self._huan_yichu(jieguo, pei)
        # 记住换完的位置：再按一次就从这儿往后接着换
        self._pipei = (jieguo[0], jieguo[1], jiewei)
        if LAN_JIAN[pei["lan"]] == "wenben":
            self._zhuren.ss_dingwei(jieguo[0], jieguo[1], jiewei)
        else:
            self._zhuren.ss_dingwei(jieguo[0])
        pei = self._qu_peizhi()
        self._ji_peizhi(pei)
        _jia_lishi(PEI_CHAZHAO, pei["chazhao"])
        _jia_lishi(self._q + PEI_TIHUAN, pei["tihuan"])
        self._shuaxin_lishi()
        self._huan_le += 1
        self._zui_hou = "huan"
        self._shuaxin_tishi(jieguo[0])
        self._zhuren.ss_zhuangtai(
            f"第 {jieguo[0] + 1} 条：替换了「{pei['chazhao']}」"
        )

    def _quanbu_huan(self):
        pei = self._qu_peizhi()
        if not pei["chazhao"]:
            self._zhuren.ss_zhuangtai("先写上要查找的内容")
            return
        hang = self._zhuren.ss_hang_men()
        if not hang:
            self._ti_shi_cuo("还没有字幕")
            return
        jian = LAN_JIAN[pei["lan"]]
        suoding = self._jian_bi_you(pei)
        xuan_jiu = self._zhuren.ss_xuan_hang()      # 换之前选了哪几条，换完还选着
        xiugai = []
        zong = 0
        zhao_dao = 0        # 命中几处（换完跟原来一样的也算，好说实话）
        try:
            for i, yi in enumerate(hang):
                if suoding is not None and i not in suoding:
                    continue
                if pei["hulve_zhushi"] and yi["zhushi"]:
                    continue
                jiu = str(yi[jian] or "")
                if pei["zhengze"]:
                    biao = re.compile(
                        pei["chazhao"], 0 if pei["qufen"] else re.IGNORECASE
                    )
                    xin, ci = biao.subn(
                        _tihuan_moban(_xie_ru(pei["tihuan"])), jiu
                    )
                else:
                    xin = jiu
                    ci = 0
                    wei = 0
                    # 「替换为」里写的 \N 就是换行，跟单条替换一个口径
                    tian = _xie_ru(pei["tihuan"])
                    while True:
                        m = zhao_pipei(
                            xin, pei["chazhao"], qufen=pei["qufen"],
                            hulve_texiao=pei["hulve_texiao"], congyi=wei,
                        )
                        if m is None:
                            break
                        qi_, zhi_ = m
                        xin = huan_yiduan(xin, qi_, zhi_, tian)
                        wei = qi_ + len(tian)
                        ci += 1
                zhao_dao += ci
                if ci > 0 and xin != jiu:
                    xiugai.append((i, xin))
                    zong += ci
        except re.error as cuowu:
            self._ti_shi_cuo("正则表达式写错了", str(cuowu))
            return
        if not xiugai:
            self._zui_hou = "huan"
            self._shuaxin_tishi()
            if zhao_dao > 0:
                self._zhuren.ss_zhuangtai("换完跟原来一样，没改动")
            else:
                self._zhuren.ss_zhuangtai("没有找到匹配")
            return
        self._zhuren.ss_gai(jian, xiugai)
        # 整表重建会把选中冲掉（只剩最后动过的那条），换回原来选的那批
        self._zhuren.ss_she_xuan(xuan_jiu)
        self._ji_peizhi(pei)
        _jia_lishi(PEI_CHAZHAO, pei["chazhao"])
        _jia_lishi(self._q + PEI_TIHUAN, pei["tihuan"])
        self._shuaxin_lishi()
        self._pipei = None
        self._huan_le += zong
        self._zui_hou = "huan"
        self._shuaxin_tishi()
        self._zhuren.ss_zhuangtai(
            f"替换完成：换了 {zong} 处，动了 {len(xiugai)} 条字幕"
        )


# =====================================================================
# 选择窗口（Ctrl+R）
# =====================================================================
class XuanZeDialog(QtWidgets.QDialog):
    """选择（Ctrl+R）：按内容挑一批字幕，设为所选 / 加入 / 移出 / 取交集

    照 AEG 的 dialog_selection.cpp。挑出来的那批直接反映到字幕列表和时间轴
    的高亮上（就是 Ctrl+A / Shift 连选那种多选），不改任何字幕内容。
    """

    def __init__(self, zhuren):
        super().__init__(zhuren)
        self._zhuren = zhuren
        # 自己的配置键前缀：三个窗口的勾选/选项各存各的
        self._x = QIAN_ZHUI["xuan"]
        self.setWindowTitle("选择")
        self.setModal(False)
        # 三个窗口要能同时开着：给个最小化按钮，用不上的时候收走
        self.setWindowFlags(self.windowFlags() | Qt.WindowMinimizeButtonHint)
        base = _du_zhi(self._x + PEI_LAN, 0)
        self.setStyleSheet(_ys_kuang())

        wai = QtWidgets.QHBoxLayout(self)      # 左：说话人 / 样式清单；右：原来那些
        wai.setContentsMargins(12, 12, 12, 12)
        wai.setSpacing(10)

        # ---- 左边两列：点名字就按它挑（不用每次去输入框里敲）----
        # 说话人那列还带勾：勾着 = 显示，去掉勾 = 把这个人说的字幕全藏起来
        zuo = QtWidgets.QVBoxLayout()
        zuo.setSpacing(4)
        biao_shuo = QtWidgets.QLabel("说话人")
        biao_shuo.setStyleSheet(_ys_xuan_tishi())
        zuo.addWidget(biao_shuo)
        self.lie_shuo = QtWidgets.QListWidget()
        self.lie_shuo.setToolTip(
            "点名字 = 按这个说话人挑字幕\n把勾去掉 = 隐藏这个人说的字幕（时间轴不画、画面也不画）"
        )
        self.lie_shuo.setMinimumWidth(118)
        self.lie_shuo.setMaximumWidth(190)
        # 可多选（Ctrl 加选 / Shift 连选）：选了谁就直接把谁的字幕挑出来，
        # 右边那些输入框、模式、动作一个字都不动
        self.lie_shuo.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.lie_shuo.itemSelectionChanged.connect(self._an_ming_xuan)
        self.lie_shuo.itemChanged.connect(self._gou_shuo)
        zuo.addWidget(self.lie_shuo, 1)
        zuo.addLayout(self._lie_anniu(self.lie_shuo))
        biao_yang = QtWidgets.QLabel("样式")
        biao_yang.setStyleSheet(_ys_xuan_tishi())
        zuo.addWidget(biao_yang)
        self.lie_yang = QtWidgets.QListWidget()
        self.lie_yang.setToolTip("点名字 = 按这个样式挑字幕")
        self.lie_yang.setMinimumWidth(118)
        self.lie_yang.setMaximumWidth(190)
        self.lie_yang.setSelectionMode(
            QtWidgets.QAbstractItemView.ExtendedSelection
        )
        self.lie_yang.itemSelectionChanged.connect(self._an_ming_xuan)
        self.lie_yang.itemChanged.connect(self._gou_yang)
        zuo.addWidget(self.lie_yang, 1)
        zuo.addLayout(self._lie_anniu(self.lie_yang))
        wai.addLayout(zuo)

        # ---- 右边：原来那一套 ----
        you = QtWidgets.QVBoxLayout()
        you.setSpacing(8)

        # ---- 匹配 ----
        he_pipei = QtWidgets.QGroupBox("匹配")
        he_pipei.setStyleSheet(_ys_kuang() + _ys_xuanxiang())
        wang = QtWidgets.QVBoxLayout(he_pipei)
        wang.setContentsMargins(8, 6, 8, 6)
        wang.setSpacing(6)
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(14)
        self.an_pipei = QtWidgets.QRadioButton("匹配项")
        self.an_bu_pipei = QtWidgets.QRadioButton("不匹配")
        self.gou_qufen = QtWidgets.QCheckBox("区分大小写")
        hang.addWidget(self.an_pipei)
        hang.addWidget(self.an_bu_pipei)
        hang.addWidget(self.gou_qufen)
        hang.addStretch(1)
        wang.addLayout(hang)
        self.shuru_wen = QtWidgets.QLineEdit(
            str(_du_zhi(self._x + PEI_XUAN_WEN, "") or "")
        )
        self.shuru_wen.setStyleSheet(_ys_shuru())
        self.shuru_wen.setPlaceholderText("要挑什么样的字幕？")
        wang.addWidget(self.shuru_wen)
        you.addWidget(he_pipei)

        # ---- 模式 / 栏 / 对话注释 / 动作 ----
        self.he_moshi = _danxuan_zu(
            "模式", ("精确匹配", "包含", "正则表达式匹配"), pai=1
        )
        you.addWidget(self.he_moshi)
        self.he_lan = _danxuan_zu("在下列栏中搜索", LAN_MING, pai=3)
        you.addWidget(self.he_lan)
        self.he_leixing = _gou_zu("匹配对话 / 注释", ("对话", "注释"))
        you.addWidget(self.he_leixing)
        self.he_dongzuo = _danxuan_zu(
            "动作",
            ("设为所选", "加入所选", "移出所选", "选中与所选之交集",
             "所选行及其后续"),
            pai=1,
        )
        you.addWidget(self.he_dongzuo)

        # ---- 提示行（按钮上面）：现在选中了几行 ----
        self.ti_shi = QtWidgets.QLabel("")
        self.ti_shi.setStyleSheet(_ys_xuan_tishi())
        you.addWidget(self.ti_shi)

        # ---- 按钮 ----
        an = QtWidgets.QHBoxLayout()
        an.setSpacing(8)
        an.addStretch(1)
        self.an_queding = QtWidgets.QPushButton("确定")
        self.an_queding.setStyleSheet(_ys_zhu_anniu())
        self.an_queding.clicked.connect(lambda: self._zhixing(guan=True))
        self.an_yingyong = QtWidgets.QPushButton("应用")
        self.an_yingyong.setStyleSheet(_ys_ci_anniu())
        self.an_yingyong.clicked.connect(lambda: self._zhixing(guan=False))
        self.an_guan = QtWidgets.QPushButton("关闭")
        self.an_guan.setStyleSheet(_ys_ci_anniu())
        self.an_guan.clicked.connect(self.close)
        an.addWidget(self.an_yingyong)
        an.addWidget(self.an_queding)
        an.addWidget(self.an_guan)
        you.addLayout(an)
        wai.addLayout(you)

        # ---- 还原上次那一套 ----
        self.an_bu_pipei.setChecked(bool(int(_du_zhi(self._x + PEI_XUAN_PIPEI, 0) or 0)))
        self.an_pipei.setChecked(not self.an_bu_pipei.isChecked())
        self.gou_qufen.setChecked(_du_kai(self._x + PEI_QUFEN, False))
        moshi = int(_du_zhi(self._x + PEI_XUAN_MOSHI, 1) or 0)
        if 0 <= moshi < len(self.he_moshi.an_men):
            self.he_moshi.an_men[moshi].setChecked(True)
        if 0 <= int(base or 0) < len(self.he_lan.an_men):
            # 越界（旧配置里存过"特效"）就不勾，留默认的「文本」
            self.he_lan.an_men[int(base or 0)].setChecked(True)
        dong = int(_du_zhi(self._x + PEI_XUAN_DONGZUO, 0) or 0)
        if 0 <= dong < len(self.he_dongzuo.an_men):
            self.he_dongzuo.an_men[dong].setChecked(True)
        duihua = _du_kai(self._x + PEI_XUAN_DUIHUA, True)
        zhushi = _du_kai(self._x + PEI_XUAN_ZHUSHI, True)
        if not duihua and not zhushi:
            duihua = True        # 头一回 / 存坏了：至少留一个
        self.he_leixing.an_men[0].setChecked(duihua)
        self.he_leixing.an_men[1].setChecked(zhushi)
        # 两个都不勾就勾回另一个（照 AEG 的 OnDialogueCheckbox）
        for i, an2 in enumerate(self.he_leixing.an_men):
            an2.toggled.connect(
                lambda _kai, wo=i: self._kan_leixing(wo)
            )

        self.shuru_wen.returnPressed.connect(
            lambda: self._zhixing(guan=False)
        )

        self._tian_ming_liebiao()   # 说话人 / 样式清单
        self._shuaxin_tishi()
        _gua_chexiao(self)      # 焦点在这个窗口里也能 Ctrl+Z 撤工作台的字幕

    def showEvent(self, event):
        """每次打开都把两列清单重新填一遍（字幕增删过的话名字会变）"""
        super().showEvent(event)
        if getattr(self, "lie_shuo", None) is not None:
            self._tian_ming_liebiao()

    def closeEvent(self, event):
        """关窗口时也把这一套存下来（只改了勾选、没按按钮也不丢）"""
        self._ji_peizhi(self._qu_peizhi())
        super().closeEvent(event)

    def _tian_ming_liebiao(self):
        """把说话人 / 样式两列填上（说话人那列按主窗口记着的"藏了谁"打勾）"""
        self._zai_tian = True       # 填的时候 itemChanged 别当成用户点的
        self._gang_gou = 0.0        # 刚勾过（那一下别再当成"点名字挑字幕"）
        try:
            try:
                yin = set(self._zhuren.ss_yin_shuo())
            except Exception:       # noqa
                yin = set()
            self.lie_shuo.clear()
            for ming in (self._zhuren.ss_shuo_ming() or []):
                xiang = QtWidgets.QListWidgetItem(str(ming))
                xiang.setData(Qt.UserRole, str(ming))
                xiang.setFlags(xiang.flags() | Qt.ItemIsUserCheckable)
                xiang.setCheckState(
                    Qt.Unchecked if ming in yin else Qt.Checked
                )
                self.lie_shuo.addItem(xiang)
            try:
                yin_yang = set(self._zhuren.ss_yin_yang())
            except Exception:       # noqa
                yin_yang = set()
            self.lie_yang.clear()
            for ming in (self._zhuren.ss_yang_ming() or []):
                xiang = QtWidgets.QListWidgetItem(str(ming))
                xiang.setData(Qt.UserRole, str(ming))
                xiang.setFlags(xiang.flags() | Qt.ItemIsUserCheckable)
                xiang.setCheckState(
                    Qt.Unchecked if ming in yin_yang else Qt.Checked
                )
                self.lie_yang.addItem(xiang)
        finally:
            self._zai_tian = False

    def _lie_anniu(self, lie):
        """每列下面那排按钮：全选 / 反选 / 取消 —— 动的都是前面那个勾

        勾 = 显示这一批，去掉勾 = 藏起来。全选 = 全打勾，反选 = 打上的去掉、
        没打的打上，取消 = 全部去掉勾。
        """
        hang = QtWidgets.QHBoxLayout()
        hang.setSpacing(4)
        for wenzi, fangshi in (("全选", "quan"), ("反选", "fan"), ("取消", "kong")):
            an = QtWidgets.QPushButton(wenzi)
            an.setStyleSheet(_ys_ci_anniu())
            an.clicked.connect(
                lambda _=False, l=lie, f=fangshi: self._lie_gou(l, f)
            )
            hang.addWidget(an)
        return hang

    def _lie_gou(self, lie, fangshi):
        """整列的勾一起改，改完一次算完（不逐项去重算字幕隐藏）"""
        lie.blockSignals(True)
        try:
            for i in range(lie.count()):
                xiang = lie.item(i)
                if fangshi == "quan":
                    xiang.setCheckState(Qt.Checked)
                elif fangshi == "kong":
                    xiang.setCheckState(Qt.Unchecked)
                else:
                    xiang.setCheckState(
                        Qt.Unchecked
                        if xiang.checkState() == Qt.Checked
                        else Qt.Checked
                    )
        finally:
            lie.blockSignals(False)
        self._ying_yong_gou()

    def _gou_yang(self, xiang):
        """样式那一列单个勾变了：勾 = 显示，去掉 = 把这个样式的字幕藏起来"""
        if getattr(self, "_zai_tian", False) or xiang is None:
            return
        ming = str(xiang.data(Qt.UserRole) or "")
        if not ming:
            return
        yin = xiang.checkState() != Qt.Checked
        self._gang_gou = time.time()
        try:
            self._zhuren.ss_set_yin_yang(ming, yin)
        except Exception as cuowu:      # noqa
            self._zhuren.ss_tishi("切换显示失败", str(cuowu))

    def _ying_yong_gou(self):
        """把两列现在的勾状态整批交给宿主：没勾的 = 藏起来"""
        shuo = set()
        for i in range(self.lie_shuo.count()):
            xiang = self.lie_shuo.item(i)
            if xiang.checkState() != Qt.Checked:
                shuo.add(str(xiang.data(Qt.UserRole) or ""))
        yang = set()
        for i in range(self.lie_yang.count()):
            xiang = self.lie_yang.item(i)
            if xiang.checkState() != Qt.Checked:
                yang.add(str(xiang.data(Qt.UserRole) or ""))
        try:
            self._zhuren.ss_set_yin_ji(shuo, yang)
        except Exception as cuowu:      # noqa
            self._zhuren.ss_tishi("切换显示失败", str(cuowu))

    def _an_ming_xuan(self):
        """左边清单里选了谁，就把他们的字幕整批选中（多选 = 并起来）

        只做客选，不往右边那几个输入框里写东西 —— 要按文字挑还是照原来那样
        自己敲。说话人列选了几个 + 样式列选了几个，都算上。
        右侧「动作」五项照走：设为 / 加入 / 移出 / 交集 / 所选行及其后续。
        """
        if getattr(self, "_zai_tian", False):
            return          # 正在填清单，不是用户点的
        if time.time() - getattr(self, "_gang_gou", 0.0) < 0.2:
            return          # 刚点的是前面那个勾：那一下只切显示，不挑字幕
        shuo = {
            str(x.data(Qt.UserRole) or "")
            for x in self.lie_shuo.selectedItems()
        }
        yang = {
            str(x.data(Qt.UserRole) or "")
            for x in self.lie_yang.selectedItems()
        }
        if not shuo and not yang:
            return
        try:
            hang = self._zhuren.ss_hang_men()
        except Exception:       # noqa
            return
        xin = [
            i for i, yi in enumerate(hang)
            if str(yi["shuo"] or "").strip() in shuo
            or str(yi["yang"] or "").strip() in yang
        ]
        dong = _zhi_zhong(self.he_dongzuo.an_men)
        try:
            jiu = {int(x) for x in self._zhuren.ss_xuan_hang()}
        except Exception:       # noqa
            jiu = set()
        pipei = set(xin)
        if dong == 0:
            xin = pipei
        elif dong == 1:
            xin = jiu | pipei
        elif dong == 2:
            xin = jiu - pipei
        elif dong == 4:
            # 所选行及其后续：从原来的所选里最靠前那条起；没选就拿当前编辑行
            qi = min(jiu) if jiu else int(self._zhuren.ss_dangqian())
            if qi < 0:
                qi = 0
            xin = {i for i in pipei if i >= qi}
        else:
            xin = jiu & pipei
        xin = sorted(xin)
        self._zhuren.ss_she_xuan(xin)
        self.ti_shi.setText(f"选中了 {len(xin)} 行")

    def _gou_shuo(self, xiang):
        """说话人那一列的勾变了：勾 = 显示，去掉 = 把这个人说的字幕藏起来
        （藏起来 = 时间轴上不画这些块、画面也不画，数据一个字不动）
        """
        if getattr(self, "_zai_tian", False) or xiang is None:
            return
        ming = str(xiang.data(Qt.UserRole) or "")
        if not ming:
            return
        yin = xiang.checkState() != Qt.Checked
        self._gang_gou = time.time()
        try:
            self._zhuren.ss_set_yin_shuo(ming, yin)
        except Exception as cuowu:      # noqa
            self._zhuren.ss_tishi("切换显示失败", str(cuowu))

    def _shuaxin_tishi(self):
        """提示行：现在选中了几行"""
        try:
            shu = len(self._zhuren.ss_xuan_hang())
        except Exception:  # noqa
            shu = 0
        self.ti_shi.setText(f"选中了 {shu} 行")

    def _kan_leixing(self, wo):
        """对话 / 注释两个勾：两个都不勾就把刚点掉的那个再勾回来"""
        if all(not an.isChecked() for an in self.he_leixing.an_men):
            self.he_leixing.an_men[wo].setChecked(True)

    def qing_jiaodian(self):
        self.shuru_wen.setFocus(Qt.OtherFocusReason)
        self.shuru_wen.selectAll()

    def _qu_peizhi(self):
        moshi = _zhi_zhong(self.he_moshi.an_men)
        return {
            "wen": str(self.shuru_wen.text() or ""),
            "fan": self.an_bu_pipei.isChecked(),
            "qufen": self.gou_qufen.isChecked(),
            "moshi": moshi,
            "lan": _zhi_zhong(self.he_lan.an_men),
            "duihua": self.he_leixing.an_men[0].isChecked(),
            "zhushi": self.he_leixing.an_men[1].isChecked(),
            "dongzuo": _zhi_zhong(self.he_dongzuo.an_men),
        }

    def _ji_peizhi(self, pei):
        _cun_zhi(self._x + PEI_XUAN_WEN, pei["wen"])
        _cun_zhi(self._x + PEI_XUAN_PIPEI, 1 if pei["fan"] else 0)
        _cun_zhi(self._x + PEI_QUFEN, pei["qufen"])
        _cun_zhi(self._x + PEI_XUAN_MOSHI, pei["moshi"])
        _cun_zhi(self._x + PEI_LAN, pei["lan"])
        _cun_zhi(self._x + PEI_XUAN_DONGZUO, pei["dongzuo"])
        _cun_zhi(self._x + PEI_XUAN_DUIHUA, pei["duihua"])
        _cun_zhi(self._x + PEI_XUAN_ZHUSHI, pei["zhushi"])

    def _zhixing(self, guan=False):
        """按现在这一套挑一批字幕，再把选择按"动作"改掉"""
        pei = self._qu_peizhi()
        hang = self._zhuren.ss_hang_men()
        jian = LAN_JIAN[pei["lan"]]
        pipei = set()
        try:
            for i, yi in enumerate(hang):
                if yi["zhushi"] and not pei["zhushi"]:
                    continue
                if (not yi["zhushi"]) and not pei["duihua"]:
                    continue
                m = zhao_pipei(
                    yi[jian], pei["wen"], qufen=pei["qufen"],
                    zhengze=pei["moshi"] == 2, jingque=pei["moshi"] == 0,
                    hulve_texiao=False, congyi=0,
                )
                if bool(pei["fan"]) != bool(m):
                    pipei.add(i)
        except re.error as cuowu:
            self._zhuren.ss_tishi("正则表达式写错了", str(cuowu))
            return

        jiu = set(int(x) for x in self._zhuren.ss_xuan_hang())
        if pei["dongzuo"] == 0:
            xin = set(pipei)
        elif pei["dongzuo"] == 1:
            xin = jiu | pipei
        elif pei["dongzuo"] == 2:
            xin = jiu - pipei
        elif pei["dongzuo"] == 4:
            # 所选行及其后续：从最靠前的那条起一直选到末尾（不管匹配结果）
            hang = self._zhuren.ss_hang_men()
            qi = min(jiu) if jiu else int(self._zhuren.ss_dangqian())
            if qi < 0:
                qi = 0
            xin = set(range(max(0, qi), len(hang)))
        else:
            xin = jiu & pipei

        self._zhuren.ss_she_xuan(sorted(xin))
        self._ji_peizhi(pei)
        self.ti_shi.setText(f"选中了 {len(xin)} 行")
        # 一条都没选就只把提示行改掉，不弹框也不关窗口（照用户改的，别学 AEG 那套）
        if guan and xin:
            self.close()
