import os
import json
import copy
import math

# 合并框内掩膜时，闭运算连通半径（像素）。从画笔配置读取，读不到时用这个值。
MASK_MERGE_RADIUS_DEFAULT = 10

def cross_product(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

def convex_hull(points):
    """
    Computes the convex hull of a set of 2D points using the Monotone Chain algorithm.
    Points are expected as a list of [x, y] lists.
    """
    if len(points) <= 2:
        return points

    # Sort points lexicographically
    points.sort()

    # Build lower hull
    lower = []
    for p in points:
        while len(lower) >= 2 and cross_product(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    # Build upper hull
    upper = []
    for p in reversed(points):
        while len(upper) >= 2 and cross_product(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    # Concatenation of the lower and upper hulls
    # Last point of lower hull is the same as first point of upper hull
    # Last point of upper hull is the same as first point of lower hull
    return lower[:-1] + upper[:-1]

def dot_product(v1, v2):
    return v1[0] * v2[0] + v1[1] * v2[1]

def normalize_vector(v):
    length = math.sqrt(v[0]**2 + v[1]**2)
    if length == 0: return (0, 0)
    return (v[0] / length, v[1] / length)

def perpendicular_vector(v):
    return (-v[1], v[0])

def get_bounding_box(shape):
    """
    根据 shape['points'] 计算外接矩形 [x_min, y_min, x_max, y_max]。
    """
    points = shape['points']
    x_coords = [p[0] for p in points]
    y_coords = [p[1] for p in points]
    return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]

# 两个旋转框自身水平方向夹角超过这个值，就当作不同方向的框，不放在一起合并
# （漫画斜排文字角度常有十几度浮动，所以放宽）
ROTATION_AXIS_TOL_RAD = math.radians(25.0)
# 框倾斜超过这个角度才算"斜框"，几乎正放的框仍走普通矩形的轴对齐判定。
# 界面上可以调（旋转框判定角度），这里是没设置时的兜底值
ROTATION_TILT_TOL_DEFAULT_DEG = 2.0

# 旧版本存过的值，读配置时自动换成新值
ROTATION_MERGE_MODE_ALIASES = {
    "LONG_AXIS": "HORIZONTAL",
    "SHORT_AXIS": "VERTICAL",
}


def get_rotation_merge_setting(config):
    """读取旋转框自己的合并方向设置。
    HORIZONTAL = 沿旋转框自身的水平方向（沿字排列的方向）合并
    VERTICAL   = 沿旋转框自身的垂直方向合并
    SAME_AS_MAIN = 跟随上面的合并模式
    """
    value = config.get("ROTATION_MERGE_MODE", "SAME_AS_MAIN")
    return ROTATION_MERGE_MODE_ALIASES.get(value, value)


def _rotation_axis_radians(shape):
    """取旋转框的主轴方向（弧度）。主轴取长边，保证同一条斜线上排布的字方向统一。
    非旋转框或点数不足时返回 None。"""
    if shape.get("shape_type") != "rotation":
        return None
    pts = shape.get("points") or []
    if len(pts) < 4:
        return None
    e1x, e1y = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
    e2x, e2y = pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]
    l1 = math.hypot(e1x, e1y)
    l2 = math.hypot(e2x, e2y)
    if l1 == 0 and l2 == 0:
        return None
    angle = math.atan2(e1y, e1x)
    # 第二条边比第一条边长时，主轴转到短边方向
    if l2 > l1:
        angle += math.pi / 2
    return angle


def _angle_diff_mod90(a, b):
    """两个方向角的差异，按 90 度取模（矩形旋转 90 度等价）。"""
    d = (a - b) % (math.pi / 2)
    return min(d, math.pi / 2 - d)


def get_oriented_box(shape, angle_rad):
    """把 shape 的点投影到以 angle_rad 为水平轴的局部坐标系，返回局部 [u_min, v_min, u_max, v_max]。"""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    us = []
    vs = []
    for p in shape.get("points") or []:
        us.append(p[0] * cos_a + p[1] * sin_a)
        vs.append(-p[0] * sin_a + p[1] * cos_a)
    if not us:
        box = get_bounding_box(shape)
        return box
    return [min(us), min(vs), max(us), max(vs)]


def get_rotation_tilt_tol_rad(config):
    """界面上"旋转框判定角度"的设置值，转成弧度。"""
    try:
        deg = float(config.get("ROTATION_TILT_TOL_DEG", ROTATION_TILT_TOL_DEFAULT_DEG))
    except (TypeError, ValueError):
        deg = ROTATION_TILT_TOL_DEFAULT_DEG
    return math.radians(max(0.0, deg))


def _is_tilted_axis(angle_rad, tol_rad=None):
    """框自身水平方向偏离屏幕水平/竖直是否超过门限。不超过就当正放框。"""
    if tol_rad is None:
        tol_rad = math.radians(ROTATION_TILT_TOL_DEFAULT_DEG)
    d = angle_rad % (math.pi / 2)
    return min(d, math.pi / 2 - d) > tol_rad


def get_rotation_judge_boxes(shape1, shape2, config, mode, allow_rotation=True):
    """旋转框独立合并逻辑。

    满足以下条件时走这一套，返回 (box1, box2, 判定方向)：
      - 两个框都是旋转框，且都不是"几乎正放"的框（那种交给普通逻辑）；
      - 两个框自身水平方向大致一致（同一段斜排文字）。
    否则返回 (None, None, None)，表示按普通矩形的合并模式处理。

    只要走这一套，坐标就换成框自己的坐标系：
      HORIZONTAL -> 顺着框自身水平方向（字排列方向）相邻
      VERTICAL   -> 顺着框自身垂直方向相邻（上下几行并成一块）
    设置成"跟随上方合并模式"时，方向取 mode。
    """
    setting = get_rotation_merge_setting(config)
    if setting == "SAME_AS_MAIN":
        judge_mode = mode
        if judge_mode not in ("HORIZONTAL", "VERTICAL"):
            return None, None, None
    elif setting in ("HORIZONTAL", "VERTICAL"):
        judge_mode = setting
    else:
        return None, None, None

    a1 = _rotation_axis_radians(shape1)
    a2 = _rotation_axis_radians(shape2)
    if a1 is None or a2 is None:
        return None, None, None
    tilt_tol = get_rotation_tilt_tol_rad(config)
    if not _is_tilted_axis(a1, tilt_tol) or not _is_tilted_axis(a2, tilt_tol):
        return None, None, None
    if _angle_diff_mod90(a1, a2) > ROTATION_AXIS_TOL_RAD:
        return None, None, None

    if not allow_rotation:
        # 多趟模式的后续趟次：旋转框已经按自己那套合并过，不再交给主模式重复处理
        return None, None, "SKIP"

    return get_oriented_box(shape1, a1), get_oriented_box(shape2, a1), judge_mode


def get_common_rotation_axis(group_shapes):
    """组内所有框都是旋转框且主轴一致时返回公共主轴角，否则返回 None。"""
    axes = [_rotation_axis_radians(s) for s in group_shapes]
    if not axes or any(a is None for a in axes):
        return None
    if all(_angle_diff_mod90(a, axes[0]) <= ROTATION_AXIS_TOL_RAD for a in axes):
        return axes[0]
    return None


def build_merged_rotation_points(group_shapes):
    """生成合并后的旋转框点，返回 (points, direction)。

    主轴一致时沿自身坐标系做局部合并（宽高都是真实宽高，不会因倾斜被撑大）；
    方向不一致时退回最小面积外接矩形。
    """
    all_points = [p for s in group_shapes for p in (s.get("points") or [])]
    if not all_points:
        return [], 0.0

    axis = get_common_rotation_axis(group_shapes)
    if axis is not None:
        cos_a = math.cos(axis)
        sin_a = math.sin(axis)
        us = []
        vs = []
        for x, y in all_points:
            us.append(x * cos_a + y * sin_a)
            vs.append(-x * sin_a + y * cos_a)
        u0, u1 = min(us), max(us)
        v0, v1 = min(vs), max(vs)
        local_corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        points = []
        for u, v in local_corners:
            points.append([u * cos_a - v * sin_a, u * sin_a + v * cos_a])
        return points, axis % (2 * math.pi)

    center_x, center_y, width, height, mab_angle = get_mabr_from_points(all_points)
    cos_a = math.cos(mab_angle)
    sin_a = math.sin(mab_angle)
    half_w = width / 2.0
    half_h = height / 2.0
    corners = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
    points = []
    for dx, dy in corners:
        points.append([dx * cos_a - dy * sin_a + center_x, dx * sin_a + dy * cos_a + center_y])
    return points, mab_angle % (2 * math.pi)


def get_mabr_from_points(points):
    """
    Computes the Minimum Area Bounding Rectangle (MABR) for a set of 2D points.
    Returns: (center_x, center_y, width, height, angle_radians)
    """
    if len(points) <= 1:
        # Handle single point or empty list
        if not points: return 0, 0, 0, 0, 0
        p = points[0]
        return p[0], p[1], 0, 0, 0

    hull_points = convex_hull(points)
    if len(hull_points) <= 1:
        p = hull_points[0]
        return p[0], p[1], 0, 0, 0

    min_area = float('inf')
    mabr_params = None # (center_x, center_y, width, height, angle_radians)

    for i in range(len(hull_points)):
        p1 = hull_points[i]
        p2 = hull_points[(i + 1) % len(hull_points)]

        # Edge vector
        edge_vec = (p2[0] - p1[0], p2[1] - p1[1])
        edge_len = math.sqrt(edge_vec[0]**2 + edge_vec[1]**2)
        if edge_len == 0: continue

        # Normalized edge vector (axis of the potential MABR)
        axis = (edge_vec[0] / edge_len, edge_vec[1] / edge_len)
        # Perpendicular axis
        perp_axis = (-axis[1], axis[0])

        # Project all hull points onto both axes
        min_proj_axis = float('inf')
        max_proj_axis = float('-inf')
        min_proj_perp = float('inf')
        max_proj_perp = float('-inf')

        for p in hull_points:
            proj_axis = dot_product(p, axis)
            proj_perp = dot_product(p, perp_axis)

            min_proj_axis = min(min_proj_axis, proj_axis)
            max_proj_axis = max(max_proj_axis, proj_axis)
            min_proj_perp = min(min_proj_perp, proj_perp)
            max_proj_perp = max(max_proj_perp, proj_perp)

        width = max_proj_axis - min_proj_axis
        height = max_proj_perp - min_proj_perp
        area = width * height

        if area < min_area:
            min_area = area
            
            # Calculate angle of the MABR
            angle_radians = math.atan2(axis[1], axis[0])
            if angle_radians < 0: angle_radians += 2 * math.pi # Normalize to [0, 2*pi)

            # Calculate center of the MABR in the rotated coordinate system
            x_c_rot = min_proj_axis + width / 2
            y_c_rot = min_proj_perp + height / 2
            
            # Convert center back to original coordinate system (rotate by -angle_radians)
            center_orig_x = x_c_rot * math.cos(angle_radians) - y_c_rot * math.sin(angle_radians)
            center_orig_y = x_c_rot * math.sin(angle_radians) + y_c_rot * math.cos(angle_radians)

            mabr_params = (center_orig_x, center_orig_y, width, height, angle_radians)

    if mabr_params is None:
        # Fallback to AABB if MABR calculation fails (e.g., degenerate hull)
        x_coords = [p[0] for p in points]
        y_coords = [p[1] for p in points]
        x_min, y_min, x_max, y_max = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0
        width = x_max - x_min
        height = y_max - y_min
        angle_radians = 0.0
        return center_x, center_y, width, height, angle_radians

    return mabr_params

def get_merge_group_for_label(label, config):
    if not config.get("USE_SPECIFIC_MERGE_GROUPS", False):
        return -1
    for idx, group in enumerate(config.get("SPECIFIC_MERGE_GROUPS", [])):
        if label in group:
            return idx
    return -1

def can_labels_merge(label1, label2, config):
    if label1 in config.get("LABELS_TO_EXCLUDE_FROM_MERGE", set()) or label2 in config.get("LABELS_TO_EXCLUDE_FROM_MERGE", set()):
        return False

    if config.get("USE_SPECIFIC_MERGE_GROUPS", False):
        g1 = get_merge_group_for_label(label1, config)
        g2 = get_merge_group_for_label(label2, config)
        return g1 != -1 and g1 == g2

    if config.get("REQUIRE_SAME_LABEL", False):
        return label1 == label2
    return True


def merge_labels(label1, label2, strategy):
    if strategy == "FIRST":
        return label1
    elif strategy == "COMBINE":
        return label1 if label1 == label2 else f"{label1}+{label2}"
    elif strategy == "PREFER_NON_DEFAULT":
        default_labels = {"label", ""}
        if label1 in default_labels and label2 not in default_labels:
            return label2
        if label2 in default_labels and label1 not in default_labels:
            return label1
        return label1
    elif strategy == "PREFER_SHORTER":
        if label1 == label2:
            return label1
        return label1 if len(label1) <= len(label2) else label2
    else:
        return label1

def create_shape_from_box(box, shape1, shape2, config, output_shape_type="rectangle"):
    # 检查输入参数是否为None
    if shape1 is None or shape2 is None:
        raise ValueError("shape1 and shape2 cannot be None")

    new_shape = copy.deepcopy(shape1)
    x_min, y_min, x_max, y_max = box

    if output_shape_type == "rotation":
        all_points = shape1['points'] + shape2['points']
        center_x, center_y, width, height, mab_angle_radians = get_mabr_from_points(all_points)

        # Determine final angle: preserve angle if all input shapes have the same angle, else use MABR angle
        final_angle = mab_angle_radians
        if shape1.get('direction') == shape2.get('direction'):
            final_angle = shape1.get('direction', 0)

        # Calculate the four corner points of the rotated rectangle
        cos_angle = math.cos(final_angle)
        sin_angle = math.sin(final_angle)
        half_w = width / 2
        half_h = height / 2

        corners = [
            [-half_w, -half_h],  # Top-left relative to center
            [half_w, -half_h],   # Top-right relative to center
            [half_w, half_h],    # Bottom-right relative to center
            [-half_w, half_h]    # Bottom-left relative to center
        ]

        rotated_points = []
        for dx, dy in corners:
            rotated_x = dx * cos_angle - dy * sin_angle + center_x
            rotated_y = dx * sin_angle + dy * cos_angle + center_y
            rotated_points.append([rotated_x, rotated_y])

        new_shape['points'] = rotated_points
        new_shape['shape_type'] = 'rotation'
        new_shape['direction'] = final_angle
    else: # output_shape_type == "rectangle"
        # 普通矩形保持轴对齐
        new_shape['points'] = [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]
        new_shape['shape_type'] = 'rectangle'

    new_shape['label'] = merge_labels(shape1.get('label', ''), shape2.get('label', ''), config.get("LABEL_MERGE_STRATEGY", "FIRST"))

    # 合并文本内容 - 根据阅读方向决定合并顺序
    desc1 = shape1.get('description', '') or ''
    desc2 = shape2.get('description', '') or ''
    desc1 = desc1.strip() if desc1 else ''
    desc2 = desc2.strip() if desc2 else ''
    if desc1 and desc2:
        # 根据阅读方向合并文本
        reading_direction = config.get("READING_DIRECTION", "LTR")
        if reading_direction == "RTL":  # 从右到左（日文）
            # 比较x坐标，右边的文本在前
            box1 = get_bounding_box(shape1)
            box2 = get_bounding_box(shape2)
            if box1[0] > box2[0]:  # shape1在右边
                new_shape['description'] = desc1 + desc2
            else:  # shape2在右边
                new_shape['description'] = desc2 + desc1
        else:  # 从左到右（默认）
            # 比较x坐标，左边的文本在前
            box1 = get_bounding_box(shape1)
            box2 = get_bounding_box(shape2)
            if box1[0] < box2[0]:  # shape1在左边
                new_shape['description'] = desc1 + desc2
            else:  # shape2在左边
                new_shape['description'] = desc2 + desc1
    elif desc1:
        new_shape['description'] = desc1
    elif desc2:
        new_shape['description'] = desc2
    else:
        new_shape['description'] = ''

    return new_shape

def vertical_can_merge(box1, box2, params, advanced_options):
    eps = params.get("overlap_epsilon", 0.0)
    overlap_x = max(0.0, min(box1[2], box2[2]) - max(box1[0], box2[0]))
    overlap_x_adj = max(0.0, overlap_x + eps)
    width1 = max(0.0, box1[2] - box1[0])
    width2 = max(0.0, box2[2] - box2[0])
    min_width = max(1e-6, min(width1, width2))
    overlap_ratio_w = (overlap_x_adj / min_width) * 100.0
    vertical_gap = max(box1[1], box2[1]) - min(box1[3], box2[3])

    if advanced_options.get("debug_mode", False):
        print(f"      垂直判定: overlap_w={overlap_ratio_w:.2f}%, gap={vertical_gap:.3f}")

    if overlap_ratio_w < params["min_width_overlap_ratio"]:
        return False

    if advanced_options.get("allow_negative_gap", True):
        return vertical_gap <= params["max_vertical_gap"]
    else:
        return 0 <= vertical_gap <= params["max_vertical_gap"]

def horizontal_can_merge(box1, box2, params, advanced_options):
    eps = params.get("overlap_epsilon", 0.0)
    overlap_y = max(0.0, min(box1[3], box2[3]) - max(box1[1], box2[1]))
    overlap_y_adj = max(0.0, overlap_y + eps)
    height1 = max(0.0, box1[3] - box1[1])
    height2 = max(0.0, box2[3] - box2[1])
    min_height = max(1e-6, min(height1, height2))
    overlap_ratio_h = (overlap_y_adj / min_height) * 100.0
    horizontal_gap = max(box1[0], box2[0]) - min(box1[2], box2[2])

    if advanced_options.get("debug_mode", False):
        print(f"      水平判定: overlap_h={overlap_ratio_h:.2f}%, gap={horizontal_gap:.3f}")

    if overlap_ratio_h < params["min_height_overlap_ratio"]:
        return False

    if advanced_options.get("allow_negative_gap", True):
        return horizontal_gap <= params["max_horizontal_gap"]
    else:
        return 0 <= horizontal_gap <= params["max_horizontal_gap"]

def get_shape_fg_color(shape):
    """读取 shape 的文字颜色 (attributes.fg)，缺失或格式非法时返回 None"""
    attrs = shape.get("attributes") or {}
    fg = attrs.get("fg")
    if isinstance(fg, (list, tuple)) and len(fg) == 3:
        try:
            return [int(c) for c in fg]
        except (TypeError, ValueError):
            return None
    return None

def _rgb_chroma(rgb):
    """绝对饱和度 = 最大通道 - 最小通道 (0-255)，用于判断是否灰/黑/白"""
    return max(rgb) - min(rgb)

def _rgb_hue(rgb):
    """返回 RGB 的色相角 (0-360)。灰/黑色相无意义，调用前应先确认是有色。"""
    r, g, b = [c / 255.0 for c in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d == 0:
        return 0.0
    if mx == r:
        h = (g - b) / d + (6.0 if g < b else 0.0)
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    return h * 60.0

def colors_can_merge(shape1, shape2, config):
    """按文字颜色判断两个框是否允许合并。
    - 灰/黑/白（绝对饱和度低）彼此视为同色，可互相合并；
    - 彩色与彩色按色相角差异判定；
    - 灰与彩色不合并；
    - 无颜色信息的框归入黑色组（灰/黑/白）。"""
    if not config.get("MERGE_BY_COLOR", False):
        return True

    c1 = get_shape_fg_color(shape1)
    c2 = get_shape_fg_color(shape2)
    # 无颜色信息的框归入黑组（视为纯黑，饱和度 0，属于灰/黑/白组）
    if c1 is None:
        c1 = [0, 0, 0]
    if c2 is None:
        c2 = [0, 0, 0]

    gray_threshold = config.get("COLOR_GRAY_THRESHOLD", 40)
    hue_tolerance = config.get("COLOR_MATCH_TOLERANCE", 30)

    is_gray1 = _rgb_chroma(c1) <= gray_threshold
    is_gray2 = _rgb_chroma(c2) <= gray_threshold

    if is_gray1 or is_gray2:
        return is_gray1 and is_gray2

    dh = abs(_rgb_hue(c1) - _rgb_hue(c2))
    dh = min(dh, 360.0 - dh)
    return dh <= hue_tolerance

def can_merge_shapes(shape1, shape2, mode, config, allow_rotation=True):
    if not can_labels_merge(shape1.get('label', ''), shape2.get('label', ''), config):
        if config.get("ADVANCED_MERGE_OPTIONS", {}).get("debug_mode", False):
            print(f"    跳过: 标签规则不允许 -> {shape1.get('label','')} vs {shape2.get('label','')}")
        return False

    if not colors_can_merge(shape1, shape2, config):
        if config.get("ADVANCED_MERGE_OPTIONS", {}).get("debug_mode", False):
            print(f"    跳过: 文字颜色不同 -> {get_shape_fg_color(shape1)} vs {get_shape_fg_color(shape2)}")
        return False

    # 倾斜的旋转框走自己那套方向和判定；其余框走普通矩形的合并模式
    rot_box1, rot_box2, rot_mode = get_rotation_judge_boxes(shape1, shape2, config, mode, allow_rotation)
    if rot_mode == "SKIP":
        return False
    if rot_mode is not None:
        box1, box2, mode = rot_box1, rot_box2, rot_mode
    else:
        box1, box2 = get_bounding_box(shape1), get_bounding_box(shape2)

    if mode == "VERTICAL":
        return vertical_can_merge(box1, box2, config.get("VERTICAL_MERGE_PARAMS", {}), config.get("ADVANCED_MERGE_OPTIONS", {}))
    elif mode == "HORIZONTAL":
        return horizontal_can_merge(box1, box2, config.get("HORIZONTAL_MERGE_PARAMS", {}), config.get("ADVANCED_MERGE_OPTIONS", {}))
    return False

def perform_merge(shapes, mode, config, allow_rotation=True):
    # 过滤掉None值
    shapes = [shape for shape in shapes if shape is not None]

    output_shape_type = config.get("OUTPUT_SHAPE_TYPE", "rectangle")
    
    # 分离出匹配类型和不匹配类型的框
    shapes_to_merge = [s for s in shapes if s.get("shape_type") == output_shape_type]
    shapes_to_keep = [s for s in shapes if s.get("shape_type") != output_shape_type]

    if not shapes_to_merge:
        return shapes, 0, []  # 没有可合并的框，返回原始列表

    # Use a Disjoint Set Union (DSU) data structure
    parent = list(range(len(shapes_to_merge)))
    def find(i):
        if parent[i] == i:
            return i
        parent[i] = find(parent[i])
        return parent[i]

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_j] = root_i
            return True
        return False

    # Build the graph of mergeable shapes
    for i in range(len(shapes_to_merge)):
        for j in range(i + 1, len(shapes_to_merge)):
            if find(i) != find(j):
                if can_merge_shapes(shapes_to_merge[i], shapes_to_merge[j], mode, config, allow_rotation):
                    union(i, j)

    # Group shapes by their root parent
    groups = {}
    for i in range(len(shapes_to_merge)):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(i)

    # Merge shapes in each group
    final_shapes = []
    total_merge_count = 0
    merge_details = []  # 收集合并详情
    
    for root_index in groups:
        indices = groups[root_index]
        if len(indices) == 1:
            final_shapes.append(shapes_to_merge[indices[0]])
        else:
            group_shapes = [shapes_to_merge[i] for i in indices]
            
            # 收集被合并的标签
            merged_labels = [s.get('label', '未命名') for s in group_shapes]
            label_counts = {}
            for label in merged_labels:
                label_counts[label] = label_counts.get(label, 0) + 1
            
            # 格式化标签信息
            label_info = ", ".join([f"{label}×{count}" if count > 1 else label 
                                   for label, count in label_counts.items()])
            
            # --- Start of new group merge logic ---

            # Determine the final label for the group first
            final_label = ''
            if group_shapes:
                # The sorting for label merging itself doesn't matter, so we can pre-calculate the final label
                temp_label = group_shapes[0].get('label', '')
                for i in range(1, len(group_shapes)):
                    temp_label = merge_labels(temp_label, group_shapes[i].get('label', ''), config.get("LABEL_MERGE_STRATEGY", "FIRST"))
                final_label = temp_label

            # 记录合并详情
            merge_details.append(f"    {label_info} → {final_label}")

            # Determine reading direction based on the final label
            per_label_directions = config.get("PER_LABEL_DIRECTIONS", {})
            default_direction = config.get("READING_DIRECTION", "LTR")
            reading_direction = per_label_directions.get(final_label, default_direction)

            # Sort shapes based on the determined reading direction to merge descriptions correctly
            if reading_direction == "RTL":  # Right-to-Left
                group_shapes.sort(key=lambda s: get_bounding_box(s)[0], reverse=True)
            elif reading_direction == "TTB":  # Top-to-Bottom
                group_shapes.sort(key=lambda s: get_bounding_box(s)[1])
            else:  # "LTR" (Left-to-Right)
                group_shapes.sort(key=lambda s: get_bounding_box(s)[0])

            # Merge descriptions and labels from the sorted group
            final_description = "\n".join(s.get('description', '').strip() for s in group_shapes if s.get('description'))
            
            # The final_label is already calculated

            # Collect all points from all shapes in the group
            all_points = [p for shape in group_shapes for p in shape['points']]
            if not all_points:
                continue

            # Create the new merged shape from scratch
            merged_shape = copy.deepcopy(group_shapes[0]) # Use first shape as a template for flags etc.
            merged_shape['label'] = final_label
            merged_shape['description'] = final_description

            # 保存每个原始框的文字和包围盒，供画布保留文字层渲染（不重新排版）
            merged_texts = [
                {"text": (s.get("description") or "").strip(), "box": get_bounding_box(s)}
                for s in group_shapes
                if (s.get("description") or "").strip()
            ]
            if merged_texts:
                _attrs = dict(merged_shape.get("attributes") or {})
                _attrs["merged_texts"] = merged_texts
                merged_shape["attributes"] = _attrs

            if output_shape_type == "rotation":
                # 旋转框合并：同向时沿自身主轴做局部合并，不同向时退回最小面积外接矩形
                rotated_points, final_angle = build_merged_rotation_points(group_shapes)
                merged_shape['points'] = rotated_points
                merged_shape['shape_type'] = 'rotation'
                merged_shape['direction'] = final_angle
            else:  # "rectangle"
                x_coords = [p[0] for p in all_points]
                y_coords = [p[1] for p in all_points]
                merged_box = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
                merged_shape['points'] = [[merged_box[0], merged_box[1]], [merged_box[2], merged_box[1]], [merged_box[2], merged_box[3]], [merged_box[0], merged_box[3]]]
                merged_shape['shape_type'] = 'rectangle'
                if 'direction' in merged_shape:
                    merged_shape.pop('direction', None)
            
            final_shapes.append(merged_shape)
            total_merge_count += len(group_shapes) - 1
            
            # --- End of new group merge logic ---

    # 把不参与合并的框加回去
    final_shapes.extend(shapes_to_keep)

    return final_shapes, total_merge_count, merge_details

def get_merge_edge_metrics(shape1, shape2, mode, config, allow_rotation=True):
    """计算两个可合并框之间的方向/间隙距离/重叠率，供预览标注使用。"""
    rot_box1, rot_box2, rot_mode = get_rotation_judge_boxes(shape1, shape2, config, mode, allow_rotation)
    if rot_mode is not None:
        box1, box2, mode = rot_box1, rot_box2, rot_mode
    else:
        box1, box2 = get_bounding_box(shape1), get_bounding_box(shape2)
    if mode == "VERTICAL":
        params = config.get("VERTICAL_MERGE_PARAMS", {})
        eps = params.get("overlap_epsilon", 0.0)
        overlap = max(0.0, min(box1[2], box2[2]) - max(box1[0], box2[0]))
        overlap_adj = max(0.0, overlap + eps)
        min_width = max(1e-6, min(box1[2] - box1[0], box2[2] - box2[0]))
        ratio = (overlap_adj / min_width) * 100.0
        gap = max(box1[1], box2[1]) - min(box1[3], box2[3])
        return "上下", gap, ratio
    elif mode == "HORIZONTAL":
        params = config.get("HORIZONTAL_MERGE_PARAMS", {})
        eps = params.get("overlap_epsilon", 0.0)
        overlap = max(0.0, min(box1[3], box2[3]) - max(box1[1], box2[1]))
        overlap_adj = max(0.0, overlap + eps)
        min_height = max(1e-6, min(box1[3] - box1[1], box2[3] - box2[1]))
        ratio = (overlap_adj / min_height) * 100.0
        gap = max(box1[0], box2[0]) - min(box1[2], box2[2])
        return "左右", gap, ratio
    return "", 0.0, 0.0

def _node_as_shape(node):
    """把预览节点还原成一个 shape 参与判定。旋转节点保留旋转属性，避免退化成正交矩形。"""
    if node.get("repr") is not None:
        return node["repr"]
    box = node["box"]
    return {
        "label": node["label"],
        "attributes": node["attributes"],
        "points": [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
        "shape_type": "rectangle",
    }


def _build_repr_for_group(group_shapes):
    """为已折叠的节点构造代表框：同向旋转组用局部合并结果，其他用轴对齐包围盒。"""
    base = copy.deepcopy(group_shapes[0])
    if get_common_rotation_axis(group_shapes) is not None:
        points, direction = build_merged_rotation_points(group_shapes)
        base["points"] = points
        base["shape_type"] = "rotation"
        base["direction"] = direction
        return base

    boxes = [get_bounding_box(s) for s in group_shapes]
    box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
           max(b[2] for b in boxes), max(b[3] for b in boxes)]
    base["points"] = [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]
    base["shape_type"] = "rectangle"
    base.pop("direction", None)
    return base

def analyze_merge(shapes, config, merge_all=False):
    """预览用：不写文件、不实际合并，返回 (groups, edges)。

    groups: 最终合并组，每组是若干原始 shape 组成的列表（组内会合并成一个框）。
    edges:  直接合并边列表，每项 (box_a, box_b, direction, gap, overlap_ratio)，
            box_a/box_b 为该边两端的矩形 [x_min, y_min, x_max, y_max]。
    merge_all: 为 True 时不再按 OUTPUT_SHAPE_TYPE 过滤，所有传入的 shape 都参与
            分组（合并框内 mask 时用，传入的是纯框列表）。
    """
    shapes = [s for s in shapes if s is not None]
    if merge_all:
        mergeable = list(shapes)
        non_mergeable = []
    else:
        output_shape_type = config.get("OUTPUT_SHAPE_TYPE", "rectangle")
        mergeable = [s for s in shapes if s.get("shape_type") == output_shape_type]
        non_mergeable = [s for s in shapes if s.get("shape_type") != output_shape_type]

    mode = config.get("MERGE_MODE", "NONE")
    if not mergeable or (mode == "NONE" and get_rotation_merge_setting(config) == "SAME_AS_MAIN"):
        return [[s] for s in shapes], []

    # 初始节点：每个框一个节点
    nodes = []
    for s in mergeable:
        box = get_bounding_box(s)
        nodes.append({
            "shapes": [s],
            "box": box,
            "label": s.get("label", ""),
            "attributes": s.get("attributes"),
            "repr": s,
        })

    edges = []

    if mode == "VERTICAL":
        passes = ["VERTICAL"]
    elif mode == "HORIZONTAL":
        passes = ["HORIZONTAL"]
    elif mode == "VERTICAL_THEN_HORIZONTAL":
        passes = ["VERTICAL", "HORIZONTAL"]
    elif mode == "HORIZONTAL_THEN_VERTICAL":
        passes = ["HORIZONTAL", "VERTICAL"]
    else:
        # 主模式为「无」：仍需跑一趟，让倾斜旋转框按自己那套设置合并
        passes = ["NONE"]

    for pass_index, m in enumerate(passes):
        if len(nodes) <= 1:
            break
        # 旋转框按自己那套方向合并，只在第一趟生效，避免多趟模式里被重复合并
        allow_rotation = pass_index == 0
        n = len(nodes)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i, j):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
                return True
            return False

        for i in range(n):
            for j in range(i + 1, n):
                if find(i) == find(j):
                    continue
                sa = _node_as_shape(nodes[i])
                sb = _node_as_shape(nodes[j])
                if can_merge_shapes(sa, sb, m, config, allow_rotation):
                    direction, gap, overlap = get_merge_edge_metrics(sa, sb, m, config, allow_rotation)
                    edges.append((list(nodes[i]["box"]), list(nodes[j]["box"]), direction, gap, overlap))
                    union(i, j)

        # 折叠本趟各合并组为单个节点，供下一趟使用
        groups_map = {}
        for i in range(n):
            groups_map.setdefault(find(i), []).append(i)

        new_nodes = []
        for idxs in groups_map.values():
            if len(idxs) == 1:
                new_nodes.append(nodes[idxs[0]])
                continue
            merged_shapes = []
            boxes = []
            for i in idxs:
                merged_shapes.extend(nodes[i]["shapes"])
                boxes.append(nodes[i]["box"])
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes),
                   max(b[2] for b in boxes), max(b[3] for b in boxes)]
            label = nodes[idxs[0]]["label"]
            for i in idxs[1:]:
                label = merge_labels(label, nodes[i]["label"], config.get("LABEL_MERGE_STRATEGY", "FIRST"))
            new_nodes.append({
                "shapes": merged_shapes,
                "box": box,
                "label": label,
                "attributes": nodes[idxs[0]]["attributes"],
                "repr": _build_repr_for_group(merged_shapes),
            })
        nodes = new_nodes

    groups = [nd["shapes"] for nd in nodes]
    for s in non_mergeable:
        groups.append([s])

    return groups, edges

def _mask_polygon_to_mask(points, height, width):
    """把多边形点栅格化成整图掩膜。与画布融合模式同一套逻辑。"""
    import numpy as np
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [pts], 255)
    return mask


def get_mask_merge_gap(config, rotation_active=False):
    """合并多边形允许的间距（像素）：只取当前生效模式的间隙设置。

    没有旋转框时，旋转框合并模式不参与，避免横排参数串到垂直合并里。
    """
    def _read(params, key):
        try:
            return int(params.get(key, 10))
        except (TypeError, ValueError):
            return 10

    h_gap = _read(config.get("HORIZONTAL_MERGE_PARAMS", {}), "max_horizontal_gap")
    v_gap = _read(config.get("VERTICAL_MERGE_PARAMS", {}), "max_vertical_gap")
    mode = config.get("MERGE_MODE", "NONE")
    rot_mode = get_rotation_merge_setting(config)

    directions = set()
    if mode in ("HORIZONTAL", "HORIZONTAL_THEN_VERTICAL", "VERTICAL_THEN_HORIZONTAL"):
        directions.add("H")
    if mode in ("VERTICAL", "HORIZONTAL_THEN_VERTICAL", "VERTICAL_THEN_HORIZONTAL"):
        directions.add("V")
    if rotation_active and rot_mode in ("HORIZONTAL", "VERTICAL"):
        directions.add("H" if rot_mode == "HORIZONTAL" else "V")
    if not directions:
        directions = {"H", "V"}

    gaps = []
    if "H" in directions:
        gaps.append(h_gap)
    if "V" in directions:
        gaps.append(v_gap)
    return max(0, max(gaps))


def _merge_masks_fusion(points_list, height, width, gap, axis=0.0):
    """按间距把多片 mask 沿字排列方向串起来；只返回至少两片相连的结果。

    每项为 (点列表, 原始下标列表)。核是顺着主轴的长条，只沿字方向连通，
    不会把上下相邻几行串成一片。
    """
    import numpy as np
    import cv2

    valid = [(i, pts) for i, pts in enumerate(points_list) if len(pts) >= 3]
    if len(valid) < 2:
        return []

    cos_a, sin_a = math.cos(axis), math.sin(axis)

    def to_local(p):
        x, y = p
        return x * cos_a + y * sin_a, -x * sin_a + y * cos_a

    def to_global(u, v):
        return u * cos_a - v * sin_a, u * sin_a + v * cos_a

    local_sets = [[to_local(p) for p in pts] for _, pts in valid]
    us = [q[0] for pts in local_sets for q in pts]
    vs = [q[1] for pts in local_sets for q in pts]
    u0, v0 = int(math.floor(min(us))) - 2, int(math.floor(min(vs))) - 2
    u1, v1 = int(math.ceil(max(us))) + 3, int(math.ceil(max(vs))) + 3
    pw, ph = u1 - u0, v1 - v0
    if pw <= 0 or ph <= 0:
        return []

    mask = np.zeros((ph, pw), dtype=np.uint8)
    reps = {}
    for (i, _), pts in zip(valid, local_sets):
        arr = np.array(
            [[u - u0, v - v0] for u, v in pts], dtype=np.int32
        ).reshape((-1, 1, 2))
        one = np.zeros((ph, pw), dtype=np.uint8)
        cv2.fillPoly(one, [arr], 255)
        mask = np.maximum(mask, one)
        # 多边形质心可能落在字的空心处，取该片 mask 内真实像素作代表点
        ys, xs = np.where(one > 0)
        if len(xs):
            reps[i] = (int(xs[0]), int(ys[0]))

    # 只补两块之间那段缝隙，不对原 mask 做膨胀+腐蚀，
    # 否则文字的坑洼边缘会被磨平、轮廓全变。
    gap_px = max(0, int(gap))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (gap_px + 1, 5)
    )
    for _ in range(len(valid)):
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        comp_ids = sorted(set(
            int(labels[y, x]) for x, y in reps.values()
            if 0 <= x < pw and 0 <= y < ph and labels[y, x] > 0
        ))
        if len(comp_ids) <= 1:
            break

        bounds = {}
        for lab in comp_ids:
            ys, xs = np.where(labels == lab)
            bounds[lab] = (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max()))

        # 每轮每块只膨胀一次，避免两两膨胀造成输入间距时卡死
        dilated = {
            lab: cv2.dilate((labels == lab).astype(np.uint8), kernel)
            for lab in comp_ids
        }
        bridge = np.zeros_like(mask)
        found = False
        for ai in range(len(comp_ids)):
            for bi in range(ai + 1, len(comp_ids)):
                la, lb = comp_ids[ai], comp_ids[bi]
                ua0, ua1, va0, va1 = bounds[la]
                ub0, ub1, vb0, vb1 = bounds[lb]
                # 沿字方向的边缘间距才受间距设置限制；
                # 另一方向错开的相邻列（边缘无重叠）直接排除
                u_gap = max(ua0 - ub1, ub0 - ua1, 0)
                v_gap = max(va0 - vb1, vb0 - va1, 0)
                if u_gap > gap_px or v_gap > 6:
                    continue
                bridge = np.maximum(bridge, np.minimum(dilated[la], dilated[lb]))
                found = True
        if not found:
            break
        mask = np.maximum(mask, bridge)

    count, labels = cv2.connectedComponents(mask, connectivity=8)
    members = {}
    for i, (ix, iy) in reps.items():
        if 0 <= ix < pw and 0 <= iy < ph:
            lab = int(labels[iy, ix])
            if lab > 0:
                members.setdefault(lab, []).append(i)

    results = []
    for lab, mem in members.items():
        if len(mem) < 2:
            continue
        component = ((labels == lab) & (mask > 0)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            if len(contour) < 3:
                continue
            results.append((
                [
                    (float(x), float(y))
                    for x, y in (
                        to_global(px + u0, py + v0)
                        for px, py in contour.reshape(-1, 2)
                    )
                ],
                mem,
            ))
    return results


def _point_in_shape(point, shape):
    """点是否落在框内；旋转框按自身方向判断，避免斜框外接矩形互相串。"""
    x, y = point
    axis = _rotation_axis_radians(shape)
    if axis is not None:
        u0, v0, u1, v1 = get_oriented_box(shape, axis)
        cos_a, sin_a = math.cos(axis), math.sin(axis)
        u = x * cos_a + y * sin_a
        v = -x * sin_a + y * cos_a
        return u0 <= u <= u1 and v0 <= v <= v1
    x1, y1, x2, y2 = get_bounding_box(shape)
    return x1 <= x <= x2 and y1 <= y <= y2


def plan_mask_merge(shapes, config, height=0, width=0):
    """合并多边形的统一规划：框分组 + mask 归属 + 按间距连通的结果。

    预览和实际写入都用这一份结果，保证参数调整后两边一致。
    返回 (groups, group_of_mask, fused, boxes, masks, edges)。
    """
    masks = [s for s in shapes if s.get("shape_type") == "polygon"]
    boxes = [s for s in shapes if s.get("shape_type") != "polygon"]
    if not masks or not boxes:
        return [], {}, [], boxes, masks, []

    # 掩膜按框的合并模式分组：同一列/同一行且真正有重叠的框才并组，
    # 重叠为 0 的相邻列强行排除，避免跨列连成一片。
    poly_config = dict(config)
    poly_config["HORIZONTAL_MERGE_PARAMS"] = dict(config.get("HORIZONTAL_MERGE_PARAMS", {}))
    poly_config["VERTICAL_MERGE_PARAMS"] = dict(config.get("VERTICAL_MERGE_PARAMS", {}))
    allow_cross_box = config.get("ADVANCED_MERGE_OPTIONS", {}).get("allow_cross_box", False)
    min_overlap = 0 if allow_cross_box else 1
    poly_config["HORIZONTAL_MERGE_PARAMS"]["min_height_overlap_ratio"] = max(
        min_overlap, poly_config["HORIZONTAL_MERGE_PARAMS"].get("min_height_overlap_ratio", 0)
    )
    poly_config["VERTICAL_MERGE_PARAMS"]["min_width_overlap_ratio"] = max(
        min_overlap, poly_config["VERTICAL_MERGE_PARAMS"].get("min_width_overlap_ratio", 0)
    )
    groups, edges = analyze_merge(boxes, poly_config, merge_all=True)

    group_of_mask = {}
    for gi, group in enumerate(groups):
        for mi, mask in enumerate(masks):
            if mi in group_of_mask:
                continue
            pts = mask.get("points") or []
            if len(pts) < 3:
                continue
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            if any(_point_in_shape((cx, cy), box) for box in group):
                group_of_mask[mi] = gi

    if not height or not width:
        all_pts = [p for s in shapes for p in (s.get("points") or [])]
        if not all_pts:
            return groups, group_of_mask, [], boxes, masks, edges
        height = int(max(p[1] for p in all_pts)) + 1
        width = int(max(p[0] for p in all_pts)) + 1

    fused = []
    for gi, group in enumerate(groups):
        idxs = [mi for mi, g in group_of_mask.items() if g == gi]
        if len(idxs) < 2:
            continue
        points_list = [masks[mi].get("points") for mi in idxs]

        has_rotation = any(b.get("shape_type") == "rotation" for b in group)
        gap = get_mask_merge_gap(config, has_rotation)
        axis = None
        if has_rotation:
            # 旋转框里的掩膜：沿旋转框自身方向，方向由旋转框合并模式决定
            for box in group:
                a = _rotation_axis_radians(box)
                if a is not None:
                    axis = a
                    break
            if axis is not None:
                rot_mode = get_rotation_merge_setting(config)
                if rot_mode == "SAME_AS_MAIN":
                    rot_mode = config.get("MERGE_MODE", "HORIZONTAL")
                if rot_mode == "VERTICAL":
                    axis += math.pi / 2
        if axis is None:
            # 普通水平矩形里的掩膜：按主合并模式走
            mode = config.get("MERGE_MODE", "NONE")
            if mode == "VERTICAL":
                axis = math.pi / 2
            elif mode == "HORIZONTAL":
                axis = 0.0
            else:
                x1, y1, x2, y2 = get_bounding_box(group[0])
                axis = math.pi / 2 if (y2 - y1) > (x2 - x1) else 0.0
        for points, members in _merge_masks_fusion(points_list, height, width, gap, axis):
            fused.append({
                "points": points,
                "members": [idxs[i] for i in members],
                "group": gi,
            })

    return groups, group_of_mask, fused, boxes, masks, edges


def process_mask_merge(file_path, config):
    """合并多边形：只合并框内的 mask，框本身不动。

    按「水平框合并模式 + 旋转框合并模式」把框分组，每组框内的所有 mask
    用融合模式合成一片。同一片 mask 只归属一个组。
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        return False, f"读取文件失败: {e}", "读取失败"

    if 'shapes' not in data or not data['shapes']:
        return False, "文件中无标注框", "页面上未检出标签"

    shapes = data['shapes']
    masks = [s for s in shapes if s.get('shape_type') == 'polygon']
    if not masks:
        return False, "文件中无 mask 多边形", "页面上未检出 mask"

    # 分组用的框：所有非 mask 的框（矩形 / 旋转矩形都算），按现有合并模式分组
    boxes = [s for s in shapes if s.get('shape_type') != 'polygon']
    if not boxes:
        return False, "文件中无文字框", "页面上未检出文字框"

    mode = config.get("MERGE_MODE", "NONE")
    if mode == "NONE" and get_rotation_merge_setting(config) == "SAME_AS_MAIN":
        return False, "合并模式为NONE", "合并模式错误"

    height = int(data.get('imageHeight') or 0)
    width = int(data.get('imageWidth') or 0)
    groups, group_of_mask, fused, boxes, masks, _ = plan_mask_merge(
        shapes, config, height, width
    )

    # 先放所有框，框原样不动
    final_shapes = copy.deepcopy(boxes)
    merged_count = 0
    detail_lines = []

    # 按每组连通结果生成新 mask；不在间距内的 mask 原样保留
    used = set()
    for item in fused:
        members = item["members"]
        used.update(members)
        new_mask = copy.deepcopy(masks[members[0]])
        new_mask['points'] = [[float(x), float(y)] for x, y in item["points"]]
        final_shapes.append(new_mask)
        merged_count += len(members) - 1
        detail_lines.append(f"  组{item['group'] + 1}: {len(members)}片mask → 1片")

    for mi, mask in enumerate(masks):
        if mi not in used:
            final_shapes.append(copy.deepcopy(mask))

    if merged_count == 0:
        return False, "未发生任何掩膜合并", "页面上未检出符合的 mask"

    data['shapes'] = final_shapes
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as e:
        return False, f"写入文件失败: {e}", "写入失败"

    message_lines = [f"  {len(masks)}片mask → {len(masks) - merged_count}片"]
    message_lines.extend(detail_lines)
    return True, "\n".join(message_lines), ""


def process_file(file_path, config):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        return False, f"读取文件失败: {e}", "读取失败"

    if 'shapes' not in data or not data['shapes']:
        return False, "文件中无标注框", "页面上未检出标签"

    initial_shapes = copy.deepcopy(data['shapes'])
    initial_count = len(initial_shapes)

    # 合并多边形：只合并框内的 mask，框本身不动
    if config.get("OUTPUT_SHAPE_TYPE") == "polygon":
        return process_mask_merge(file_path, config)

    mode = config.get("MERGE_MODE", "NONE")
    if mode == "NONE" and get_rotation_merge_setting(config) == "SAME_AS_MAIN":
        return False, "合并模式为NONE", "合并模式错误"

    all_merge_details = []  # 收集所有合并详情
    total_merged = 0
    
    if mode == "VERTICAL":
        final_shapes, count, details = perform_merge(initial_shapes, "VERTICAL", config)
        total_merged += count
        all_merge_details.extend(details)
    elif mode == "HORIZONTAL":
        final_shapes, count, details = perform_merge(initial_shapes, "HORIZONTAL", config)
        total_merged += count
        all_merge_details.extend(details)
    elif mode == "VERTICAL_THEN_HORIZONTAL":
        temp, count1, details1 = perform_merge(initial_shapes, "VERTICAL", config, True)
        final_shapes, count2, details2 = perform_merge(temp, "HORIZONTAL", config, False)
        total_merged += (count1 + count2)
        all_merge_details.extend(details1)
        all_merge_details.extend(details2)
    elif mode == "HORIZONTAL_THEN_VERTICAL":
        temp, count1, details1 = perform_merge(initial_shapes, "HORIZONTAL", config, True)
        final_shapes, count2, details2 = perform_merge(temp, "VERTICAL", config, False)
        total_merged += (count1 + count2)
        all_merge_details.extend(details1)
        all_merge_details.extend(details2)
    else:
        # 主合并模式为「无」时，倾斜旋转框仍按它自己那套设置合并
        final_shapes, count, details = perform_merge(initial_shapes, "NONE", config, True)
        total_merged += count
        all_merge_details.extend(details)

    if total_merged == 0:
        return False, "未发生任何合并", "页面上未检出符合的标签"

    data['shapes'] = final_shapes
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        # 构建详细消息
        final_count = len(final_shapes)
        message_lines = [f"  {initial_count}个框 → {final_count}个框"]
        message_lines.extend(all_merge_details)
        
        return True, "\n".join(message_lines), ""
    except Exception as e:
        return False, f"写入文件失败: {e}", "写入失败"
