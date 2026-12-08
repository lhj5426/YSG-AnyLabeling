import os
import os.path as osp
import cv2
import json
import jsonlines
import json_repair
import math
import random
import re
import shutil
import uuid
import yaml
import pathlib
import configparser
import numpy as np
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET

from PIL import Image
from datetime import date
from itertools import chain

from anylabeling.app_info import __version__
from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils.shape import rectangle_from_diagonal
from anylabeling.views.labeling.utils.general import is_possible_rectangle


class LabelConverter:
    def __init__(self, classes_file=None, pose_cfg_file=None):
        self.classes = []
        self.yolo_skipped_unknown_label_files = {}
        self.yolo_skipped_unknown_label_details = {}
        if classes_file:
            # utf-8-sig：吃掉 Windows 记事本存 classes.txt 时带的 BOM，
            # 否则第一个类名会变成 '\ufeffxxx'，导出后类别对不上
            with open(classes_file, "r", encoding="utf-8-sig") as f:
                self.classes = f.read().splitlines()
            logger.info(f"Loading classes: {self.classes}")
        self.pose_classes = {}
        if pose_cfg_file:
            with open(pose_cfg_file, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                self.has_visible = data["has_visible"]
                for class_name, keypoint_name in data["classes"].items():
                    self.pose_classes[class_name] = keypoint_name
                self.classes = list(self.pose_classes.keys())
            logger.info(f"Loading pose classes: {self.pose_classes}")

    def _yolo_class_index(self, label, input_file):
        if label in self.classes:
            return self.classes.index(label)
        label = label or "(empty)"
        self.yolo_skipped_unknown_label_files.setdefault(label, set()).add(
            input_file
        )
        file_counts = self.yolo_skipped_unknown_label_details.setdefault(
            input_file, {}
        )
        file_counts[label] = file_counts.get(label, 0) + 1
        logger.warning(
            f"YOLO export skipped unknown label '{label}' in {input_file}."
        )
        return None

    def yolo_skipped_unknown_labels_text(self):
        if not self.yolo_skipped_unknown_label_files:
            return ""
        summary = ", ".join(
            f"{label} x{len(files)}页"
            for label, files in sorted(
                self.yolo_skipped_unknown_label_files.items()
            )
        )
        return f"\n\n未导出的未知标签: {summary}"

    def yolo_skipped_unknown_labels_details(self):
        if not self.yolo_skipped_unknown_label_details:
            return ""
        lines = []
        for input_file, label_counts in sorted(
            self.yolo_skipped_unknown_label_details.items()
        ):
            labels = ", ".join(
                f"{label} x{count}"
                for label, count in sorted(label_counts.items())
            )
            lines.append(f"{osp.basename(input_file)}: {labels}")
        return "\n".join(lines)


    def reset(self):
        self.custom_data = dict(
            version=__version__,
            flags={},
            shapes=[],
            imagePath="",
            imageData=None,
            imageHeight=-1,
            imageWidth=-1,
        )

    @staticmethod
    def calculate_rotation_theta(points):
        x1, y1 = points[0]
        x2, y2 = points[1]

        # Calculate one of the diagonal vectors (after rotation)
        diagonal_vector_x = x2 - x1
        diagonal_vector_y = y2 - y1

        # Calculate the rotation angle in radians
        rotation_angle = math.atan2(diagonal_vector_y, diagonal_vector_x)

        # Convert radians to degrees
        rotation_angle_degrees = math.degrees(rotation_angle)

        if rotation_angle_degrees < 0:
            rotation_angle_degrees += 360

        return rotation_angle_degrees / 360 * (2 * math.pi)

    @staticmethod
    def calculate_polygon_area(segmentations):
        """Calculates the total area of polygons by rasterizing them onto a mask
        and counting the pixels, aligning with pycocotools.mask.area.

        Args:
            segmentations: A list where each element is a list of coordinates
                        representing a polygon (e.g., [x1, y1, x2, y2, ...]).

        Returns:
            The total area (pixel count) of all polygons in the list as a float.
            Returns 0.0 if the input is empty or contains only invalid polygons.
        """
        if not segmentations:
            return 0.0

        all_points = []
        valid_segmentations = []
        for seg in segmentations:
            if isinstance(seg, list) and len(seg) >= 6 and len(seg) % 2 == 0:
                points = np.array(seg).reshape(-1, 2)
                all_points.extend(points.tolist())
                valid_segmentations.append(points)

        if not all_points:
            return 0.0

        all_points_np = np.array(all_points)
        min_x, min_y = np.min(all_points_np, axis=0)
        max_x, max_y = np.max(all_points_np, axis=0)

        # Determine mask dimensions and offset
        # Use ceil/floor to ensure the mask covers the entire
        # integer pixel grid spanned by the points
        offset_x = -math.floor(min_x)
        offset_y = -math.floor(min_y)
        height = int(math.ceil(max_y) - math.floor(min_y))
        width = int(math.ceil(max_x) - math.floor(min_x))

        # Ensure width and height are at least 1
        height = max(1, height)
        width = max(1, width)

        mask = np.zeros((height, width), dtype=np.uint8)

        for points in valid_segmentations:
            shifted_points = np.copy(points)
            shifted_points[:, 0] += offset_x
            shifted_points[:, 1] += offset_y
            # Use rounding instead of truncation for potentially better alignment
            points_int = np.round(shifted_points).astype(np.int32)

            cv2.fillPoly(mask, [points_int], 1)

        # Area is the sum of pixels in the mask
        total_area = np.sum(mask)

        return float(total_area)

    @staticmethod
    def get_image_size(image_file):
        with Image.open(image_file) as img:
            width, height = img.size
            return width, height

    @staticmethod
    def get_min_enclosing_bbox(segmentations):
        """
        Calculates the minimum enclosing bounding box for a list of segmentations,
        matching the logic typically used by pycocotools (integer pixel grid).

        Args:
            segmentations: A list where each element is a list of coordinates
                        representing a polygon (e.g., [x1, y1, x2, y2, ...]).

        Returns:
            A list [x_min, y_min, width, height] representing the bounding box,
            or an empty list if the input is empty or contains only empty segmentations.
            Coordinates and dimensions are returned as floats for compatibility,
            but represent integer pixel boundaries.
        """
        all_polygon_points = []
        if not segmentations:
            return []

        for segmentation in segmentations:
            if not segmentation:
                continue
            polygon_points = [
                (segmentation[i], segmentation[i + 1])
                for i in range(0, len(segmentation), 2)
            ]
            all_polygon_points.extend(polygon_points)

        if not all_polygon_points:
            return []

        x_coords, y_coords = zip(*all_polygon_points)
        x_min_fp = min(x_coords)
        y_min_fp = min(y_coords)
        x_max_fp = max(x_coords)
        y_max_fp = max(y_coords)

        # Calculate bbox based on integer pixel indices covered
        x_min_int = math.floor(x_min_fp)
        y_min_int = math.floor(y_min_fp)
        x_max_int = math.floor(x_max_fp)
        y_max_int = math.floor(y_max_fp)

        bbox_width = float(x_max_int - x_min_int + 1)
        bbox_height = float(y_max_int - y_min_int + 1)

        return [float(x_min_int), float(y_min_int), bbox_width, bbox_height]

    @staticmethod
    def get_contours_and_labels(mask, mapping_table, epsilon_factor=0.001):
        results = []
        input_type = mapping_table["type"]
        mapping_color_data = mapping_table[
            "colors"
        ]  # {"label_name": [R, G, B], ...}

        if input_type == "grayscale":
            color_to_label = {v: k for k, v in mapping_color_data.items()}
            binary_img = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
            if binary_img is None:
                logger.error(f"Failed to read grayscale mask: {mask}")
                return results

            unique_colors = np.unique(binary_img)
            for color_value in unique_colors:
                if color_value == 0 and 0 not in color_to_label:
                    continue
                if color_value not in color_to_label:
                    continue

                class_name = color_to_label.get(color_value)

                # Create a binary map for the current color_value
                label_map = (binary_img == color_value).astype(np.uint8)

                contours, _ = cv2.findContours(
                    label_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    if len(contour) < 3:
                        continue
                    epsilon = epsilon_factor * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) < 3:
                        continue

                    points = [p[0].tolist() for p in approx]
                    result_item = {"points": points, "label": class_name}
                    results.append(result_item)

        elif input_type == "rgb":
            rgb_img_bgr = cv2.imread(mask)
            if rgb_img_bgr is None:
                logger.error(f"Failed to read RGB mask: {mask}")
                return results

            for class_name, color_rgb in mapping_color_data.items():
                if (
                    not isinstance(color_rgb, (list, tuple, np.ndarray))
                    or len(color_rgb) != 3
                ):
                    logger.warning(
                        f"Invalid color format for label {class_name}: {color_rgb}. Skipping."
                    )
                    continue

                r, g, b = color_rgb
                lower_bound_bgr = np.array([b, g, r], dtype=np.uint8)
                upper_bound_bgr = np.array([b, g, r], dtype=np.uint8)

                specific_color_mask = cv2.inRange(
                    rgb_img_bgr, lower_bound_bgr, upper_bound_bgr
                )

                contours, _ = cv2.findContours(
                    specific_color_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )

                for contour in contours:
                    if len(contour) < 3:
                        continue
                    epsilon = epsilon_factor * cv2.arcLength(contour, True)
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    if len(approx) < 3:
                        continue

                    points = [p[0].tolist() for p in approx]
                    result_item = {"points": points, "label": class_name}
                    results.append(result_item)

        return results

    @staticmethod
    def clamp_points(points, image_width, image_height):
        """Clamp points to ensure they are within image boundaries.

        Args:
            points (list): List of points to be clamped.
            image_width (int): Width of the image.
            image_height (int): Height of the image.

        Returns:
            list: Clamped points within the image boundaries.
        """
        return [
            [
                max(0, min(p[0], image_width - 1)),
                max(0, min(p[1], image_height - 1)),
            ]
            for p in points
        ]

    @staticmethod
    def _extract_bbox_answer(content):
        answer_matches = re.findall(
            r"<answer>(.*?)</answer>", content, re.DOTALL
        )
        if answer_matches:
            text = answer_matches[-1]
        else:
            text = content

        try:
            data = json_repair.loads(text)
            if isinstance(data, list) and len(data) > 0:
                return data
            else:
                return []
        except Exception as e:
            logger.error(f"Error while parsing JSON: {e}")
            return []

    def get_coco_data(self, mode):
        coco_data = {
            "info": {
                "year": 2023,
                "version": __version__,
                "description": "COCO Label Conversion",
                "contributor": "CVHub",
                "url": "https://github.com/CVHub520/X-AnyLabeling",
                "date_created": str(date.today()),
            },
            "licenses": [
                {
                    "id": 1,
                    "url": "https://www.gnu.org/licenses/gpl-3.0.html",
                    "name": "GNU GENERAL PUBLIC LICENSE Version 3",
                }
            ],
            "categories": [],
            "images": [],
            "annotations": [],
        }

        if mode == "polygon":
            coco_data["type"] = "instances"

        return coco_data

    def calculate_normalized_bbox(self, poly, img_w, img_h):
        """
        Calculate the minimum bounding box for a set of four points and return the YOLO format rectangle representation (normalized).

        Args:
        - poly (list): List of four points [(x1, y1), (x2, y2), (x3, y3), (x4, y4)].
        - img_w (int): Width of the corresponding image.
        - img_h (int): Height of the corresponding image.

        Returns:
        - tuple: Tuple representing the YOLO format rectangle in xywh_center form (all normalized).
        """
        xmin, ymin, xmax, ymax = self.calculate_bounding_box(poly)
        x_center = (xmin + xmax) / (2 * img_w)
        y_center = (ymin + ymax) / (2 * img_h)
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h
        return x_center, y_center, width, height

    @staticmethod
    def calculate_bounding_box(poly):
        """
        Calculate the minimum bounding box for a set of four points.

        Args:
        - poly (list): List of four points [(x1, y1), (x2, y2), (x3, y3), (x4, y4)].

        Returns:
        - tuple: Tuple representing the bounding box (xmin, ymin, xmax, ymax).
        """
        x_vals, y_vals = zip(*poly)
        return min(x_vals), min(y_vals), max(x_vals), max(y_vals)

    @staticmethod
    def gen_quad_from_poly(poly):
        """
        Generate min area quad from poly.
        """
        point_num = poly.shape[0]
        min_area_quad = np.zeros((4, 2), dtype=np.float32)
        rect = cv2.minAreaRect(poly.astype(np.int32))
        box = np.array(cv2.boxPoints(rect))

        first_point_idx = 0
        min_dist = 1e4
        for i in range(4):
            dist = (
                np.linalg.norm(box[(i + 0) % 4] - poly[0])
                + np.linalg.norm(box[(i + 1) % 4] - poly[point_num // 2 - 1])
                + np.linalg.norm(box[(i + 2) % 4] - poly[point_num // 2])
                + np.linalg.norm(box[(i + 3) % 4] - poly[-1])
            )
            if dist < min_dist:
                min_dist = dist
                first_point_idx = i
        for i in range(4):
            min_area_quad[i] = box[(first_point_idx + i) % 4]

        bbox_new = min_area_quad.tolist()
        bbox = []

        for box in bbox_new:
            box = list(map(int, box))
            bbox.append(box)

        return bbox

    @staticmethod
    def get_rotate_crop_image(img, points):
        # Use Green's theory to judge clockwise or counterclockwise
        # author: biyanhua
        d = 0.0
        for index in range(-1, 3):
            d += (
                -0.5
                * (points[index + 1][1] + points[index][1])
                * (points[index + 1][0] - points[index][0])
            )
        if d < 0:  # counterclockwise
            tmp = np.array(points)
            points[1], points[3] = tmp[3], tmp[1]

        try:
            img_crop_width = int(
                max(
                    np.linalg.norm(points[0] - points[1]),
                    np.linalg.norm(points[2] - points[3]),
                )
            )
            img_crop_height = int(
                max(
                    np.linalg.norm(points[0] - points[3]),
                    np.linalg.norm(points[1] - points[2]),
                )
            )
            pts_std = np.float32(
                [
                    [0, 0],
                    [img_crop_width, 0],
                    [img_crop_width, img_crop_height],
                    [0, img_crop_height],
                ]
            )
            M = cv2.getPerspectiveTransform(points, pts_std)
            dst_img = cv2.warpPerspective(
                img,
                M,
                (img_crop_width, img_crop_height),
                borderMode=cv2.BORDER_REPLICATE,
                flags=cv2.INTER_CUBIC,
            )
            dst_img_height, dst_img_width = dst_img.shape[0:2]
            if dst_img_height * 1.0 / dst_img_width >= 1.5:
                dst_img = np.rot90(dst_img)
            return dst_img
        except Exception as e:
            logger.error(e)

    def yolo_obb_to_custom(self, input_file, output_file, image_file, merge=False):
        if merge and osp.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                self.custom_data = json.load(f)
        else:
            self.reset()
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        img_w, img_h = self.get_image_size(image_file)
        for line in lines:
            line = line.strip().split(" ")
            class_index = int(line[0])
            label = self.classes[class_index]
            shape_type = "rotation"
            # Extracting coordinates from YOLO format
            x0, y0, x1, y1, x2, y2, x3, y3 = map(float, line[1:])
            # Rescaling coordinates to image size
            x0, y0, x1, y1, x2, y2, x3, y3 = (
                x0 * img_w,
                y0 * img_h,
                x1 * img_w,
                y1 * img_h,
                x2 * img_w,
                y2 * img_h,
                x3 * img_w,
                y3 * img_h,
            )
            # Creating points in the custom format
            points = [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]
            shape = {
                "label": label,
                "shape_type": shape_type,
                "flags": {},
                "points": points,
                "group_id": None,
                "description": None,
                "difficult": False,
                "direction": self.calculate_rotation_theta(points),
                "attributes": {},
                "imported_from_yolo_obb": True,  # 标记为从YOLO OBB导入
            }
            self.custom_data["shapes"].append(shape)
        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = img_h
        self.custom_data["imageWidth"] = img_w
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def yolo_pose_to_custom(self, input_file, output_file, image_file, merge=False):
        if merge and osp.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                self.custom_data = json.load(f)
        else:
            self.reset()
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        img_w, img_h = self.get_image_size(image_file)
        classes = list(self.pose_classes.keys())
        for i, line in enumerate(lines):
            line = line.strip().split(" ")
            class_index = int(line[0])
            label = classes[class_index]
            # Add rectangle info
            cx = float(line[1])
            cy = float(line[2])
            nw = float(line[3])
            nh = float(line[4])
            xmin = int((cx - nw / 2) * img_w)
            ymin = int((cy - nh / 2) * img_h)
            xmax = int((cx + nw / 2) * img_w)
            ymax = int((cy + nh / 2) * img_h)
            points = [
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
            ]
            shape = {
                "label": label,
                "shape_type": "rectangle",
                "flags": {},
                "points": points,
                "group_id": i,
                "description": None,
                "difficult": False,
                "attributes": {},
            }
            self.custom_data["shapes"].append(shape)
            # Add keypoints info
            keypoint_name = self.pose_classes[label]
            keypoints = line[5:]
            interval = 3 if self.has_visible else 2
            for j in range(0, len(keypoints), interval):
                x = float(keypoints[j]) * img_w
                y = float(keypoints[j + 1]) * img_h
                flag = int(keypoints[j + 2]) if self.has_visible else 0
                if (x == 0 and y == 0) or (flag == 0 and self.has_visible):
                    continue
                if interval == 3 and flag == 1:
                    difficult = True
                else:
                    difficult = False
                shape = {
                    "label": keypoint_name[j // interval],
                    "shape_type": "point",
                    "flags": {},
                    "points": [[x, y]],
                    "group_id": i,
                    "description": None,
                    "difficult": difficult,
                    "attributes": {},
                }
                self.custom_data["shapes"].append(shape)

        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = img_h
        self.custom_data["imageWidth"] = img_w
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def yolo_to_custom(self, input_file, output_file, image_file, mode, merge=False):
        if merge and osp.exists(output_file):
            with open(output_file, 'r', encoding='utf-8') as f:
                self.custom_data = json.load(f)
        else:
            self.reset()
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()
        img_w, img_h = self.get_image_size(image_file)
        image_size = np.array([img_w, img_h], np.float64)
        for line in lines:
            line = line.strip().split(" ")
            class_index = int(line[0])
            label = self.classes[class_index]
            if mode == "hbb":
                shape_type = "rectangle"
                cx = float(line[1])
                cy = float(line[2])
                nw = float(line[3])
                nh = float(line[4])
                xmin = int((cx - nw / 2) * img_w)
                ymin = int((cy - nh / 2) * img_h)
                xmax = int((cx + nw / 2) * img_w)
                ymax = int((cy + nh / 2) * img_h)
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
            elif mode == "seg":
                shape_type = "polygon"
                points, masks = [], line[1:]
                for x, y in zip(masks[0::2], masks[1::2]):
                    point = [np.float64(x), np.float64(y)]
                    point = np.array(point, np.float64) * image_size
                    points.append(point.tolist())
            shape = {
                "label": label,
                "shape_type": shape_type,
                "flags": {},
                "points": points,
                "group_id": None,
                "description": None,
                "difficult": False,
                "attributes": {},
            }
            self.custom_data["shapes"].append(shape)
        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = img_h
        self.custom_data["imageWidth"] = img_w
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def voc_to_custom(self, input_file, output_file, image_filename, mode):
        self.reset()

        tree = ET.parse(input_file)
        root = tree.getroot()

        image_width = int(root.find("size/width").text)
        image_height = int(root.find("size/height").text)

        self.custom_data["imagePath"] = image_filename
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width

        for obj in root.findall("object"):
            label = obj.find("name").text
            difficult = "0"
            if obj.find("difficult") is not None:
                difficult = str(obj.find("difficult").text)
            points = []
            if obj.find("polygon") is not None and mode == "polygon":
                num_points = len(obj.find("polygon")) // 2
                for i in range(1, num_points + 1):
                    x_tag = f"polygon/x{i}"
                    y_tag = f"polygon/y{i}"
                    x = float(obj.find(x_tag).text)
                    y = float(obj.find(y_tag).text)
                    points.append([x, y])
                shape_type = "polygon"
            elif obj.find("bndbox") is not None and mode in [
                "rectangle",
                "polygon",
            ]:
                xmin = float(obj.find("bndbox/xmin").text)
                ymin = float(obj.find("bndbox/ymin").text)
                xmax = float(obj.find("bndbox/xmax").text)
                ymax = float(obj.find("bndbox/ymax").text)
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shape_type = "rectangle"
            shape = {
                "label": label,
                "description": "",
                "points": points,
                "group_id": None,
                "difficult": bool(int(difficult)),
                "shape_type": shape_type,
                "flags": {},
            }

            self.custom_data["shapes"].append(shape)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def coco_to_custom(self, input_file, output_dir_path, mode, merge=False):
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if mode in ["rectangle", "polygon", "rectangle_polygon"]:
            if not self.classes:
                for cat in data["categories"]:
                    self.classes.append(cat["name"])
        elif mode == "pose":
            if not self.pose_classes:
                for cat in data["categories"]:
                    self.pose_classes[cat["name"]] = cat["keypoints"]
                self.classes = list(self.pose_classes.keys())

        total_info, label_info, image_info = {}, {}, {}

        # map category_id to name
        for dic_info in data["categories"]:
            label_info[dic_info["id"]] = dic_info["name"]

        # map image_id to info
        for dic_info in data["images"]:
            total_info[dic_info["id"]] = {
                "imageWidth": dic_info["width"],
                "imageHeight": dic_info["height"],
                "imagePath": osp.basename(dic_info["file_name"]),
                "shapes": [],
            }
        image_ids = {}
        for dic_info in data["annotations"]:
            difficult = bool(int(str(dic_info.get("ignore", "0"))))
            label = label_info[dic_info["category_id"]]
            image_id = dic_info["image_id"]

            if mode == "rectangle":
                # 这个框是导出时给纯多边形补的外接框，检测入口不要它
                if dic_info.get("bbox_synthesized"):
                    continue
                shape_type = "rectangle"
                bbox = dic_info["bbox"]
                xmin = bbox[0]
                ymin = bbox[1]
                width = bbox[2]
                height = bbox[3]
                xmax = xmin + width
                ymax = ymin + height
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shape = {
                    "label": label,
                    "shape_type": shape_type,
                    "flags": {},
                    "points": points,
                    "group_id": None,
                    "description": None,
                    "difficult": difficult,
                    "attributes": {},
                }
                total_info[dic_info["image_id"]]["shapes"].append(shape)

            elif mode == "polygon":
                # 这个掩膜是导出时给纯矩形补的矩形，分割入口不要它
                if dic_info.get("seg_synthesized"):
                    continue
                shape_type = "polygon"
                segmentations_list = []

                for segmentation in dic_info["segmentation"]:
                    if (
                        isinstance(segmentation, dict)
                        and "counts" in segmentation
                    ):
                        # TODO: Handle RLE format segmentation
                        continue

                    if not isinstance(segmentation, list):
                        continue

                    if len(segmentation) < 6 or len(segmentation) % 2 != 0:
                        continue
                    segmentations_list.append(segmentation)

                if len(segmentations_list) == 0:
                    continue

                group_id = None
                if len(segmentations_list) > 1:
                    if image_id not in image_info:
                        image_info[image_id] = 1
                    else:
                        image_info[image_id] += 1
                    group_id = image_info[image_id]

                for segmentation in segmentations_list:
                    points = []
                    seen_points = set()
                    for i in range(0, len(segmentation), 2):
                        point = (segmentation[i], segmentation[i + 1])
                        if point not in seen_points:
                            points.append([point[0], point[1]])
                            seen_points.add(point)

                    if not points:
                        continue

                    shape = {
                        "label": label,
                        "shape_type": shape_type,
                        "flags": {},
                        "points": points,
                        "group_id": group_id,
                        "description": None,
                        "difficult": difficult,
                        "attributes": {},
                    }
                    total_info[dic_info["image_id"]]["shapes"].append(shape)

            elif mode == "rectangle_polygon":
                # 同一实例同时带 bbox 和 segmentation。导出时有意补出来的
                # 框/掩膜带了 bbox_synthesized / seg_synthesized 标记，
                # 导入时不还原成独立 shape；没标记的说明本就是框+掩膜一对，
                # 两个都还原并用 group_id 关联，回环不丢东西。
                bbox = dic_info["bbox"]
                xmin, ymin = bbox[0], bbox[1]
                xmax, ymax = xmin + bbox[2], ymin + bbox[3]

                polygons = []
                for segmentation in dic_info.get("segmentation") or []:
                    if (
                        isinstance(segmentation, dict)
                        and "counts" in segmentation
                    ):
                        # TODO: Handle RLE format segmentation
                        continue
                    if not isinstance(segmentation, list):
                        continue
                    if len(segmentation) < 6 or len(segmentation) % 2 != 0:
                        continue
                    polygons.append(segmentation)

                bbox_synthesized = bool(dic_info.get("bbox_synthesized"))
                seg_synthesized = bool(dic_info.get("seg_synthesized"))
                # 兼容没有标记的旧导出文件：掩膜四角正好等于 bbox 视为补的
                if len(polygons) == 1 and self._is_bbox_corners(
                    polygons[0], xmin, ymin, xmax, ymax
                ):
                    seg_synthesized = True

                if seg_synthesized:
                    polygons = []

                keep_rect = not bbox_synthesized
                keep_poly = bool(polygons)

                group_id = None
                if keep_rect and keep_poly:
                    group_id = image_ids.get(image_id, 0) + 1
                    image_ids[image_id] = group_id
                elif keep_poly and len(polygons) > 1:
                    group_id = image_ids.get(image_id, 0) + 1
                    image_ids[image_id] = group_id

                if keep_rect:
                    total_info[image_id]["shapes"].append(
                        {
                            "label": label,
                            "shape_type": "rectangle",
                            "flags": {},
                            "points": [
                                [xmin, ymin],
                                [xmax, ymin],
                                [xmax, ymax],
                                [xmin, ymax],
                            ],
                            "group_id": group_id,
                            "description": None,
                            "difficult": difficult,
                            "attributes": {},
                        }
                    )
                elif not keep_poly:
                    # 兜底：框是补的、掩膜也没有，至少留个矩形
                    total_info[image_id]["shapes"].append(
                        {
                            "label": label,
                            "shape_type": "rectangle",
                            "flags": {},
                            "points": [
                                [xmin, ymin],
                                [xmax, ymin],
                                [xmax, ymax],
                                [xmin, ymax],
                            ],
                            "group_id": None,
                            "description": None,
                            "difficult": difficult,
                            "attributes": {},
                        }
                    )

                for segmentation in polygons:
                    points = []
                    seen_points = set()
                    for i in range(0, len(segmentation), 2):
                        point = (segmentation[i], segmentation[i + 1])
                        if point not in seen_points:
                            points.append([point[0], point[1]])
                            seen_points.add(point)

                    if len(points) < 3:
                        continue

                    total_info[image_id]["shapes"].append(
                        {
                            "label": label,
                            "shape_type": "polygon",
                            "flags": {},
                            "points": points,
                            "group_id": group_id,
                            "description": None,
                            "difficult": difficult,
                            "attributes": {},
                        }
                    )

            elif mode == "pose":
                if image_id not in image_ids:
                    image_ids[image_id] = 0
                else:
                    image_ids[image_id] += 1
                # bbox
                shape_type = "rectangle"
                bbox = dic_info["bbox"]
                xmin = bbox[0]
                ymin = bbox[1]
                width = bbox[2]
                height = bbox[3]
                xmax = xmin + width
                ymax = ymin + height
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shape = {
                    "label": label,
                    "shape_type": shape_type,
                    "flags": {},
                    "points": points,
                    "group_id": image_ids[image_id],
                    "description": None,
                    "difficult": difficult,
                    "attributes": {},
                }
                total_info[dic_info["image_id"]]["shapes"].append(shape)
                # keypoints
                keypoints = dic_info["keypoints"]
                kpt_names = self.pose_classes[label]
                if len(kpt_names) * 3 == len(keypoints):
                    has_visible = True
                else:
                    has_visible = False
                interval = 3 if has_visible else 2
                for i in range(0, len(keypoints), interval):
                    x = keypoints[i]
                    y = keypoints[i + 1]
                    flag = keypoints[i + 2] if has_visible else 0
                    if x == 0 and y == 0 and flag == 0:
                        continue
                    shape = {
                        "label": kpt_names[i // interval],
                        "shape_type": "point",
                        "flags": {},
                        "points": [[x, y]],
                        "group_id": image_ids[image_id],
                        "description": None,
                        "difficult": flag == 1,
                        "attributes": {},
                    }
                    total_info[dic_info["image_id"]]["shapes"].append(shape)

        for dic_info in total_info.values():
            self.reset()
            self.custom_data["imagePath"] = dic_info["imagePath"]
            self.custom_data["imageHeight"] = dic_info["imageHeight"]
            self.custom_data["imageWidth"] = dic_info["imageWidth"]

            output_file = osp.join(
                output_dir_path,
                osp.splitext(dic_info["imagePath"])[0] + ".json",
            )

            shapes = dic_info["shapes"]
            if merge and osp.exists(output_file):
                # 合并：保留已有标签，把这次导入的追加在后面。
                # 新的 group_id 整体后移，避免和旧的重号串成一组
                try:
                    with open(output_file, "r", encoding="utf-8") as f:
                        old_shapes = json.load(f).get("shapes") or []
                except Exception:
                    old_shapes = []

                if old_shapes:
                    max_gid = 0
                    for old_shape in old_shapes:
                        gid = old_shape.get("group_id")
                        if gid is not None:
                            try:
                                max_gid = max(max_gid, int(gid))
                            except (TypeError, ValueError):
                                pass
                    for shape in shapes:
                        gid = shape.get("group_id")
                        if gid is not None:
                            shape["group_id"] = int(gid) + max_gid
                    shapes = list(old_shapes) + shapes

            self.custom_data["shapes"] = shapes
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def dota_to_custom(self, input_file, output_file, image_file):
        self.reset()

        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        image_width, image_height = self.get_image_size(image_file)

        for line in lines:
            line = line.strip().split(" ")
            x0, y0, x1, y1, x2, y2, x3, y3 = [float(i) for i in line[:8]]
            difficult = line[-1]
            points = [[x0, y0], [x1, y1], [x2, y2], [x3, y3]]
            shape = {
                "label": line[8],
                "description": None,
                "points": points,
                "group_id": None,
                "difficult": bool(int(difficult)),
                "direction": self.calculate_rotation_theta(points),
                "shape_type": "rotation",
                "flags": {},
            }
            self.custom_data["shapes"].append(shape)

        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def mask_to_custom(
        self, input_file, output_file, image_file, mapping_table
    ):
        self.reset()
        results = self.get_contours_and_labels(input_file, mapping_table)
        for result in results:
            shape = {
                "label": result["label"],
                "text": "",
                "points": result["points"],
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
            self.custom_data["shapes"].append(shape)

        image_width, image_height = self.get_image_size(image_file)
        self.custom_data["imagePath"] = os.path.basename(image_file)
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def mot_to_custom(self, input_file, output_path, image_path):
        with open(input_file, "r", encoding="utf-8") as f:
            mot_data = [line.strip().split(",") for line in f]

        data_to_shape = {}
        for data in mot_data:
            frame_id = int(data[0])
            group_id = int(data[1])
            xmin = int(data[2])
            ymin = int(data[3])
            xmax = int(data[4]) + xmin
            ymax = int(data[5]) + ymin
            label = self.classes[int(data[7])]
            info = [label, xmin, ymin, xmax, ymax, group_id]
            if frame_id not in data_to_shape:
                data_to_shape[frame_id] = [info]
            else:
                data_to_shape[frame_id].append(info)

        file_list = os.listdir(image_path)
        for file_name in file_list:
            if file_name.endswith(".json"):
                continue

            self.reset()
            frame_id = osp.splitext(file_name.rsplit("_")[-1])[0]
            if frame_id.isdigit():
                frame_id = int(frame_id)
            else:
                match = re.search(r"\d+", frame_id)
                frame_id = int(match.group()) if match else 0

            data = data_to_shape[frame_id]
            image_file = osp.join(image_path, file_name)
            imageWidth, imageHeight = self.get_image_size(image_file)

            shapes = []
            for d in data:
                label, xmin, ymin, xmax, ymax, group_id = d
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shape = {
                    "label": label,
                    "description": None,
                    "points": points,
                    "group_id": group_id,
                    "difficult": False,
                    "direction": 0,
                    "shape_type": "rectangle",
                    "flags": {},
                }
                shapes.append(shape)

            imagePath = file_name
            if output_path != image_path:
                imagePath = osp.join(output_path, file_name)
            self.custom_data["imagePath"] = imagePath
            self.custom_data["imageWidth"] = imageWidth
            self.custom_data["imageHeight"] = imageHeight
            self.custom_data["shapes"] = shapes

            output_file = osp.join(
                output_path, osp.splitext(file_name)[0] + ".json"
            )
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def odvg_to_custom(self, input_file, output_path):
        # Load od.json or od.jsonl
        with jsonlines.open(input_file, "r") as reader:
            od_data = list(reader)
        # Save custom info
        for data in od_data:
            self.reset()
            shapes = []
            for instances in data["detection"]["instances"]:
                xmin, ymin, xmax, ymax = instances["bbox"]
                points = [
                    [xmin, ymin],
                    [xmax, ymin],
                    [xmax, ymax],
                    [xmin, ymax],
                ]
                shape = {
                    "label": instances["category"],
                    "description": None,
                    "points": points,
                    "group_id": None,
                    "difficult": False,
                    "direction": 0,
                    "shape_type": "rectangle",
                    "flags": {},
                }
                shapes.append(shape)
            self.custom_data["imagePath"] = data["filename"]
            self.custom_data["imageHeight"] = data["height"]
            self.custom_data["imageWidth"] = data["width"]
            self.custom_data["shapes"] = shapes
            output_file = osp.join(
                output_path, osp.splitext(data["filename"])[0] + ".json"
            )
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def mmgd_to_custom(
        self, input_file, output_file, image_file, labels, thresholds
    ):
        self.reset()

        with open(input_file, "r", encoding="utf-8") as f:
            mmgd_data = json.load(f)

        required_keys = ["labels", "scores", "bboxes"]
        missing_keys = [key for key in required_keys if key not in mmgd_data]
        if missing_keys:
            logger.error(
                f"Missing required keys in uploaded file: {missing_keys}"
            )
            raise ValueError(
                f"Missing required keys in uploaded file: {missing_keys}"
            )
        indexes = mmgd_data["labels"]
        scores = mmgd_data["scores"]
        bboxes = mmgd_data["bboxes"]

        image_width, image_height = self.get_image_size(image_file)
        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width

        valid_label_set = set(labels)
        filtered = [
            (self.classes[index], score, bbox)
            for index, score, bbox in zip(indexes, scores, bboxes)
            if (
                index < len(self.classes)
                and self.classes[index] in valid_label_set
                and score >= thresholds[self.classes[index]]
            )
        ]

        for label, score, bbox in filtered:
            xmin, ymin, xmax, ymax = bbox
            points = [
                [xmin, ymin],
                [xmax, ymin],
                [xmax, ymax],
                [xmin, ymax],
            ]
            shape_type = "rectangle"
            shape = {
                "label": label,
                "score": round(score, 2),
                "description": "",
                "points": points,
                "group_id": None,
                "difficult": False,
                "shape_type": shape_type,
                "flags": {},
            }
            self.custom_data["shapes"].append(shape)

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def ppocr_to_custom(self, input_file, output_path, image_path, mode):
        if mode in ["rec", "kie"]:
            with open(input_file, "r", encoding="utf-8") as f:
                ocr_data = [line.strip().split("\t", 1) for line in f]

        for data in ocr_data:
            # init
            self.reset()

            # image
            filename = osp.basename(data[0])
            image_file = osp.join(image_path, filename)
            imageWidth, imageHeight = self.get_image_size(image_file)
            self.custom_data["imageHeight"] = imageHeight
            self.custom_data["imageWidth"] = imageWidth
            self.custom_data["imagePath"] = filename

            # label
            shapes = []
            annotations = json.loads(data[1])
            for annotation in annotations:
                points = annotation["points"]
                shape_type = (
                    "rectangle" if is_possible_rectangle(points) else "polygon"
                )
                shape = {
                    "label": annotation.get("label", "text"),
                    "description": annotation["transcription"],
                    "points": points,
                    "group_id": annotation.get("id", None),
                    "difficult": annotation.get("difficult", False),
                    "kie_linking": annotation.get("linking", []),
                    "shape_type": shape_type,
                    "flags": {},
                }
                shapes.append(shape)
            self.custom_data["shapes"] = shapes
            output_file = osp.join(
                output_path, osp.splitext(filename)[0] + ".json"
            )
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def vlm_r1_ovd_to_custom(self, input_data, output_file, image_file):
        self.reset()

        image_width, image_height = self.get_image_size(image_file)

        bbox_data = self._extract_bbox_answer(input_data)
        for bbox in bbox_data:
            label = bbox["label"]
            xmin, ymin, xmax, ymax = bbox["bbox_2d"]
            points = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]
            shape = {
                "label": label,
                "points": points,
                "group_id": None,
                "description": None,
                "shape_type": "rectangle",
            }
            self.custom_data["shapes"].append(shape)

        self.custom_data["imagePath"] = osp.basename(image_file)
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.custom_data, f, indent=2, ensure_ascii=False)

    def ballontranslator_to_custom(self, items, image_width, image_height):
        shapes = []
        for item in items:
            description = ''.join(item.get('text', []))
            angle_deg = item.get('angle', 0)
            rect = item.get('_bounding_rect')
            if not rect:
                xyxy = item.get('xyxy')
                if xyxy:
                    rect = [xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]]

            if not rect:
                continue

            x, y, w, h = rect
            
            shape_type = "rectangle"
            points = []
            direction = 0.0

            if angle_deg != 0:
                shape_type = "rotation"
                angle_rad = math.radians(angle_deg)
                direction = angle_rad

                center_x = x + w / 2
                center_y = y + h / 2

                unrotated_points = [
                    (-w / 2, -h / 2), (w / 2, -h / 2),
                    (w / 2, h / 2), (-w / 2, h / 2)
                ]

                cos_a = math.cos(angle_rad)
                sin_a = math.sin(angle_rad)
                
                for px, py in unrotated_points:
                    final_x = center_x + (px * cos_a - py * sin_a)
                    final_y = center_y + (px * sin_a + py * cos_a)
                    points.append([final_x, final_y])
            else:
                shape_type = "rectangle"
                points = [
                    [x, y], [x + w, y],
                    [x + w, y + h], [x, y + h]
                ]

            shape = {
                "label": item.get("label", "text_region"), 
                "score": None,
                "points": points,
                "group_id": None,
                "description": description,
                "difficult": False,
                "shape_type": shape_type,
                "flags": {},
                "attributes": {},
                "kie_linking": []
            }
            if shape_type == "rotation":
                shape["direction"] = direction

            shapes.append(shape)
        
        self.reset()
        self.custom_data["shapes"] = shapes
        self.custom_data["imageHeight"] = image_height
        self.custom_data["imageWidth"] = image_width
        return self.custom_data

    def _convert_shape_to_rotated_json_obj(self, shape):
        if 'points' not in shape or not shape['points']:
            return None

        description = shape.get('description') or ''
        translation = shape.get('translation') or ''
        label_text = shape.get('label') or ''
        points = shape['points']
        
        # 原文和译文：直接从独立字段读取
        source_text = (description or '').strip()
        target_text = (translation or '').strip()

        angle_deg = 0.0
        
        if shape.get('shape_type') == 'rotation' and len(points) == 4:
            p1, p2, p3, p4 = points[0], points[1], points[2], points[3]

            width = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            height = math.hypot(p4[0] - p1[0], p4[1] - p1[1])

            if 'direction' in shape and shape['direction'] is not None:
                angle_deg = math.degrees(shape['direction'])
            else:
                angle_rad = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
                angle_deg = math.degrees(angle_rad)

            center_x = sum(p[0] for p in points) / 4
            center_y = sum(p[1] for p in points) / 4

            # BallonsTranslator 兼容：盒方向每 180° 等同，缩至 [-45, 45]
            # 例: 270° → 0°,   180° → 0°,   269° → -1°,   271° → 1°,   -3° → -3°
            box_w, box_h = width, height
            angle_deg = angle_deg % 360           # → [0, 360)
            angle_deg = angle_deg % 180           # 方向每 180° 循环
            if angle_deg > 90:
                angle_deg -= 180                  # → [-90, 90]
            if angle_deg > 45:
                angle_deg -= 90
                box_w, box_h = height, width
            elif angle_deg < -45:
                angle_deg += 90
                box_w, box_h = height, width

            unrotated_x = center_x - box_w / 2
            unrotated_y = center_y - box_h / 2

            # 保留浮点精度给字号计算，_bounding_rect 会被取整不能用
            _float_w, _float_h = box_w, box_h

            x1_unrotated = int(round(unrotated_x))
            y1_unrotated = int(round(unrotated_y))
            x2_unrotated = int(round(unrotated_x + box_w))
            y2_unrotated = int(round(unrotated_y + box_h))

            final_lines = [[[x1_unrotated, y1_unrotated], [x2_unrotated, y1_unrotated], [x2_unrotated, y2_unrotated], [x1_unrotated, y2_unrotated]]]
            _bounding_rect = [x1_unrotated, y1_unrotated, x2_unrotated - x1_unrotated, y2_unrotated - y1_unrotated]

            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            xyxy = [
                int(round(min(x_coords))),
                int(round(min(y_coords))),
                int(round(max(x_coords))),
                int(round(max(y_coords)))
            ]
            w, h = xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]

        else:
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            x_min, y_min = min(x_coords), min(y_coords)
            x_max, y_max = max(x_coords), max(y_coords)
            
            # 保留浮点精度给字号计算
            _float_w, _float_h = x_max - x_min, y_max - y_min

            x1, y1 = math.floor(x_min), math.floor(y_min)
            x2, y2 = math.ceil(x_max), math.ceil(y_max)
            w, h = x2 - x1, y2 - y1
            xyxy = [x1, y1, x2, y2]
            final_lines = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]
            _bounding_rect = [x1, y1, w, h]

        # 根据标签名决定文字排版方向（竖排/横排）
        vertical_labels = {"balloon", "qipao", "shuqing"}
        is_vertical = label_text in vertical_labels
        shape_attrs = shape.get('attributes', {}) or {}
        fg_color = shape_attrs.get('fg', [0, 0, 0])
        bg_color = shape_attrs.get('bg', [255, 255, 255])
        # 确保是整数列表
        fg_color = [int(c) for c in fg_color[:3]] if isinstance(fg_color, list) and len(fg_color) >= 3 else [0, 0, 0]
        bg_color = [int(c) for c in bg_color[:3]] if isinstance(bg_color, list) and len(bg_color) >= 3 else [255, 255, 255]
        # 字号：优先使用保存时 Qt 计算的真实值
        # 字号计算
        raw_fs = shape_attrs.get('estimated_font_size', 24.0)
        _from_geometry = False  # 标记是否走了几何兜底

        if source_text:
            est_w = _float_w if _float_w > 1 else 1
            est_h = _float_h if _float_h > 1 else 1
            if is_vertical:
                chars = [ch for ch in source_text if not ch.isspace()]
                n_chars = max(len(chars), 1)
                if label_text in ("shuqing", "balloon", "qipao"):
                    raw_fs = min((est_w + 3.9) * 0.662, est_h / max(n_chars, 1))
                    _from_geometry = True
            elif raw_fs == 24.0:
                raw_fs = min((est_w + 3.9) * 0.662, est_h / max(n_chars, 1))
                _from_geometry = True
            else:
                lines = [ln.strip() for ln in source_text.splitlines() if ln.strip()] or [source_text]
                raw_fs = min((est_h + 3.9) * 0.66, est_w / max(len(lines), 1))
                _from_geometry = True

        # 字号输出：统一切断小数
        if _from_geometry:
            estimated_font_size = int(raw_fs)
        elif is_vertical:
            estimated_font_size = int(raw_fs * 1.02)
        else:
            estimated_font_size = int(raw_fs * 0.90)

        # 补偿 BT 排版引擎内部占用的空间：
        #   1) documentMargin() × 2 (QTextDocument 默认边距, 两边各一份)
        #   2) setPadding(fs × (stroke_width+0.05)/2) 描边内边距 × 2
        # 综合约需额外增加 字号×(0.15~0.25) 的可用宽度
        # 通过放大 _bounding_rect 宽度和 xyxy 右边界来实现
        w_compensation = max(round(estimated_font_size * 0.70), 10)
        if not is_vertical and source_text:
            _bounding_rect[2] += w_compensation
            xyxy[2] += w_compensation
            # 同步更新 lines 中矩形的右边界坐标
            updated_lines = []
            for line in final_lines:
                if len(line) == 4:
                    line = [
                        list(line[0]),
                        [line[1][0] + w_compensation, line[1][1]],
                        [line[2][0] + w_compensation, line[2][1]],
                        list(line[3])
                    ]
                updated_lines.append(line)
            final_lines = updated_lines

        # 竖排底部高度补偿
        if is_vertical and source_text:
            h_compensation = max(round(estimated_font_size * 0.70), 10)
            _bounding_rect[3] += h_compensation
            xyxy[3] += h_compensation
            updated_lines = []
            for line in final_lines:
                if len(line) == 4:
                    line = [
                        list(line[0]),
                        list(line[1]),
                        [line[2][0], line[2][1] + h_compensation],
                        [line[3][0], line[3][1] + h_compensation]
                    ]
                updated_lines.append(line)
            final_lines = updated_lines

        obj = {
            "label": label_text,
            "xyxy": xyxy,
            "lines": final_lines,
            "language": "unknown",
            "distance": None,
            "angle": angle_deg,
            "vec": None,
            "norm": -1,
            "merged": False,
            "text": [source_text] if source_text else [],
            "translation": target_text, "rich_text": "",
            "_bounding_rect": _bounding_rect,
            "src_is_vertical": is_vertical,
            "det_model": "XAL_Import",
            "region_mask": None, "region_inpaint_dict": None,
            "bg": bg_color,
            "fontformat": {
                "font_family": "", "font_size": estimated_font_size, "stroke_width": 0.15,
                "frgb": fg_color, "srgb": bg_color, "bold": False,
                "underline": False, "italic": False, "alignment": 0,
                "vertical": is_vertical, "font_weight": 400, "line_spacing": 1.2,
                "letter_spacing": 1.15, "opacity": 1.0, "shadow_radius": 0.0,
                "shadow_strength": 1.0, "shadow_color": [0, 0, 0],
                "shadow_offset": [0.0, 0.0], "gradient_enabled": False,
                "gradient_start_color": [0, 0, 0], "gradient_end_color": [255, 255, 255],
                "gradient_angle": 0.0, "gradient_size": 1.0, "_style_name": "",
                "line_spacing_type": 0, "deprecated_attributes": {}
            }
        }
        return obj

    def custom_to_ballontranslator(self, image_list, label_dir_path, output_file, excluded_labels=None):
        if excluded_labels is None:
            excluded_labels = []

        all_data = {
            "directory": label_dir_path,
            "pages": {},
            "current_img": ""
        }

        for i, image_file in enumerate(image_list):
            image_name = osp.basename(image_file)
            label_file_name = osp.splitext(image_name)[0] + ".json"
            label_file_path = osp.join(label_dir_path, label_file_name)

            if not osp.exists(label_file_path):
                label_file_path = osp.join(osp.dirname(image_file), label_file_name)
                if not osp.exists(label_file_path):
                    continue

            with open(label_file_path, 'r', encoding='utf-8') as f:
                xal_data = json.load(f)

            if 'shapes' not in xal_data:
                continue

            page_objects = []
            for shape in xal_data['shapes']:
                if shape.get('label') in excluded_labels:
                    continue
                balloon_obj = self._convert_shape_to_rotated_json_obj(shape)
                if balloon_obj:
                    page_objects.append(balloon_obj)
            
            if page_objects:
                all_data["pages"][image_name] = page_objects
                if not all_data["current_img"]:
                    all_data["current_img"] = image_name
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)

    def _convert_shape_to_itrans_box(self, shape):
        """
        Converts a single X-AnyLabeling shape object to ImageTrans's box format.
        Uses OBB for rotation shapes and AABB for others.
        Exports: text, target, fontcolor, bgColor, shadowColor, shadowRadius, suitableSize.
        """
        if 'points' not in shape or not shape['points']:
            return None

        label = shape.get('label', 'unknown')
        points = shape['points']
        description = shape.get('description', '')
        translation = shape.get('translation', '')
        
        text_content = (description or '').strip()
        target_content = (translation or '').strip()
        
        # 读取颜色/字号/描边属性
        attrs = shape.get('attributes', {}) or {}
        fg_color = attrs.get('fg', None)
        bg_color = attrs.get('bg', None)
        font_size = attrs.get('estimated_font_size', None)
        shadow_color_attr = attrs.get('shadow_color', None)
        shadow_radius_attr = attrs.get('shadow_radius', None)
        
        # 文字颜色 → localStyle.fontcolor
        fg_str = None
        if fg_color and isinstance(fg_color, (list, tuple)) and len(fg_color) >= 3:
            fg_str = f"{int(fg_color[0])},{int(fg_color[1])},{int(fg_color[2])}"
        
        # 背景颜色 → bgColor
        bg_str = None
        if bg_color and isinstance(bg_color, (list, tuple)) and len(bg_color) >= 3:
            bg_str = f"{int(bg_color[0])},{int(bg_color[1])},{int(bg_color[2])}"
        
        # 描边颜色：优先使用已保存的 shadow_color，否则按 fg 亮度自动判断
        shadow_color = "255,255,255,1"
        if shadow_color_attr and isinstance(shadow_color_attr, (list, tuple)) and len(shadow_color_attr) >= 3:
            shadow_color = f"{int(shadow_color_attr[0])},{int(shadow_color_attr[1])},{int(shadow_color_attr[2])},1"
        elif fg_color and isinstance(fg_color, (list, tuple)) and len(fg_color) >= 3:
            r, g, b = fg_color[0], fg_color[1], fg_color[2]
            fg_lum = 0.299 * r + 0.587 * g + 0.114 * b
            if fg_lum > 190:
                shadow_color = "0,0,0,1"
            else:
                shadow_color = "255,255,255,1"
        
        # 描边粗细：优先使用已保存的 shadow_radius，否则按标签判断
        if shadow_radius_attr is not None:
            try:
                shadow_radius = int(shadow_radius_attr)
            except (TypeError, ValueError):
                shadow_radius = 10 if label.lower() in ('balloon', 'qipao', 'shuqing') else 2
        else:
            shadow_radius = 10 if label.lower() in ('balloon', 'qipao', 'shuqing') else 2
        
        # 推荐字号
        try:
            suitable_size = int(font_size) if font_size is not None else 35
        except (TypeError, ValueError):
            suitable_size = 35
        
        itrans_box = None

        if shape.get('shape_type') == 'rotation' and len(points) == 4:
            p1, p2, p3, p4 = points[0], points[1], points[2], points[3]
            
            vec1_x, vec1_y = p2[0] - p1[0], p2[1] - p1[1]
            vec2_x, vec2_y = p4[0] - p1[0], p4[1] - p1[1]

            true_width = math.hypot(vec1_x, vec1_y)
            true_height = math.hypot(vec2_x, vec2_y)
            
            angle_rad = math.atan2(vec1_y, vec1_x)
            angle_deg = math.degrees(angle_rad) % 360
            
            center_x = (p1[0] + p3[0]) / 2
            center_y = (p1[1] + p3[1]) / 2
            
            unrotated_x = center_x - true_width / 2
            unrotated_y = center_y - true_height / 2

            itrans_box = {
                "fontstyle": label,
                "degree": math.floor(angle_deg),
                "geometry": {
                    "X": math.floor(unrotated_x),
                    "Y": math.floor(unrotated_y),
                    "width": math.floor(true_width),
                    "height": math.floor(true_height)
                },
                "text": text_content,
                "wrappedText": text_content,
                "suitableSize": suitable_size,
                "shadowRadius": shadow_radius,
                "shadowColor": shadow_color,
            }
            if fg_str:
                itrans_box["localStyle"] = {"fontcolor": fg_str}
            if bg_str:
                itrans_box["bgColor"] = bg_str
            if target_content:
                itrans_box["target"] = target_content
        else:
            x_coords = [p[0] for p in points]
            y_coords = [p[1] for p in points]
            
            x_min, y_min = min(x_coords), min(y_coords)
            x_max, y_max = max(x_coords), max(y_coords)
            
            width = x_max - x_min
            height = y_max - y_min
            
            itrans_box = {
                "fontstyle": label,
                "geometry": {
                    "X": math.floor(x_min),
                    "Y": math.floor(y_min),
                    "width": math.floor(width),
                    "height": math.floor(height)
                },
                "text": text_content,
                "wrappedText": text_content,
                "suitableSize": suitable_size,
                "shadowRadius": shadow_radius,
                "shadowColor": shadow_color,
            }
            if fg_str:
                itrans_box["localStyle"] = {"fontcolor": fg_str}
            if bg_str:
                itrans_box["bgColor"] = bg_str
            if target_content:
                itrans_box["target"] = target_content
        
        return itrans_box

    def custom_to_imagetrans(self, image_list, label_dir_path, template_path, output_path, excluded_labels=None):
        if excluded_labels is None:
            excluded_labels = []

        try:
            with open(template_path, 'r', encoding='utf-8') as f:
                itrans_data = json.load(f)
        except Exception as e:
            raise IOError(f"Failed to read template file: {e}")

        all_images_data = {}
        for i, image_file in enumerate(image_list):
            image_name = osp.basename(image_file)
            label_file_name = osp.splitext(image_name)[0] + ".json"
            label_file_path = osp.join(label_dir_path, label_file_name)

            if not osp.exists(label_file_path):
                label_file_path = osp.join(osp.dirname(image_file), label_file_name)
                if not osp.exists(label_file_path):
                    continue
            
            try:
                with open(label_file_path, 'r', encoding='utf-8') as f:
                    xal_data = json.load(f)
            except Exception:
                continue

            if 'shapes' not in xal_data:
                continue

            itrans_boxes = []
            for shape in xal_data['shapes']:
                if shape.get('label') in excluded_labels:
                    continue
                
                itrans_box = self._convert_shape_to_itrans_box(shape)
                if itrans_box:
                    itrans_boxes.append(itrans_box)
            
            if itrans_boxes:
                all_images_data[image_name] = {"boxes": itrans_boxes}

        itrans_data['images'] = all_images_data
        itrans_data['dirPath'] = osp.dirname(image_list[0]) if image_list else label_dir_path

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(itrans_data, f, indent=4, ensure_ascii=False)
        except Exception as e:
            raise IOError(f"Failed to save output file: {e}")

    def custom_to_rotated_json(self, image_list, label_dir_path, output_file, excluded_labels=None):
        if excluded_labels is None:
            excluded_labels = []

        all_data = {
            "directory": label_dir_path,
            "pages": {},
            "current_img": ""
        }

        for i, image_file in enumerate(image_list):
            image_name = osp.basename(image_file)
            label_file_name = osp.splitext(image_name)[0] + ".json"
            label_file_path = osp.join(label_dir_path, label_file_name)

            if not osp.exists(label_file_path):
                label_file_path = osp.join(osp.dirname(image_file), label_file_name)
                if not osp.exists(label_file_path):
                    continue

            with open(label_file_path, 'r', encoding='utf-8') as f:
                xal_data = json.load(f)

            if 'shapes' not in xal_data:
                continue

            page_objects = []
            for shape in xal_data['shapes']:
                if shape.get('label') in excluded_labels:
                    continue
                balloon_obj = self._convert_shape_to_rotated_json_obj(shape)
                if balloon_obj:
                    page_objects.append(balloon_obj)
            
            if page_objects:
                all_data["pages"][image_name] = page_objects
                if not all_data["current_img"]:
                    all_data["current_img"] = image_name
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_data, f, indent=2, ensure_ascii=False)

    # Export functions
    def custom_to_yolo(  # noqa: C901
        self, input_file, output_file, mode, skip_empty_files=False, excluded_labels=None
    ):
        if excluded_labels is None:
            excluded_labels = []
        is_empty_file = True
        if osp.exists(input_file):
            with open(input_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            if not skip_empty_files:
                pathlib.Path(output_file).touch()
            return is_empty_file

        image_width = data["imageWidth"]
        image_height = data["imageHeight"]
        image_size = np.array([[image_width, image_height]])
        if mode == "pose":
            pose_data = {}
        with open(output_file, "w", encoding="utf-8") as f:
            for shape in data["shapes"]:
                if shape.get("label") in excluded_labels:
                    continue
                shape_type = shape["shape_type"]
                if mode == "hbb" and shape_type == "rectangle":
                    label = shape["label"]
                    points = self.clamp_points(
                        shape["points"], image_width, image_height
                    )
                    if len(points) == 2:
                        logger.warning(
                            "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                            "Please update your code to accommodate the new four-point mode."
                        )
                        points = rectangle_from_diagonal(points)

                    class_index = self._yolo_class_index(label, input_file)
                    if class_index is None:
                        continue

                    x_center = (points[0][0] + points[2][0]) / (
                        2 * image_width
                    )
                    y_center = (points[0][1] + points[2][1]) / (
                        2 * image_height
                    )
                    width = abs(points[2][0] - points[0][0]) / image_width
                    height = abs(points[2][1] - points[0][1]) / image_height

                    f.write(
                        f"{class_index} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n"
                    )

                    is_empty_file = False
                elif mode == "seg" and shape_type == "polygon":
                    label = shape["label"]
                    points = np.array(
                        self.clamp_points(
                            shape["points"], image_width, image_height
                        )
                    )
                    if len(points) < 3:
                        continue
                    class_index = self._yolo_class_index(label, input_file)
                    if class_index is None:
                        continue
                    norm_points = points / image_size
                    f.write(
                        f"{class_index} "
                        + " ".join(
                            [
                                " ".join([str(cell[0]), str(cell[1])])
                                for cell in norm_points.tolist()
                            ]
                        )
                        + "\n"
                    )
                    is_empty_file = False
                elif mode == "obb" and shape_type == "rotation":
                    label = shape["label"]
                    points = shape["points"]
                    if not any(
                        0 <= p[0] < image_width and 0 <= p[1] < image_height
                        for p in points
                    ):
                        logger.warning(
                            f"{data['imagePath']}: Skip out of bounds coordinates of {points}!"
                        )
                        continue
                    points = list(chain.from_iterable(points))
                    normalized_coords = [
                        (
                            points[i] / image_width
                            if i % 2 == 0
                            else points[i] / image_height
                        )
                        for i in range(8)
                    ]
                    x0, y0, x1, y1, x2, y2, x3, y3 = normalized_coords
                    class_index = self._yolo_class_index(label, input_file)
                    if class_index is None:
                        continue
                    f.write(
                        f"{class_index} {x0} {y0} {x1} {y1} {x2} {y2} {x3} {y3}\n"
                    )
                    is_empty_file = False
                elif mode == "pose":
                    if shape_type not in ["rectangle", "point"]:
                        continue
                    if shape["group_id"] is None:
                        logger.error(
                            f"group_id is None for {shape} in {input_file}."
                        )
                        raise ValueError(
                            f"group_id is None for {shape} in {input_file}."
                        )
                    label = shape["label"]
                    points = self.clamp_points(
                        shape["points"], image_width, image_height
                    )
                    group_id = int(shape["group_id"])
                    if group_id not in pose_data:
                        pose_data[group_id] = {
                            "rectangle": [],
                            "keypoints": {},
                        }
                    if shape_type == "rectangle":
                        if len(points) == 2:
                            points = rectangle_from_diagonal(points)
                        pose_data[group_id]["rectangle"] = points
                        pose_data[group_id]["box_label"] = label
                    else:
                        x, y = points[0]
                        difficult = shape.get("difficult", False)
                        visible = 1 if difficult is True else 2
                        pose_data[group_id]["keypoints"][label] = [
                            x,
                            y,
                            visible,
                        ]
                    is_empty_file = False
            if mode == "pose":
                classes = list(self.pose_classes.keys())
                max_keypoints = max(
                    [len(kpts) for kpts in self.pose_classes.values()]
                )
                for data in pose_data.values():
                    box_label = data["box_label"]
                    box_index = self._yolo_class_index(box_label, input_file)
                    if box_index is None:
                        continue
                    kpt_names = self.pose_classes[box_label]
                    rectangle = data["rectangle"]
                    x_center = (rectangle[0][0] + rectangle[2][0]) / (
                        2 * image_width
                    )
                    y_center = (rectangle[0][1] + rectangle[2][1]) / (
                        2 * image_height
                    )
                    width = (
                        abs(rectangle[2][0] - rectangle[0][0]) / image_width
                    )
                    height = (
                        abs(rectangle[2][1] - rectangle[0][1]) / image_height
                    )
                    x = round(x_center, 6)
                    y = round(y_center, 6)
                    w = round(width, 6)
                    h = round(height, 6)
                    label = f"{box_index} {x} {y} {w} {h}"
                    keypoints = data["keypoints"]
                    for name in kpt_names:
                        # 0: Invisible, 1: Occluded, 2: Visible
                        if name not in keypoints:
                            if self.has_visible:
                                label += " 0 0 0"
                            else:
                                label += " 0 0"
                        else:
                            x, y, visible = keypoints[name]
                            x = round((int(x) / image_width), 6)
                            y = round((int(y) / image_height), 6)
                            if self.has_visible:
                                label += f" {x} {y} {visible}"
                            else:
                                label += f" {x} {y}"

                    # Pad the label with zeros to meet
                    # the yolov8-pose model's training data format requirements
                    for _ in range(max_keypoints - len(kpt_names)):
                        if self.has_visible:
                            label += " 0 0 0"
                        else:
                            label += " 0 0"
                    f.write(f"{label}\n")
        return is_empty_file

    def custom_to_voc(
        self, image_file, input_file, output_dir, mode, skip_empty_files=False, excluded_labels=None
    ):
        if excluded_labels is None:
            excluded_labels = []
        is_emtpy_file = True
        image = cv2.imread(image_file)
        image_height, image_width, image_depth = image.shape
        if osp.exists(input_file):
            with open(input_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            shapes = data["shapes"]
        else:
            if not skip_empty_files:
                shapes = []
            else:
                return is_emtpy_file

        image_path = osp.basename(image_file)
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = osp.dirname(output_dir)
        ET.SubElement(root, "filename").text = osp.basename(image_path)
        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(image_width)
        ET.SubElement(size, "height").text = str(image_height)
        ET.SubElement(size, "depth").text = str(image_depth)
        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = (
            "https://github.com/CVHub520/X-AnyLabeling"
        )
        for shape in shapes:
            label = shape["label"]
            if label in excluded_labels:
                continue
            points = self.clamp_points(
                shape["points"], image_width, image_height
            )
            difficult = shape.get("difficult", False)
            object_elem = ET.SubElement(root, "object")
            ET.SubElement(object_elem, "name").text = label
            ET.SubElement(object_elem, "pose").text = "Unspecified"
            ET.SubElement(object_elem, "truncated").text = "0"
            ET.SubElement(object_elem, "occluded").text = "0"
            ET.SubElement(object_elem, "difficult").text = str(int(difficult))
            if shape["shape_type"] == "rectangle" and mode in [
                "rectangle",
                "polygon",
            ]:
                is_emtpy_file = False
                if len(points) == 2:
                    logger.warning(
                        "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                        "Please update your code to accommodate the new four-point mode."
                    )
                    points = rectangle_from_diagonal(points)
                xmin, ymin, xmax, ymax = self.calculate_bounding_box(points)
                bndbox = ET.SubElement(object_elem, "bndbox")
                ET.SubElement(bndbox, "xmin").text = str(int(xmin))
                ET.SubElement(bndbox, "ymin").text = str(int(ymin))
                ET.SubElement(bndbox, "xmax").text = str(int(xmax))
                ET.SubElement(bndbox, "ymax").text = str(int(ymax))
            elif shape["shape_type"] == "polygon" and mode == "polygon":
                if len(points) < 3:
                    continue
                is_emtpy_file = False
                xmin, ymin, xmax, ymax = self.calculate_bounding_box(points)
                bndbox = ET.SubElement(object_elem, "bndbox")
                ET.SubElement(bndbox, "xmin").text = str(int(xmin))
                ET.SubElement(bndbox, "ymin").text = str(int(ymin))
                ET.SubElement(bndbox, "xmax").text = str(int(xmax))
                ET.SubElement(bndbox, "ymax").text = str(int(ymax))
                polygon = ET.SubElement(object_elem, "polygon")
                for i, point in enumerate(points):
                    x_tag = ET.SubElement(polygon, f"x{i+1}")
                    y_tag = ET.SubElement(polygon, f"y{i+1}")
                    x_tag.text = str(point[0])
                    y_tag.text = str(point[1])

        xml_string = ET.tostring(root, encoding="utf-8")
        dom = minidom.parseString(xml_string)
        formatted_xml = dom.toprettyxml(indent="  ")

        with open(output_dir, "w", encoding="utf-8") as f:
            f.write(formatted_xml)

        return is_emtpy_file

    def custom_to_coco(self, image_list, input_path, output_path, mode, excluded_labels=None):
        coco_data = self._build_coco(image_list, input_path, mode, excluded_labels)
        output_file = osp.join(output_path, self._coco_file_name(mode))
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(coco_data, f, indent=4, ensure_ascii=False)

    @staticmethod
    def _coco_file_name(mode):
        return {
            "rectangle": "coco_detection.json",
            "polygon": "coco_instance_segmentation.json",
            "pose": "coco_keypoints.json",
            "rectangle_polygon": "coco_detection_segmentation.json",
        }.get(mode, "coco_annotations.json")

    def custom_to_coco_dataset(
        self,
        image_list,
        input_path,
        output_path,
        mode,
        ratios=(0.8, 0.1, 0.1),
        seed=0,
        excluded_labels=None,
    ):
        """导出可直接训练的 COCO 数据集：图片 + train/valid/test 各自一份标注。

        布局（RF-DETR / YOLO 通用）：
            output_path/train/_annotations.coco.json + 图片
            output_path/valid/_annotations.coco.json + 图片
            output_path/test/_annotations.coco.json  + 图片
        """
        coco_data = self._build_coco(image_list, input_path, mode, excluded_labels)

        # 按图片划分，保证同一张图的所有实例落在同一个 split
        path_by_name = {osp.basename(p): p for p in image_list}
        images = list(coco_data["images"])
        random.Random(seed).shuffle(images)
        total = len(images)
        n_train = int(total * ratios[0])
        n_valid = int(total * ratios[1])
        splits = {
            "train": images[:n_train],
            "valid": images[n_train : n_train + n_valid],
            "test": images[n_train + n_valid :],
        }

        anns_by_image = {}
        for ann in coco_data["annotations"]:
            anns_by_image.setdefault(ann["image_id"], []).append(ann)

        for split_name, split_images in splits.items():
            split_dir = osp.join(output_path, split_name)
            os.makedirs(split_dir, exist_ok=True)

            id_map = {
                img["id"]: new_id
                for new_id, img in enumerate(split_images, start=1)
            }
            new_images = []
            for img in split_images:
                item = dict(img)
                item["id"] = id_map[img["id"]]
                item["file_name"] = osp.basename(img["file_name"])
                new_images.append(item)
                src = path_by_name.get(item["file_name"])
                if src and osp.exists(src):
                    shutil.copy(src, osp.join(split_dir, item["file_name"]))

            new_anns = []
            for img in split_images:
                for ann in anns_by_image.get(img["id"], []):
                    item = dict(ann)
                    item["id"] = len(new_anns) + 1
                    item["image_id"] = id_map[img["id"]]
                    new_anns.append(item)

            split_coco = {
                key: coco_data[key]
                for key in ("info", "licenses", "categories")
                if key in coco_data
            }
            split_coco["images"] = new_images
            split_coco["annotations"] = new_anns
            with open(
                osp.join(split_dir, "_annotations.coco.json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(split_coco, f, indent=4, ensure_ascii=False)

    def _build_coco(self, image_list, input_path, mode, excluded_labels=None):
        if excluded_labels is None:
            excluded_labels = []
        coco_data = self.get_coco_data(mode)

        if mode in ["rectangle", "rectangle_polygon"]:
            for i, class_name in enumerate(self.classes):
                coco_data["categories"].append(
                    {"id": i + 1, "name": class_name, "supercategory": ""}
                )
        elif mode == "polygon":
            class_name_to_id = {}
            if self.classes[0] == "__ignore__":
                self.classes = self.classes[1:]
            if self.classes[0] != "_background_":
                self.classes = ["_background_"] + self.classes
            for i, class_name in enumerate(self.classes):
                class_name_to_id[class_name] = i
                coco_data["categories"].append(
                    {"id": i, "name": class_name, "supercategory": None}
                )
        elif mode == "pose":
            for i, (name, keypoints) in enumerate(self.pose_classes.items()):
                coco_data["categories"].append(
                    {
                        "id": i + 1,
                        "name": name,
                        "supercategory": "",
                        "keypoints": keypoints,
                        "skeleton": [],
                    }
                )

        image_id = 0
        annotation_id = 0

        for image_file in image_list:
            # Reset pose_data for each new image when in pose mode
            if mode == "pose":
                pose_data = {}
            elif mode == "polygon":
                polygon_data = {}
            elif mode == "rectangle_polygon":
                rect_items = []
                poly_items = []

            image_name = osp.basename(image_file)
            label_name = osp.splitext(image_name)[0] + ".json"
            label_file = osp.join(input_path, label_name)
            if not osp.exists(label_file):
                label_file = osp.join(osp.dirname(image_file), label_name)
                if not osp.exists(label_file):
                    continue

            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            image_width = data["imageWidth"]
            image_height = data["imageHeight"]
            coco_data["images"].append(
                {
                    "license": 0,
                    "url": None,
                    "file_name": image_name,
                    "height": image_height,
                    "width": image_width,
                    "date_captured": None,
                    "id": image_id,
                }
            )
            for shape in data["shapes"]:
                label = shape["label"]
                if label in excluded_labels:
                    continue
                points = self.clamp_points(
                    shape["points"], image_width, image_height
                )

                group_id = shape.get("group_id", None)
                if group_id is not None:
                    group_id = int(group_id)
                else:
                    group_id = hash(uuid.uuid1())

                difficult = shape.get("difficult", False)
                bbox, area = [], 0
                shape_type = shape["shape_type"]

                if mode == "pose":
                    if shape_type in ["point", "rectangle"]:
                        group_id = int(shape["group_id"])
                        if group_id not in pose_data:
                            pose_data[group_id] = {
                                "rectangle": [],
                                "keypoints": {},
                            }
                        if shape_type == "rectangle":
                            if len(points) == 2:
                                points = rectangle_from_diagonal(points)
                            pose_data[group_id]["rectangle"] = points
                            pose_data[group_id]["box_label"] = label
                        else:
                            x, y = points[0]
                            difficult = shape.get("difficult", False)
                            visible = 1 if difficult is True else 2
                            pose_data[group_id]["keypoints"][label] = [
                                x,
                                y,
                                visible,
                            ]

                elif mode == "rectangle":
                    if shape_type != "rectangle":
                        continue

                    if len(points) == 2:
                        logger.warning(
                            "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                            "Please update your code to accommodate the new four-point mode."
                        )
                        points = rectangle_from_diagonal(points)

                    x_min = min(points[0][0], points[2][0])
                    y_min = min(points[0][1], points[2][1])
                    x_max = max(points[0][0], points[2][0])
                    y_max = max(points[0][1], points[2][1])

                    width = x_max - x_min
                    height = y_max - y_min
                    bbox = [x_min, y_min, width, height]
                    area = width * height
                    class_id = self.classes.index(label)

                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id + 1,
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0,
                        "ignore": int(difficult),
                        "segmentation": [],
                    }
                    coco_data["annotations"].append(annotation)
                    annotation_id += 1

                elif mode == "polygon":
                    if shape_type != "polygon":
                        continue

                    if label == "__ignore__" or label not in class_name_to_id:
                        continue

                    instance = (label, group_id)

                    if instance not in polygon_data:
                        polygon_data[instance] = {
                            "label": label,
                            "difficult": difficult,
                            "segmentation": [],
                        }
                    flattened_points = [
                        coord for point in points for coord in point
                    ]
                    polygon_data[instance]["segmentation"].append(
                        flattened_points
                    )

                elif mode == "rectangle_polygon":
                    if label not in self.classes:
                        continue
                    # 配对用的 group_id 必须是标注里真实存在的值，
                    # 不能用上面兜底 hash 出来的随机值
                    raw_group_id = shape.get("group_id", None)
                    if raw_group_id is not None:
                        raw_group_id = int(raw_group_id)

                    if shape_type == "rectangle":
                        if len(points) == 2:
                            points = rectangle_from_diagonal(points)
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]
                        rect_items.append(
                            {
                                "label": label,
                                "bbox": [
                                    min(xs),
                                    min(ys),
                                    max(xs) - min(xs),
                                    max(ys) - min(ys),
                                ],
                                "difficult": difficult,
                                "group_id": raw_group_id,
                            }
                        )
                    elif shape_type == "polygon":
                        flattened_points = [
                            coord for point in points for coord in point
                        ]
                        xs = [p[0] for p in points]
                        ys = [p[1] for p in points]
                        poly_items.append(
                            {
                                "label": label,
                                "segmentation": [flattened_points],
                                "bbox": [
                                    min(xs),
                                    min(ys),
                                    max(xs) - min(xs),
                                    max(ys) - min(ys),
                                ],
                                "area": self.calculate_polygon_area(
                                    [flattened_points]
                                ),
                                "difficult": difficult,
                                "group_id": raw_group_id,
                            }
                        )

            if mode == "pose":
                for data in pose_data.values():
                    points = data["rectangle"]
                    box_label = data["box_label"]
                    class_id = self.classes.index(box_label)
                    if len(points) == 2:
                        logger.warning(
                            "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                            "Please update your code to accommodate the new four-point mode."
                        )
                        points = rectangle_from_diagonal(points)
                    x_min = min(points[0][0], points[2][0])
                    y_min = min(points[0][1], points[2][1])
                    x_max = max(points[0][0], points[2][0])
                    y_max = max(points[0][1], points[2][1])
                    width = x_max - x_min
                    height = y_max - y_min
                    bbox = [x_min, y_min, width, height]
                    area = width * height

                    keypoints = []
                    kpt_names = self.pose_classes[box_label]
                    num_keypoints = 0
                    for name in kpt_names:
                        # 0: Invisible, 1: Occluded, 2: Visible
                        if name not in data["keypoints"]:
                            if self.has_visible:
                                keypoints += [0, 0, 0]
                            else:
                                keypoints += [0, 0]
                        else:
                            num_keypoints += 1
                            x, y, visible = data["keypoints"][name]
                            x = int(x)
                            y = int(y)
                            if self.has_visible:
                                keypoints += [x, y, visible]
                            else:
                                keypoints += [x, y]

                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id + 1,
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0,
                        "keypoints": keypoints,
                        "num_keypoints": num_keypoints,
                        "ignore": int(difficult),
                        "segmentation": [],
                    }
                    coco_data["annotations"].append(annotation)
                    annotation_id += 1

            elif mode == "polygon":
                for _, data in polygon_data.items():
                    area = self.calculate_polygon_area(data["segmentation"])
                    bbox = self.get_min_enclosing_bbox(data["segmentation"])

                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_name_to_id[data["label"]],
                        "segmentation": data["segmentation"],
                        "area": area,
                        "bbox": bbox,
                        "iscrowd": 0,
                        "ignore": int(data["difficult"]),
                    }
                    coco_data["annotations"].append(annotation)

                    annotation_id += 1

            elif mode == "rectangle_polygon":
                used_rect = set()
                used_poly = set()

                def _push_instance(
                    label,
                    bbox,
                    segmentation,
                    area,
                    difficult,
                    bbox_synthesized=False,
                    seg_synthesized=False,
                ):
                    nonlocal annotation_id
                    ann = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": self.classes.index(label) + 1,
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0,
                        "ignore": int(difficult),
                        "segmentation": segmentation,
                    }
                    # 标记导出时补出来的框/掩膜，导入端据此判断该不该还原成
                    # 独立 shape。pycocotools 只读固定几个键，多余字段会被忽略
                    if bbox_synthesized:
                        ann["bbox_synthesized"] = 1
                    if seg_synthesized:
                        ann["seg_synthesized"] = 1
                    coco_data["annotations"].append(ann)
                    annotation_id += 1

                # 1) group_id 精确配对（同一实例的矩形和多边形）
                for pi, poly in enumerate(poly_items):
                    if poly["group_id"] is None:
                        continue
                    for ri, rect in enumerate(rect_items):
                        if ri in used_rect:
                            continue
                        if rect["label"] != poly["label"]:
                            continue
                        if rect["group_id"] != poly["group_id"]:
                            continue
                        _push_instance(
                            poly["label"],
                            rect["bbox"],
                            poly["segmentation"],
                            poly["area"],
                            poly["difficult"],
                        )
                        used_rect.add(ri)
                        used_poly.add(pi)
                        break

                # 2) 没有 group_id 时按 IoU 配对：
                #    掩膜外接框通常比手画的框略大一圈，用包含判定会全部落空，
                #    所以取外接框 IoU 最高且不低于 0.5 的那个矩形
                for pi, poly in enumerate(poly_items):
                    if pi in used_poly:
                        continue
                    best_ri = None
                    best_iou = 0.0
                    for ri, rect in enumerate(rect_items):
                        if ri in used_rect:
                            continue
                        if rect["label"] != poly["label"]:
                            continue
                        iou = self._bbox_iou(rect["bbox"], poly["bbox"])
                        if iou > best_iou:
                            best_iou = iou
                            best_ri = ri
                    if best_ri is not None and best_iou >= 0.5:
                        rect = rect_items[best_ri]
                        _push_instance(
                            poly["label"],
                            rect["bbox"],
                            poly["segmentation"],
                            poly["area"],
                            poly["difficult"],
                        )
                        used_rect.add(best_ri)
                        used_poly.add(pi)

                # 3) 落单的多边形：bbox 用外接框补
                for pi, poly in enumerate(poly_items):
                    if pi in used_poly:
                        continue
                    _push_instance(
                        poly["label"],
                        poly["bbox"],
                        poly["segmentation"],
                        poly["area"],
                        poly["difficult"],
                        bbox_synthesized=True,
                    )

                # 4) 落单的矩形：用 bbox 生成矩形多边形
                #    COCO 实例分割里不能留空 segmentation，
                #    pycocotools 评估时会对空数组报 IndexError
                for ri, rect in enumerate(rect_items):
                    if ri in used_rect:
                        continue
                    x, y, w, h = rect["bbox"]
                    _push_instance(
                        rect["label"],
                        rect["bbox"],
                        [[x, y, x + w, y, x + w, y + h, x, y + h]],
                        w * h,
                        rect["difficult"],
                        seg_synthesized=True,
                    )

            image_id += 1

        return coco_data

    @staticmethod
    def _is_bbox_corners(flat_points, xmin, ymin, xmax, ymax):
        """扁平多边形是否恰好就是 (xmin,ymin)-(xmax,ymax) 这个矩形的四角。"""
        if len(flat_points) != 8:
            return False
        pts = {
            (round(flat_points[i], 3), round(flat_points[i + 1], 3))
            for i in range(0, 8, 2)
        }
        corners = {
            (round(xmin, 3), round(ymin, 3)),
            (round(xmax, 3), round(ymin, 3)),
            (round(xmax, 3), round(ymax, 3)),
            (round(xmin, 3), round(ymax, 3)),
        }
        return pts == corners

    @staticmethod
    def _bbox_iou(a, b):
        """两个 xywh 框的 IoU。"""
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1 = max(ax, bx)
        iy1 = max(ay, by)
        ix2 = min(ax + aw, bx + bw)
        iy2 = min(ay + ah, by + bh)
        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def custom_to_dota(self, input_file, output_file):
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        w, h = data["imageWidth"], data["imageHeight"]
        with open(output_file, "w", encoding="utf-8") as f:
            for shape in data["shapes"]:
                points = shape["points"]
                shape_type = shape["shape_type"]
                if shape_type != "rotation" or len(points) != 4:
                    continue
                if not any(0 <= p[0] < w and 0 <= p[1] < h for p in points):
                    logger.warning(
                        f"{data['imagePath']}: Skip out of bounds coordinates of {points}!"
                    )
                    continue
                label = shape["label"]
                difficult = shape.get("difficult", False)
                x0 = points[0][0]
                y0 = points[0][1]
                x1 = points[1][0]
                y1 = points[1][1]
                x2 = points[2][0]
                y2 = points[2][1]
                x3 = points[3][0]
                y3 = points[3][1]
                f.write(
                    f"{x0} {y0} {x1} {y1} {x2} {y2} {x3} {y3} {label} {int(difficult)}\n"
                )

    def custom_to_mask(self, input_file, output_file, mapping_table):
        with open(input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        image_width = data["imageWidth"]
        image_height = data["imageHeight"]
        image_shape = (image_height, image_width)

        polygons = []
        for shape in data["shapes"]:
            shape_type = shape["shape_type"]
            if shape_type != "polygon":
                continue
            points = self.clamp_points(
                shape["points"], image_width, image_height
            )
            polygon = []
            for point in points:
                x, y = point
                polygon.append((int(x), int(y)))
            polygons.append(
                {
                    "label": shape["label"],
                    "polygon": polygon,
                }
            )

        output_format = mapping_table["type"]
        if output_format not in ["grayscale", "rgb"]:
            raise ValueError("Invalid output format specified")
        mapping_color = mapping_table["colors"]
        if output_format == "grayscale" and polygons:
            # Initialize binary_mask
            binary_mask = np.zeros(image_shape, dtype=np.uint8)
            # Sort polygons by area to handle overlapping (larger areas first)
            polygons.sort(
                key=lambda x: cv2.contourArea(np.array(x["polygon"])),
                reverse=True,
            )

            for item in polygons:
                label, polygon = item["label"], item["polygon"]
                if label in mapping_color:
                    mask = np.zeros(image_shape, dtype=np.uint8)
                    cv2.fillPoly(
                        mask,
                        [np.array(polygon, dtype=np.int32)],
                        mapping_color[label],
                    )
                    # Only update unassigned pixels (where binary_mask is still 0)
                    binary_mask = np.where(binary_mask == 0, mask, binary_mask)

            cv2.imencode(".png", binary_mask)[1].tofile(output_file)

        elif output_format == "rgb" and polygons:
            # Initialize rgb_mask
            color_mask = np.zeros(
                (image_height, image_width, 3), dtype=np.uint8
            )
            polygons.sort(
                key=lambda x: cv2.contourArea(np.array(x["polygon"])),
                reverse=True,
            )

            for item in polygons:
                label, polygon = item["label"], item["polygon"]
                if label in mapping_color:
                    color = mapping_color[label]
                    # Create mask for current polygon
                    curr_mask = np.zeros(image_shape[:2], dtype=np.uint8)
                    cv2.fillPoly(
                        curr_mask, [np.array(polygon, dtype=np.int32)], 1
                    )
                    # Only update pixels that haven't been assigned yet
                    unassigned = np.all(color_mask == 0, axis=2)
                    color_mask[curr_mask.astype(bool) & unassigned] = color

            cv2.imencode(".png", cv2.cvtColor(color_mask, cv2.COLOR_BGR2RGB))[
                1
            ].tofile(output_file)

    def custom_to_mot(self, input_path, save_path):
        mot_structure = {
            "sequence": dict(
                name="MOT",
                imDir=osp.basename(save_path),
                frameRate=30,
                seqLength=None,
                imWidth=None,
                imHeight=None,
                imExt=None,
            ),
            "det": [],
            "gt": [],
        }
        seg_len, im_widht, im_height, im_ext = 0, None, None, None

        label_file_list = os.listdir(input_path)
        label_file_list.sort(
            key=lambda x: (
                int(osp.splitext(x.rsplit("-", 1)[-1])[0])
                if osp.splitext(x.rsplit("-", 1)[-1])[0].isdigit()
                else 0
            )
        )

        for label_file_name in label_file_list:
            if not label_file_name.endswith("json"):
                continue
            label_file = os.path.join(input_path, label_file_name)
            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            seg_len += 1
            if im_widht is None:
                im_widht = data["imageWidth"]
            if im_height is None:
                im_height = data["imageHeight"]
            if im_ext is None:
                im_ext = osp.splitext(osp.basename(data["imagePath"]))[-1]

            frame_id = osp.splitext(label_file_name.rsplit("_")[-1])[0]
            if frame_id.isdigit():
                frame_id = int(frame_id)
            else:
                match = re.search(r"\d+", frame_id)
                frame_id = int(match.group()) if match else 0

            for shape in data["shapes"]:
                if shape["shape_type"] != "rectangle":
                    continue
                diccicult = shape.get("diccicult", False)
                class_id = int(self.classes.index(shape["label"]))
                track_id = int(shape["group_id"]) if shape["group_id"] else -1
                points = self.clamp_points(
                    shape["points"], im_widht, im_height
                )
                if len(points) == 2:
                    logger.warning(
                        "UserWarning: Diagonal vertex mode is deprecated in X-AnyLabeling release v2.2.0 or later.\n"
                        "Please update your code to accommodate the new four-point mode."
                    )
                    points = rectangle_from_diagonal(points)
                xmin = int(points[0][0])
                ymin = int(points[0][1])
                xmax = int(points[2][0])
                ymax = int(points[2][1])
                boxw = xmax - xmin
                boxh = ymax - ymin
                det = [frame_id, -1, xmin, ymin, boxw, boxh, 1, -1, -1, -1]
                gt = [
                    frame_id,
                    track_id,
                    xmin,
                    ymin,
                    boxw,
                    boxh,
                    int(not diccicult),
                    class_id,
                    1,
                ]
                mot_structure["det"].append(det)
                mot_structure["gt"].append(gt)

        # Save seqinfo.ini
        mot_structure["sequence"]["seqLength"] = seg_len
        mot_structure["sequence"]["imWidth"] = im_widht
        mot_structure["sequence"]["imHeight"] = im_height
        mot_structure["sequence"]["imExt"] = im_ext
        config = configparser.ConfigParser()
        config.add_section("Sequence")
        for key, value in mot_structure["sequence"].items():
            config["Sequence"][key] = str(value)
        with open(osp.join(save_path, "seqinfo.ini"), "w") as f:
            config.write(f)
        # Save det.txt
        with open(osp.join(save_path, "det.txt"), "w", encoding="utf-8") as f:
            for row in mot_structure["det"]:
                f.write(",".join(map(str, row)) + "\n")
        # Save gt.txt
        with open(osp.join(save_path, "gt.txt"), "w", encoding="utf-8") as f:
            for row in mot_structure["gt"]:
                f.write(",".join(map(str, row)) + "\n")

    def custom_to_mots(self, input_path, save_path):
        mots_structure = {
            "sequence": dict(
                name="MOTS",
                imDir=osp.basename(save_path),
                frameRate=30,
                seqLength=None,
                imWidth=None,
                imHeight=None,
                imExt=None,
            ),
            "gt": [],
        }
        seg_len, im_widht, im_height, im_ext = 0, None, None, None

        label_file_list = os.listdir(input_path)
        label_file_list.sort(
            key=lambda x: (
                int(osp.splitext(x.rsplit("-", 1)[-1])[0])
                if osp.splitext(x.rsplit("-", 1)[-1])[0].isdigit()
                else 0
            )
        )

        for label_file_name in label_file_list:
            if not label_file_name.endswith("json"):
                continue
            label_file = os.path.join(input_path, label_file_name)
            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            seg_len += 1
            if im_widht is None:
                im_widht = data["imageWidth"]
            if im_height is None:
                im_height = data["imageHeight"]
            if im_ext is None:
                im_ext = osp.splitext(osp.basename(data["imagePath"]))[-1]

            frame_id = osp.splitext(label_file_name.split("_")[-1])[0]
            if frame_id.isdigit():
                frame_id = int(frame_id)
            else:
                match = re.search(r"\d+", frame_id)
                frame_id = int(match.group()) if match else 0

            for shape in data["shapes"]:
                if shape["shape_type"] != "polygon":
                    continue
                class_id = int(self.classes.index(shape["label"]))
                track_id = int(shape["group_id"]) if shape["group_id"] else -1
                points = self.clamp_points(
                    shape["points"], im_widht, im_height
                )
                gt = [
                    frame_id,
                    track_id,
                    class_id,
                    im_height,
                    im_widht,
                    points,
                ]
                mots_structure["gt"].append(gt)

        # Save seqinfo.ini
        mots_structure["sequence"]["seqLength"] = seg_len
        mots_structure["sequence"]["imWidth"] = im_widht
        mots_structure["sequence"]["imHeight"] = im_height
        mots_structure["sequence"]["imExt"] = im_ext
        config = configparser.ConfigParser()
        config.add_section("Sequence")
        for key, value in mots_structure["sequence"].items():
            config["Sequence"][key] = str(value)
        with open(osp.join(save_path, "seqinfo.ini"), "w") as f:
            config.write(f)
        # Save gt.txt
        with open(
            osp.join(save_path, "custom_gt.txt"), "w", encoding="utf-8"
        ) as f:
            for row in mots_structure["gt"]:
                f.write(" ".join(map(str, row)) + "\n")

    def custom_to_odvg(self, image_list, label_path, save_path):
        # Save label_map.json
        label_map = {}
        for i, c in enumerate(self.classes):
            label_map[i] = c
        label_map_file = osp.join(save_path, "label_map.json")
        with open(label_map_file, "w") as f:
            json.dump(label_map, f)
        # Save od.json
        od_data = []
        for image_file in image_list:
            image_name = osp.basename(image_file)
            label_name = osp.splitext(image_name)[0] + ".json"
            label_file = osp.join(label_path, label_name)
            if not osp.exists(label_file):
                label_file = osp.join(osp.dirname(image_file), label_name)
            img = cv2.imdecode(np.fromfile(image_file, dtype=np.uint8), 1)
            height, width = img.shape[:2]
            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            instances = []
            for shape in data["shapes"]:
                if (
                    shape["shape_type"] != "rectangle"
                    or shape["label"] not in self.classes
                ):
                    continue
                points = self.clamp_points(shape["points"], width, height)
                xmin = float(points[0][0])
                ymin = float(points[0][1])
                xmax = float(points[2][0])
                ymax = float(points[2][1])
                bbox = [xmin, ymin, xmax, ymax]
                label = self.classes.index(shape["label"])
                category = shape["label"]
                instances.append(
                    {"bbox": bbox, "label": label, "category": category}
                )
            od_data.append(
                {
                    "filename": image_name,
                    "height": height,
                    "width": width,
                    "detection": {"instances": instances},
                }
            )
        od_file = osp.join(save_path, "od.json")
        with jsonlines.open(od_file, mode="w") as writer:
            writer.write_all(od_data)

    def custom_to_vlm_r1_ovd(
        self, image_list, label_path, save_path, prefix=""
    ):
        with jsonlines.open(save_path, mode="w") as writer:
            for i, image_file in enumerate(image_list):
                image_name = osp.basename(image_file)
                label_name = osp.splitext(image_name)[0] + ".json"
                label_file = osp.join(label_path, label_name)
                if not osp.exists(label_file):
                    label_file = osp.join(osp.dirname(image_file), label_name)

                img = cv2.imdecode(np.fromfile(image_file, dtype=np.uint8), 1)
                height, width = img.shape[:2]

                with open(label_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                box_labels, unique_labels = [], set()
                for shape in data["shapes"]:
                    if shape["shape_type"] != "rectangle":
                        continue

                    points = self.clamp_points(shape["points"], width, height)
                    xmin = int(points[0][0])
                    ymin = int(points[0][1])
                    xmax = int(points[2][0])
                    ymax = int(points[2][1])

                    label = shape["label"]
                    if not self.classes:
                        box_labels.append(
                            {
                                "bbox_2d": [xmin, ymin, xmax, ymax],
                                "label": label,
                            }
                        )
                        unique_labels.add(label)
                    else:
                        if label in self.classes:
                            box_labels.append(
                                {
                                    "bbox_2d": [xmin, ymin, xmax, ymax],
                                    "label": label,
                                }
                            )
                            unique_labels.add(label)

                if not box_labels and not self.classes:
                    continue

                if self.classes and not box_labels:
                    answer = "None"
                else:
                    box_strings = [
                        f'{{"bbox_2d": {b["bbox_2d"]}, "label": "{b["label"]}"}}'
                        for b in box_labels
                    ]
                    boxes_str = ",\n ".join(box_strings)
                    answer = f"""```json\n[\n{boxes_str}\n]\n```"""

                if self.classes:
                    labels = self.classes
                else:
                    labels = list(unique_labels)

                question = f"Please carefully check the image and detect the following objects: {labels}. "
                question = (
                    question
                    + 'Output the bbox coordinates of detected objects in JSON format in <answer></answer>. The bbox coordinate format should be: \n```json\n[{"bbox_2d": [x1, y1, x2, y2], "label": "object name"},\n{"bbox_2d": [x1, y1, x2, y2], "label": "object name"},\n...\n]\n```\n. If no targets are detected in the image, simply respond with "None".'
                )

                item = {
                    "id": i + 1,
                    "image": prefix + image_name,
                    "conversations": [
                        {"from": "human", "value": question},
                        {"from": "assistant", "value": answer},
                    ],
                }

                writer.write(item)

    def custom_to_ppocr(self, image_file, label_file, save_path, mode):
        if not osp.exists(label_file):
            return
        image_name = osp.basename(image_file)
        prefix = osp.splitext(image_name)[0]
        dir_name = osp.basename(osp.dirname(image_file))

        avaliable_shape_types = ["rectangle", "rotation", "polygon"]
        img = cv2.imdecode(np.fromfile(image_file, dtype=np.uint8), 1)
        with open(label_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        image_width = data["imageWidth"]
        image_height = data["imageHeight"]

        if mode == "rec":
            crop_img_count, rec_gt, annotations = 0, [], []
            Label_file = osp.join(save_path, "Label.txt")
            rec_gt_file = osp.join(save_path, "rec_gt.txt")
            save_crop_img_path = osp.join(save_path, "crop_img")

            for shape in data["shapes"]:
                shape_type = shape["shape_type"]
                if shape_type not in avaliable_shape_types:
                    continue
                transcription = shape["description"]
                difficult = shape.get("difficult", False)
                points = [
                    list(map(int, p))
                    for p in self.clamp_points(
                        shape["points"], image_width, image_height
                    )
                ]
                annotations.append(
                    dict(
                        transcription=transcription,
                        points=points,
                        difficult=difficult,
                    )
                )
                if len(points) > 4:
                    points = self.gen_quad_from_poly(np.array(points))
                assert len(points) == 4
                img_crop = self.get_rotate_crop_image(
                    img, np.array(points, np.float32)
                )
                if img_crop is None:
                    logger.warning(
                        f"Can not recognise the detection box in {image_file}. Please change manually"
                    )
                    continue
                crop_img_filenmame = f"{prefix}_crop_{crop_img_count}.jpg"
                crop_img_file = osp.join(
                    save_crop_img_path, crop_img_filenmame
                )
                cv2.imwrite(crop_img_file, img_crop)
                rec_gt.append(
                    f"crop_img/{crop_img_filenmame}\t{transcription}\n"
                )
                crop_img_count += 1
            if annotations:
                Label = f"{dir_name}/{image_name}\t{json.dumps(annotations, ensure_ascii=False)}\n"
                with open(Label_file, "a", encoding="utf-8") as f:
                    f.write(Label)
                with open(rec_gt_file, "a", encoding="utf-8") as f:
                    for item in rec_gt:
                        f.write(item)
        elif mode == "kie":
            annotations, class_set = [], set()
            ppocr_kie_file = osp.join(save_path, "ppocr_kie.json")
            for shape in data["shapes"]:
                shape_type = shape["shape_type"]
                if shape_type not in avaliable_shape_types:
                    continue
                label = shape["label"]
                class_set.add(label)
                transcription = shape["description"]
                group_id = shape.get("group_id", 0)
                kie_linking = shape.get("kie_linking", [])
                difficult = shape.get("difficult", False)
                points = [list(map(int, p)) for p in shape["points"]]
                annotations.append(
                    dict(
                        transcription=transcription,
                        label=label,
                        points=points,
                        difficult=difficult,
                        id=group_id,
                        linking=kie_linking,
                    )
                )
            if annotations:
                item = f"{dir_name}/{image_name}\t{json.dumps(annotations, ensure_ascii=False)}\n"
                with open(ppocr_kie_file, "a", encoding="utf-8") as f:
                    f.write(item)
            return class_set

    def custom_to_labelplus(self, image_list, label_dir_path, save_path):
        """
        Export annotations to LabelPlus format.

        LabelPlus format uses the top-right corner of rectangles or point positions
        as normalized coordinates [x, y, 1].

        Args:
            image_list: List of image file paths
            label_dir_path: Directory containing label JSON files
            save_path: Output file path for LabelPlus format
        """
        # Collect all unique labels
        all_labels = set()
        annotations_by_image = {}

        # First pass: collect labels and annotations
        for image_file in image_list:
            image_name = osp.basename(image_file)
            label_file_name = osp.splitext(image_name)[0] + ".json"
            label_file = osp.join(label_dir_path, label_file_name)

            if not osp.exists(label_file):
                label_file = osp.join(osp.dirname(image_file), label_file_name)

            if not osp.exists(label_file):
                continue

            with open(label_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            image_width = data["imageWidth"]
            image_height = data["imageHeight"]

            annotations = []
            for shape in data["shapes"]:
                label = shape["label"]
                all_labels.add(label)
                shape_type = shape["shape_type"]
                points = shape["points"]

                # Extract coordinate based on shape type
                if shape_type == "point" and len(points) >= 1:
                    # For point annotation, use the point position
                    x = points[0][0]
                    y = points[0][1]
                elif shape_type in ["rectangle", "rotation", "rotation3", "rectangle3"] and len(points) >= 2:
                    # For rectangle, use top-right corner
                    # Find the point with maximum x and minimum y (top-right)
                    x_coords = [p[0] for p in points]
                    y_coords = [p[1] for p in points]

                    # Top-right corner: max x, min y
                    max_x = max(x_coords)
                    min_y = min(y_coords)

                    # Find the actual top-right point (closest to max_x and min_y)
                    min_dist = float('inf')
                    top_right_x, top_right_y = max_x, min_y

                    for px, py in points:
                        dist = (px - max_x) ** 2 + (py - min_y) ** 2
                        if dist < min_dist:
                            min_dist = dist
                            top_right_x, top_right_y = px, py

                    x = top_right_x
                    y = top_right_y
                else:
                    # Skip unsupported shape types
                    continue

                # Normalize coordinates
                norm_x = x / image_width
                norm_y = y / image_height

                # Get description text
                description = shape.get("description", "")

                annotations.append({
                    'label': label,
                    'coords': [norm_x, norm_y],
                    'description': description
                })

            if annotations:
                annotations_by_image[image_name] = annotations

        # Write LabelPlus format file
        with open(save_path, "w", encoding="utf-8") as f:
            # Write header
            f.write("1,0\n")
            f.write("-\n")

            # Write labels
            sorted_labels = sorted(all_labels)
            label_to_index = {label: idx for idx, label in enumerate(sorted_labels)}

            for label in sorted_labels:
                f.write(f"{label}\n")

            f.write("-\n")
            f.write("Default Comment\n")
            f.write(" You can edit me\n")
            f.write("\n")

            # Write annotations for each image
            for image_name in sorted(annotations_by_image.keys()):
                annotations = annotations_by_image[image_name]

                f.write(f"\n>>>>>>>>[{image_name}]<<<<<<<<\n")

                for idx, ann in enumerate(annotations, start=1):
                    # Label index starts from 1 (not 0)
                    label_index = label_to_index[ann['label']] + 1
                    coords_str = f"{ann['coords'][0]:.3f},{ann['coords'][1]:.3f},{label_index}"

                    f.write(f"----------------[{idx}]----------------[{coords_str}]\n")

                    # Write description (or empty line if no description)
                    description = ann.get('description', '').strip()
                    f.write(f"{description}\n")

                    # Always write a second empty line
                    f.write("\n")

                # Extra empty line between images
                f.write("\n")

    def labelplus_to_custom(self, input_file, output_dir_path, image_dir_path):
        """
        将 LabelPlus 格式导入为 X-AnyLabeling 格式

        参数:
            input_file: LabelPlus 格式文本文件路径
            output_dir_path: 保存 JSON 文件的目录
            image_dir_path: 包含图像文件的目录
        """
        with open(input_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 解析文件头获取标签列表
        labels = []
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line == "-":
                i += 1
                # 读取标签直到下一个 "-"
                while i < len(lines):
                    line = lines[i].strip()
                    if line == "-":
                        break
                    if line:
                        labels.append(line)
                    i += 1
                break
            i += 1

        # 按图像解析标注
        annotations_by_image = {}
        current_image = None
        i = 0

        while i < len(lines):
            line = lines[i].strip()

            # 检查图像标记
            if line.startswith(">>>>>>>>[") and line.endswith("]<<<<<<<<"):
                current_image = line[9:-9]  # 提取图像名称
                annotations_by_image[current_image] = []
                i += 1
                continue

            # 检查标注行
            if line.startswith("----------------[") and current_image:
                # 解析格式: ----------------[1]----------------[0.967,0.433,2]
                parts = line.split("]----------------[")
                if len(parts) == 2:
                    coords_str = parts[1].rstrip("]")
                    coords = coords_str.split(",")

                    if len(coords) == 3:
                        norm_x = float(coords[0])
                        norm_y = float(coords[1])
                        label_index = int(coords[2]) - 1  # 从1开始转换为从0开始

                        logger.info(f"解析坐标: norm_x={norm_x}, norm_y={norm_y}, label_index={label_index}")

                        # 获取下一行的 description 文本
                        description = ""
                        if i + 1 < len(lines):
                            next_line = lines[i + 1].rstrip("\n")
                            if next_line and not next_line.startswith(">>>>>>>>[") and not next_line.startswith("----------------["):
                                description = next_line

                        # 获取标签名称
                        label = labels[label_index] if 0 <= label_index < len(labels) else "unknown"

                        annotations_by_image[current_image].append({
                            'x': norm_x,
                            'y': norm_y,
                            'label': label,
                            'description': description
                        })

            i += 1

        # Create JSON files for each image
        for image_name, annotations in annotations_by_image.items():
            image_path = osp.join(image_dir_path, image_name)

            if not osp.exists(image_path):
                logger.warning(f"Image not found: {image_path}")
                continue

            # Get image dimensions
            try:
                with Image.open(image_path) as img:
                    image_width, image_height = img.size
            except Exception as e:
                logger.error(f"Failed to open image {image_path}: {e}")
                continue

            # 创建标注形状
            shapes = []
            for ann in annotations:
                # LabelPlus 存储的是归一化坐标（0-1范围），需要转换为像素坐标
                x = ann['x'] * image_width
                y = ann['y'] * image_height

                logger.info(f"图像 {image_name}: 归一化坐标 ({ann['x']:.3f}, {ann['y']:.3f}) -> 像素坐标 ({x:.1f}, {y:.1f}), 图像尺寸 {image_width}x{image_height}")

                shape = {
                    "label": ann['label'],
                    "score": None,
                    "points": [[x, y]],
                    "group_id": None,
                    "description": ann['description'],
                    "difficult": False,
                    "shape_type": "point",
                    "flags": {},
                    "attributes": {},
                    "kie_linking": []
                }
                shapes.append(shape)

            # Create output JSON
            output_data = {
                "version": __version__,
                "flags": {},
                "shapes": shapes,
                "imagePath": image_name,
                "imageData": None,
                "imageHeight": image_height,
                "imageWidth": image_width,
                "description": ""
            }

            # Save JSON file
            output_file = osp.join(output_dir_path, osp.splitext(image_name)[0] + ".json")
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

    def manga109_to_custom(self, input_xml, image_dir_path, output_dir_path):
        """
        将 Manga109-s 数据集的 XML 标注导入为 X-AnyLabeling 格式。

        参数:
            input_xml: Manga109 标注 XML 文件路径
            image_dir_path: 包含漫画图片文件的目录
            output_dir_path: 保存 JSON 文件的目录

        返回:
            (成功数, 失败数, 输出文件列表)
        """
        try:
            tree = ET.parse(input_xml)
        except ET.ParseError as e:
            logger.error(f"XML 解析失败 {input_xml}: {e}")
            return 0, 1, []
        root = tree.getroot()

        # 角色 id -> 名称 映射（当前 label 使用元素类型，角色名保留以备扩展）
        character_names = {}
        characters = root.find("characters")
        if characters is not None:
            for character in characters.findall("character"):
                character_names[character.get("id")] = character.get("name")

        pages = root.find("pages")
        if pages is None:
            logger.error(f"未找到 <pages> 节点: {input_xml}")
            return 0, 1, []

        success_count = 0
        fail_count = 0
        output_files = []
        skipped_pages = []

        for page in pages.findall("page"):
            index = page.get("index")
            if index is None:
                continue
            try:
                page_index = int(index)
            except ValueError:
                continue

            image_name = f"{page_index:03d}.jpg"
            image_path = osp.join(image_dir_path, image_name)

            if not osp.exists(image_path):
                skipped_pages.append(page_index)
                continue

            try:
                image_width = int(page.get("width"))
                image_height = int(page.get("height"))
            except (TypeError, ValueError):
                skipped_pages.append(page_index)
                continue

            shapes = []
            for elem in page:
                tag = elem.tag
                if tag not in ("body", "face", "frame", "text"):
                    continue
                try:
                    xmin = float(elem.get("xmin"))
                    ymin = float(elem.get("ymin"))
                    xmax = float(elem.get("xmax"))
                    ymax = float(elem.get("ymax"))
                except (TypeError, ValueError):
                    continue

                description = ""
                if tag == "text":
                    description = (elem.text or "").strip()

                shape = {
                    "label": tag,
                    "score": None,
                    "points": [
                        [xmin, ymin],
                        [xmax, ymin],
                        [xmax, ymax],
                        [xmin, ymax],
                    ],
                    "group_id": None,
                    "description": description,
                    "difficult": False,
                    "shape_type": "rectangle",
                    "flags": {},
                    "attributes": {},
                    "kie_linking": [],
                }
                shapes.append(shape)

            output_data = {
                "version": __version__,
                "flags": {},
                "shapes": shapes,
                "imagePath": image_name,
                "imageData": None,
                "imageHeight": image_height,
                "imageWidth": image_width,
                "description": "",
            }

            output_file = osp.join(output_dir_path, f"{page_index:03d}.json")
            try:
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(output_data, f, ensure_ascii=False, indent=2)
                success_count += 1
                output_files.append(output_file)
            except OSError as e:
                logger.error(f"写入 JSON 失败 {output_file}: {e}")
                fail_count += 1

        if skipped_pages:
            logger.info(
                f"跳过未找到图片的页面: {skipped_pages}"
            )
        return success_count, fail_count, output_files
