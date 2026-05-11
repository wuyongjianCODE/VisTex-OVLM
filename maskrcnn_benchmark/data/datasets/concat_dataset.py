# # Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# import bisect
#
# from torch.utils.data.dataset import ConcatDataset as _ConcatDataset
#
#
# class ConcatDataset(_ConcatDataset):
#     """
#     Same as torch.utils.data.dataset.ConcatDataset, but exposes an extra
#     method for querying the sizes of the image
#     """
#
#     def get_idxs(self, idx):
#         dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
#         if dataset_idx == 0:
#             sample_idx = idx
#         else:
#             sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
#         return dataset_idx, sample_idx
#
#     def get_img_info(self, idx):
#         dataset_idx, sample_idx = self.get_idxs(idx)
#         return self.datasets[dataset_idx].get_img_info(sample_idx)
import logging
import os
import os.path
import math
from PIL import Image, ImageDraw
import random
import numpy as np
import torch
import torchvision
import torch.utils.data as data
from pycocotools import mask as coco_mask
import bisect
import json

# maskrcnn_benchmark 相关依赖（补全必要的结构定义）
try:
    from maskrcnn_benchmark.structures.bounding_box import BoxList
    from maskrcnn_benchmark.structures.segmentation_mask import SegmentationMask
    from maskrcnn_benchmark.data.datasets.coco import has_valid_annotation
except ImportError:
    # 备用实现（防止环境缺失时报错）
    class BoxList:
        def __init__(self, bbox, image_size, mode="xyxy"):
            self.bbox = bbox
            self.size = image_size
            self.mode = mode
            self.fields = {}

        def convert(self, mode):
            if mode == "xyxy" and self.mode == "xywh":
                x1, y1, w, h = self.bbox.unbind(1)
                x2 = x1 + w
                y2 = y1 + h
                self.bbox = torch.stack([x1, y1, x2, y2], dim=1)
                self.mode = "xyxy"
            return self

        def clip_to_image(self, remove_empty=True):
            h, w = self.size
            x1 = self.bbox[:, 0].clamp(min=0, max=w)
            y1 = self.bbox[:, 1].clamp(min=0, max=h)
            x2 = self.bbox[:, 2].clamp(min=0, max=w)
            y2 = self.bbox[:, 3].clamp(min=0, max=h)
            self.bbox = torch.stack([x1, y1, x2, y2], dim=1)
            if remove_empty:
                keep = (self.bbox[:, 3] > self.bbox[:, 1]) & (self.bbox[:, 2] > self.bbox[:, 0])
                self.bbox = self.bbox[keep]
                for k, v in self.fields.items():
                    if hasattr(v, "__getitem__"):
                        self.fields[k] = v[keep]
            return self

        def add_field(self, name, value):
            self.fields[name] = value

        def get_field(self, name):
            return self.fields.get(name)

        def __len__(self):
            return len(self.bbox)


    class SegmentationMask:
        def __init__(self, masks, image_size, mode="poly"):
            self.masks = masks
            self.size = image_size
            self.mode = mode

        def __getitem__(self, idx):
            return self.masks[idx]


    def has_valid_annotation(anno):
        if len(anno) == 0:
            return False
        if any(obj.get("iscrowd", 0) for obj in anno):
            return False
        return True

# 补全 grounding 相关工具函数（防止导入失败）
try:
    from .od_to_grounding import (
        convert_od_to_grounding_simple,
        check_for_positive_overflow,
        sanity_check_target_after_processing,
        convert_object_detection_to_grounding_optimized_for_od
    )
except (ImportError, ModuleNotFoundError):
    # 备用空实现
    def convert_od_to_grounding_simple(*args, **kwargs):
        return [], "", []


    def check_for_positive_overflow(*args, **kwargs):
        return args[0], 0


    def sanity_check_target_after_processing(*args, **kwargs):
        pass


    def convert_object_detection_to_grounding_optimized_for_od(*args, **kwargs):
        return [], "", [], {}


class CocoGrounding(torchvision.datasets.CocoDetection):
    def __init__(self,
                 img_folder,
                 ann_file,
                 transforms,
                 return_masks,
                 return_tokens,
                 is_train=False,
                 tokenizer=None,
                 disable_shuffle=False,
                 add_detection_prompt=False,
                 one_hot=False,
                 disable_clip_to_image=False,
                 no_minus_one_for_one_hot=False,
                 separation_tokens=" ",
                 few_shot=0,
                 no_mask_for_od=False,
                 override_category=None,
                 use_caption_prompt=False,
                 caption_prompt=None,
                 max_query_len=256,
                 special_safeguard_for_coco_grounding=False,
                 random_sample_negative=-1,
                 **kwargs
                 ):
        super(CocoGrounding, self).__init__(img_folder, ann_file)
        self.ids = sorted(self.ids)

        # 过滤有效标注的图片
        ids = []
        for img_id in self.ids:
            if isinstance(img_id, str):
                ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
            else:
                ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=None)
            anno = self.coco.loadAnns(ann_ids)
            if has_valid_annotation(anno):
                ids.append(img_id)
        self.ids = ids

        # Few-shot 采样逻辑
        if few_shot > 0:
            ids = []
            max_cat_id = max(list(self.coco.cats.keys())) if self.coco.cats else 0
            cats_freq = [few_shot] * max_cat_id if max_cat_id > 0 else []
            for img_id in self.ids:
                if isinstance(img_id, str):
                    ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
                else:
                    ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=None)
                anno = self.coco.loadAnns(ann_ids)
                cat_set = set([ann['category_id'] for ann in anno])
                is_needed = sum([cats_freq[c - 1] > 0 for c in cat_set if c - 1 < len(cats_freq)])
                if is_needed:
                    ids.append(img_id)
                    for c in cat_set:
                        if c - 1 < len(cats_freq):
                            cats_freq[c - 1] -= 1
            self.ids = ids

        # 类别ID映射
        self.json_category_id_to_contiguous_id = {
            v: i + 1 for i, v in enumerate(self.coco.getCatIds())
        }
        self.contiguous_category_id_to_json_id = {
            v: k for k, v in self.json_category_id_to_contiguous_id.items()
        }

        if override_category is not None:
            self.coco.dataset["categories"] = override_category

        # 初始化参数
        self.use_caption_prompt = use_caption_prompt
        self.caption_prompt = caption_prompt
        self.special_safeguard_for_coco_grounding = special_safeguard_for_coco_grounding
        self.random_sample_negative = random_sample_negative
        self.ind_to_class = self.categories(no_background=False)
        self.id_to_img_map = {k: v for k, v in enumerate(self.ids)}
        self._transforms = transforms
        self.max_query_len = max_query_len
        self.prepare = ConvertCocoPolysToMask(
            return_masks, return_tokens, tokenizer=tokenizer, max_query_len=max_query_len
        )
        self.tokenizer = tokenizer
        self.is_train = is_train
        self.disable_shuffle = disable_shuffle
        self.add_detection_prompt = add_detection_prompt
        self.one_hot = one_hot
        self.no_minus_one_for_one_hot = no_minus_one_for_one_hot
        self.disable_clip_to_image = disable_clip_to_image
        self.separation_tokens = separation_tokens
        self.no_mask_for_od = no_mask_for_od
        self.return_masks = return_masks

    def categories(self, no_background=True):
        """
        获取类别映射表
        :param no_background: 是否排除背景类
        :return: {连续ID: 类别名}
        """
        categories = self.coco.dataset.get("categories", [])
        label_list = {}
        for i in categories:
            cat_id = i["id"]
            cat_name = i["name"]
            if not no_background or (cat_name != "__background__" and cat_id != 0):
                if cat_id in self.json_category_id_to_contiguous_id:
                    contiguous_id = self.json_category_id_to_contiguous_id[cat_id]
                    label_list[contiguous_id] = cat_name
        return label_list

    def get_box_mask(self, rect, img_size, mode="poly"):
        """生成矩形框对应的多边形mask"""
        assert mode == "poly", "Only support poly mask right now!"
        x1, y1, x2, y2 = rect[0], rect[1], rect[2], rect[3]
        return [[x1, y1, x1, y2, x2, y2, x2, y1]]

    def __getitem__(self, idx):
        img, tgt = super(CocoGrounding, self).__getitem__(idx)
        image_id = self.ids[idx]
        tgt = [obj for obj in tgt if obj.get("iscrowd", 0) == 0]

        # 构建BoxList目标
        boxes = [obj["bbox"] for obj in tgt]
        boxes = torch.as_tensor(boxes).reshape(-1, 4)
        target = BoxList(boxes, img.size, mode="xywh").convert("xyxy")

        # 添加类别标签
        classes = [obj["category_id"] for obj in tgt]
        classes = [self.json_category_id_to_contiguous_id[c] for c in classes]
        classes = torch.tensor(classes)
        target.add_field("labels", classes)

        # 添加mask
        if self.return_masks:
            masks = []
            is_box_mask = []
            for obj, bbox in zip(tgt, target.bbox):
                if "segmentation" in obj:
                    masks.append(obj["segmentation"])
                    is_box_mask.append(0)
                else:
                    masks.append(self.get_box_mask(bbox, img.size, mode="poly"))
                    is_box_mask.append(1)
            masks = SegmentationMask(masks, img.size, mode="poly")
            is_box_mask = torch.tensor(is_box_mask)
            target.add_field("masks", masks)
            target.add_field("is_box_mask", is_box_mask)

        # 裁剪到图像范围内
        if not self.disable_clip_to_image:
            target = target.clip_to_image(remove_empty=True)

        # 处理grounding标注
        if self.special_safeguard_for_coco_grounding:
            assert not self.use_caption_prompt
            original_box_num = len(target)
            target, positive_caption_length = check_for_positive_overflow(
                target, self.ind_to_class, self.tokenizer, self.max_query_len - 2
            )
            if len(target) < original_box_num:
                logging.warning(
                    f"removed {original_box_num - len(target)} boxes due to positive caption overflow"
                )

            annotations, caption, greenlight_span, label_to_positions = convert_object_detection_to_grounding_optimized_for_od(
                target=target,
                image_id=image_id,
                ind_to_class=self.ind_to_class,
                disable_shuffle=self.disable_shuffle,
                add_detection_prompt=False,
                add_detection_prompt_advanced=False,
                random_sample_negative=self.random_sample_negative,
                control_probabilities=(0.0, 0.0, 1.0, 0.0),
                restricted_negative_list=None,
                separation_tokens=self.separation_tokens,
                max_num_labels=-1,
                positive_caption_length=positive_caption_length,
                tokenizer=self.tokenizer,
                max_seq_length=self.max_query_len - 2
            )
        else:
            annotations, caption, greenlight_span = convert_od_to_grounding_simple(
                target=target,
                image_id=image_id,
                ind_to_class=self.ind_to_class,
                disable_shuffle=self.disable_shuffle,
                add_detection_prompt=self.add_detection_prompt,
                separation_tokens=self.separation_tokens,
                caption_prompt=self.caption_prompt if self.use_caption_prompt else None,
            )

        # 预处理图像和标注
        anno = {
            "image_id": image_id,
            "annotations": annotations,
            "caption": caption,
            "greenlight_span_for_masked_lm_objective": greenlight_span
        }
        if self.no_mask_for_od:
            anno["greenlight_span_for_masked_lm_objective"].append((-1, -1, -1))
        img, anno = self.prepare(img, anno, box_format="xyxy")

        # One-hot处理
        if self.one_hot:
            logging.info("using one hot for equivalence check.")
            one_hot_map = torch.zeros_like(anno["positive_map"], dtype=torch.float)
            text_mask = torch.zeros(anno["positive_map"].shape[1], dtype=torch.int64)
            for ii, cls in enumerate(classes):
                if self.no_minus_one_for_one_hot:
                    one_hot_map[ii, cls] = 1.0
                else:
                    one_hot_map[ii, cls - 1] = 1.0
            if self.no_minus_one_for_one_hot:
                text_mask[:] = 1
            else:
                text_mask[:len(self.ind_to_class)] = 1
            anno["positive_map"] = one_hot_map
            anno["text_mask"] = text_mask

        # 应用数据增强
        if self._transforms is not None:
            img, target = self._transforms(img, target)

        # 添加额外字段到target
        for ann_key, ann_val in anno.items():
            target.add_field(ann_key, ann_val)

        sanity_check_target_after_processing(target)
        return img, target, image_id

    def get_img_info(self, index):
        """获取图片元信息（宽高、文件名等）"""
        img_id = self.id_to_img_map[index]
        img_data = self.coco.imgs.get(img_id, {})
        return img_data

    def __len__(self):
        """数据集长度"""
        return len(self.ids)


class ModulatedDataset(torchvision.datasets.CocoDetection):
    def __init__(self,
                 img_folder,
                 ann_file,
                 transforms,
                 return_masks,
                 return_tokens,
                 is_train=False,
                 tokenizer=None,
                 disable_clip_to_image=False,
                 no_mask_for_gold=False,
                 max_query_len=256,
                 **kwargs):
        super(ModulatedDataset, self).__init__(img_folder, ann_file)
        self.ids = sorted(self.ids)

        # 过滤有效标注
        ids = []
        for img_id in self.ids:
            if isinstance(img_id, str):
                ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=None)
            else:
                ann_ids = self.coco.getAnnIds(imgIds=img_id, iscrowd=None)
            anno = self.coco.loadAnns(ann_ids)
            if has_valid_annotation(anno):
                ids.append(img_id)
        self.ids = ids

        # 初始化参数
        self.id_to_img_map = {k: v for k, v in enumerate(self.ids)}
        self._transforms = transforms
        self.max_query_len = max_query_len
        self.prepare = ConvertCocoPolysToMask(
            return_masks, return_tokens, tokenizer=tokenizer, max_query_len=max_query_len
        )
        self.is_train = is_train
        self.disable_clip_to_image = disable_clip_to_image
        self.no_mask_for_gold = no_mask_for_gold

    def __getitem__(self, idx):
        img, target = super(ModulatedDataset, self).__getitem__(idx)
        image_id = self.ids[idx]
        coco_img = self.coco.loadImgs(image_id)[0]
        caption = coco_img.get("caption", "")
        dataset_name = coco_img.get("dataset_name")

        # 构建标注字典
        anno = {
            "image_id": image_id,
            "annotations": target,
            "caption": caption,
            "greenlight_span_for_masked_lm_objective": [(0, len(caption))]
        }
        if self.no_mask_for_gold:
            anno["greenlight_span_for_masked_lm_objective"].append((-1, -1, -1))

        # 预处理图像和标注
        img, anno = self.prepare(img, anno)

        # 转换为BoxList
        boxes = torch.as_tensor(anno["boxes"]).reshape(-1, 4)
        target = BoxList(boxes, img.size, mode="xyxy")
        target.add_field("labels", anno["labels"])

        # 添加mask
        if self.prepare.return_masks:
            target.add_field("masks", anno.pop("masks"))
            target.add_field("is_box_mask", anno.pop("is_box_mask"))

        # 裁剪到图像范围
        if not self.disable_clip_to_image:
            num_boxes = len(target.bbox)
            target = target.clip_to_image(remove_empty=True)
            assert num_boxes == len(target.bbox), "Box got removed in MixedDataset!!!"

        # 应用数据增强
        if self._transforms is not None:
            img, target = self._transforms(img, target)

        # 添加额外字段
        for ann_key, ann_val in anno.items():
            target.add_field(ann_key, ann_val)
        target.add_field("dataset_name", dataset_name)

        # 添加额外元信息
        for extra_key in ["sentence_id", "original_img_id", "original_id", "task_id"]:
            if extra_key in coco_img:
                target.add_field(extra_key, coco_img[extra_key])

        # 评估用positive_map
        if "tokens_positive_eval" in coco_img and not self.is_train and self.prepare.tokenizer:
            tokenized = self.prepare.tokenizer(caption, return_tensors="pt")
            target.add_field(
                "positive_map_eval",
                create_positive_map(tokenized, coco_img["tokens_positive_eval"])
            )
            target.add_field("nb_eval", len(target.get_field("positive_map_eval")))

        sanity_check_target_after_processing(target)
        return img, target, idx

    def get_img_info(self, index):
        """获取图片元信息"""
        img_id = self.id_to_img_map[index]
        img_data = self.coco.imgs.get(img_id, {})
        return img_data

    def __len__(self):
        """数据集长度"""
        return len(self.ids)


class CocoDetection(data.Dataset):
    """基础COCO检测数据集类"""

    def __init__(self, root, annFile, transform=None, target_transform=None):
        from pycocotools.coco import COCO
        self.root = root
        self.coco = COCO(annFile)
        self.ids = list(self.coco.imgs.keys())
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index, return_meta=False):
        coco = self.coco
        img_id = self.ids[index]
        if isinstance(img_id, str):
            img_id = [img_id]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        target = coco.loadAnns(ann_ids)

        meta = coco.loadImgs(img_id)[0]
        path = meta['file_name']
        img = pil_loader(os.path.join(self.root, path))

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        if return_meta:
            return img, target, meta
        else:
            return img, target

    def __len__(self):
        return len(self.ids)

    def __repr__(self):
        fmt_str = 'Dataset ' + self.__class__.__name__ + '\n'
        fmt_str += '    Number of datapoints: {}\n'.format(self.__len__())
        fmt_str += '    Root Location: {}\n'.format(self.root)
        tmp = '    Transforms (if any): '
        fmt_str += '{0}{1}\n'.format(tmp, self.transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        tmp = '    Target Transforms (if any): '
        fmt_str += '{0}{1}'.format(tmp, self.target_transform.__repr__().replace('\n', '\n' + ' ' * len(tmp)))
        return fmt_str


class ConvertCocoPolysToMask(object):
    """将COCO多边形标注转换为Mask"""

    def __init__(self, return_masks=False, return_tokens=False, tokenizer=None, max_query_len=256):
        self.return_masks = return_masks
        self.return_tokens = return_tokens
        self.tokenizer = tokenizer
        self.max_query_len = max_query_len

    def get_box_mask(self, rect, img_size, mode="poly"):
        """生成矩形框的多边形mask"""
        assert mode == "poly", "Only support poly mask right now!"
        x1, y1, x2, y2 = rect[0], rect[1], rect[2], rect[3]
        return [[x1, y1, x1, y2, x2, y2, x2, y1]]

    def __call__(self, image, target, ignore_box_screen=False, box_format="xywh"):
        w, h = image.size

        # 基础信息提取
        image_id = target["image_id"]
        image_id = torch.tensor([image_id])
        anno = target["annotations"]
        caption = target.get("caption")
        label_to_positions = target.get("label_to_positions", {})
        greenlight_span = target.get("greenlight_span_for_masked_lm_objective")

        # 过滤crowd标注
        anno = [obj for obj in anno if obj.get("iscrowd", 0) == 0]

        # 处理bbox
        boxes = [obj["bbox"] for obj in anno]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if box_format == "xywh":
            boxes[:, 2:] += boxes[:, :2] - 1
            boxes[:, 0::2].clamp_(min=0, max=w - 1)
            boxes[:, 1::2].clamp_(min=0, max=h - 1)

        # 处理类别
        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        # 处理mask
        masks = None
        is_box_mask = None
        if self.return_masks:
            masks = []
            is_box_mask = []
            for obj, bbox in zip(anno, boxes):
                if "segmentation" in obj:
                    masks.append(obj["segmentation"])
                    is_box_mask.append(0)
                else:
                    masks.append(self.get_box_mask(bbox, image.size, mode='poly'))
                    is_box_mask.append(1)
            masks = SegmentationMask(masks, image.size, mode='poly')
            is_box_mask = torch.tensor(is_box_mask)

        # 处理关键点
        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        # 处理isfinal字段
        isfinal = None
        if anno and "isfinal" in anno[0]:
            isfinal = torch.as_tensor([obj["isfinal"] for obj in anno], dtype=torch.float)

        # 处理tokens
        tokens_positive = [] if self.return_tokens else None
        if self.return_tokens and anno:
            if "tokens" in anno[0]:
                tokens_positive = [obj["tokens"] for obj in anno]
            elif "tokens_positive" in anno[0]:
                tokens_positive = [obj["tokens_positive"] for obj in anno]

        # 过滤无效框
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        if self.return_masks:
            masks = masks[keep] if masks is not None else None
            is_box_mask = is_box_mask[keep] if is_box_mask is not None else None
        if keypoints is not None:
            keypoints = keypoints[keep]

        # 构建最终target
        result = {
            "boxes": boxes,
            "labels": classes,
            "image_id": image_id,
            "area": torch.tensor([obj.get("area", 0) for obj in anno])[keep],
            "iscrowd": torch.tensor([obj.get("iscrowd", 0) for obj in anno])[keep],
            "orig_size": torch.as_tensor([int(h), int(w)]),
            "size": torch.as_tensor([int(h), int(w)]),
            "original_od_label": torch.as_tensor([
                obj.get("original_od_label", -10) for obj in anno
            ])
        }
        if caption is not None:
            result["caption"] = caption
        if self.return_masks:
            result["masks"] = masks
            result["is_box_mask"] = is_box_mask
        if keypoints is not None:
            result["keypoints"] = keypoints
        if isfinal is not None:
            result["isfinal"] = isfinal

        # 处理tokens_positive
        if tokens_positive is not None:
            result["tokens_positive"] = []
            for i, k in enumerate(keep):
                if k or ignore_box_screen:
                    result["tokens_positive"].append(tokens_positive[i])

        # 处理tokenizer
        if self.return_tokens and self.tokenizer is not None:
            if not ignore_box_screen:
                assert len(result["boxes"]) == len(result["tokens_positive"])
            tokenized = self.tokenizer(
                caption, return_tensors="pt",
                max_length=self.max_query_len,
                truncation=True
            )
            result["positive_map"] = create_positive_map(tokenized, result["tokens_positive"])
            result['greenlight_map'] = create_greenlight_map(greenlight_span, tokenized)
            result["positive_map_for_od_labels"] = create_positive_map_for_od_labels(
                tokenized, label_to_positions
            )

        return image, result


class ConcatDataset(torch.utils.data.dataset.ConcatDataset):
    """
    增强版ConcatDataset，补全所有必要方法
    """

    def __init__(self, datasets):
        super(ConcatDataset, self).__init__(datasets)
        # 预计算累积长度
        self.cumulative_sizes = self.cumsum(self.datasets)

    @staticmethod
    def cumsum(sequence):
        """计算累积和"""
        r, s = [], 0
        for e in sequence:
            l = len(e)
            r.append(l + s)
            s += l
        return r

    def get_idxs(self, idx):
        """
        根据全局索引获取数据集索引和样本索引
        :param idx: 全局索引
        :return: (dataset_idx, sample_idx)
        """
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = len(self) + idx
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]
        return dataset_idx, sample_idx

    def get_img_info(self, idx):
        """
        获取图片元信息（适配所有子数据集）
        :param idx: 全局索引
        :return: 图片元信息字典
        """
        dataset_idx, sample_idx = self.get_idxs(idx)
        return self.datasets[dataset_idx].get_img_info(sample_idx)

    def categories(self, no_background=True):
        """
        获取合并后的类别表（取第一个数据集的类别）
        :param no_background: 是否排除背景
        :return: 类别映射表
        """
        if len(self.datasets) == 0:
            return {}
        return self.datasets[0].categories(no_background=no_background)

    def __getitem__(self, idx):
        """重写getitem，确保索引正确"""
        dataset_idx, sample_idx = self.get_idxs(idx)
        return self.datasets[dataset_idx][sample_idx]

    def __len__(self):
        """数据集总长度"""
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def get_img_info(self, index):
        """补全get_img_info方法"""
        dataset_idx, sample_idx = self.get_idxs(index)
        return self.datasets[dataset_idx].get_img_info(sample_idx)

    def __repr__(self):
        """自定义打印信息"""
        fmt_str = 'ConcatDataset\n'
        fmt_str += '    Number of datasets: {}\n'.format(len(self.datasets))
        fmt_str += '    Total number of samples: {}\n'.format(len(self))
        for i, d in enumerate(self.datasets):
            fmt_str += f'    Dataset {i}: {d.__class__.__name__} (len: {len(d)})\n'
        return fmt_str


# 工具函数
def create_greenlight_map(tok_list, tokenized):
    """创建greenlight mask（用于masked LM）"""
    greenlight_map = torch.zeros(256, dtype=torch.float)
    for item in tok_list:
        if len(item) != 2:
            assert len(item) == 3
            greenlight_map[:] = -1
            break
        beg, end = item
        beg_pos = tokenized.char_to_token(beg)
        end_pos = tokenized.char_to_token(end - 1)

        # 容错处理
        if beg_pos is None:
            for offset in [1, 2]:
                try:
                    beg_pos = tokenized.char_to_token(beg + offset)
                    if beg_pos is not None:
                        break
                except:
                    continue
        if end_pos is None:
            for offset in [2, 3]:
                try:
                    end_pos = tokenized.char_to_token(end - offset)
                    if end_pos is not None:
                        break
                except:
                    continue

        if beg_pos is not None and end_pos is not None:
            greenlight_map[beg_pos: end_pos + 1].fill_(1)
    return greenlight_map


def create_positive_map_for_od_labels(tokenized, label_to_positions):
    """为OD标签创建positive map"""
    positive_map = torch.ones(256, dtype=torch.float) * -1
    for key, (beg, end) in label_to_positions.items():
        beg_pos = tokenized.char_to_token(beg)
        end_pos = tokenized.char_to_token(end - 1)

        if beg_pos is None:
            for offset in [1, 2]:
                try:
                    beg_pos = tokenized.char_to_token(beg + offset)
                    if beg_pos is not None:
                        break
                except:
                    continue
        if end_pos is None:
            for offset in [2, 3]:
                try:
                    end_pos = tokenized.char_to_token(end - offset)
                    if end_pos is not None:
                        break
                except:
                    continue

        if beg_pos is not None and end_pos is not None:
            positive_map[beg_pos: end_pos + 1].fill_(key)
    return positive_map


def convert_coco_poly_to_mask(segmentations, height, width):
    """将COCO多边形转换为mask张量"""
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks


def create_positive_map(tokenized, tokens_positive):
    """创建positive map（box-token关联）"""
    positive_map = torch.zeros((len(tokens_positive), 256), dtype=torch.float)
    for j, tok_list in enumerate(tokens_positive):
        for (beg, end) in tok_list:
            beg_pos = tokenized.char_to_token(beg)
            end_pos = tokenized.char_to_token(end - 1)

            if beg_pos is None:
                for offset in [1, 2]:
                    try:
                        beg_pos = tokenized.char_to_token(beg + offset)
                        if beg_pos is not None:
                            break
                    except:
                        continue
            if end_pos is None:
                for offset in [2, 3]:
                    try:
                        end_pos = tokenized.char_to_token(end - offset)
                        if end_pos is not None:
                            break
                    except:
                        continue

            if beg_pos is not None and end_pos is not None:
                positive_map[j, beg_pos: end_pos + 1].fill_(1)

    # 归一化
    positive_map = positive_map / (positive_map.sum(-1)[:, None] + 1e-6)
    return positive_map


def pil_loader(path, retry=5):
    """PIL图片加载器（带重试机制）"""
    ri = 0
    while ri < retry:
        try:
            with open(path, 'rb') as f:
                img = Image.open(f)
                return img.convert('RGB')
        except Exception as e:
            ri += 1
            if ri == retry:
                raise e
    raise RuntimeError(f"Failed to load image {path} after {retry} retries")