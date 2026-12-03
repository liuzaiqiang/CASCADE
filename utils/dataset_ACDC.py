#!/usr/bin/env python
# -*- coding:utf-8 -*-

import os
import random
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from lib.file_load_audit import audit_load


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class ACDCdataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        list_path = os.path.join(list_dir, self.split+'.txt')
        with audit_load('ACDC_split_list', list_path, split=self.split) as audit:
            with open(list_path, encoding="utf-8") as stream:
                self.sample_list = [line.strip() for line in stream if line.strip()]
            if not self.sample_list:
                raise ValueError("Empty ACDC split: " + self.split)
            audit['sample_count'] = len(self.sample_list)
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train" or self.split == "valid":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, self.split, slice_name)
            with audit_load('ACDC_sample_'+self.split, data_path, group=os.path.dirname(data_path),
                            split=self.split, first_sample=True, format='NPZ') as audit:
                with np.load(data_path, allow_pickle=False) as data:
                    image, label = data['img'], data['label']
                audit.update(image_shape=list(image.shape), label_shape=list(label.shape),
                             image_dtype=str(image.dtype), label_dtype=str(label.dtype))
        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}".format(vol_name)
            with audit_load('ACDC_sample_'+self.split, filepath, group=os.path.dirname(filepath),
                            split=self.split, first_sample=True, format='NPZ') as audit:
                with np.load(filepath, allow_pickle=False) as data:
                    image, label = data['img'], data['label']
                audit.update(image_shape=list(image.shape), label_shape=list(label.shape),
                             image_dtype=str(image.dtype), label_dtype=str(label.dtype))

        sample = {'image': image, 'label': label}
        if self.transform and self.split == "train":
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample