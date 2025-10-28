#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : mnist_loader.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/4/30 16:57
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

import numpy as np
import struct
from utils.tools import get_pwd
from pathlib import Path


def __load_mnist_images(file:Path):
    """读取MNIST图像二进制文件"""
    with file.open("rb") as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, rows*cols)
    return images.astype(np.float32) / 255.0  # 归一化到[0,1]

def __load_mnist_labels(file:Path):
    """读取MNIST标签二进制文件"""
    with file.open("rb") as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

def load_mnist(data_dir):
    """加载完整MNIST数据集"""
    train_images = __load_mnist_images(get_pwd(f"{data_dir}/train-images-idx3-ubyte"))
    train_labels = __load_mnist_labels(get_pwd(f"{data_dir}/train-labels-idx1-ubyte"))
    test_images = __load_mnist_images(get_pwd(f"{data_dir}/t10k-images-idx3-ubyte"))
    test_labels = __load_mnist_labels(get_pwd(f"{data_dir}/t10k-labels-idx1-ubyte"))
    return (train_images, train_labels), (test_images, test_labels)

def batch_load_mnist(X,y,batch_size):
    """批次导入数据"""
    n_samples = X.shape[0]
    for i in range(0, n_samples, batch_size):
        yield X[i:i + batch_size], y[i:i + batch_size]

