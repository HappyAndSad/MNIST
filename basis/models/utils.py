#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : utils.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/5/4 22:09
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

import numpy as np

def relu(z):
    """激活函数"""
    return  np.maximum(0,z)

def soft_max(z,eps=1e-15):
    """输出函数"""
    exp_x = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_x / (exp_x.sum(axis=1, keepdims=True)+eps)

def cross_entropy_loss(y_pred, y_true):
    """交叉熵损失"""
    m = y_true.shape[0]
    log_likelihood = -np.log(y_pred[range(m), y_true] + 1e-15)
    return np.sum(log_likelihood) / m

def accuracy(y_pred,y_true):
    """计算准确率"""
    return np.mean(np.argmax(y_pred, axis=1) == y_true)
