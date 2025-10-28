#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : nn_model.py.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/5/1 15:07
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

import numpy as np
from models.utils import relu,soft_max
from utils.tools import get_pwd
from configs import configloader


class TwoLayerNN:
    """两层训练模型"""

    def __init__(self, input_dim, hidden_dim, output_dim, activation='relu'):
        self.config = configloader.ConfigLoader().config
        input_dim = self.config['model']['input_dim']
        hidden_dim =  self.config['model']['hidden_dim']
        output_dim =  self.config['model']['output_dim']

        # He初始化隐藏层权重
        self.W1  = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)

        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(1.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)

        self.activation = activation

    def forward(self, X):
        """前向传播"""
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self._activation_func()
        self.z2 = self.a1 @ self.W2 + self.b2
        self.probs = soft_max(self.z2)
        return self.probs

    def backward(self,X,y_true,lr=0.01,weight_decay=0.0):
        """反向传播"""
        m = X.shape[0]

        # 输出层梯度
        y_one_hot = np.eye(self.W2.shape[1])[y_true] # one_hot
        dz2 = (self.probs - y_one_hot)/m
        dw2 = self.a1.T @ dz2 + weight_decay * self.W2
        db2 = np.sum(dz2,axis=0)

        # 隐藏层梯度
        dz1 = ( dz2 @ self.W2.T ) * ( self.z1 )
        dw1 = X.T @ dz1
        db1 = np.sum(dz1,axis=0)

        self.W1 -= lr * dw1
        self.b1 -= lr * db1
        self.W2 -= lr * dw2
        self.b2 -= lr * db2

    def _activation_func(self):
        """激活函数"""
        func = globals().get(f"{self.activation}")
        if func:
            result =  func(self.z1)
        else:
            print(f"Error:Function {self.activation} not found. Use relu ")
            result = relu(self.z1)  # rule
        return result

    def save_model(self):
        np.savez(get_pwd( self.config['training']['save_path']),
                W1 = self.W1,
                b1 = self.b1,
                W2 = self.W2,
                b2 = self.b2)

    def load_model(self):
        data = np.load(get_pwd( self.config['training']['save_path']))
        model = TwoLayerNN(
        input_dim = self.config['model']['input_dim'],
        hidden_dim = self.config['model']['hidden_dim'],
        output_dim = self.config['model']['output_dim'])
        model.W1 = data['W1']
        model.b1 = data['b1']
        model.W2 = data['W2']
        model.b2 = data['b2']
        return model


