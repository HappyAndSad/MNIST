#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : dataloader.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/04/27 14:52:36
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)
from collections import defaultdict
from utils.mnist_loader import load_mnist
import numpy as np

class DataLoader:
    """数据加载类"""
    
    def __init__(self,config) -> None:
        """初始化函数"""
        self.data_path = config['data']['data_path']
        self.test_split = config['data']['test_split']
        self.batch_size = config['training']['batch_size']

    def load_data(self) -> None:
        """导入数据"""
        data = load_mnist(self.data_path)
        # X 表示特征矩阵，y表示目标变量
        X = data[:,1:]
        y = data[:,0:].astype(int)
        
        # 分层抽样
        class_indices = defaultdict(list) #indeices 索引
        for idx,label in enumerate(y):
            class_indices[label].append(idx) #将数据按值分类

        X_train,X_test,y_train,y_test = [],[],[],[]

        for label,indices in class_indices.items():
            n_test = int(len(indices)* self.test_split)
            shuffled_indices = np.random.permutation(indices)  # 用于生成一个随机排列的索引数组

            test_indices  = shuffled_indices[:n_test]
            train_indices = shuffled_indices[n_test:]

            X_test.extend(X[test_indices])
            X_train.extend(X[train_indices])
            y_test.extend(y[test_indices])
            y_train.extend(y[train_indices])

        return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test)

    def get_batches(self,X,y)->tuple:
        """按批次切分"""
        n_samples = X.shape[0]
        for i in range(0,n_samples,self.batch_size):
            yield X[i:i + self.batch_size], y[i:i + self.batch_size]
