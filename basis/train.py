#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : train.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/5/5 20:26
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

import configs.configloader
from  utils.mnist_loader import  load_mnist,batch_load_mnist
from models.utils import cross_entropy_loss,accuracy
from models.nn_model import TwoLayerNN


def main():
    """主函数说明"""
    config = configs.configloader.ConfigLoader().config
    (X_train,y_train),(X_test,y_test) = load_mnist(config["data"]["data_path"])
    #print(X_train.shape)
    model = TwoLayerNN(
        input_dim = config['model']['input_dim'],
        hidden_dim = config['model']['hidden_dim'],
        output_dim = config['model']['output_dim'])
    model = model.load_model()
    # 按批次训练
    for epoch in range(config['training']['epochs']):
        for X_batch,y_batch in batch_load_mnist(X_train,y_train,config['training']['batch_size']):
            probs = model.forward(X_batch)
            loss = cross_entropy_loss(probs,y_batch)
            model.backward(X_batch,y_batch,
                           lr = config['training']['learning_rate'],
                           weight_decay = config['training']['weight_decay'])

        val_probs = model.forward(X_test)
        val_acc = accuracy(val_probs,y_test)
        print(f"Epoch {epoch + 1}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}")
    model.save_model()

if __name__ == '__main__':
    main()
