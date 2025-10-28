#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : config.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/5/5 20:29
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

import yaml
from utils.tools import get_pwd


class ConfigLoader:
    """ 配置类 """

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls, *args, **kwargs)
            return cls._instance
        return cls._instance

    def __init__(self):
        with open(get_pwd("configs","model_config.yaml"),"r") as config:
            self.config = yaml.safe_load(config.read())



