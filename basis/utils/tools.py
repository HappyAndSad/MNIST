#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @File    : tools.py
# @Author  : HappyAndSad
# @Version : 1.0
# @Time    : 2025/5/5 20:30
# @Desc    : 这个懒虫没写描述 (￣皿￣╬)

__author__ = "HappyAndSad"

from pathlib import Path

def get_pwd(*args)->Path:
    path = Path(__file__).parent.parent
    for arg in args:
        path = Path.joinpath(path, arg)
    return path