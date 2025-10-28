import os.path
import unittest
from utils.tools import get_pwd

class TestTools(unittest.TestCase):
    def test_getpwd(self):
        self.assertEqual(os.path.abspath(__file__), str(get_pwd("tests/utils/test_tools.py")))  # add assertion here


if __name__ == '__main__':
    unittest.main()
