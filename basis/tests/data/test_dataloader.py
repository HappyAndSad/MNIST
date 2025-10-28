import unittest
import yaml
from data.dataloader import DataLoader
from utils.tools import get_pwd

class TestDataLoader(unittest.TestCase):
    def setUp(self):
        with get_pwd("configs/model_config.yaml").open("r") as f:
            config = yaml.safe_load(f)
        self.dataloader = DataLoader(config)
        self.assertIsNone(self.dataloader)

    # def test_load_data(self):
    #     data = self.dataloader.load_data()
    #     # self.assert

if __name__ == '__main__':
    unittest.main()
