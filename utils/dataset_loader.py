import pandas as pd


class DatasetLoader:

    def __init__(self, url):
        self.url = url

    def load(self):
        return pd.read_csv(self.url)