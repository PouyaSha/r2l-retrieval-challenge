import abc
import json
from typing import Dict
from pathlib import Path

class BaseRetriever(abc.ABC):
    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        self.corpus: Dict[str, str] = {}
        self.queries: Dict[str, str] = {}
        
    @abc.abstractmethod
    def load_data(self) -> None:
        pass
        
    @abc.abstractmethod
    def build_index(self) -> None:
        pass
        
    @abc.abstractmethod
    def retrieve(self, top_k: int = 100) -> Dict[str, Dict[str, float]]:
        pass
        
    def save_results(self, results: Dict[str, Dict[str, float]], output_path: str) -> None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with open(out_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=4)
