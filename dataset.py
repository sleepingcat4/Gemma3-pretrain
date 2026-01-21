import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm.auto import tqdm

class TokenizedDatasetPreparer:
    def __init__(
        self,
        dataset_name,
        config_name=None,
        text_field="text",
        splits=None,
        encoding="gpt2",
        num_proc=8,
        total_batches=1024
    ):
        self.dataset_name = dataset_name
        self.config_name = config_name
        self.text_field = text_field
        self.splits = splits
        self.enc = tiktoken.get_encoding(encoding)
        self.num_proc = num_proc
        self.total_batches = total_batches

        if splits is None:
            self.ds = load_dataset(dataset_name, config_name)
        else:
            self.ds = load_dataset(dataset_name, config_name, split=splits)

    def process(self, example):
        ids = self.enc.encode_ordinary(example[self.text_field])
        return {"ids": ids, "len": len(ids)}

    def prepare(self, output_dir="."):
        tokenized = self.ds.map(
            self.process,
            remove_columns=[self.text_field],
            num_proc=self.num_proc
        )

        if not isinstance(tokenized, dict):
            tokenized = {"train": tokenized}

        for split, dset in tokenized.items():
            arr_len = np.sum(dset["len"], dtype=np.uint64)
            path = os.path.join(output_dir, f"{split}.bin")
            arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(arr_len,))
            idx = 0

            for batch_idx in tqdm(range(self.total_batches), desc=f"writing {split}.bin"):
                batch = dset.shard(
                    num_shards=self.total_batches,
                    index=batch_idx,
                    contiguous=True
                ).with_format("numpy")
                arr_batch = np.concatenate(batch["ids"])
                arr[idx:idx + len(arr_batch)] = arr_batch
                idx += len(arr_batch)

            arr.flush()
