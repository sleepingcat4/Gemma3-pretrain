from dataset import TokenizedDatasetPreparer

prep = TokenizedDatasetPreparer(
    dataset_name="roneneldan/TinyStories",
    text_field="text",
)
prep.prepare()

