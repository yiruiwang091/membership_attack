# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python (colx531-lab)
#     language: python
#     name: colx531-lab
# ---

# %%
import zlib
from datasets import load_dataset


class ZlibMethod:

    def __init__(self):
        pass

    def score(self, text):

        text_bytes = text.encode("utf-8")

        if len(text_bytes) == 0:
            return 0.0

        compressed = zlib.compress(text_bytes)

        return len(compressed) / len(text_bytes)

    def predict(self, texts):

        scores = []

        for t in texts:
            scores.append(self.score(t))

        return scores


if __name__ == "__main__":

    # load dataset from HuggingFace
    dataset = load_dataset("UBC-SLIME/colx_531_group_project")

    test_data = dataset["test"]

    texts = test_data["text"]
    ids = test_data["id"]

    model = ZlibMethod()

    scores = model.predict(texts)

    # save predictions
    import pandas as pd

    df = pd.DataFrame({
        "id": ids,
        "label": scores
    })

    df.to_csv("submissions/week2_submission_zlib.csv", index=False)

    print("Predictions saved to submissions/week2_submission_zlib.csv")
