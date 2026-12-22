# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


def transform_scores_batched(examples):
    """Convert cumulative rollout scores into marginal changes."""
    new_scores_batch = []
    for scores_list in examples["scores"]:
        scores = scores_list.copy()
        # Walk backwards so each predecessor is still a cumulative score.
        for i in range(len(scores) - 1, 0, -1):
            scores[i] -= scores[i - 1]
        new_scores_batch.append(scores)
    return {"scores": new_scores_batch}
