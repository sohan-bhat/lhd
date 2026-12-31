# Rules

These rules were fixed before any run was scored.

## Which posts count

A post counts as one real bug when all six points are true.

1. The program in the post trains a neural network, and the training ends with no crash.
2. The author reports bad training, such as a loss or an accuracy that stays the same, gets worse, or is far too low.
3. The accepted answer names a defect in the program and gives the fix.
4. The defect changes the training, through the data, the network, the loss, the optimizer, or the training loop. A defect only in the prediction or in the metric does not count.
5. The fixed network has the same weight layers with the same shapes, because a healthy range is measured on healthy runs of the same network.
6. The post gives enough of the program to build the same network and the same training. The data is the same public or generated data, or a stand-in with the shape, the units, and the task of the post.

An answer that clearly leaves the network unable to learn gives no fix, so the post fails point 3. A training of a single step has no epochs to record, so the post fails point 6. The first failed point is recorded for every other post.

## Where the posts come from

The first search takes Stack Overflow questions with an accepted answer. The second search takes every other question in the [public dump of Stack Overflow](https://huggingface.co/datasets/mikex86/stackoverflow-posts) up to June 2023 that has a tag and a word of the first search. The third search takes the questions in this dump that have a tag but no word of the first search, and all questions in the [public dumps](https://archive.org/details/stackexchange) of Data Science, Cross Validated, and Artificial Intelligence Stack Exchange up to April 2024.

For a question with no accepted answer, the answer with the most votes and at least one vote has the place of the accepted answer. A fixed filter in `src/realbugs/choose.py` removes posts with no network, no training, a crash, or no sign of bad training. The second and the third search also take posts that show a loss or an optimizer but no call that trains the network, and the second search includes such posts from the first search.

The posts are read in batches of 40. The first search and the first 6 batches of the second search each have one random order. The rest of the second search and the third search share one order from a word model in `src/realbugs/rank.py`, with the most promising posts first. The model learned from the decisions on the first search and on batches 1, 3 and 5 of the second search, which were finished when the order was made, and gets no score and no report.

Reading stops after the batch in which 500 programs show the bug in the pilot, which means that every run with the bug ends with a lower score than every fixed run. Up to three batches are read at the same time, so a batch that has started is also finished and counted.

The dump replaced a second search on the website on 2026-12-30, because the daily limit of the website was reached. The stop rule, the third search, and the word model were added on the same day, because the second search gives few programs. No report of LHD was computed before.

## How a bug is rebuilt

- One file holds the program with the bug and with the fix, and only the defect of the post differs.
- The network, the loss, the optimizer, the learning rate, and the batch size come from the post.
- A program from TensorFlow 1 or another old library is rebuilt in PyTorch or Keras with the same start weights and the same loss.
- A Keras program gets the cross-entropy loss of the Keras version of the post, because a wrong last activation has another effect in each version. The version comes from the post, or else from the date of the question, and `src/realbugs/losses.py` holds the three kinds. The gates of LSTM and GRU layers, the steps of RMSprop and Nadam, and the epsilon of all optimizers follow the version in the same way, in `src/realbugs/versions.py`. A relu of Keras hands on a NaN gradient as in TensorFlow, and an LSTM of another library that is rebuilt in PyTorch has one bias vector and not two. An LSTM or a GRU of old Keras that is rebuilt in PyTorch has the gates of PyTorch.
- The data is a subset when the full data is slow, and every program records 10 to 20 epochs. When the training with the bug is much shorter than the fixed training, the whole short training is cut into the same number of recorded epochs, so no epoch is recorded after the training ends.
- The score is measured the same way with the bug and with the fix.

## Pilot

Every program first gets three fixed runs and three runs with the bug, on seeds that are never scored. A program changes at most once after the pilot, and only for one of five reasons.

1. A run ends with an error.
2. A run takes longer than 60 seconds.
3. The program differs from the post.
4. The fixed program does not learn.
5. The bad training of the post does not appear.

For reasons 4 and 5, only parts that the post leaves open change, such as the size of the data, the number of epochs, and the stand-in data. The defect and the fix never change. LHD's reports are never computed for a pilot run, and [data/changes.csv](../data/changes.csv) lists every changed program. No program changes after the scored runs start.

This section was added on 2026-12-30, after a first test of 25 programs and before any report of LHD was computed. The losses of the old Keras versions were added on the same day, after the pilot of 93 programs and before any report of LHD was computed. The gates and the steps of the old versions were added at the end of the same day, after an independent check of 30 programs, and the epsilon, the relu gradient and the one bias vector followed on 2026-12-31 after a check of 60 more programs. No report of LHD was computed before these additions, and every affected program got a new pilot.

After the pilot, 120 random programs were compared with the posts again. 91 were right, 22 had a small difference, and 7 broke a rule, and [data/checks.csv](../data/checks.csv) holds every result. Of the 7 programs, 3 were corrected, and the bug did not show in the pilot of the other 4. The differences between library versions were corrected in all programs. Most programs train with float32, also when the post has float64.

## Runs

| Runs of each bug | Program | Seeds | Use |
|---|---|---|---|
| 20 | Fixed | 0 to 19 | Healthy ranges |
| 5 | Fixed | 1000 to 1004 | False positives |
| 5 | With the bug | 2000 to 2004 | Detection |

## Which bugs are scored

A bug is reproduced when the final score of the 5 runs with the bug is lower than the final score of the 25 fixed runs, with p under 0.05 in a one-sided Mann-Whitney U test, and when every fixed run ends with finite numbers. LHD's reports are not used for this step. The other bugs are counted and listed.

## Scoring

- LHD has the settings of the study, with a margin of 0.5, a floor of 0.05, a patience of three consecutive epochs, and five signals. The four-signal variant is scored too.
- For the accuracy baseline, a detection is recorded when the score is below the lowest healthy value for three consecutive epochs.
- A bug counts as detected when at least 3 of the 5 runs are detected.
- For LHD and the accuracy baseline, the bugs that both, only one, or neither method detects are counted, and so are the bugs where LHD's median detection epoch is earlier, the same, or later.
- The diagnosis and the layer of a bug are the most common ones in the detected runs. For a bug of the kind last activation, the defect is in the last layer, so the number of such bugs where LHD names the last layer is given.
- For the programs that are not reproduced, the number that each method reports is given apart, because such a change of the program did not make the training worse.
- Some defects change the number of training steps, such as too few epochs or another batch size, and a recorded epoch then holds fewer or more steps than in the fixed program. The detected bugs are also counted without such programs.
- Some programs have no random part, because the start weights are fixed and every step uses all rows, so all fixed runs are equal. The detected bugs are also counted without such programs.
- The posts of the third search were ordered by a word model, so the detected bugs are also counted for the first search alone, where every post was read.
- Every number is given for all reproduced bugs and never only for a chosen group.
